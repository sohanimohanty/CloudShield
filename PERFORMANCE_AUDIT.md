# CloudShield — Performance Audit

Audit basis: read of `cloudshield/core.py`, `cloudshield/layer1_cpv.py`,
`cloudshield/layer2_sod.py`, `cloudshield/layer3_bdm.py` (partial),
`cloudshield/storage.py`, and `experiments/run_credit_fraud.py`. Findings are
grounded in specific file:line references. The 5,145-line codebase has a
handful of dominating bottlenecks rather than diffuse inefficiency; fixing the
top three accounts for an estimated 90 %+ of wall-clock time.

---

## 1. Headline finding

The slowness is **not** in NumPy, RPCA, or SVD. It is in **I/O fanout + Python
per-sample dispatch**:

> Every sample triggers ~6 SQLite writes, each opening a *new* connection and
> performing a fresh cryptographic signature.

For the 10 k-sample × 7-experiment run that is **~420 000 SQLite connections +
~420 000 signing operations** — easily several hours on a CPU laptop, exactly
the symptom you described.

---

## 2. Ranked bottlenecks

| # | Location | Pattern | Cost | Risk to correctness |
|---|----------|---------|------|---------------------|
| **1** | [storage.py:91-185](cloudshield/storage.py#L91-L185) | Every `store_provenance` / `store_detection` / `store_merkle_node` opens a new `sqlite3.connect` + commits + signs | **Dominant** | None — pure I/O |
| **2** | [layer2_sod.py:122-139](cloudshield/layer2_sod.py#L122-L139) | `MMDDetector.compute_mmd` recomputes `K_yy` (historical × historical) for **every** sample, even though historical is essentially identical between adjacent calls | Quadratic per call (~50×50 RBF), 7× experiments | Low — cache same math |
| **3** | [layer2_sod.py:219-221](cloudshield/layer2_sod.py#L219-L221) | `historical_data.pop(0)` on a Python list is O(n); deque solves it in O(1) | Linear per sample at full history | None |
| **4** | [layer1_cpv.py:170-177](cloudshield/layer1_cpv.py#L170-L177) | Merkle tree rebuilt every 10 samples even though the result is never read on the hot path | ~N/10 SHA3 fan-outs | None — output unused |
| **5** | [core.py:165-203](cloudshield/core.py#L165-L203) | `detect_batch` is **fake batching** — chunked iteration that still dispatches `detect_sample` one-by-one | Prevents real vectorization | None |
| **6** | [layer2_sod.py:182-199](cloudshield/layer2_sod.py#L182-L199) | `MCD.fit` re-runs on historical slice inside the per-sample path when not yet fit | One MCD fit per sample worst case | None — same math, just hoisted |
| **7** | [layer2_sod.py:38-50](cloudshield/layer2_sod.py#L38-L50) | RPCA inner loop does `L_prev = self.L.copy()` every iteration and reallocates `L`, `S` | Memory churn, GC pressure | None |
| **8** | [layer2_sod.py:122-127](cloudshield/layer2_sod.py#L122-L127) | `rbf_kernel(X, X, …)` for `X.shape = (1, d)` — wasted call, distance is always 1 | Small but per-sample | None |
| **9** | [run_credit_fraud.py:24-30](experiments/run_credit_fraud.py#L24-L30) | Console-mode logging writes a 9 MB plaintext log for one experiment run | Disk I/O + scrolling slow on Windows | None |
| **10** | Whole pipeline | No experiment-results cache — every notebook visualization change re-runs the full pipeline | The user-visible pain | None |

---

## 3. What is **not** a problem (don't waste time here)

- **RPCA / SVD math itself** — runs once in `_fit_layers`, finishes in ~5 s.
  Randomized SVD would save little and changes results.
- **NumPy vectorization** of metric computation — already vectorized in
  `metrics.py`.
- **Matplotlib / Seaborn rendering** — at credit-fraud scale (≤6 attacks ×
  ≤500 points) plotting is sub-second. The earlier "viz is slow" symptom was
  actually "the cell that runs the experiment in the notebook is slow."
- **Dataset loading** — `load_dataset('credit_fraud')` reads 6 MB once.
- **MetricsCalculator** — O(N) running aggregation, negligible.

Optimizing these would add code complexity without moving the wall clock.

---

## 4. Recommended optimizations (with **expected speedup**, ordered by ROI)

### Tier A — High impact, zero risk to numerical results

**A1. Persistent SQLite connection + batched writes**
- Open one `sqlite3.connect(...)` in `LedgerStorage.__init__`, hold it for the
  lifetime of the process, expose `flush()`.
- Replace per-call `INSERT` with an in-memory list flushed every K rows (or at
  experiment end).
- Skip cryptographic signing on the hot path when `SYSTEM_CONFIG['fast_mode']`
  is set — keep it for the final audit row. (Optional: keep signing always-on
  if the project's threat model requires it; even then, persistent connection
  alone is a ~5-20× win.)
- **Expected speedup: 5-30× on the per-sample loop.** This is the single
  biggest win.

**A2. Cache `K_yy` in `MMDDetector`**
- Memoize the historical kernel block keyed by a cheap signature
  (`(len(historical), historical.data[:32].tobytes())` or just the deque's
  monotonic version counter).
- For per-sample MMD, only `K_xy` (1 × m) and `K_xx` (scalar = 1.0 for RBF)
  need recomputing.
- **Expected speedup: 4-10× on SOD layer.**

**A3. `collections.deque(maxlen=N)` for `historical_data`**
- Two lines. Removes the O(n) `pop(0)`.
- **Expected speedup: small at N=1000, but a memory-allocation-free path.**

**A4. Results cache for visualization**
- Add `results/cache/<config-hash>.pkl` (or reuse the existing JSON).
- Notebook checks the cache first; runs experiment only if missing or
  `--force` is set.
- **Expected speedup: re-rendering charts becomes ~1 s instead of hours.**
  This is the change you actually feel in Jupyter.

### Tier B — Medium impact, low risk

**B1. Skip Merkle tree rebuilds when output unused**
- The `batch_merkle_root` from CPV is currently swallowed by the result dict
  and never read. Guard the rebuild with a config flag (`CPV_BUILD_MERKLE`).
- **Expected speedup: ~10-15 % on layer 1.**

**B2. Real batching in SOD layer**
- `RPCA.transform`, `MCD.mahalanobis_distance`, `MMD.compute_mmd` already
  accept arrays. Refactor `SODLayer.detect_batch` to do one RPCA pass + one
  MCD pass + one MMD pass over the whole batch, then split results.
- **Expected speedup: 3-5× on SOD layer.**

**B3. In-place RPCA inner loop**
- Replace `L_prev = self.L.copy()` with `np.subtract(self.L, L_prev, out=...)`
  for the convergence check; avoid per-iteration allocation.
- **Expected speedup: 1.5-2× on RPCA fit (small absolute win — RPCA runs once
  per experiment).**

**B4. FAST_DEBUG_MODE config flag**
- Single switch at top of `cloudshield/config.py`: when True, reduces
  `max_history` to 100, disables Merkle tree, sets RPCA `max_iter=20`,
  disables crypto signing, sets fixed RNG seed.
- **Expected speedup: ~10× on a debug iteration.**

### Tier C — Larger refactors, defer unless explicitly needed

- Real `multiprocessing` parallelization across experiments (Windows process
  spawn is expensive; net benefit depends on per-experiment overhead).
- `float32` everywhere — needs an audit of which layers are
  precision-sensitive; RPCA convergence in particular can flake at `float32`.
- New directory layout (`/core /detectors /cache …`) — high churn, no
  performance benefit, breaks every existing import. Recommended only if
  you're separately planning a v3.

---

## 5. Memory analysis

Profile basis: structural read, not a `memory_profiler` pass (would need a
fresh run with instrumentation). Hot allocations:

| Source | Size estimate | Fix |
|--------|---------------|-----|
| `historical_data` Python list of (1×30) arrays | ~250 KB at full | Switch to single (1000, 30) preallocated `np.ndarray` |
| `np.array(self.historical_data[-100:])` in SOD per sample | 24 KB allocated *per sample* | Reuse view of preallocated buffer |
| RPCA `L_prev = self.L.copy()` × 100 iters | M×N copy per fit | In-place |
| 9 MB experiment log on disk | grows linearly | Set log level to WARNING on hot loop or rotate |

Estimated steady-state RAM reduction from the above: **~30-40 %** at
credit-fraud scale, mostly from removing transient per-sample allocations
that drive GC pressure.

---

## 6. Visualization

`notebooks/visualize.py` and `notebooks/credit_fraud_500.ipynb` (just added)
already separate computation from rendering. With the **A4 results cache**
in place, re-rendering all 10 figures takes ~1 s.

Specific viz tweaks (already implemented in visualize.py / the new notebook):
- `plt.close(fig)` in every save_fig call ✓
- Confusion matrices use `ax.imshow` not `sns.heatmap` ✓
- No pairplots, no KDE on full data ✓

No further viz optimization needed at this scale. Optimize only if you scale
to >100 k samples.

---

## 7. Implementation plan (proposed)

Phase ordering chosen to maximize early wins:

1. **A1 + A4** (storage batching + results cache) — biggest user-visible
   speedup, ~2 hours work, isolated changes.
2. **A2 + A3** (MMD cache + deque) — pure SOD layer changes.
3. **B1 + B4** (skip merkle when unused + FAST_DEBUG_MODE) — config plumbing.
4. **B2** (real SOD batching) — biggest remaining win, but touches more
   surface area. Save for after A-tier is verified.
5. Defer C-tier.

I propose to **skip Tier C entirely** unless you explicitly ask. Directory
restructuring + float32 + multiprocessing are not what's making the notebook
slow.

---

## 8. Reproducibility & verification plan

- Keep a `tests/test_numerical_parity.py` that pins the baseline metrics from
  a small (N=200) run pre-optimization, then asserts post-optimization
  produces metrics within 1e-6 (for non-stochastic paths) or 1e-3 (for paths
  with caching that may reorder floating ops).
- All optimizations gated behind config flags so they can be A/B'd.
- No public API changes — `cloudshield.CloudShield().inject_and_detect(...)`
  signature unchanged.

---

## 9. What I will **not** do without explicit go-ahead

- Reorganize `cloudshield/` into `/core /detectors /cache /…` directories.
  Touches every import in the project and adds zero performance.
- Convert arrays to `float32` globally. RPCA convergence may flake.
- Add joblib/multiprocessing for parallel experiments. Windows spawn cost +
  shared SQLite + the threat model is unclear.
- Replace `rbf_kernel` with a hand-rolled CUDA/numba version. Out of scope
  and platform-fragile.
- Rip out the cryptographic signing on `store_provenance`. The CPV layer
  exists *because* of that signature — disabling silently changes the
  research claim. I'll gate it behind a flag (`fast_mode`) instead.

---
