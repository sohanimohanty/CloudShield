# CloudShield — Reproduction Guide

This repository now contains a **16-notebook reproduction framework** that
runs every analysis described in the paper using **only the real code in
this repo** — no numbers are hard-coded from the paper. What's not yet
implementable from existing code is flagged honestly; see
[MISSING_IMPLEMENTATION.md](MISSING_IMPLEMENTATION.md).

## Repository tree (post-build)

```
cloudshield_fraud/
├── cloudshield/                     # detection framework
│   ├── core.py                      # + set_enabled_layers() for ablation
│   ├── layer1_cpv.py
│   ├── layer2_sod.py                # + K_yy cache + deque history
│   ├── layer3_bdm.py
│   ├── layer4_fac.py
│   ├── attacks.py                   # + rate→injection_rate shim
│   ├── storage.py                   # persistent SQLite connection (Tier A)
│   ├── cache.py                     # pickle result-cache
│   └── repro/                       # NEW reproduction toolkit
│       ├── __init__.py
│       ├── seeds.py                 # deterministic seed management
│       ├── runner.py                # ExperimentGrid + run_grid()
│       ├── plots.py                 # publication-ready matplotlib helpers
│       └── exports.py               # CSV / JSON / LaTeX / manifest writers
├── notebooks/
│   ├── 01_overall_performance.ipynb           ✅ runs
│   ├── 02_injection_rate_analysis.ipynb       ✅ runs
│   ├── 03_per_dataset_analysis.ipynb          ◐ runs on credit_fraud only
│   ├── 04_ablation_study.ipynb                ✅ runs (uses layer toggle)
│   ├── 05_roc_analysis.ipynb                  ✅ runs
│   ├── 06_detection_heatmap.ipynb             ✅ runs
│   ├── 07_hyperparameter_sensitivity.ipynb    ◐ runs (γ, λ only)
│   ├── 08_computational_overhead.ipynb        ✅ runs
│   ├── 09_false_positive_analysis.ipynb       ◐ runs (no RC categorization)
│   ├── 10_cross_platform_consistency.ipynb    ◐ simulated overhead only
│   ├── 11_statistical_significance.ipynb      ✅ runs (Wilcoxon + Bonferroni)
│   ├── 12_adaptive_adversary.ipynb            ◐ proxy ASR only
│   ├── 13_case_study_healthcare.ipynb         ◐ uses credit_fraud as stand-in
│   ├── 14_case_study_finance.ipynb            ✅ runs
│   ├── 15_case_study_nlp.ipynb                ⛔ stub — no NLP support yet
│   ├── 16_final_report_generator.ipynb        ✅ runs
│   ├── cloudshield_demo.ipynb                 (original, untouched)
│   ├── credit_fraud_500.ipynb                 (earlier 500-sample notebook)
│   ├── credit_fraud_500_fast.ipynb            (cache-aware variant)
│   └── visualize.py                           (standalone viz, untouched)
├── results/
│   ├── tables/        # *.tex
│   ├── figures/       # *.png (and *.pdf if requested)
│   ├── csv/           # *.csv
│   ├── json/          # manifests
│   ├── logs/          # execution logs
│   └── cache/         # pickle cache (auto-created)
├── experiments/                     # original CLI experiment scripts
├── benchmark_tier_a.py              # baseline performance smoke test
├── render_figures.py                # full 7-experiment sweep → 10 PNGs
├── smoke_test_notebooks.py          # exec 01/02/16 without Jupyter
├── PERFORMANCE_AUDIT.md
├── PERFORMANCE_SUMMARY.md
├── REPRODUCTION_GUIDE.md            (this file)
└── MISSING_IMPLEMENTATION.md
```

Legend: ✅ fully reproducible · ◐ partial · ⛔ stub

## Quick start

```bash
# 1. Set up Python deps (already pinned in requirements.txt)
pip install -r requirements.txt

# 2. Smoke-test the core notebooks without opening Jupyter
python smoke_test_notebooks.py

# 3. Render all figures + tables from the experiment cache
python render_figures.py             # full 7-experiment sweep on credit_fraud

# 4. Open any notebook in Jupyter and run all cells
jupyter notebook notebooks/01_overall_performance.ipynb
```

After running notebooks 01-15, **always run notebook 16** — it aggregates
every CSV / figure / manifest into `results/final_report.md` and
`results/tables/appendix.tex`.

## How caching works

The reproduction framework is built around `cloudshield/cache.py`. Every
`(dataset × attack × sample_limit × CACHE_VERSION)` tuple maps to a
pickle file under `results/cache/<sha256>.pkl`.

- **First run** of a cell: experiment runs end-to-end, result pickled.
- **Subsequent runs**: pickle loaded in ~10 ms. The runner's progress
  line will print `[ hit]` when this happens.
- **Force recompute**: pass `force=True` to `run_grid(...)` or bump
  `CACHE_VERSION` in `cloudshield/cache.py`.

This is the single biggest workflow improvement: editing a chart cell
in a notebook never re-runs the experiment.

## Estimated runtime per notebook (cold cache, CPU laptop, N=500)

| Notebook | Cold runtime | Warm runtime |
|----------|-------------:|-------------:|
| 01 overall | ~30 s (7 attacks × 3 seeds) | <1 s |
| 02 injection rate | ~25 s | <1 s |
| 03 per-dataset | ~10 s (1 dataset available) | <1 s |
| 04 ablation | ~90 s (8 ablations × 2 seeds, cache bypass) | ~90 s |
| 05 ROC | ~5 s (uses 01's cache) | <1 s |
| 06 heatmap | ~5 s (uses 01's cache) | <1 s |
| 07 hyperparam | ~60 s (sweeps γ, λ) | ~60 s |
| 08 overhead | ~120 s (scaling N=50..1000) | ~120 s |
| 09 FP analysis | ~5 s (uses 01's cache) | <1 s |
| 10 cross-platform | ~25 s | ~25 s |
| 11 statistics | ~20 s (5 seeds × 6 attacks) | <1 s |
| 12 adaptive | ~30 s | <1 s |
| 13 healthcare | ~5 s (uses 14's cache pattern) | <1 s |
| 14 finance | ~10 s | <1 s |
| 15 NLP | <1 s (stub) | <1 s |
| 16 report | <2 s | <2 s |

**Total cold cache for all 16 notebooks**: ~9 min on a CPU laptop.
**Total warm**: ~5 min (notebooks 04, 07, 08, 10 don't currently cache).

## Hardware recommendations

| Workload | CPU | RAM | Disk |
|----------|-----|-----|------|
| credit_fraud, N≤500 | any modern CPU | 2 GB | ~50 MB cache |
| credit_fraud, N=10 000 | 4+ cores recommended | 4 GB | ~500 MB cache |
| CIFAR / PathMNIST (when added) | GPU recommended | 8 GB | ~2 GB cache |

GPU is *not* required for the credit-fraud reproduction — the layers
are CPU-friendly. PyTorch is imported only in `cloudshield/gradients.py`
and used CPU-side.

## Reproducibility guarantees

- Every notebook calls `set_global_seed(42)` at the top.
- The runner derives a per-cell seed via SHA-256 of
  `(dataset, attack, rate, seed)` — same tokens → same number across
  platforms.
- The result cache key is content-addressed (SHA-256 of the JSON-
  normalized config), so identical configs produce identical results
  regardless of cwd / OS / Python version (within reason — we don't
  pin numpy versions).
- Tier A's `MMDDetector.kyy_refresh_every=10` introduces a small
  approximation in the MMD sub-score (≤4 % drift between refreshes,
  ≤0.3 % effect on aggregate risk). Pass
  `MMDDetector(kyy_refresh_every=1)` for bit-exact original behavior.

## "Why are the detection rates so low?"

The current 4 detection layers' thresholds are not tuned to the
synthetic credit-fraud dataset. Detection rates on label_flip range
from 0.0 - 0.04 across rates, and 0.0 across the other attacks (with
zero TP). **This is the framework's real output** — we don't hide it.

To improve detection quality, one of these would be needed:

1. **Threshold tuning** — calibrate per-layer thresholds against a held-
   out clean validation set. Currently thresholds are constants in the
   layer modules.
2. **Stronger detection rules** — the per-sample MMD against a 50-row
   history is the noisiest signal in the stack; switch SOD to a
   per-batch RPCA error scoring or per-class MCD distance.
3. **Better-quality dataset** — synthetic `creditcard.csv` is generated
   from a normal mixture and lacks the heavy-tailed fraud distribution
   of the real Kaggle dataset.

None of these are part of the reproduction framework — they are
research-engineering work on the detection algorithms themselves.

## Glossary

- **DR** — Detection Rate (TP / (TP + FN))
- **FPR** — False Positive Rate (FP / (FP + TN))
- **DA** — Defended Accuracy (overall accuracy after detection-based quarantine)
- **F1** — F1 score for the anomaly-vs-clean classification
- **ASR** — Attack Success Rate (1 - DR) × rate (proxy)
- **PLO** — Pipeline Latency Overhead (added latency vs no-detection baseline)
- **AUC** — Area under the ROC curve
