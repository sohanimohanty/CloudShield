# Missing Implementation Report

This is the honest gap analysis. The 16 reproduction notebooks are built
and runnable. For paper-faithful reproduction, the items below would
need to be filled in. Each entry includes **rough effort** and **which
notebook it unblocks**.

Legend:
- 🔴 blocks a notebook entirely
- 🟡 lets a notebook produce more than the credit_fraud-only output
- 🟢 nice-to-have

---

## 1. Dataset loaders 🔴 🟡

`cloudshield/datasets.py` only generates a synthetic `credit_fraud`
file. The other 5 dataset entries in `cloudshield/config.py` have no
loader code:

| Dataset | Source | Loader status | Effort |
|---------|--------|---------------|--------|
| MNIST | torchvision.datasets.MNIST | not implemented | 1-2 hrs |
| CIFAR-10 | torchvision.datasets.CIFAR10 | not implemented | 1-2 hrs |
| HAR | UCI archive (CSV download) | not implemented | 3-4 hrs |
| IMDB | torchtext / HuggingFace | not implemented | 4-6 hrs (needs tokenizer + embeddings) |
| PathMNIST | medmnist | not implemented | 2-3 hrs |

Unblocks: **notebook 03** (per-dataset), **notebook 06** (cross-dataset
heatmap), **notebook 13** (healthcare via PathMNIST), **notebook 15**
(NLP via IMDB).

### Minimal contract

Each loader must return a dict shaped like the existing credit_fraud
loader:

```python
{
    'n_samples': int,
    'n_features': int,
    'X_train': np.ndarray,   # shape (n_samples, n_features) for tabular,
                              # or (n_samples, ...) for image
    'y_train': np.ndarray,   # shape (n_samples,), int labels
    'X_test':  np.ndarray,
    'y_test':  np.ndarray,
}
```

For image datasets, `X_train` should be flattened or the detection
layers need an upstream feature-extraction step (out of scope here).

---

## 2. Attack class implementations 🔴

The paper describes 8 attack families; the repo has 4 classes that run
(after my `rate→injection_rate` shim) plus 1 partially implemented:

| Attack | Repo status | Effort to complete |
|--------|-------------|--------------------|
| Label Flipping | ✅ works (low DR — needs threshold tuning, not class fix) | — |
| Backdoor (static) | ✅ runs but DR=0 in benchmark | tune the trigger pattern in `BackdoorAttack` |
| Backdoor (dynamic) | ❌ not implemented | 1 day |
| Noise injection | ✅ runs but DR=0 | feature-level (std) is too small; tune `noise_std` |
| Adversarial (FGSM) | ✅ runs but DR=0 | needs target gradient access — `GradientAnalyzer` exists; wire it in |
| Gradient-matching feature perturbation | ❌ not implemented | 2-3 days |
| Trojan NLP | ❌ not implemented | 3-4 days (depends on IMDB loader) |
| Supply-chain poisoning | ❌ not implemented | 2-3 days (needs multi-stage injection harness) |
| Clean-label backdoor | ⚠️ skeleton in `attacks.py` (`CleanLabelAttack`) but not wired into `AttackInjector` | 1 day |
| Model degradation | ❌ not implemented | 2-3 days |

Unblocks: **notebook 05** (ROC across all attack types), **notebook 12**
(real adaptive attacks not just rate sweep), **notebook 15** (NLP
trojan case study).

---

## 3. Detection threshold calibration 🟡

Independently of any missing code, the **DR≈0 problem** for non-
label_flip attacks is a tuning issue, not a missing-module issue:

- `SOD._normalize_score` divides raw RPCA error by a hard-coded
  constant of 10 (`layer2_sod.py:294`), MCD distance by 20, MMD by 1.
  These constants were chosen without per-dataset calibration.
- `SOD._get_adaptive_threshold` always returns 0.5 (the "adaptive"
  branch only fires when `recent_scores` is non-empty, but that list
  is never populated — see `layer2_sod.py:302-309`).
- The FAC consensus threshold is buried in `layer4_fac.py` and isn't
  exposed.

Fix: add a `cloudshield/calibration.py` module that takes a held-out
clean batch and computes per-layer percentiles for use as thresholds.
Effort: ~1 day.

Unblocks meaningful numbers in **all notebooks**.

---

## 4. Hyperparameter exposure 🟢

For notebook 07, these knobs are needed but currently hard-coded:

| Hyperparameter | Location | Suggested API |
|----------------|----------|---------------|
| GNA threshold *k* | `cloudshield/gradients.py:~150` | `GradientAnalyzer(threshold_k=...)` |
| SDS thresholds | `cloudshield/layer3_bdm.py:~250` | `SDSDetector(thresholds={...})` |
| FAC consensus threshold | `cloudshield/layer4_fac.py:~100` | `FACLayer(consensus_threshold=...)` |

Effort: ~2 hrs each.

---

## 5. False-positive root-cause categorization 🟢

Notebook 09 currently shows the FP rate and score distribution. The
paper categorizes each FP into one of:

- Out-of-distribution
- Domain shift
- Augmentation artifact
- High-gradient clean sample

To support this we'd need a `cloudshield/fp_diagnostics.py` module that
takes a flagged-clean sample and runs:

1. Nearest-training-neighbor distance ratio (OOD signal)
2. Class-prior shift test (domain shift)
3. Augmentation detector (depends on whether augmentations were applied)
4. Gradient-norm test (existing `GradientAnalyzer` can supply this)

Effort: ~1 week. Modest value unless real datasets are in play.

---

## 6. Cross-platform measurement 🟢

Notebook 10 currently simulates AWS/GCP/Azure latency by adding a
constant per-sample sleep. For real numbers, the experiments would need
to be packaged (Docker + IaC) and run on the three platforms. This is
infrastructure work, not algorithm work, and is orthogonal to the
research claim.

Effort: ~1-2 weeks. **Skip unless reviewers require it.**

---

## 7. Adaptive adversary 🟡

`experiments/adaptive_adversary.py` exists in the repo but its public
API is incomplete and it isn't called by anything. Currently notebook 12
uses a proxy:

> `ASR_proxy = (1 - DR) * injection_rate`

For a real adaptive adversary, we need:
- A gradient-masking attack (uses model gradients to evade SOD/BDM)
- A slow-drift attack (gradually shifts feature distribution)
- A combined attack (multi-family poisoning)

Effort: ~3-5 days (depends on whether we surface model gradients
through `GradientAnalyzer`).

---

## 8. Case-study scaffolding 🟢

Notebooks 13/15 (healthcare, NLP) currently use credit_fraud as a
stand-in for the case-study template. Once dataset loaders exist for
PathMNIST and IMDB respectively, only the dataset name needs to change
in those notebooks.

---

## Priority order if you're going to fill these in

1. **Calibration module** (§3). Single change with the highest impact —
   makes existing detection actually work.
2. **MNIST + CIFAR-10 loaders** (§1). Cheapest non-credit-fraud
   datasets to add (torchvision one-liners).
3. **Wire `CleanLabelAttack` + fix `BackdoorAttack`/`NoiseAttack`
   parameters** (§2). Existing classes, just need tuning + plumbing.
4. **Hyperparameter exposure** (§4). 2 hours each, unblocks notebook 07.
5. **IMDB + NLP trojan** (§1, §2). Two-day effort each but unblocks
   notebook 15.
6. **Adaptive adversary** (§7). Higher complexity, lower marginal
   value than 1-5.

---

## What's already done (post-build status)

- ✅ Tier A optimizations (storage, MMD cache, deque history,
  experiment cache) — see `PERFORMANCE_SUMMARY.md`
- ✅ Repro framework: `cloudshield/repro/{seeds,runner,plots,exports}`
- ✅ Layer-toggle for ablation (`CloudShield.set_enabled_layers`)
- ✅ All 16 notebooks generated and structurally valid
- ✅ 3 of them smoke-tested end-to-end without errors
  (01_overall_performance, 02_injection_rate_analysis,
  16_final_report_generator)
- ✅ Result cache, deterministic seeds, manifest export, LaTeX export

The framework is real. The science needs work.
