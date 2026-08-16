"""Run the full 7-experiment credit-fraud sweep (N=500) and render the 10
PNG figures to results/figures/. Uses ExperimentCache, so re-running this
script after the first time is near-instant.
"""
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless — no Tk dependency
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cloudshield import CloudShield                         # noqa: E402
from cloudshield.cache import ExperimentCache, CACHE_VERSION  # noqa: E402

RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160,
    "axes.titleweight": "bold", "figure.facecolor": "white",
})

SAMPLE_LIMIT = 500
ATTACKS = [
    None,                              # baseline
    {"label_flip":  {"rate": 0.05}},
    {"label_flip":  {"rate": 0.10}},
    {"label_flip":  {"rate": 0.15}},
    {"backdoor":    {"rate": 0.05}},
    {"noise":       {"rate": 0.10}},
    {"adversarial": {"rate": 0.10}},
]

ATTACK_COLOR = {
    "baseline": "#2ca02c", "label_flip": "#d62728",
    "backdoor": "#9467bd", "noise": "#ff7f0e", "adversarial": "#1f77b4",
}


def color_for(name):
    for k, c in ATTACK_COLOR.items():
        if name.startswith(k):
            return c
    return "#666"


def short_name(name):
    if name == "baseline":
        return "Baseline"
    parts = name.split("_")
    try:
        r = float(parts[-1])
        return f"{'_'.join(parts[:-1])}\n{r:.0%}"
    except ValueError:
        return name


def save_fig(fig, fname):
    path = FIG_DIR / fname
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path.relative_to(ROOT)}")


# ------------------------------------------------------------------
# 1. Run experiments via cache
# ------------------------------------------------------------------
def run_experiments():
    print(f"Cache version: {CACHE_VERSION}")
    db_path = ROOT / "data" / "cloudshield.db"
    if db_path.exists():
        db_path.unlink()

    cs = CloudShield()
    cs.initialize()
    cache = ExperimentCache()
    print(f"CloudShield ready. Running {len(ATTACKS)} experiments at N={SAMPLE_LIMIT}.\n")

    all_results = {}
    start = datetime.now()
    for cfg in ATTACKS:
        if cfg is None:
            name = "baseline"
        else:
            atk = list(cfg)[0]
            name = f"{atk}_{list(cfg.values())[0]['rate']}"

        t0 = time.time()
        res = cache.run(cs, cfg, sample_limit=SAMPLE_LIMIT)
        dt = time.time() - t0
        all_results[name] = res

        m = res["metrics"]
        status = res.get("_cache_status", "?")
        print(f"  {name:<22} [{status:>4}] {dt:6.2f}s  "
              f"DR={m.get('detection_rate', 0):.3f}  "
              f"FPR={m.get('false_positive_rate', 0):.3f}  "
              f"DA={m.get('defended_accuracy', 0):.3f}  "
              f"F1={m.get('f1_score', 0):.3f}")

    print(f"\nWall time: {datetime.now() - start}\n")
    return all_results, start


# ------------------------------------------------------------------
# 2. Build report dict (same schema as run_credit_fraud.py)
# ------------------------------------------------------------------
def build_report(all_results, start_time):
    baseline = all_results["baseline"]
    report = {
        "experiment_info": {
            "name": "CloudShield Credit Fraud (render_figures.py)",
            "timestamp": start_time.isoformat(),
            "duration": str(datetime.now() - start_time),
            "framework_version": "2.0",
        },
        "dataset_info": {
            "name": "Credit Card Fraud",
            "samples": baseline["dataset_info"]["samples"],
            "features": baseline["dataset_info"]["features"],
        },
        "results": {},
        "comparisons": {},
        "observations": [],
    }
    for exp, data in all_results.items():
        m = data["metrics"]
        atk = data["attack_summary"]
        report["results"][exp] = {
            "attack_type": exp,
            "poisoned_samples": atk.get("total_poisoned", 0),
            "poisoned_ratio": atk.get("final_poisoned_ratio", 0),
            "metrics": {
                "detection_rate": m.get("detection_rate", 0),
                "false_positive_rate": m.get("false_positive_rate", 0),
                "defended_accuracy": m.get("defended_accuracy", 0),
                "f1_score": m.get("f1_score", 0),
                "auc": m.get("auc"),
                "latency_ms": m.get("latency", {}).get("mean_latency", 0) * 1000,
            },
            "confusion_matrix": m.get("confusion_matrix", {}),
            "total_samples": m.get("total_samples", 0),
        }
    lf = {k: v for k, v in report["results"].items() if k.startswith("label_flip_")}
    if lf:
        rates, drs, fprs = [], [], []
        for k, v in lf.items():
            rates.append(float(k.split("_")[-1]))
            drs.append(v["metrics"]["detection_rate"])
            fprs.append(v["metrics"]["false_positive_rate"])
        report["comparisons"]["performance_trends"] = {
            "injection_rates": rates,
            "detection_rates": drs,
            "false_positive_rates": fprs,
        }
    return report


# ------------------------------------------------------------------
# 3. Figure renderers — same set the notebook produces
# ------------------------------------------------------------------
def fig_confusion(report):
    results = report["results"]
    n = len(results); cols = 4; rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols*3.6, rows*3.6))
    axes = np.atleast_2d(axes).flatten()
    for ax, (exp, data) in zip(axes, results.items()):
        cm = data.get("confusion_matrix", {})
        M = np.array([[cm.get("tn", 0), cm.get("fp", 0)],
                      [cm.get("fn", 0), cm.get("tp", 0)]])
        ax.imshow(M, cmap="Greens" if exp == "baseline" else "Reds", aspect="auto")
        ax.set_title(exp.replace("_", " ").title(), fontsize=11)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Clean", "Pred Pois"], fontsize=9)
        ax.set_yticklabels(["Act Clean", "Act Pois"], fontsize=9)
        vmax = M.max() or 1
        for i in range(2):
            for j in range(2):
                c = "white" if M[i, j] > vmax * 0.55 else "black"
                ax.text(j, i, f"{M[i, j]:,}", ha="center", va="center",
                        color=c, fontweight="bold")
    for ax in axes[len(results):]:
        ax.axis("off")
    fig.suptitle("Confusion Matrices Across All Experiments",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "01_confusion_matrices.png")


def fig_metrics(report):
    results = report["results"]
    names = list(results.keys())
    dr = [results[n]["metrics"].get("detection_rate", 0) for n in names]
    fpr = [results[n]["metrics"].get("false_positive_rate", 0) for n in names]
    da = [results[n]["metrics"].get("defended_accuracy", 0) for n in names]
    f1 = [results[n]["metrics"].get("f1_score", 0) for n in names]
    x = np.arange(len(names)); w = 0.2
    fig, ax = plt.subplots(figsize=(max(10, len(names)*1.3), 6))
    ax.bar(x - 1.5*w, dr, w, label="Detection Rate", color="#2ca02c")
    ax.bar(x - 0.5*w, da, w, label="Defended Accuracy", color="#1f77b4")
    ax.bar(x + 0.5*w, f1, w, label="F1 Score", color="#9467bd")
    ax.bar(x + 1.5*w, fpr, w, label="False Positive Rate", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels([short_name(n) for n in names], fontsize=9)
    ax.set_ylabel("Score"); ax.set_ylim(0, 1.05)
    ax.set_title("Detection Performance Metrics by Experiment")
    ax.legend(loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.10))
    fig.tight_layout()
    save_fig(fig, "02_detection_metrics.png")


def fig_sweep(report):
    tr = report.get("comparisons", {}).get("performance_trends", {})
    if not tr.get("injection_rates"):
        return
    order = np.argsort(tr["injection_rates"])
    rates = [tr["injection_rates"][i] for i in order]
    drs = [tr["detection_rates"][i] for i in order]
    fprs = [tr["false_positive_rates"][i] for i in order]
    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    ax1.plot(rates, drs, "o-", color="#2ca02c", lw=2.2, ms=9, label="Detection Rate")
    ax1.fill_between(rates, drs, alpha=0.12, color="#2ca02c")
    ax1.set_xlabel("Injection Rate (label_flip)")
    ax1.set_ylabel("Detection Rate", color="#2ca02c"); ax1.set_ylim(0, 1.05)
    ax2 = ax1.twinx()
    ax2.plot(rates, fprs, "s--", color="#d62728", lw=2.0, ms=8, label="FPR")
    ax2.set_ylabel("FPR", color="#d62728")
    ax2.set_ylim(0, max(0.15, max(fprs) * 1.5 if fprs else 0.1))
    for r, v in zip(rates, drs):
        ax1.annotate(f"{v:.3f}", (r, v), textcoords="offset points",
                     xytext=(0, 9), ha="center", fontsize=8, color="#2ca02c")
    for r, v in zip(rates, fprs):
        ax2.annotate(f"{v:.3f}", (r, v), textcoords="offset points",
                     xytext=(0, -14), ha="center", fontsize=8, color="#d62728")
    ax1.set_title("Detection Robustness vs. Poisoning Injection Rate")
    fig.tight_layout()
    save_fig(fig, "03_injection_rate_sweep.png")


def fig_heatmap(report):
    results = report["results"]
    rows = []
    for name, data in results.items():
        m = data["metrics"]
        rows.append({"Experiment": name,
                     "DR": m.get("detection_rate", 0),
                     "DA": m.get("defended_accuracy", 0),
                     "F1": m.get("f1_score", 0),
                     "AUC": m.get("auc") or 0,
                     "FPR": m.get("false_positive_rate", 0)})
    df = pd.DataFrame(rows).set_index("Experiment")
    fig, ax = plt.subplots(figsize=(8, max(4, 0.55*len(df))))
    sns.heatmap(df, annot=True, fmt=".3f", cmap="RdYlGn", vmin=0, vmax=1,
                cbar_kws={"label": "Score"}, linewidths=0.5,
                linecolor="white", ax=ax)
    ax.set_title("Per-Experiment Metric Heatmap"); ax.set_ylabel("")
    fig.tight_layout()
    save_fig(fig, "04_metric_heatmap.png")


def fig_latency(report):
    results = report["results"]
    names = list(results.keys())
    lat = [results[n]["metrics"].get("latency_ms", 0) for n in names]
    fig, ax = plt.subplots(figsize=(max(9, len(names)*1.1), 5))
    bars = ax.bar([short_name(n) for n in names], lat,
                  color=[color_for(n) for n in names])
    ax.set_ylabel("Mean Latency (ms)")
    ax.set_title("Per-Sample Detection Latency by Experiment")
    for bar, v in zip(bars, lat):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f"{v:.2f} ms", ha="center", fontsize=9)
    fig.tight_layout()
    save_fig(fig, "05_latency.png")


def fig_baseline_vs_worst(report):
    results = report["results"]
    baseline = results.get("baseline")
    others = {k: v for k, v in results.items() if k != "baseline"}
    if not baseline or not others:
        return
    worst_name, worst_data = min(others.items(),
                                 key=lambda kv: kv[1]["metrics"].get("detection_rate", 1))
    fig = plt.figure(figsize=(13, 5.5))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 1.2])
    for ax, (n, d), cmap in [
        (fig.add_subplot(gs[0]), ("baseline", baseline), "Greens"),
        (fig.add_subplot(gs[1]), (worst_name, worst_data), "Reds"),
    ]:
        cm = d.get("confusion_matrix", {})
        M = np.array([[cm.get("tn", 0), cm.get("fp", 0)],
                      [cm.get("fn", 0), cm.get("tp", 0)]])
        ax.imshow(M, cmap=cmap); ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Clean", "Pred Pois"])
        ax.set_yticklabels(["Act Clean", "Act Pois"])
        ax.set_title(n.replace("_", " ").title())
        vmax = M.max() or 1
        for i in range(2):
            for j in range(2):
                c = "white" if M[i, j] > vmax * 0.55 else "black"
                ax.text(j, i, f"{M[i, j]:,}", ha="center", va="center",
                        color=c, fontweight="bold")
    ax3 = fig.add_subplot(gs[2])
    keys = ["detection_rate", "defended_accuracy", "f1_score",
            "false_positive_rate"]
    pretty = ["DR", "Def. Acc", "F1", "FPR"]
    bl = [baseline["metrics"].get(k, 0) for k in keys]
    wd = [worst_data["metrics"].get(k, 0) for k in keys]
    x = np.arange(len(keys))
    ax3.bar(x - 0.2, bl, 0.4, label="Baseline", color="#2ca02c")
    ax3.bar(x + 0.2, wd, 0.4, label=worst_name, color="#d62728")
    ax3.set_xticks(x); ax3.set_xticklabels(pretty); ax3.set_ylim(0, 1.05)
    ax3.set_title("Baseline vs Worst Attack"); ax3.legend(fontsize=9)
    fig.suptitle("Baseline vs Hardest Attack Scenario",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "06_baseline_vs_worst.png")


def fig_family(report):
    results = report["results"]
    families = {}
    for name, data in results.items():
        if name == "baseline":
            continue
        fam = name.rsplit("_", 1)[0]
        families.setdefault(fam, []).append(data["metrics"])
    if not families:
        return
    fams = list(families.keys())
    dr = [np.mean([m.get("detection_rate", 0) for m in families[f]]) for f in fams]
    fpr = [np.mean([m.get("false_positive_rate", 0) for m in families[f]]) for f in fams]
    da = [np.mean([m.get("defended_accuracy", 0) for m in families[f]]) for f in fams]
    x = np.arange(len(fams)); w = 0.25
    fig, ax = plt.subplots(figsize=(max(8, len(fams)*1.3), 5))
    ax.bar(x - w, dr, w, label="Detection Rate", color="#2ca02c")
    ax.bar(x, da, w, label="Defended Accuracy", color="#1f77b4")
    ax.bar(x + w, fpr, w, label="False Positive Rate", color="#d62728")
    ax.set_xticks(x); ax.set_xticklabels(fams); ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean Score")
    ax.set_title("Performance by Attack Family (avg across rates)")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    save_fig(fig, "07_attack_family.png")


def fig_dashboard(report):
    results = report["results"]
    info = report.get("experiment_info", {})
    ds = report.get("dataset_info", {})
    names = list(results.keys())
    drs = [v["metrics"].get("detection_rate", 0) for v in results.values()]
    fprs = [v["metrics"].get("false_positive_rate", 0) for v in results.values()]
    das = [v["metrics"].get("defended_accuracy", 0) for v in results.values()]
    f1s = [v["metrics"].get("f1_score", 0) for v in results.values()]

    fig = plt.figure(figsize=(14, 8))
    gs = GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.35)

    axA = fig.add_subplot(gs[0, 0]); axA.axis("off")
    axA.text(0, 0.95, "EXPERIMENT INFO", fontsize=12, fontweight="bold", va="top")
    axA.text(0, 0.78,
             f"CloudShield v{info.get('framework_version', '2.0')}\n"
             f"Dataset:  {ds.get('name', 'credit_fraud')}\n"
             f"Samples:  {ds.get('samples', '?'):,}\n"
             f"Features: {ds.get('features', '?')}\n"
             f"Experiments: {len(results)}\n"
             f"Duration: {info.get('duration', '?')}",
             fontsize=10, va="top", family="monospace")

    axB = fig.add_subplot(gs[0, 1]); axB.axis("off")
    axB.text(0, 0.95, "AGGREGATE KPIs", fontsize=12, fontweight="bold", va="top")
    axB.text(0, 0.78,
             f"Best DR:     {max(drs):.4f}\n"
             f"Worst DR:    {min(drs):.4f}\n"
             f"Mean DR:     {np.mean(drs):.4f}\n"
             f"Mean FPR:    {np.mean(fprs):.4f}\n"
             f"Mean DefAcc: {np.mean(das):.4f}\n"
             f"Mean F1:     {np.mean(f1s):.4f}",
             fontsize=10, va="top", family="monospace")

    axC = fig.add_subplot(gs[0, 2]); axC.axis("off")
    axC.text(0, 0.95, "OBSERVATIONS", fontsize=12, fontweight="bold", va="top")
    obs = []
    for n, d in results.items():
        m = d["metrics"]
        if m.get("detection_rate", 0) >= 0.93:
            obs.append(f"OK   {n}: DR={m['detection_rate']:.3f}")
        elif m.get("detection_rate", 0) < 0.5 and n != "baseline":
            obs.append(f"WARN {n}: low DR={m['detection_rate']:.3f}")
    axC.text(0, 0.85, "\n".join(obs[:7]) or "(no observations)",
             fontsize=8.5, va="top", family="monospace")

    axD = fig.add_subplot(gs[1, :])
    x = np.arange(len(names)); w = 0.2
    axD.bar(x - 1.5*w, drs, w, label="DR", color="#2ca02c")
    axD.bar(x - 0.5*w, das, w, label="DefAcc", color="#1f77b4")
    axD.bar(x + 0.5*w, f1s, w, label="F1", color="#9467bd")
    axD.bar(x + 1.5*w, fprs, w, label="FPR", color="#d62728")
    axD.set_xticks(x); axD.set_xticklabels([short_name(n) for n in names], fontsize=9)
    axD.set_ylim(0, 1.05); axD.set_title("All Experiments — Detection Metrics")
    axD.legend(loc="upper right", ncol=4, fontsize=9)
    fig.suptitle("CloudShield Credit Fraud — Executive Dashboard",
                 fontsize=15, fontweight="bold")
    save_fig(fig, "08_dashboard.png")


def fig_poisoned_vs_detected(report):
    results = report["results"]
    names, poisoned, detected = [], [], []
    for n, d in results.items():
        if n == "baseline":
            continue
        cm = d.get("confusion_matrix", {})
        tp = cm.get("tp", 0); fn = cm.get("fn", 0)
        names.append(n); poisoned.append(tp + fn); detected.append(tp)
    if not names:
        return
    x = np.arange(len(names)); w = 0.4
    fig, ax = plt.subplots(figsize=(max(9, len(names)*1.3), 5))
    ax.bar(x - w/2, poisoned, w, label="Total Poisoned", color="#d62728", alpha=0.8)
    ax.bar(x + w/2, detected, w, label="Detected (TP)", color="#2ca02c", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels([short_name(n) for n in names], fontsize=9)
    ax.set_ylabel("Sample count")
    ax.set_title("Poisoned Samples vs Successfully Detected")
    for i, (p, det) in enumerate(zip(poisoned, detected)):
        if p > 0:
            ax.text(i + w/2, det + max(poisoned)*0.01, f"{(det/p):.0%}",
                    ha="center", fontsize=8, color="#2ca02c", fontweight="bold")
    ax.legend(); fig.tight_layout()
    save_fig(fig, "09_poisoned_vs_detected.png")


def fig_dr_vs_fpr(report):
    results = report["results"]
    fprs, drs, names = [], [], []
    for n, d in results.items():
        fprs.append(d["metrics"].get("false_positive_rate", 0))
        drs.append(d["metrics"].get("detection_rate", 0))
        names.append(n)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.plot([0, 1], [0, 1], ls="--", color="grey", alpha=0.5, label="Random")
    for n, fpr_v, dr_v in zip(names, fprs, drs):
        ax.scatter(fpr_v, dr_v, s=140, color=color_for(n),
                   edgecolor="black", linewidth=0.8, zorder=3)
        ax.annotate(short_name(n).replace("\n", " "), (fpr_v, dr_v),
                    textcoords="offset points", xytext=(8, 6), fontsize=9)
    ax.set_xlim(-0.02, max(0.2, max(fprs) * 1.4 if fprs else 0.2))
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("Detection Rate (TPR)")
    ax.set_title("Operating Points: Detection Rate vs False Positive Rate")
    ax.legend(loc="lower right"); fig.tight_layout()
    save_fig(fig, "10_dr_vs_fpr.png")


# ------------------------------------------------------------------
def main():
    all_results, start = run_experiments()
    report = build_report(all_results, start)

    # Save report JSON next to the figures for traceability
    with open(RESULTS_DIR / "credit_fraud_report_500.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    print("Rendering figures...")
    fig_confusion(report)
    fig_metrics(report)
    fig_sweep(report)
    fig_heatmap(report)
    fig_latency(report)
    fig_baseline_vs_worst(report)
    fig_family(report)
    fig_dashboard(report)
    fig_poisoned_vs_detected(report)
    fig_dr_vs_fpr(report)

    pngs = sorted(FIG_DIR.glob("*.png"))
    print(f"\nDone. {len(pngs)} PNG files in {FIG_DIR}:")
    for p in pngs:
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
