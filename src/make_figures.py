"""Generate 4 publication-ready 300 DPI figures (PNG + PDF) in results/figures/."""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate_safety import compute_adaptive_ece, compute_ece, fit_temperature  # noqa: E402
from src.utils import ensure_dirs, load_config, select_backbone  # noqa: E402

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
MODEL_LABELS = {"resnet18": "ResNet-18", "densenet121": "DenseNet-121", "convnext_tiny": "ConvNeXt-Tiny"}
DS_LABELS = {"pneumoniamnist": "PneumoniaMNIST", "breastmnist": "BreastMNIST", "bloodmnist": "BloodMNIST"}


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
        }
    )


def _adaptive_bin_points(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10):
    p = np.asarray(probs, dtype=np.float64)
    confs = np.max(p, axis=1)
    accs = (np.argmax(p, axis=1) == labels).astype(np.float64)
    order = np.argsort(confs, kind="mergesort")
    splits = np.array_split(order, min(n_bins, len(labels)))
    bx = [float(np.mean(confs[s])) for s in splits if len(s) > 0]
    by = [float(np.mean(accs[s])) for s in splits if len(s) > 0]
    return np.array(bx), np.array(by)


def make_fig1_reliability(cfg, dirs) -> None:
    n_bins = int(cfg["safety"]["ece_bins"])
    seed = int(cfg["seeds"][0])
    temp_bounds = tuple(float(x) for x in cfg["safety"]["temp_bounds"])

    fig, axes = plt.subplots(1, len(cfg["datasets"]), figsize=(12.5, 4.0), sharey=True)
    if len(cfg["datasets"]) == 1:
        axes = [axes]
    for ax, ds in zip(axes, cfg["datasets"]):
        best_model = select_backbone(ds, cfg, dirs["tables"])
        with np.load(dirs["logits"] / f"{ds}_{best_model}_seed{seed}.npz") as npz:
            cal_ts_logits = np.asarray(npz["cal_ts_logits"], dtype=np.float64)
            cal_ts_labels = np.asarray(npz["cal_ts_labels"], dtype=np.int64)
            test_logits = np.asarray(npz["test_logits"], dtype=np.float64)
            y = np.asarray(npz["test_labels"], dtype=np.int64)

        temp = fit_temperature(cal_ts_logits, cal_ts_labels, bounds=temp_bounds)
        raw_p = softmax(test_logits, axis=1)
        cal_p = softmax(test_logits / temp, axis=1)

        rx, ry = _adaptive_bin_points(raw_p, y, n_bins)
        cx, cy = _adaptive_bin_points(cal_p, y, n_bins)

        ax.plot([0, 1], [0, 1], "--", color="#666666", lw=1.2, label="Perfect")
        ax.plot(rx, ry, "o-", color=OKABE_ITO[1], lw=1.8, ms=4.5, label="Uncalibrated")
        ax.plot(cx, cy, "s-", color=OKABE_ITO[0], lw=1.8, ms=4.5, label=f"Temp Scaled (T={temp:.2f})")

        aece_r = compute_adaptive_ece(raw_p, y, n_bins)
        aece_c = compute_adaptive_ece(cal_p, y, n_bins)
        ece_c = compute_ece(cal_p, y, n_bins)
        ax.text(
            0.04,
            0.84,
            f"AECE: {aece_r:.3f} → {aece_c:.3f}\nECE₁₀: {ece_c:.3f}",
            transform=ax.transAxes,
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#cccccc"),
        )
        ax.set_title(f"{DS_LABELS.get(ds, ds)}\n({MODEL_LABELS.get(best_model, best_model)}, seed {seed})")
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_xlim(0.45 if len(np.unique(y)) == 2 else 0.0, 1.02)
        ax.set_ylim(0.0, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", frameon=True)

    axes[0].set_ylabel("Observed Accuracy (10 Equal-Mass Bins)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(dirs["figures"] / f"fig1_reliability_diagrams.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig2_risk_coverage(cfg, dirs) -> None:
    curves = np.load(dirs["artifacts"] / "risk_coverage_curves.npz")
    safety_agg = pd.read_csv(dirs["tables"] / "safety_metrics_aggregated.csv")
    ens_df = pd.read_csv(dirs["tables"] / "ensemble_and_bootstrap_ci.csv")
    cov_grid = np.linspace(50.0, 100.0, 101)

    fig, axes = plt.subplots(1, len(cfg["datasets"]), figsize=(13.0, 4.2))
    if len(cfg["datasets"]) == 1:
        axes = [axes]
    for ax, ds in zip(axes, cfg["datasets"]):
        for idx, m in enumerate(cfg["models"]):
            seed_curves = np.stack([curves[f"{ds}__{m}__seed{s}__ent"] for s in cfg["seeds"]], axis=0)
            mean_c = np.mean(seed_curves, axis=0) * 100.0
            std_c = (np.std(seed_curves, axis=0, ddof=1) if len(seed_curves) > 1 else np.zeros_like(mean_c)) * 100.0
            row_m = safety_agg[(safety_agg["dataset"] == ds) & (safety_agg["model"] == m)].iloc[0]
            ax.plot(
                cov_grid,
                mean_c,
                color=OKABE_ITO[idx % len(OKABE_ITO)],
                lw=1.8,
                label=f"{MODEL_LABELS.get(m, m)} (E-AURC={row_m['e_aurc_mean']:.4f})",
            )
            ax.fill_between(
                cov_grid,
                np.maximum(0, mean_c - std_c),
                mean_c + std_c,
                color=OKABE_ITO[idx % len(OKABE_ITO)],
                alpha=0.15,
            )

        best_ens_m = select_backbone(ds, cfg, dirs["tables"])
        sub_ens = ens_df[(ens_df["dataset"] == ds) & (ens_df["model"] == best_ens_m)].iloc[0]
        ens_c = curves[f"{ds}__{best_ens_m}__ensemble__ent"] * 100.0
        ens_eaurc = float(sub_ens["ens_e_aurc_ent"])
        ax.plot(
            cov_grid,
            ens_c,
            "--",
            color="#111111",
            lw=2.0,
            label=f"Ensemble {MODEL_LABELS.get(best_ens_m, best_ens_m)} (E-AURC={ens_eaurc:.4f})",
        )
        ax.set_title(DS_LABELS.get(ds, ds))
        ax.set_xlabel("Coverage (% Retained)")
        ax.set_xlim(100.0, 50.0)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", frameon=True, fontsize=8.0)

    axes[0].set_ylabel("Selective Error Rate (%)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(dirs["figures"] / f"fig2_risk_coverage_curves.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig3_stress_test(cfg, dirs) -> None:
    corr_agg = pd.read_csv(dirs["tables"] / "corruption_aggregated.csv")
    corr_ens = pd.read_csv(dirs["tables"] / "corruption_ensemble.csv")

    ds = "pneumoniamnist" if "pneumoniamnist" in cfg["datasets"] else cfg["datasets"][0]
    best_model = select_backbone(ds, cfg, dirs["tables"])

    corrs = ["gaussian_noise", "gaussian_blur", "low_contrast", "overexposure"]
    titles = ["Gaussian Noise", "Gaussian Blur", "Low Contrast", "Overexposure"]

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.2), sharex=True, sharey=True)
    for ax, corr, title in zip(axes.flat, corrs, titles):
        sevs = [0, 1, 2, 3]
        single_rows = []
        ens_rows = []
        for s in sevs:
            c_name = "clean" if s == 0 else corr
            single_rows.append(
                corr_agg[
                    (corr_agg["dataset"] == ds)
                    & (corr_agg["model"] == best_model)
                    & (corr_agg["corruption"] == c_name)
                    & (corr_agg["severity"] == s)
                ].iloc[0]
            )
            ens_rows.append(
                corr_ens[
                    (corr_ens["dataset"] == ds)
                    & (corr_ens["model"] == best_model)
                    & (corr_ens["corruption"] == c_name)
                    & (corr_ens["severity"] == s)
                ].iloc[0]
            )

        acc = [r["accuracy_mean"] for r in single_rows]
        defer = [r["conformal_deferral_010_mean"] for r in single_rows]
        err80_s = [r["matched_cov_err_80_mean"] for r in single_rows]
        err80_e = [r["matched_cov_err_80"] for r in ens_rows]
        det_auc = [r["error_detection_auroc_mean"] for r in single_rows]

        ax.plot(sevs, acc, "o-", color=OKABE_ITO[0], lw=2.0, label="Accuracy (Single Mean)")
        ax.plot(sevs, defer, "s--", color=OKABE_ITO[1], lw=2.0, label="Conformal Deferral (α=0.10)")
        ax.plot(sevs, err80_s, "^:", color=OKABE_ITO[3], lw=1.8, label="Accepted Error @80% (Single)")
        ax.plot(sevs, err80_e, "d-", color=OKABE_ITO[2], lw=1.8, label="Accepted Error @80% (Ensemble)")
        ax.plot(sevs, det_auc, "v-.", color="#444444", lw=1.6, label="Error-Detection AUROC")

        ax.set_title(f"{title} ({MODEL_LABELS.get(best_model, best_model)})")
        ax.set_xticks(sevs)
        ax.set_xticklabels(["Clean (0)", "Mild (1)", "Mod (2)", "Sev (3)"])
        ax.set_ylim(-0.02, 1.05)
        ax.grid(alpha=0.25)

    axes[0, 0].legend(loc="lower left", fontsize=7.8, frameon=True)
    axes[1, 0].set_xlabel("Corruption Severity")
    axes[1, 1].set_xlabel("Corruption Severity")
    axes[0, 0].set_ylabel("Metric Value [0–1]")
    axes[1, 0].set_ylabel("Metric Value [0–1]")
    fig.suptitle(f"{DS_LABELS.get(ds, ds)} Acquisition-Hazard Stress-Test", y=1.01, fontsize=12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(dirs["figures"] / f"fig3_corruption_stress_test.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig4_triage_grid(dirs) -> None:
    with np.load(dirs["artifacts"] / "qualitative_examples.npz") as q:
        imgs = q["images"]
        y_true = q["true_labels"]
        y_pred = q["pred_labels"]
        confs = q["confidences"]
        ents = q["entropies"]
        sets = q["set_sizes"]
        valid_mask = q["valid_mask"] if "valid_mask" in q else np.ones(len(imgs), dtype=bool)
        label_names = [str(x) for x in q["label_names"]] if "label_names" in q else None
        ds_name = str(q["dataset"][0]) if "dataset" in q else "pneumoniamnist"
        model_name = str(q["model"][0]) if "model" in q else ""
        seed_val = int(q["seed"][0]) if "seed" in q else None
        selection_rules = str(q["selection_rules"][0]) if "selection_rules" in q else ""

    n_rows = max(1, len(imgs) // 4)
    row_titles = [
        "Auto-Triage\n(Clean, Correct, |C|=1)",
        "Clean Deferred\n(Ambiguous, |C|≠1)",
        "Corrupted Flagged\n(Noise Sev 3, |C|≠1)",
        "Corrupted Silent Failure\n(Noise Sev 3, Wrong & |C|=1)",
    ][:n_rows]

    def _lbl(idx: int) -> str:
        i = int(idx)
        if label_names is not None and 0 <= i < len(label_names):
            return label_names[i]
        return str(i)

    fig_h = 8.6 if n_rows == 3 else 11.6
    fig, axes = plt.subplots(n_rows, 4, figsize=(12.0, fig_h))
    if n_rows == 1:
        axes = axes[None, :]
    for i, ax in enumerate(axes.flat):
        ax.set_xticks([])
        ax.set_yticks([])
        if not bool(valid_mask[i]):
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_facecolor("#f7f7f7")
            ax.text(
                0.5,
                0.5,
                "No additional\nsilent failure",
                ha="center",
                va="center",
                fontsize=8.5,
                color="#666666",
                transform=ax.transAxes,
            )
        else:
            ax.imshow(np.clip(imgs[i], 0.0, 1.0))
            is_silent_row = (i // 4) == 3
            title_color = "#B00020" if is_silent_row else "#111111"
            ax.set_title(
                f"True: {_lbl(y_true[i])} | Pred: {_lbl(y_pred[i])}\n"
                f"p={confs[i]:.2f} | H={ents[i]:.2f} | |C(x)|={sets[i]}",
                fontsize=8.0,
                color=title_color,
            )
        if i % 4 == 0:
            ax.set_ylabel(row_titles[i // 4], fontsize=9.0, fontweight="bold")

    ds_disp = DS_LABELS.get(ds_name, ds_name)
    m_disp = MODEL_LABELS.get(model_name, model_name)
    seed_txt = f", seed {seed_val}" if seed_val is not None else ""
    fig.suptitle(f"{ds_disp} Triage & Failure-Mode Examples ({m_disp}{seed_txt})", fontsize=12, y=0.99)
    if selection_rules:
        wrapped = textwrap.fill(selection_rules, width=128)
        fig.text(0.5, 0.006, wrapped, ha="center", va="bottom", fontsize=7.5, color="#333333")
        fig.tight_layout(rect=[0.0, 0.045, 1.0, 0.955])
    else:
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])

    for ext in ("png", "pdf"):
        fig.savefig(dirs["figures"] / f"fig4_triage_case_grid.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication-ready figures.")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dirs = ensure_dirs(cfg)
    _set_style()
    make_fig1_reliability(cfg, dirs)
    make_fig2_risk_coverage(cfg, dirs)
    make_fig3_stress_test(cfg, dirs)
    make_fig4_triage_grid(dirs)
    print(f"[Saved] 4 PNG+PDF figures in {dirs['figures']}")


if __name__ == "__main__":
    main()
