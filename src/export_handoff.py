"""Compile verified tables, metadata, citations, and AI disclosure into results/handoff/."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import medmnist
import numpy as np
import pandas as pd
import timm
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate_safety import conformal_coverage_interval  # noqa: E402
from src.utils import atomic_write_text, ensure_dirs, get_git_metadata, load_config, select_backbone  # noqa: E402


def _fmt_ms(mean_val: float, std_val: float, digits: int = 3) -> str:
    if pd.isna(mean_val):
        return "NaN"
    return f"{mean_val:.{digits}f} ± {std_val:.{digits}f}"


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf and NumPy scalars/arrays into strict JSON-safe primitives."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_json(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def _write_requirements_freeze(handoff_dir: Path) -> Path:
    """Record exact installed package versions into requirements_freeze.txt."""
    out_path = handoff_dir / "requirements_freeze.txt"
    freeze_txt = ""
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            freeze_txt = proc.stdout.strip() + "\n"
    except OSError:
        freeze_txt = ""

    if not freeze_txt:
        pkgs = sorted(
            (
                f"{dist.metadata.get('Name', 'unknown')}=={dist.version}"
                for dist in importlib.metadata.distributions()
            ),
            key=str.lower,
        )
        freeze_txt = "\n".join(pkgs) + "\n"

    atomic_write_text(out_path, freeze_txt)
    return out_path


def _collect_pretrained_cfgs(cfg: Dict[str, Any], dirs: Dict[str, Path]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    first_ds = cfg["datasets"][0]
    first_seed = cfg["seeds"][0]
    for model_name in cfg["models"]:
        ckpt_path = dirs["checkpoints"] / f"{first_ds}_{model_name}_seed{first_seed}.pt"
        if not ckpt_path.exists():
            out[model_name] = None
            continue
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            out[model_name] = ckpt.get("pretrained_cfg") if isinstance(ckpt, dict) else None
        except Exception:
            out[model_name] = None
    return out


def _format_dataset_splits(cfg: Dict[str, Any], train_df: pd.DataFrame, per_run_df: pd.DataFrame) -> List[str]:
    lines: List[str] = []
    for ds in cfg["datasets"]:
        tr_sub = train_df[train_df["dataset"] == ds]
        sr_sub = per_run_df[per_run_df["dataset"] == ds]
        n_tr = int(tr_sub["n_train"].iloc[0]) if ("n_train" in tr_sub.columns and not tr_sub.empty) else None
        n_vs = int(tr_sub["n_val_select"].iloc[0]) if ("n_val_select" in tr_sub.columns and not tr_sub.empty) else None
        n_ts = int(sr_sub["n_cal_ts"].iloc[0]) if not sr_sub.empty else None
        n_cp = int(sr_sub["n_cal_cp"].iloc[0]) if not sr_sub.empty else None
        n_te = int(sr_sub["n_test"].iloc[0]) if not sr_sub.empty else None

        tr_str = str(n_tr) if n_tr is not None and n_tr >= 0 else "?"
        vs_str = str(n_vs) if n_vs is not None and n_vs >= 0 else "?"
        ts_str = str(n_ts) if n_ts is not None else "?"
        cp_str = str(n_cp) if n_cp is not None else "?"
        te_str = str(n_te) if n_te is not None else "?"

        if ds == "breastmnist":
            pooled = (
                f"{n_tr + n_vs + n_ts + n_cp} -> "
                if None not in (n_tr, n_vs, n_ts, n_cp) and min(n_tr, n_vs, n_ts, n_cp) >= 0
                else ""
            )
            lines.append(
                f"> - `breastmnist`: pools official `train+val` ({pooled}{tr_str}/{vs_str}/{ts_str}/{cp_str} for "
                f"`train/val_select/cal_ts/cal_cp`) while keeping official `test` ({te_str}) untouched; "
                "do **not** benchmark raw accuracy/AUROC directly against published MedMNIST+ train-split baselines."
            )
        else:
            lines.append(
                f"> - `{ds}`: `train/val_select/cal_ts/cal_cp/test` = {tr_str}/{vs_str}/{ts_str}/{cp_str}/{te_str}."
            )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CHAPTER_HANDOFF_REPORT.md and all_metrics.json.")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dirs = ensure_dirs(cfg)

    train_df = pd.read_csv(dirs["tables"] / "training_summary.csv")
    per_run_df = pd.read_csv(dirs["tables"] / "safety_metrics_per_run.csv")
    safety_agg = pd.read_csv(dirs["tables"] / "safety_metrics_aggregated.csv")
    ens_df = pd.read_csv(dirs["tables"] / "ensemble_and_bootstrap_ci.csv")
    corr_agg = pd.read_csv(dirs["tables"] / "corruption_aggregated.csv")
    corr_ens = pd.read_csv(dirs["tables"] / "corruption_ensemble.csv")

    _write_requirements_freeze(dirs["handoff"])
    git_meta = get_git_metadata()
    selected_backbones = {ds: select_backbone(ds, cfg, dirs["tables"]) for ds in cfg["datasets"]}
    pretrained_cfgs = _collect_pretrained_cfgs(cfg, dirs)

    expected_runs = len(cfg["datasets"]) * len(cfg["models"]) * len(cfg["seeds"])
    n_seeds = len(cfg["seeds"])

    env_meta: Dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "timm": timm.__version__,
        "medmnist": medmnist.__version__,
        "total_train_seconds": float(train_df["train_seconds"].sum()),
        "expected_runs": expected_runs,
        "completed_runs": len(train_df),
        "clinical_positive_class": cfg.get("clinical_positive_class", {}),
        "disable_hflip_datasets": cfg.get("disable_hflip_datasets", []),
        "selected_backbones": selected_backbones,
        "pretrained_cfgs": pretrained_cfgs,
        "requirements_freeze": "requirements_freeze.txt",
        **git_meta,
    }

    all_metrics = {
        "environment": env_meta,
        "config": cfg,
        "safety_aggregated": safety_agg.to_dict(orient="records"),
        "ensemble_and_bootstrap_ci": ens_df.to_dict(orient="records"),
        "corruption_aggregated": corr_agg.to_dict(orient="records"),
        "corruption_ensemble": corr_ens.to_dict(orient="records"),
    }
    json_path = dirs["handoff"] / "all_metrics.json"
    atomic_write_text(json_path, json.dumps(_sanitize_for_json(all_metrics), indent=2, allow_nan=False))

    git_str = env_meta["git_commit"] or "untracked"
    if env_meta["git_dirty"] is True:
        git_str += " (dirty)"
    sel_str = ", ".join(f"{ds}={m}" for ds, m in selected_backbones.items())
    no_hflip_str = ", ".join(env_meta["disable_hflip_datasets"]) if env_meta["disable_hflip_datasets"] else "none"

    lines = [
        "# Chapter Handoff Report: Fail-Safe Medical Image Triage",
        "",
        "## 1. Environment & Reproducibility Metadata",
        f"- **GPU:** {env_meta['gpu_name']} (CUDA {env_meta['cuda_version']})",
        f"- **Software:** Python {env_meta['python']}, PyTorch {env_meta['torch']}, timm {env_meta['timm']}, medmnist {env_meta['medmnist']}",
        f"- **Git Commit & Package Lock:** `{git_str}` | [`requirements_freeze.txt`](requirements_freeze.txt)",
        f"- **Completed Training Runs:** {len(train_df)} / {expected_runs} (Total training time: {env_meta['total_train_seconds'] / 60:.1f} min)",
        f"- **Validation-Selected Backbones (`best_val_select_auroc`):** {sel_str}",
        f"- **Verified Positive Classes:** PneumoniaMNIST = `{cfg['clinical_positive_class']['pneumoniamnist']}`, BreastMNIST = `{cfg['clinical_positive_class']['breastmnist']}`",
        f"- **Horizontal Flip Disabled:** `{no_hflip_str}` (anatomical laterality preservation); GPU determinism uses `CUBLAS_WORKSPACE_CONFIG=:4096:8` with `warn_only=True` (best-effort seeding, not bit-for-bit across all CUDA kernels).",
        "",
        "> **Methodological Scope Notes & Verified Split Sizes:**",
    ]
    lines.extend(_format_dataset_splits(cfg, train_df, per_run_df))
    lines.extend([
        "> - `pneumoniamnist` official `test` exhibits documented class-prevalence and acquisition shift relative to `train/val` (~74% pneumonia prevalence in train/val vs. 62.5% [390/624] in test; Kermany et al., 2018; Yang et al., 2023); report per-class coverage explicitly rather than claiming Mondrian solves the shift.",
        f"> - Single-model MSP, entropy, and TS are monotone on binary tasks; E-AURC (accuracy-adjusted) is the primary selective-prediction comparison against the {n_seeds}-seed mean baseline.",
        "",
        f"## 2. Table 1 — Baseline Discrimination & Calibration (Mean ± Std across {n_seeds} Seeds)",
        "| Dataset | Model | AUROC | Acc | AECE₁₀ (Raw → Cal) | ECE₁₀ Cal | Brier Cal | NLL Cal | Temp T |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in safety_agg.iterrows():
        lines.append(
            f"| {r['dataset']} | {r['model']} | {_fmt_ms(r['auroc_mean'], r['auroc_std'], 4)} | "
            f"{_fmt_ms(r['accuracy_mean'], r['accuracy_std'], 4)} | "
            f"{r['adaptive_ece_raw_mean']:.3f} → {_fmt_ms(r['adaptive_ece_cal_mean'], r['adaptive_ece_cal_std'], 3)} | "
            f"{_fmt_ms(r['ece_cal_mean'], r['ece_cal_std'], 3)} | "
            f"{_fmt_ms(r['brier_cal_mean'], r['brier_cal_std'], 4)} | "
            f"{_fmt_ms(r['nll_cal_mean'], r['nll_cal_std'], 4)} | "
            f"{_fmt_ms(r['temperature_mean'], r['temperature_std'], 2)} |"
        )

    lines.extend([
        "",
        f"## 3. Table 2 — Selective Prediction & {n_seeds}-Seed Deep Ensemble (E-AURC Primary)",
        "| Dataset | Model | Mean Single E-AURC | Ensemble E-AURC (95% Boot CI) | Δ E-AURC (95% CI) | Ensemble MI E-AURC | Err @100% → @80% | Holm p (NLL) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, e in ens_df.iterrows():
        s = safety_agg[(safety_agg["dataset"] == e["dataset"]) & (safety_agg["model"] == e["model"])].iloc[0]
        lines.append(
            f"| {e['dataset']} | {e['model']} | {_fmt_ms(s['e_aurc_mean'], s['e_aurc_std'], 4)} | "
            f"{e['ens_e_aurc_ent']:.4f} ({e['ens_e_aurc_ci_lo']:.4f}–{e['ens_e_aurc_ci_hi']:.4f}) | "
            f"{e['delta_eaurc_vs_mean_single']:+.4f} ({e['delta_eaurc_ci_lo']:+.4f} to {e['delta_eaurc_ci_hi']:+.4f}) | "
            f"{e['ens_e_aurc_mi']:.4f} | {s['sel_err_100_mean']:.3f} → {s['sel_err_80_mean']:.3f} | "
            f"{e['nll_perm_p_holm']:.4f} |"
        )

    lines.extend([
        "",
        "## 4. Table 3 — Split & Mondrian Conformal Prediction (α = 0.05 & 0.10)",
        "| Dataset | Model | n_cal_cp | Exp. 90% Cov (α=0.10) | LAC Cov (α=0.05) | LAC Defer (α=0.05) | LAC Cov (α=0.10) | LAC Min-Class Cov (α=0.10) | Mondrian Min-Class Cov (α=0.10) | Empty Rate (α=0.10) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    ds_cov_notes: List[str] = []
    seen_ds_notes = set()
    for _, r in safety_agg.iterrows():
        n_cp = int(round(r["n_cal_cp_mean"]))
        n_te = int(round(r["n_test_mean"]))
        band_010 = conformal_coverage_interval(n_cp, 0.10, n_test=n_te, level=0.90)
        exp_lo = float(r.get("lac_010_exp_cov_90_lo_mean", band_010["true_lo"]))
        exp_hi = float(r.get("lac_010_exp_cov_90_hi_mean", band_010["true_hi"]))
        if r["dataset"] not in seen_ds_notes:
            seen_ds_notes.add(r["dataset"])
            ds_cov_notes.append(
                f"`{r['dataset']}` (`n_cal_cp={n_cp}`, `n_test={n_te}`): Beta true-coverage 90% range "
                f"[{band_010['true_lo']:.3f}, {band_010['true_hi']:.3f}], finite-test Beta-Binomial 90% range "
                f"[{band_010['emp_lo']:.3f}, {band_010['emp_hi']:.3f}]"
            )
        lines.append(
            f"| {r['dataset']} | {r['model']} | {n_cp} | "
            f"[{exp_lo:.3f}–{exp_hi:.3f}] | "
            f"{_fmt_ms(r['lac_005_coverage_mean'], r['lac_005_coverage_std'], 3)} | "
            f"{_fmt_ms(r['lac_005_deferral_rate_mean'], r['lac_005_deferral_rate_std'], 3)} | "
            f"{_fmt_ms(r['lac_010_coverage_mean'], r['lac_010_coverage_std'], 3)} | "
            f"{_fmt_ms(r['lac_010_min_class_cov_mean'], r['lac_010_min_class_cov_std'], 3)} | "
            f"{_fmt_ms(r['mondrian_010_min_class_cov_mean'], r['mondrian_010_min_class_cov_std'], 3)} | "
            f"{_fmt_ms(r['lac_010_empty_set_rate_mean'], r['lac_010_empty_set_rate_std'], 3)} |"
        )
    lines.append(
        "> *Conformal finite-sample coverage note:* Across seeds, the calibration/test data split is fixed, so seed-averaged coverage inherits the single-draw calibration variance (`Beta(n+1-l, l)` at α=0.10): "
        + "; ".join(ds_cov_notes)
        + ". Deviations inside these bands are expected finite-sample variance rather than calibration failure."
    )

    lines.extend([
        "",
        "## 5. Table 4 — Corruption Stress-Test (Clean vs. Severe Severity=3, Validation-Selected Backbone)",
        "| Dataset | Model | Corruption | Clean Acc → Sev3 Acc | Clean Defer → Sev3 Defer (α=0.10) | Sev3 Err@80% (Single vs. Ens) | Sev3 Det-AUROC |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    for ds in cfg["datasets"]:
        best_m = selected_backbones[ds]
        c_clean = corr_agg[(corr_agg["dataset"] == ds) & (corr_agg["model"] == best_m) & (corr_agg["corruption"] == "clean")].iloc[0]
        for corr in ("gaussian_noise", "gaussian_blur", "low_contrast", "overexposure"):
            c_sev = corr_agg[
                (corr_agg["dataset"] == ds)
                & (corr_agg["model"] == best_m)
                & (corr_agg["corruption"] == corr)
                & (corr_agg["severity"] == 3)
            ].iloc[0]
            e_sev = corr_ens[
                (corr_ens["dataset"] == ds)
                & (corr_ens["model"] == best_m)
                & (corr_ens["corruption"] == corr)
                & (corr_ens["severity"] == 3)
            ].iloc[0]
            lines.append(
                f"| {ds} | {best_m} | {corr} | {c_clean['accuracy_mean']:.3f} → {c_sev['accuracy_mean']:.3f} | "
                f"{c_clean['conformal_deferral_010_mean']:.3f} → {c_sev['conformal_deferral_010_mean']:.3f} | "
                f"{c_sev['matched_cov_err_80_mean']:.3f} vs. {e_sev['matched_cov_err_80']:.3f} | "
                f"{c_sev['error_detection_auroc_mean']:.3f} |"
            )

    qual_path = dirs["artifacts"] / "qualitative_examples.npz"
    if qual_path.exists():
        with np.load(qual_path) as q:
            if "selection_rules" in q:
                lines.extend([
                    "",
                    "### Figure 4 Qualitative Triage Grid Selection Rule",
                    f"- {str(q['selection_rules'][0])}",
                ])

    lines.extend([
        "",
        "## 6. Required Citations & World Scientific AI Disclosure",
        "### Datasets",
        "- Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., & Ni, B. (2023). *MedMNIST v2—A large-scale lightweight benchmark for 2D and 3D biomedical image classification*. Scientific Data, 10, 41.",
        "- Doerrich, S., Di Salvo, F., Brockmann, J., & Ledig, C. (2025). *Rethinking model prototyping through the MedMNIST+ dataset collection*. Scientific Reports, 15, 7669 (arXiv:2404.15786).",
        "- Kermany, D. S., et al. (2018). *Identifying medical diagnoses and treatable diseases by image-based deep learning*. Cell, 172(5), 1122–1131. (PneumoniaMNIST source & pediatric chest X-ray split shift)",
        "- Al-Dhabyani, W., Gomaa, M., Khaled, H., & Fahmy, A. (2020). *Dataset of breast ultrasound images*. Data in Brief, 28, 104863. (BreastMNIST source)",
        "- Acevedo, A., et al. (2020). *A dataset of microscopic peripheral blood cell images for development of automatic recognition systems*. Data in Brief, 30, 105474. (BloodMNIST source)",
        "",
        "### Methods & Benchmarks",
        "- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On calibration of modern neural networks*. Proceedings of the 34th International Conference on Machine Learning (ICML), 1321–1330. (Temperature scaling)",
        "- Nixon, J., Dusenberry, M. W., Zhang, L., Jerfel, G., & Tran, D. (2019). *Measuring calibration in deep learning*. CVPR Workshops. (Adaptive / equal-mass ECE)",
        "- Geifman, Y., & El-Yaniv, R. (2017). *Selective classification for deep neural networks*. Advances in Neural Information Processing Systems (NeurIPS), 30. (Selective prediction & risk-coverage)",
        "- Geifman, Y., Uziel, G., & El-Yaniv, R. (2019). *Bias-reduced uncertainty estimation for deep neural classifiers*. International Conference on Learning Representations (ICLR). (AURC & E-AURC)",
        "- Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). *Simple and scalable predictive uncertainty estimation using deep ensembles*. Advances in Neural Information Processing Systems (NeurIPS), 30. (Deep ensembles)",
        "- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer. (Split & Mondrian conformal prediction)",
        "- Sadinle, M., Lei, J., & Wasserman, L. (2019). *Least ambiguous set-valued classifiers with bounded error levels*. Journal of the American Statistical Association, 114(525), 223–234. (LAC nonconformity score)",
        "- Angelopoulos, A. N., & Bates, S. (2023). *Conformal prediction: A gentle introduction*. Foundations and Trends in Machine Learning, 16(4), 494–591. (Finite-sample conformal coverage guarantees & Beta distribution)",
        "- Hendrycks, D., & Dietterich, T. (2019). *Benchmarking neural network robustness to common corruptions and perturbations*. International Conference on Learning Representations (ICLR). (Acquisition-hazard corruptions)",
        "- Di Salvo, F., Doerrich, S., & Ledig, C. (2024). *MedMNIST-C: Comprehensive benchmark and improved classifier robustness by simulating realistic image corruptions*. arXiv:2406.17536. (MedMNIST corruption benchmarking)",
        "",
        "### Declaration of AI Use (World Scientific Policy Template)",
        "- Place a dedicated **Declaration of AI Use** section in the chapter introduction/preface or immediately preceding References per World Scientific volume guidelines:",
        "- *During the preparation of this work, the author(s) used [Coding/Experiment Agent Name & Version] to assist with code implementation, automated verification, and experiment execution, and [LLM Name & Version, e.g., Google Gemini] to assist with manuscript drafting and language editing. The human author(s) designed the methodology, audited the code and statistical metrics, independently verified all logged experimental outputs, figures, and references, critically revised the manuscript, and assume full responsibility for the content and integrity of the publication.*",
    ])

    md_path = dirs["handoff"] / "CHAPTER_HANDOFF_REPORT.md"
    atomic_write_text(md_path, "\n".join(lines) + "\n")
    print(f"[Saved] {json_path} and {md_path}")


if __name__ == "__main__":
    main()
