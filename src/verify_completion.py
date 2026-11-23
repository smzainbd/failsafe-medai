"""Pipeline plumbing, strict JSON, and non-fatal scientific sanity check."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate_safety import conformal_coverage_interval  # noqa: E402
from src.utils import atomic_write_text, ensure_dirs, load_config  # noqa: E402

CORE_SAFETY_COLS = [
    "auroc_mean",
    "accuracy_mean",
    "macro_f1_mean",
    "ece_raw_mean",
    "ece_cal_mean",
    "adaptive_ece_raw_mean",
    "adaptive_ece_cal_mean",
    "brier_cal_mean",
    "nll_cal_mean",
    "temperature_mean",
    "aurc_mean",
    "e_aurc_mean",
    "lac_005_coverage_mean",
    "lac_010_coverage_mean",
    "mondrian_010_coverage_mean",
]

CORE_ENS_COLS = [
    "ens_auroc",
    "ens_accuracy",
    "ens_adaptive_ece_10",
    "ens_brier",
    "ens_nll",
    "ens_e_aurc_ent",
    "ens_e_aurc_mi",
    "ens_lac_005_coverage",
    "ens_lac_010_coverage",
    "brier_perm_p_holm",
    "nll_perm_p_holm",
]

CORE_CORR_COLS = [
    "accuracy_mean",
    "auroc_mean",
    "ece_cal_mean",
    "adaptive_ece_cal_mean",
    "mean_entropy_mean",
    "matched_cov_err_80_mean",
    "conformal_deferral_010_mean",
    "empty_set_rate_010_mean",
]


def _reject_nonstandard_json(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant '{token}' is disallowed")


def verify_pipeline(cfg: Dict, dirs: Dict[str, Path]) -> List[str]:
    errors: List[str] = []
    n_ds = len(cfg["datasets"])
    n_models = len(cfg["models"])
    n_seeds = len(cfg["seeds"])
    expected_runs = n_ds * n_models * n_seeds

    # 1. Checkpoints and logits
    for ds in cfg["datasets"]:
        for m in cfg["models"]:
            for s in cfg["seeds"]:
                ckpt = dirs["checkpoints"] / f"{ds}_{m}_seed{s}.pt"
                npz = dirs["logits"] / f"{ds}_{m}_seed{s}.npz"
                if not ckpt.exists() or ckpt.stat().st_size == 0:
                    errors.append(f"Missing or empty checkpoint: {ckpt}")
                if not npz.exists() or npz.stat().st_size == 0:
                    errors.append(f"Missing or empty logit file: {npz}")

    # 2. CSV tables & core non-NaN checks
    table_checks = [
        ("training_summary.csv", expected_runs, ["dataset", "model", "seed", "test_auroc", "test_accuracy"]),
        ("safety_metrics_per_run.csv", expected_runs, ["auroc", "accuracy", "e_aurc", "lac_010_coverage"]),
        ("safety_metrics_aggregated.csv", n_ds * n_models, CORE_SAFETY_COLS),
        ("ensemble_and_bootstrap_ci.csv", n_ds * n_models, CORE_ENS_COLS),
        ("corruption_per_run.csv", expected_runs * 13, ["accuracy", "matched_cov_err_80", "conformal_deferral_010"]),
        ("corruption_aggregated.csv", n_ds * n_models * 13, CORE_CORR_COLS),
        ("corruption_ensemble.csv", n_ds * n_models * 13, ["accuracy", "matched_cov_err_80", "conformal_deferral_010"]),
    ]
    for fname, exp_rows, cols in table_checks:
        p = dirs["tables"] / fname
        if not p.exists():
            errors.append(f"Missing table: {p}")
            continue
        df = pd.read_csv(p)
        if len(df) != exp_rows:
            errors.append(f"{fname}: expected {exp_rows} rows, found {len(df)}")
        missing_cols = [c for c in cols if c not in df.columns]
        if missing_cols:
            errors.append(f"{fname}: missing core columns {missing_cols}")
        else:
            nan_cols = [c for c in cols if df[c].isna().any()]
            if nan_cols:
                errors.append(f"{fname}: unexpected NaNs in core columns {nan_cols}")

        if fname == "safety_metrics_aggregated.csv":
            for cov_col in ("lac_005_coverage_mean", "lac_010_coverage_mean", "mondrian_010_coverage_mean"):
                if cov_col in df.columns:
                    vals = df[cov_col].to_numpy(dtype=np.float64)
                    if np.any((vals < 0.0) | (vals > 1.0)):
                        errors.append(f"{fname}: out-of-bounds coverage in {cov_col}")

    # 3. Artifacts & Figures
    for art in ("risk_coverage_curves.npz", "qualitative_examples.npz"):
        p = dirs["artifacts"] / art
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty artifact: {p}")

    fig_stems = [
        "fig1_reliability_diagrams",
        "fig2_risk_coverage_curves",
        "fig3_corruption_stress_test",
        "fig4_triage_case_grid",
    ]
    for stem in fig_stems:
        for ext in ("png", "pdf"):
            fp = dirs["figures"] / f"{stem}.{ext}"
            if not fp.exists() or fp.stat().st_size == 0:
                errors.append(f"Missing or empty figure: {fp}")

    # 4. Handoff bundle, strict JSON check, freeze file & clinical_positive_class check
    json_path = dirs["handoff"] / "all_metrics.json"
    md_path = dirs["handoff"] / "CHAPTER_HANDOFF_REPORT.md"
    freeze_path = dirs["handoff"] / "requirements_freeze.txt"

    if not json_path.exists() or json_path.stat().st_size == 0:
        errors.append(f"Missing or empty handoff JSON: {json_path}")
    else:
        try:
            meta = json.loads(json_path.read_text(encoding="utf-8"), parse_constant=_reject_nonstandard_json)
            pos_map = meta.get("environment", {}).get("clinical_positive_class", {})
            for ds_key, expected_pos in cfg.get("clinical_positive_class", {}).items():
                if pos_map.get(ds_key) != expected_pos:
                    errors.append(
                        f"Unexpected clinical_positive_class['{ds_key}'] in all_metrics.json: "
                        f"got {pos_map.get(ds_key)}, expected {expected_pos}"
                    )
        except Exception as exc:
            errors.append(f"Invalid strict JSON in {json_path}: {exc}")

    if not md_path.exists() or md_path.stat().st_size == 0:
        errors.append(f"Missing or empty handoff report: {md_path}")

    if not freeze_path.exists() or freeze_path.stat().st_size == 0:
        errors.append(f"Missing or empty requirements freeze: {freeze_path}")

    return errors


def check_sanity_warnings(cfg: Dict, dirs: Dict[str, Path]) -> List[str]:
    """Check non-fatal scientific and calibration sanity criteria."""
    warnings: List[str] = []
    tables_dir = dirs["tables"]
    temp_lo, temp_hi = (float(x) for x in cfg["safety"]["temp_bounds"])
    alphas = [float(a) for a in cfg["safety"]["conformal_alphas"]]
    epochs = int(cfg["training"]["epochs"])

    train_path = tables_dir / "training_summary.csv"
    safety_run_path = tables_dir / "safety_metrics_per_run.csv"
    safety_agg_path = tables_dir / "safety_metrics_aggregated.csv"
    ens_path = tables_dir / "ensemble_and_bootstrap_ci.csv"
    corr_run_path = tables_dir / "corruption_per_run.csv"

    if train_path.exists() and epochs > 1:
        tdf = pd.read_csv(train_path)
        if "best_epoch" in tdf.columns:
            ep1 = tdf[tdf["best_epoch"] <= 1]
            for _, r in ep1.iterrows():
                warnings.append(
                    f"Early best epoch (best_epoch={int(r['best_epoch'])}) for "
                    f"{r['dataset']}/{r['model']}/seed={r['seed']}."
                )

    safety_df = pd.read_csv(safety_run_path) if safety_run_path.exists() else None
    if safety_df is not None:
        if "temperature" in safety_df.columns:
            for _, r in safety_df.iterrows():
                t_val = float(r["temperature"])
                if abs(t_val - temp_lo) <= 1e-3 or abs(t_val - temp_hi) <= 1e-3:
                    warnings.append(
                        f"Temperature stuck near bound [{temp_lo}, {temp_hi}] (T={t_val:.4f}) for "
                        f"{r['dataset']}/{r['model']}/seed={r['seed']}."
                    )
        if "auroc" in safety_df.columns:
            for _, r in safety_df.iterrows():
                auc = float(r["auroc"])
                if pd.notna(auc) and auc <= 0.5:
                    warnings.append(
                        f"Degenerate single-run AUROC <= 0.5 ({auc:.4f}) for "
                        f"{r['dataset']}/{r['model']}/seed={r['seed']}."
                    )

    if ens_path.exists():
        edf = pd.read_csv(ens_path)
        if "ens_auroc" in edf.columns:
            for _, r in edf.iterrows():
                auc = float(r["ens_auroc"])
                if pd.notna(auc) and auc <= 0.5:
                    warnings.append(
                        f"Degenerate ensemble AUROC <= 0.5 ({auc:.4f}) for {r['dataset']}/{r['model']}."
                    )

    if safety_agg_path.exists():
        adf = pd.read_csv(safety_agg_path)
        for _, r in adf.iterrows():
            ds = str(r["dataset"])
            if ds not in ("breastmnist", "bloodmnist"):
                continue
            if "n_cal_cp_mean" not in r or pd.isna(r["n_cal_cp_mean"]):
                continue
            n_cp = int(round(float(r["n_cal_cp_mean"])))
            n_te = int(round(float(r["n_test_mean"]))) if ("n_test_mean" in r and pd.notna(r["n_test_mean"])) else None
            for alpha in alphas:
                a_tag = f"{int(round(alpha * 100)):03d}"
                cov_col = f"lac_{a_tag}_coverage_mean"
                if cov_col not in r or pd.isna(r[cov_col]):
                    continue
                cov_val = float(r[cov_col])
                band = conformal_coverage_interval(n_cp, alpha, n_test=n_te, level=0.90)
                if cov_val < band["true_lo"] or cov_val > band["true_hi"]:
                    warnings.append(
                        f"Clean coverage {cov_val:.3f} outside Beta 90% range "
                        f"[{band['true_lo']:.3f}, {band['true_hi']:.3f}] "
                        f"(Beta-Binomial 90%: [{band['emp_lo']:.3f}, {band['emp_hi']:.3f}]) "
                        f"for {ds}/{r['model']} at alpha={alpha:.2f}."
                    )

    if safety_df is not None and corr_run_path.exists():
        cdf = pd.read_csv(corr_run_path)
        clean_cdf = cdf[cdf["corruption"] == "clean"].copy()
        merged = pd.merge(
            safety_df,
            clean_cdf,
            on=["dataset", "model", "seed"],
            suffixes=("_eval", "_stress"),
            how="inner",
        )
        if len(merged) != len(safety_df) or len(merged) != len(clean_cdf):
            warnings.append(
                f"Clean stress-test row mismatch vs evaluate_safety: "
                f"eval={len(safety_df)}, stress_clean={len(clean_cdf)}, merged={len(merged)}."
            )
        else:
            pairs = [
                ("accuracy_eval", "accuracy_stress", "accuracy"),
                ("auroc_eval", "auroc_stress", "auroc"),
                ("ece_cal_eval", "ece_cal_stress", "ece_cal"),
                ("adaptive_ece_cal_eval", "adaptive_ece_cal_stress", "adaptive_ece_cal"),
                ("lac_010_deferral_rate", "conformal_deferral_010", "conformal_deferral_010"),
            ]
            for col_a, col_b, label in pairs:
                if col_a in merged.columns and col_b in merged.columns:
                    diffs = np.abs(
                        merged[col_a].to_numpy(dtype=np.float64) - merged[col_b].to_numpy(dtype=np.float64)
                    )
                    max_diff = float(np.nanmax(diffs)) if len(diffs) > 0 else 0.0
                    if max_diff > 1e-3:
                        warnings.append(
                            f"Clean stress-test mismatch vs evaluate_safety on '{label}': max |diff|={max_diff:.5f} (> 1e-3)."
                        )

    return warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify pipeline outputs, schemas, and core invariants.")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dirs = ensure_dirs(cfg)
    errors = verify_pipeline(cfg, dirs)
    warnings = check_sanity_warnings(cfg, dirs)

    expected_runs = len(cfg["datasets"]) * len(cfg["models"]) * len(cfg["seeds"])
    n_dm = len(cfg["datasets"]) * len(cfg["models"])

    report_path = dirs["handoff"] / "verification_report.txt"
    lines: List[str] = []
    if errors:
        lines.append("Errors:")
        lines.extend(f"- {e}" for e in errors)
    else:
        lines.extend([
            f"- All {expected_runs} checkpoints and logit files verified.",
            f"- All 7 CSV tables match expected row counts ({expected_runs} runs, {n_dm} dataset-model groups) with zero NaNs in core columns.",
            "- Positive class mappings, strict JSON (no NaN/Inf), and requirements_freeze.txt verified.",
            "- All 4 PNG+PDF figures and CHAPTER_HANDOFF_REPORT.md verified.",
        ])

    lines.append("")
    lines.append("WARNINGS:")
    if warnings:
        lines.extend(f"- {w}" for w in warnings)
    else:
        lines.append("- None.")

    lines.append("")
    status = "FAIL" if errors else "PASS"
    lines.append(f"PIPELINE PLUMBING & SCHEMA CHECK: {status}")

    msg = "\n".join(lines)
    atomic_write_text(report_path, msg + "\n")
    print(msg)
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
