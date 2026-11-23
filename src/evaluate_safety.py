"""Post-hoc calibration, selective abstention, ensemble MI, Mondrian conformal, and statistical CIs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, logsumexp, softmax
from scipy.stats import beta, betabinom
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import atomic_npz_save, atomic_write_text, ensure_dirs, load_config  # noqa: E402


def compute_nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    log_p = log_softmax(np.asarray(logits, dtype=np.float64) / float(temperature), axis=1)
    return float(-np.mean(log_p[np.arange(len(labels)), labels]))


def per_sample_nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    log_p = log_softmax(np.asarray(logits, dtype=np.float64) / float(temperature), axis=1)
    return -log_p[np.arange(len(labels)), labels]


def per_sample_brier(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return np.sum((p - one_hot) ** 2, axis=1)


def compute_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(per_sample_brier(probs, labels)))


def fit_temperature(cal_logits: np.ndarray, cal_labels: np.ndarray, bounds: Tuple[float, float] = (0.1, 10.0)) -> float:
    logits64 = np.asarray(cal_logits, dtype=np.float64)
    res = minimize_scalar(
        lambda t: compute_nll(logits64, cal_labels, temperature=float(t)),
        bounds=bounds,
        method="bounded",
    )
    return float(res.x)


def _tie_averaged_sorted_arrays(scores: np.ndarray, *arrays: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Sort arrays by float64 scores and replace tied score groups with within-group means."""
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    if n == 0:
        return tuple(np.empty(0, dtype=np.float64) for _ in arrays)

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    sorted_arrays = [np.asarray(arr, dtype=np.float64)[order].copy() for arr in arrays]

    change_idx = np.flatnonzero(s_sorted[1:] != s_sorted[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n]))

    for st, en in zip(starts, ends):
        if en - st > 1:
            for arr_s in sorted_arrays:
                arr_s[st:en] = float(np.mean(arr_s[st:en]))

    return tuple(sorted_arrays)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    p = np.asarray(probs, dtype=np.float64)
    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    accuracies = (predictions == labels).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidences >= lo) & (confidences <= hi) if i == 0 else (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def compute_adaptive_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    p = np.asarray(probs, dtype=np.float64)
    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    accuracies = (predictions == labels).astype(np.float64)
    conf_sorted, acc_sorted = _tie_averaged_sorted_arrays(confidences, confidences, accuracies)
    splits = np.array_split(np.arange(len(labels)), min(n_bins, len(labels)))
    ece = 0.0
    n = len(labels)
    for idx in splits:
        if len(idx) > 0:
            ece += (len(idx) / n) * abs(float(np.mean(acc_sorted[idx])) - float(np.mean(conf_sorted[idx])))
    return float(ece)


def compute_auroc(probs: np.ndarray, labels: np.ndarray, pos_class: int) -> float:
    p = np.asarray(probs, dtype=np.float64)
    if len(np.unique(labels)) < 2:
        return float("nan")
    if p.shape[1] == 2:
        return float(roc_auc_score((labels == pos_class).astype(int), p[:, pos_class]))
    return float(roc_auc_score(labels, p, multi_class="ovr", average="macro"))


def compute_binary_fnr_fpr(preds: np.ndarray, labels: np.ndarray, pos_class: int) -> Tuple[float, float]:
    y_true = labels == pos_class
    y_pred = preds == pos_class
    tp = int(np.sum(y_true & y_pred))
    fn = int(np.sum(y_true & (~y_pred)))
    fp = int(np.sum((~y_true) & y_pred))
    tn = int(np.sum((~y_true) & (~y_pred)))
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else float("nan")
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
    return fnr, fpr


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0.0, p * np.log(p), 0.0)
    return -np.sum(terms, axis=1)


def ensemble_log_probs(seed_logits: List[np.ndarray], seed_temps: List[float]) -> np.ndarray:
    """Compute exact log-probabilities of an equal-weight calibrated deep ensemble via logsumexp."""
    member_log_p = np.stack(
        [log_softmax(np.asarray(lg, dtype=np.float64) / float(t), axis=1) for lg, t in zip(seed_logits, seed_temps)],
        axis=0,
    )
    return logsumexp(member_log_p, axis=0) - np.log(len(seed_logits))


def selective_error_at_coverage(
    probs: np.ndarray,
    labels: np.ndarray,
    uncertainty: np.ndarray,
    coverage: float,
) -> float:
    """Order-invariant selective error rate at target coverage using tie averaging."""
    p = np.asarray(probs, dtype=np.float64)
    n = len(labels)
    k = max(1, int(round(coverage * n)))
    preds = np.argmax(p, axis=1)
    errors = (preds != labels).astype(np.float64)
    (err_sorted,) = _tie_averaged_sorted_arrays(uncertainty, errors)
    return float(np.mean(err_sorted[:k]))


def compute_aurc_and_selective(
    probs: np.ndarray,
    labels: np.ndarray,
    uncertainty: np.ndarray,
    coverage_targets: List[float],
    pos_class: int | None = None,
) -> Dict[str, Any]:
    p = np.asarray(probs, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    n = len(labels_arr)
    preds = np.argmax(p, axis=1)
    errors = (preds != labels_arr).astype(np.float64)
    m = int(np.sum(errors))

    is_binary_pos = pos_class is not None and p.shape[1] == 2
    if is_binary_pos:
        is_pos = (labels_arr == pos_class).astype(np.float64)
        is_fn = ((labels_arr == pos_class) & (preds != pos_class)).astype(np.float64)
        err_sorted, fn_sorted, pos_sorted = _tie_averaged_sorted_arrays(uncertainty, errors, is_fn, is_pos)
    else:
        (err_sorted,) = _tie_averaged_sorted_arrays(uncertainty, errors)

    cum_err = np.cumsum(err_sorted)
    k_arr = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_err / k_arr
    aurc = float(np.mean(risks))

    if m == 0:
        aurc_opt = 0.0
    else:
        opt_k = np.arange(n - m + 1, n + 1, dtype=np.float64)
        aurc_opt = float(np.sum((opt_k - (n - m)) / opt_k) / n)
    e_aurc = float(aurc - aurc_opt)

    cov_grid = np.linspace(0.50, 1.00, 101)
    raw_cov = k_arr / n
    curve_interp = np.interp(cov_grid, raw_cov, risks)

    out: Dict[str, Any] = {"aurc": aurc, "e_aurc": e_aurc, "curve_grid": curve_interp}

    for cov in coverage_targets:
        k = max(1, int(round(cov * n)))
        tag = f"{int(round(cov * 100))}"
        out[f"sel_err_{tag}"] = float(np.mean(err_sorted[:k]))
        if is_binary_pos:
            pos_mass = float(np.sum(pos_sorted[:k]))
            out[f"sel_fnr_{tag}"] = float(np.sum(fn_sorted[:k]) / pos_mass) if pos_mass > 0.0 else float("nan")
    return out


def conformal_coverage_interval(
    n_cal: int,
    alpha: float,
    n_test: int | None = None,
    level: float = 0.90,
) -> Dict[str, float]:
    """Finite-calibration Beta (true coverage) and Beta-Binomial (empirical coverage) equal-tailed bands."""
    if n_cal <= 0:
        return {"true_lo": 0.0, "true_hi": 1.0, "emp_lo": 0.0, "emp_hi": 1.0}
    l_idx = int(np.floor((n_cal + 1) * float(alpha)))
    if l_idx <= 0:
        return {"true_lo": 1.0, "true_hi": 1.0, "emp_lo": 1.0, "emp_hi": 1.0}

    a = n_cal + 1 - l_idx
    b = l_idx
    q_lo = (1.0 - level) / 2.0
    q_hi = 1.0 - q_lo
    true_lo, true_hi = beta.ppf([q_lo, q_hi], a, b)

    if n_test is not None and n_test > 0:
        emp_lo, emp_hi = betabinom.ppf([q_lo, q_hi], int(n_test), a, b) / float(n_test)
    else:
        emp_lo, emp_hi = true_lo, true_hi

    return {
        "true_lo": float(true_lo),
        "true_hi": float(true_hi),
        "emp_lo": float(emp_lo),
        "emp_hi": float(emp_hi),
    }


def conformal_lac_evaluate(
    cal_probs: np.ndarray,
    cal_labels: np.ndarray,
    test_probs: np.ndarray,
    test_labels: np.ndarray,
    alpha: float,
    mondrian: bool = False,
) -> Dict[str, Any]:
    cal_p = np.asarray(cal_probs, dtype=np.float64)
    test_p = np.asarray(test_probs, dtype=np.float64)
    num_classes = cal_p.shape[1]
    cal_scores = 1.0 - cal_p[np.arange(len(cal_labels)), cal_labels]

    if not mondrian:
        n = len(cal_labels)
        q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
        q_hat = float(np.quantile(cal_scores, q_level, method="higher"))
        pred_sets = (1.0 - test_p) <= q_hat
    else:
        q_hats = np.ones(num_classes, dtype=np.float64)
        for c in range(num_classes):
            mask_c = cal_labels == c
            n_c = int(np.sum(mask_c))
            if n_c == 0:
                q_hats[c] = 1.0
            else:
                q_level_c = min(1.0, float(np.ceil((n_c + 1) * (1.0 - alpha)) / n_c))
                q_hats[c] = float(np.quantile(cal_scores[mask_c], q_level_c, method="higher"))
        pred_sets = (1.0 - test_p) <= q_hats[None, :]
        q_hat = float(np.mean(q_hats))

    covered = pred_sets[np.arange(len(test_labels)), test_labels]
    set_sizes = np.sum(pred_sets, axis=1)
    singleton_mask = set_sizes == 1
    if np.any(singleton_mask):
        singleton_preds = np.argmax(pred_sets[singleton_mask], axis=1)
        singleton_acc = float(np.mean(singleton_preds == test_labels[singleton_mask]))
    else:
        singleton_acc = float("nan")

    res: Dict[str, Any] = {
        "q_hat": q_hat,
        "coverage": float(np.mean(covered)),
        "avg_set_size": float(np.mean(set_sizes)),
        "empty_set_rate": float(np.mean(set_sizes == 0)),
        "multi_set_rate": float(np.mean(set_sizes >= 2)),
        "deferral_rate": float(np.mean(set_sizes != 1)),
        "singleton_accuracy": singleton_acc,
    }
    per_class_cov = []
    for c in range(num_classes):
        m_c = test_labels == c
        cov_c = float(np.mean(covered[m_c])) if np.any(m_c) else float("nan")
        res[f"cov_class_{c}"] = cov_c
        if not np.isnan(cov_c):
            per_class_cov.append(cov_c)
    res["min_class_cov"] = float(np.min(per_class_cov)) if per_class_cov else float("nan")
    return res


def _stratified_bootstrap_indices(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    classes = np.unique(labels)
    idx_list = []
    for c in classes:
        c_idx = np.where(labels == c)[0]
        idx_list.append(rng.choice(c_idx, size=len(c_idx), replace=True))
    return np.concatenate(idx_list)


def bootstrap_temp_ci(
    cal_ts_logits: np.ndarray,
    cal_ts_labels: np.ndarray,
    bounds: Tuple[float, float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    logits64 = np.asarray(cal_ts_logits, dtype=np.float64)
    rng = np.random.default_rng(seed)
    temps = []
    for _ in range(n_resamples):
        b_idx = _stratified_bootstrap_indices(cal_ts_labels, rng)
        temps.append(fit_temperature(logits64[b_idx], cal_ts_labels[b_idx], bounds=bounds))
    return float(np.percentile(temps, 2.5)), float(np.percentile(temps, 97.5))


def sign_flip_permutation_pvalue(diffs: np.ndarray, n_flips: int = 10000, seed: int = 42) -> float:
    """Two-sided paired sign-flip permutation p-value strictly for additive per-sample score diffs."""
    diffs64 = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    obs = abs(float(np.mean(diffs64)))
    n = len(diffs64)
    signs = rng.choice([-1.0, 1.0], size=(n_flips, n))
    perm_means = np.abs(np.mean(signs * diffs64[None, :], axis=1))
    return float((1 + np.sum(perm_means >= obs - 1e-12)) / (n_flips + 1))


def holm_bonferroni(p_values: List[float]) -> List[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = (m - rank) * p_values[idx]
        running_max = max(running_max, adj)
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate calibration, selective abstention, and conformal risk.")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dirs = ensure_dirs(cfg)
    logits_dir = dirs["logits"]
    tables_dir = dirs["tables"]
    artifacts_dir = dirs["artifacts"]

    n_bins = int(cfg["safety"]["ece_bins"])
    alphas = [float(a) for a in cfg["safety"]["conformal_alphas"]]
    cov_targets = [float(c) for c in cfg["safety"]["coverage_targets"]]
    temp_bounds = tuple(float(x) for x in cfg["safety"]["temp_bounds"])
    n_boot = int(cfg["safety"]["bootstrap_resamples"])
    n_flips = int(cfg["safety"]["permutation_flips"])

    per_run_rows: List[Dict[str, Any]] = []
    curve_store: Dict[str, np.ndarray] = {}
    ensemble_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for ds in cfg["datasets"]:
        pos_class = int(cfg.get("clinical_positive_class", {}).get(ds, 1))
        for model_name in cfg["models"]:
            seed_cal_cp_logits: List[np.ndarray] = []
            seed_test_probs: List[np.ndarray] = []
            seed_test_logits: List[np.ndarray] = []
            seed_temps: List[float] = []
            cal_cp_labels_ref = None
            test_labels_ref = None

            for seed in cfg["seeds"]:
                npz_path = logits_dir / f"{ds}_{model_name}_seed{seed}.npz"
                with np.load(npz_path) as data:
                    cal_ts_logits = np.asarray(data["cal_ts_logits"], dtype=np.float64)
                    cal_ts_labels = np.asarray(data["cal_ts_labels"], dtype=np.int64)
                    cal_cp_logits = np.asarray(data["cal_cp_logits"], dtype=np.float64)
                    cal_cp_labels = np.asarray(data["cal_cp_labels"], dtype=np.int64)
                    test_logits = np.asarray(data["test_logits"], dtype=np.float64)
                    test_labels = np.asarray(data["test_labels"], dtype=np.int64)
                cal_cp_labels_ref = cal_cp_labels
                test_labels_ref = test_labels

                temp = fit_temperature(cal_ts_logits, cal_ts_labels, bounds=temp_bounds)
                t_lo, t_hi = bootstrap_temp_ci(cal_ts_logits, cal_ts_labels, temp_bounds, n_resamples=n_boot, seed=seed)

                raw_probs = softmax(test_logits, axis=1)
                cal_probs = softmax(test_logits / temp, axis=1)
                cal_cp_probs = softmax(cal_cp_logits / temp, axis=1)

                seed_cal_cp_logits.append(cal_cp_logits)
                seed_test_probs.append(cal_probs)
                seed_test_logits.append(test_logits)
                seed_temps.append(temp)

                preds = np.argmax(cal_probs, axis=1)
                row: Dict[str, Any] = {
                    "dataset": ds,
                    "model": model_name,
                    "seed": seed,
                    "n_cal_ts": len(cal_ts_labels),
                    "n_cal_cp": len(cal_cp_labels),
                    "n_test": len(test_labels),
                    "temperature": temp,
                    "temp_ci_low": t_lo,
                    "temp_ci_high": t_hi,
                    "auroc": compute_auroc(cal_probs, test_labels, pos_class),
                    "accuracy": float(accuracy_score(test_labels, preds)),
                    "macro_f1": float(f1_score(test_labels, preds, average="macro", zero_division=0)),
                    "ece_raw": compute_ece(raw_probs, test_labels, n_bins),
                    "ece_cal": compute_ece(cal_probs, test_labels, n_bins),
                    "adaptive_ece_raw": compute_adaptive_ece(raw_probs, test_labels, n_bins),
                    "adaptive_ece_cal": compute_adaptive_ece(cal_probs, test_labels, n_bins),
                    "brier_raw": compute_brier(raw_probs, test_labels),
                    "brier_cal": compute_brier(cal_probs, test_labels),
                    "nll_raw": compute_nll(test_logits, test_labels, 1.0),
                    "nll_cal": compute_nll(test_logits, test_labels, temp),
                }
                if cal_probs.shape[1] == 2:
                    fnr, fpr = compute_binary_fnr_fpr(preds, test_labels, pos_class)
                    row["fnr_100"] = fnr
                    row["fpr_100"] = fpr

                msp_unc = 1.0 - np.max(cal_probs, axis=1)
                ent_unc = predictive_entropy(cal_probs)
                sel_msp = compute_aurc_and_selective(cal_probs, test_labels, msp_unc, cov_targets, pos_class)
                sel_ent = compute_aurc_and_selective(cal_probs, test_labels, ent_unc, cov_targets, pos_class)

                row["aurc_msp"] = sel_msp["aurc"]
                row["e_aurc_msp"] = sel_msp["e_aurc"]
                row["aurc"] = sel_ent["aurc"]
                row["e_aurc"] = sel_ent["e_aurc"]
                for cov in cov_targets:
                    tag = f"{int(round(cov * 100))}"
                    row[f"sel_err_{tag}"] = sel_ent[f"sel_err_{tag}"]
                    if f"sel_fnr_{tag}" in sel_ent:
                        row[f"sel_fnr_{tag}"] = sel_ent[f"sel_fnr_{tag}"]

                curve_store[f"{ds}__{model_name}__seed{seed}__ent"] = sel_ent["curve_grid"]

                for alpha in alphas:
                    a_tag = f"{int(round(alpha * 100)):03d}"
                    lac = conformal_lac_evaluate(cal_cp_probs, cal_cp_labels, cal_probs, test_labels, alpha, mondrian=False)
                    mon = conformal_lac_evaluate(cal_cp_probs, cal_cp_labels, cal_probs, test_labels, alpha, mondrian=True)
                    cov_band = conformal_coverage_interval(len(cal_cp_labels), alpha, n_test=len(test_labels), level=0.90)
                    for k, v in lac.items():
                        row[f"lac_{a_tag}_{k}"] = v
                    row[f"lac_{a_tag}_exp_cov_90_lo"] = cov_band["true_lo"]
                    row[f"lac_{a_tag}_exp_cov_90_hi"] = cov_band["true_hi"]
                    row[f"lac_{a_tag}_exp_emp_cov_90_lo"] = cov_band["emp_lo"]
                    row[f"lac_{a_tag}_exp_emp_cov_90_hi"] = cov_band["emp_hi"]
                    for k, v in mon.items():
                        row[f"mondrian_{a_tag}_{k}"] = v

                per_run_rows.append(row)

            # Deep ensemble: equal-weight mixture of calibrated member distributions
            ens_cal_cp_probs = np.exp(ensemble_log_probs(seed_cal_cp_logits, seed_temps))
            ens_test_log_p = ensemble_log_probs(seed_test_logits, seed_temps)
            ens_test_probs = np.exp(ens_test_log_p)
            ens_ent = predictive_entropy(ens_test_probs)
            member_ent_mean = np.mean([predictive_entropy(p) for p in seed_test_probs], axis=0)
            ens_mi = np.maximum(0.0, ens_ent - member_ent_mean)

            ens_sel_ent = compute_aurc_and_selective(ens_test_probs, test_labels_ref, ens_ent, cov_targets, pos_class)
            ens_sel_mi = compute_aurc_and_selective(ens_test_probs, test_labels_ref, ens_mi, cov_targets, pos_class)
            curve_store[f"{ds}__{model_name}__ensemble__ent"] = ens_sel_ent["curve_grid"]
            curve_store[f"{ds}__{model_name}__ensemble__mi"] = ens_sel_mi["curve_grid"]

            ensemble_cache[(ds, model_name)] = {
                "cal_cp_probs": ens_cal_cp_probs,
                "cal_cp_labels": cal_cp_labels_ref,
                "test_probs": ens_test_probs,
                "test_log_p": ens_test_log_p,
                "test_labels": test_labels_ref,
                "seed_test_probs": seed_test_probs,
                "seed_test_logits": seed_test_logits,
                "seed_temps": seed_temps,
                "ens_ent": ens_ent,
                "ens_mi": ens_mi,
                "sel_ent": ens_sel_ent,
                "sel_mi": ens_sel_mi,
            }

    per_run_df = pd.DataFrame(per_run_rows)
    per_run_path = tables_dir / "safety_metrics_per_run.csv"
    atomic_write_text(per_run_path, per_run_df.to_csv(index=False))

    num_cols = [c for c in per_run_df.columns if c not in ("dataset", "model", "seed")]
    agg_rows: List[Dict[str, Any]] = []
    for (ds, model_name), grp in per_run_df.groupby(["dataset", "model"], sort=False):
        agg_r: Dict[str, Any] = {"dataset": ds, "model": model_name}
        for col in num_cols:
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            agg_r[f"{col}_mean"] = float(np.mean(vals)) if len(vals) > 0 else float("nan")
            agg_r[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        agg_rows.append(agg_r)
    agg_df = pd.DataFrame(agg_rows)
    agg_path = tables_dir / "safety_metrics_aggregated.csv"
    atomic_write_text(agg_path, agg_df.to_csv(index=False))

    # Ensemble evaluation + paired stratified bootstrap CIs + permutation tests (NLL/Brier)
    ens_rows: List[Dict[str, Any]] = []
    raw_pvals: List[float] = []
    pval_row_refs: List[Tuple[int, str]] = []

    for ds in cfg["datasets"]:
        pos_class = int(cfg.get("clinical_positive_class", {}).get(ds, 1))
        for model_name in cfg["models"]:
            ec = ensemble_cache[(ds, model_name)]
            ens_p = ec["test_probs"]
            ens_log_p = ec["test_log_p"]
            y_test = ec["test_labels"]
            ens_preds = np.argmax(ens_p, axis=1)

            obs_ens_auroc = compute_auroc(ens_p, y_test, pos_class)
            obs_ens_aece = compute_adaptive_ece(ens_p, y_test, n_bins)
            obs_ens_eaurc = ec["sel_ent"]["e_aurc"]

            obs_mean_single_auroc = float(np.mean([compute_auroc(sp, y_test, pos_class) for sp in ec["seed_test_probs"]]))
            obs_mean_single_aece = float(np.mean([compute_adaptive_ece(sp, y_test, n_bins) for sp in ec["seed_test_probs"]]))
            obs_mean_single_eaurc = float(
                np.mean(
                    [
                        compute_aurc_and_selective(sp, y_test, predictive_entropy(sp), cov_targets, pos_class)["e_aurc"]
                        for sp in ec["seed_test_probs"]
                    ]
                )
            )

            rng = np.random.default_rng(42)
            boot_auroc, boot_aece, boot_eaurc_ens = [], [], []
            boot_delta_auroc, boot_delta_aece, boot_delta_eaurc = [], [], []

            for _ in range(n_boot):
                b_idx = _stratified_bootstrap_indices(y_test, rng)
                y_b = y_test[b_idx]
                p_b = ens_p[b_idx]
                boot_auroc.append(compute_auroc(p_b, y_b, pos_class))
                boot_aece.append(compute_adaptive_ece(p_b, y_b, n_bins))
                e_b = compute_aurc_and_selective(p_b, y_b, predictive_entropy(p_b), [0.80], pos_class)["e_aurc"]
                boot_eaurc_ens.append(e_b)

                s_aurocs, s_aeces, s_eaurcs = [], [], []
                for sp in ec["seed_test_probs"]:
                    sp_b = sp[b_idx]
                    s_aurocs.append(compute_auroc(sp_b, y_b, pos_class))
                    s_aeces.append(compute_adaptive_ece(sp_b, y_b, n_bins))
                    s_eaurcs.append(
                        compute_aurc_and_selective(sp_b, y_b, predictive_entropy(sp_b), [0.80], pos_class)["e_aurc"]
                    )
                boot_delta_auroc.append(boot_auroc[-1] - float(np.mean(s_aurocs)))
                boot_delta_aece.append(boot_aece[-1] - float(np.mean(s_aeces)))
                boot_delta_eaurc.append(e_b - float(np.mean(s_eaurcs)))

            # Additive proper scoring rule permutation tests (Ensemble vs. mean single-seed per-sample loss)
            ens_brier_i = per_sample_brier(ens_p, y_test)
            single_brier_i = np.mean([per_sample_brier(sp, y_test) for sp in ec["seed_test_probs"]], axis=0)
            p_brier = sign_flip_permutation_pvalue(ens_brier_i - single_brier_i, n_flips=n_flips, seed=42)

            ens_nll_i = -ens_log_p[np.arange(len(y_test)), y_test]
            single_nll_i = np.mean(
                [per_sample_nll(lg, y_test, t) for lg, t in zip(ec["seed_test_logits"], ec["seed_temps"])],
                axis=0,
            )
            p_nll = sign_flip_permutation_pvalue(ens_nll_i - single_nll_i, n_flips=n_flips, seed=42)

            row_idx = len(ens_rows)
            raw_pvals.extend([p_brier, p_nll])
            pval_row_refs.extend([(row_idx, "brier_perm_p_holm"), (row_idx, "nll_perm_p_holm")])

            erow: Dict[str, Any] = {
                "dataset": ds,
                "model": model_name,
                "ens_auroc": obs_ens_auroc,
                "ens_auroc_ci_lo": float(np.percentile(boot_auroc, 2.5)),
                "ens_auroc_ci_hi": float(np.percentile(boot_auroc, 97.5)),
                "ens_accuracy": float(accuracy_score(y_test, ens_preds)),
                "ens_macro_f1": float(f1_score(y_test, ens_preds, average="macro", zero_division=0)),
                "ens_ece_10": compute_ece(ens_p, y_test, n_bins),
                "ens_adaptive_ece_10": obs_ens_aece,
                "ens_adaptive_ece_ci_lo": float(np.percentile(boot_aece, 2.5)),
                "ens_adaptive_ece_ci_hi": float(np.percentile(boot_aece, 97.5)),
                "ens_brier": float(np.mean(ens_brier_i)),
                "ens_nll": float(np.mean(ens_nll_i)),
                "ens_aurc_ent": ec["sel_ent"]["aurc"],
                "ens_e_aurc_ent": obs_ens_eaurc,
                "ens_e_aurc_ci_lo": float(np.percentile(boot_eaurc_ens, 2.5)),
                "ens_e_aurc_ci_hi": float(np.percentile(boot_eaurc_ens, 97.5)),
                "ens_aurc_mi": ec["sel_mi"]["aurc"],
                "ens_e_aurc_mi": ec["sel_mi"]["e_aurc"],
                "delta_auroc_vs_mean_single": float(obs_ens_auroc - obs_mean_single_auroc),
                "delta_auroc_ci_lo": float(np.percentile(boot_delta_auroc, 2.5)),
                "delta_auroc_ci_hi": float(np.percentile(boot_delta_auroc, 97.5)),
                "delta_aece_vs_mean_single": float(obs_ens_aece - obs_mean_single_aece),
                "delta_aece_ci_lo": float(np.percentile(boot_delta_aece, 2.5)),
                "delta_aece_ci_hi": float(np.percentile(boot_delta_aece, 97.5)),
                "delta_eaurc_vs_mean_single": float(obs_ens_eaurc - obs_mean_single_eaurc),
                "delta_eaurc_ci_lo": float(np.percentile(boot_delta_eaurc, 2.5)),
                "delta_eaurc_ci_hi": float(np.percentile(boot_delta_eaurc, 97.5)),
                "brier_perm_p_raw": p_brier,
                "nll_perm_p_raw": p_nll,
            }
            for alpha in alphas:
                a_tag = f"{int(round(alpha * 100)):03d}"
                lac = conformal_lac_evaluate(ec["cal_cp_probs"], ec["cal_cp_labels"], ens_p, y_test, alpha, mondrian=False)
                mon = conformal_lac_evaluate(ec["cal_cp_probs"], ec["cal_cp_labels"], ens_p, y_test, alpha, mondrian=True)
                cov_band = conformal_coverage_interval(len(ec["cal_cp_labels"]), alpha, n_test=len(y_test), level=0.90)
                for k, v in lac.items():
                    erow[f"ens_lac_{a_tag}_{k}"] = v
                erow[f"ens_lac_{a_tag}_exp_cov_90_lo"] = cov_band["true_lo"]
                erow[f"ens_lac_{a_tag}_exp_cov_90_hi"] = cov_band["true_hi"]
                erow[f"ens_lac_{a_tag}_exp_emp_cov_90_lo"] = cov_band["emp_lo"]
                erow[f"ens_lac_{a_tag}_exp_emp_cov_90_hi"] = cov_band["emp_hi"]
                for k, v in mon.items():
                    erow[f"ens_mondrian_{a_tag}_{k}"] = v

            ens_rows.append(erow)

    adj_pvals = holm_bonferroni(raw_pvals)
    for (r_idx, col_name), p_adj in zip(pval_row_refs, adj_pvals):
        ens_rows[r_idx][col_name] = p_adj

    ens_df = pd.DataFrame(ens_rows)
    ens_path = tables_dir / "ensemble_and_bootstrap_ci.csv"
    atomic_write_text(ens_path, ens_df.to_csv(index=False))

    atomic_npz_save(artifacts_dir / "risk_coverage_curves.npz", **curve_store)
    print(f"[Saved] {per_run_path}, {agg_path}, {ens_path}")


if __name__ == "__main__":
    main()
