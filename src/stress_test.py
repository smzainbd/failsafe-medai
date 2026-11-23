"""GPU-accelerated acquisition-hazard stress-testing (Single-Model + Deep Ensemble in 1 pass)."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import utils before torch so CUBLAS_WORKSPACE_CONFIG is set prior to CUDA init.
from src.utils import atomic_npz_save, atomic_write_text, ensure_dirs, get_device, load_config, select_backbone  # noqa: E402
from src.data import IMAGENET_MEAN, IMAGENET_STD, get_test_dataloader  # noqa: E402
from src.evaluate_safety import (  # noqa: E402
    compute_adaptive_ece,
    compute_auroc,
    compute_ece,
    conformal_lac_evaluate,
    ensemble_log_probs,
    fit_temperature,
    predictive_entropy,
    selective_error_at_coverage,
)

import medmnist  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
from scipy.special import softmax  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402
from torchvision.transforms import functional as TF  # noqa: E402

CORRUPTION_SPECS: Dict[str, List[float]] = {
    "gaussian_noise": [0.05, 0.12, 0.22],
    "gaussian_blur": [1.0, 2.0, 3.5],
    "low_contrast": [0.65, 0.45, 0.25],
    "overexposure": [0.15, 0.30, 0.45],
}


def apply_corruption_batch(
    x: torch.Tensor,
    corruption: str,
    severity: int,
    rng: torch.Generator | None = None,
    grayscale: bool = False,
) -> torch.Tensor:
    """Apply deterministic corruption on a [B, C, H, W] float tensor in [0, 1]."""
    if corruption == "clean" or severity == 0:
        return x
    param = CORRUPTION_SPECS[corruption][severity - 1]
    if corruption == "gaussian_noise":
        if grayscale and x.shape[1] > 1:
            noise = torch.randn(
                (x.shape[0], 1, x.shape[2], x.shape[3]),
                generator=rng,
                device=x.device,
                dtype=x.dtype,
            ).expand_as(x) * param
        else:
            noise = torch.randn(x.shape, generator=rng, device=x.device, dtype=x.dtype) * param
        return torch.clamp(x + noise, 0.0, 1.0)
    if corruption == "gaussian_blur":
        k = 2 * int(np.ceil(3.0 * param)) + 1
        return torch.clamp(TF.gaussian_blur(x, kernel_size=[k, k], sigma=[param, param]), 0.0, 1.0)
    if corruption == "low_contrast":
        mean = x.mean(dim=(2, 3), keepdim=True)
        return torch.clamp((x - mean) * param + mean, 0.0, 1.0)
    if corruption == "overexposure":
        return torch.clamp(x + param, 0.0, 1.0)
    raise ValueError(f"Unknown corruption: {corruption}")


@torch.no_grad()
def _run_corrupted_inference(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool,
    corruption: str,
    severity: int,
    grayscale: bool = False,
    return_inputs: bool = False,
) -> Tuple[np.ndarray, np.ndarray] | Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    mean_t = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    amp_enabled = use_amp and (device.type == "cuda")

    rng = torch.Generator(device=device)
    rng.manual_seed(10000 + severity)

    logits_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []
    inputs_list: List[np.ndarray] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        x_corr = apply_corruption_batch(x, corruption, severity, rng=rng, grayscale=grayscale)
        if return_inputs:
            inputs_list.append(x_corr.detach().cpu().numpy())
        x_norm = (x_corr - mean_t) / std_t
        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            logits = model(x_norm)
        logits_list.append(logits.float().cpu().numpy())
        labels_list.append(y.squeeze(-1).numpy())

    all_logits = np.concatenate(logits_list, axis=0)
    all_labels = np.concatenate(labels_list, axis=0).astype(np.int64)
    if return_inputs:
        return all_logits, all_labels, np.concatenate(inputs_list, axis=0)
    return all_logits, all_labels


def _compute_condition_metrics(
    cal_probs: np.ndarray,
    raw_probs: np.ndarray,
    labels: np.ndarray,
    uncertainty: np.ndarray,
    cal_cp_probs: np.ndarray,
    cal_cp_labels: np.ndarray,
    pos_class: int,
    cfg: Dict[str, Any],
) -> Dict[str, float]:
    cal_p = np.asarray(cal_probs, dtype=np.float64)
    raw_p = np.asarray(raw_probs, dtype=np.float64)
    n_bins = int(cfg["safety"]["ece_bins"])
    matched_cov = float(cfg["safety"]["matched_coverage"])
    hcwr_taus = [float(t) for t in cfg["safety"]["hcwr_thresholds"]]

    preds = np.argmax(cal_p, axis=1)
    confs = np.max(cal_p, axis=1)
    is_error = (preds != labels).astype(np.int64)

    matched_cov_err = selective_error_at_coverage(cal_p, labels, uncertainty, matched_cov)
    err_det_auroc = float(roc_auc_score(is_error, uncertainty)) if len(np.unique(is_error)) >= 2 else float("nan")
    lac_010 = conformal_lac_evaluate(cal_cp_probs, cal_cp_labels, cal_p, labels, alpha=0.10, mondrian=False)

    out: Dict[str, float] = {
        "accuracy": float(accuracy_score(labels, preds)),
        "auroc": compute_auroc(cal_p, labels, pos_class),
        "ece_raw": compute_ece(raw_p, labels, n_bins),
        "ece_cal": compute_ece(cal_p, labels, n_bins),
        "adaptive_ece_cal": compute_adaptive_ece(cal_p, labels, n_bins),
        "mean_entropy": float(np.mean(uncertainty)),
        "matched_cov_err_80": matched_cov_err,
        "error_detection_auroc": err_det_auroc,
        "conformal_deferral_010": lac_010["deferral_rate"],
        "empty_set_rate_010": lac_010["empty_set_rate"],
    }
    for tau in hcwr_taus:
        t_tag = f"{int(round(tau * 100)):03d}"
        out[f"hcwr_{t_tag}"] = float(np.mean((is_error == 1) & (confs >= tau)))
    return out


def _save_qualitative_examples(
    ds_name: str,
    best_model: str,
    cfg: Dict[str, Any],
    dirs: Dict[str, Path],
    device: torch.device,
) -> None:
    seed = int(cfg["seeds"][0])
    ckpt_path = dirs["checkpoints"] / f"{ds_name}_{best_model}_seed{seed}.pt"
    logit_path = dirs["logits"] / f"{ds_name}_{best_model}_seed{seed}.npz"
    with np.load(logit_path) as npz:
        cal_ts_logits = np.asarray(npz["cal_ts_logits"], dtype=np.float64)
        cal_ts_labels = np.asarray(npz["cal_ts_labels"], dtype=np.int64)
        cal_cp_logits = np.asarray(npz["cal_cp_logits"], dtype=np.float64)
        cal_cp_labels = np.asarray(npz["cal_cp_labels"], dtype=np.int64)

    temp = fit_temperature(cal_ts_logits, cal_ts_labels, tuple(cfg["safety"]["temp_bounds"]))
    cal_cp_probs = softmax(cal_cp_logits / temp, axis=1)

    n_cp = len(cal_cp_labels)
    q_level = min(1.0, float(np.ceil((n_cp + 1) * 0.90) / n_cp))
    cal_scores = 1.0 - cal_cp_probs[np.arange(n_cp), cal_cp_labels]
    q_hat = float(np.quantile(cal_scores, q_level, method="higher"))

    test_loader, num_classes, label_map = get_test_dataloader(ds_name, cfg, normalize_test=False, num_workers=0)
    is_grayscale = int(medmnist.INFO[ds_name]["n_channels"]) == 1
    label_names = [str(label_map[str(c)]).strip().replace("_", " ").title() for c in range(num_classes)]

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = timm.create_model(best_model, pretrained=False, num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    use_amp = bool(cfg["training"]["use_amp"])

    clean_logits, test_labels, raw_imgs = _run_corrupted_inference(
        model, test_loader, device, use_amp, "clean", 0, grayscale=is_grayscale, return_inputs=True
    )
    clean_probs = softmax(np.asarray(clean_logits, dtype=np.float64) / temp, axis=1)
    clean_preds = np.argmax(clean_probs, axis=1)
    clean_confs = np.max(clean_probs, axis=1)
    clean_ent = predictive_entropy(clean_probs)
    clean_sets = np.sum((1.0 - clean_probs) <= q_hat, axis=1)

    corr_logits, _, corr_imgs = _run_corrupted_inference(
        model, test_loader, device, use_amp, "gaussian_noise", 3, grayscale=is_grayscale, return_inputs=True
    )
    corr_probs = softmax(np.asarray(corr_logits, dtype=np.float64) / temp, axis=1)
    corr_preds = np.argmax(corr_probs, axis=1)
    corr_confs = np.max(corr_probs, axis=1)
    corr_ent = predictive_entropy(corr_probs)
    corr_sets = np.sum((1.0 - corr_probs) <= q_hat, axis=1)

    # Row 1: Clean Auto-Triage (correct & |C|=1, lowest entropy)
    auto_idx = np.where((clean_preds == test_labels) & (clean_sets == 1))[0]
    auto_fallback = len(auto_idx) < 4
    if auto_fallback:
        auto_sel = np.argsort(clean_ent, kind="mergesort")[:4]
    else:
        auto_sel = auto_idx[np.argsort(clean_ent[auto_idx], kind="mergesort")[:4]]

    # Row 2: Clean Deferred (|C|!=1, highest entropy)
    defer_idx = np.where(clean_sets != 1)[0]
    defer_fallback = len(defer_idx) < 4
    if defer_fallback:
        defer_sel = np.argsort(-clean_ent, kind="mergesort")[:4]
    else:
        defer_sel = defer_idx[np.argsort(-clean_ent[defer_idx], kind="mergesort")[:4]]

    # Row 3: Corrupted Flagged (Gaussian Noise Sev=3, |C|!=1, highest entropy)
    corr_defer_idx = np.where(corr_sets != 1)[0]
    corr_defer_fallback = len(corr_defer_idx) < 4
    if corr_defer_fallback:
        corr_sel = np.argsort(-corr_ent, kind="mergesort")[:4]
    else:
        corr_sel = corr_defer_idx[np.argsort(-corr_ent[corr_defer_idx], kind="mergesort")[:4]]

    # Row 4: Corrupted Silent Failures (Gaussian Noise Sev=3, wrong & |C|=1, highest confidence; never pad with non-failures)
    silent_idx = np.where((corr_preds != test_labels) & (corr_sets == 1))[0]
    silent_total = int(len(silent_idx))
    if silent_total > 0:
        silent_order = np.lexsort((corr_ent[silent_idx], -corr_confs[silent_idx]))
        silent_sel = silent_idx[silent_order[:4]]
    else:
        silent_sel = np.empty(0, dtype=np.int64)

    n_silent_shown = len(silent_sel)
    n_pad = 4 - n_silent_shown
    if n_pad > 0:
        pad_imgs = np.zeros((n_pad, *corr_imgs.shape[1:]), dtype=corr_imgs.dtype)
        silent_imgs = np.concatenate([corr_imgs[silent_sel], pad_imgs], axis=0) if n_silent_shown > 0 else pad_imgs
        silent_true = np.concatenate([test_labels[silent_sel], np.full(n_pad, -1, dtype=np.int64)])
        silent_pred = np.concatenate([corr_preds[silent_sel], np.full(n_pad, -1, dtype=np.int64)])
        silent_conf = np.concatenate([corr_confs[silent_sel], np.full(n_pad, np.nan, dtype=np.float64)])
        silent_ent = np.concatenate([corr_ent[silent_sel], np.full(n_pad, np.nan, dtype=np.float64)])
        silent_set = np.concatenate([corr_sets[silent_sel], np.full(n_pad, -1, dtype=np.int64)])
        silent_valid = np.array([True] * n_silent_shown + [False] * n_pad, dtype=bool)
    else:
        silent_imgs = corr_imgs[silent_sel]
        silent_true = test_labels[silent_sel]
        silent_pred = corr_preds[silent_sel]
        silent_conf = corr_confs[silent_sel]
        silent_ent = corr_ent[silent_sel]
        silent_set = corr_sets[silent_sel]
        silent_valid = np.ones(4, dtype=bool)

    sel_imgs = np.concatenate([raw_imgs[auto_sel], raw_imgs[defer_sel], corr_imgs[corr_sel], silent_imgs], axis=0)
    sel_imgs = np.transpose(sel_imgs, (0, 2, 3, 1))
    valid_mask = np.concatenate([np.ones(12, dtype=bool), silent_valid])

    selection_rules = (
        f"Row 1 (Auto-Triage): clean, correct & |C|=1, lowest H"
        f"{' [fallback: lowest H]' if auto_fallback else ''}; "
        f"Row 2 (Clean Deferred): clean, |C|!=1, highest H"
        f"{' [fallback: highest H]' if defer_fallback else ''}; "
        f"Row 3 (Corrupted Flagged): Gaussian noise sev 3, |C|!=1, highest H"
        f"{' [fallback: highest H]' if corr_defer_fallback else ''}; "
        f"Row 4 (Silent Failures): Gaussian noise sev 3, wrong & |C|=1, highest conf (total={silent_total}/{len(test_labels)})."
    )

    atomic_npz_save(
        dirs["artifacts"] / "qualitative_examples.npz",
        images=sel_imgs,
        true_labels=np.concatenate([test_labels[auto_sel], test_labels[defer_sel], test_labels[corr_sel], silent_true]),
        pred_labels=np.concatenate([clean_preds[auto_sel], clean_preds[defer_sel], corr_preds[corr_sel], silent_pred]),
        confidences=np.concatenate([clean_confs[auto_sel], clean_confs[defer_sel], corr_confs[corr_sel], silent_conf]),
        entropies=np.concatenate([clean_ent[auto_sel], clean_ent[defer_sel], corr_ent[corr_sel], silent_ent]),
        set_sizes=np.concatenate([clean_sets[auto_sel], clean_sets[defer_sel], corr_sets[corr_sel], silent_set]),
        valid_mask=valid_mask,
        silent_failure_total=np.array([silent_total], dtype=np.int64),
        categories=np.array(
            ["auto_triage"] * 4
            + ["clean_deferred"] * 4
            + ["corrupted_flagged"] * 4
            + ["corrupted_silent_failure"] * 4
        ),
        label_names=np.array(label_names),
        dataset=np.array([ds_name]),
        model=np.array([best_model]),
        seed=np.array([seed], dtype=np.int64),
        corruption=np.array(["gaussian_noise"]),
        severity=np.array([3], dtype=np.int64),
        selection_rules=np.array([selection_rules]),
    )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GPU-accelerated acquisition-hazard stress tests.")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dirs = ensure_dirs(cfg)
    device = get_device()
    use_amp = bool(cfg["training"]["use_amp"])
    temp_bounds = tuple(float(x) for x in cfg["safety"]["temp_bounds"])

    conditions: List[Tuple[str, int]] = [("clean", 0)]
    for corr in CORRUPTION_SPECS:
        for sev in (1, 2, 3):
            conditions.append((corr, sev))

    per_run_rows: List[Dict[str, Any]] = []
    ens_rows: List[Dict[str, Any]] = []

    for ds in cfg["datasets"]:
        pos_class = int(cfg.get("clinical_positive_class", {}).get(ds, 1))
        test_loader, num_classes, _ = get_test_dataloader(ds, cfg, normalize_test=False)
        is_grayscale = int(medmnist.INFO[ds]["n_channels"]) == 1

        for model_name in cfg["models"]:
            seed_cond_probs: Dict[Tuple[str, int], List[np.ndarray]] = {c: [] for c in conditions}
            seed_cond_logits: Dict[Tuple[str, int], List[np.ndarray]] = {c: [] for c in conditions}
            seed_cal_cp_logits: List[np.ndarray] = []
            seed_temps: List[float] = []
            cal_cp_labels_ref = None
            test_labels_ref = None

            for seed in cfg["seeds"]:
                ckpt_path = dirs["checkpoints"] / f"{ds}_{model_name}_seed{seed}.pt"
                logit_path = dirs["logits"] / f"{ds}_{model_name}_seed{seed}.npz"
                with np.load(logit_path) as npz:
                    cal_ts_logits = np.asarray(npz["cal_ts_logits"], dtype=np.float64)
                    cal_ts_labels = np.asarray(npz["cal_ts_labels"], dtype=np.int64)
                    cal_cp_logits = np.asarray(npz["cal_cp_logits"], dtype=np.float64)
                    cal_cp_labels = np.asarray(npz["cal_cp_labels"], dtype=np.int64)

                temp = fit_temperature(cal_ts_logits, cal_ts_labels, bounds=temp_bounds)
                cal_cp_probs = softmax(cal_cp_logits / temp, axis=1)
                cal_cp_labels_ref = cal_cp_labels
                seed_cal_cp_logits.append(cal_cp_logits)
                seed_temps.append(temp)

                ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                model = timm.create_model(model_name, pretrained=False, num_classes=num_classes).to(device)
                model.load_state_dict(ckpt["model_state_dict"])

                for corr, sev in conditions:
                    corr_logits, test_labels = _run_corrupted_inference(
                        model, test_loader, device, use_amp, corr, sev, grayscale=is_grayscale
                    )
                    test_labels_ref = test_labels
                    corr_logits64 = np.asarray(corr_logits, dtype=np.float64)
                    raw_p = softmax(corr_logits64, axis=1)
                    cal_p = softmax(corr_logits64 / temp, axis=1)
                    seed_cond_probs[(corr, sev)].append(cal_p)
                    seed_cond_logits[(corr, sev)].append(corr_logits64)

                    m = _compute_condition_metrics(
                        cal_p,
                        raw_p,
                        test_labels,
                        predictive_entropy(cal_p),
                        cal_cp_probs,
                        cal_cp_labels,
                        pos_class,
                        cfg,
                    )
                    per_run_rows.append(
                        {"dataset": ds, "model": model_name, "seed": seed, "corruption": corr, "severity": sev, **m}
                    )

                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            ens_cal_cp_probs = np.exp(ensemble_log_probs(seed_cal_cp_logits, seed_temps))
            for corr, sev in conditions:
                ens_p = np.exp(ensemble_log_probs(seed_cond_logits[(corr, sev)], seed_temps))
                ens_ent = predictive_entropy(ens_p)
                m_ens = _compute_condition_metrics(
                    ens_p,
                    ens_p,
                    test_labels_ref,
                    ens_ent,
                    ens_cal_cp_probs,
                    cal_cp_labels_ref,
                    pos_class,
                    cfg,
                )
                ens_rows.append({"dataset": ds, "model": model_name, "corruption": corr, "severity": sev, **m_ens})

    per_run_df = pd.DataFrame(per_run_rows)
    atomic_write_text(dirs["tables"] / "corruption_per_run.csv", per_run_df.to_csv(index=False))

    num_cols = [c for c in per_run_df.columns if c not in ("dataset", "model", "seed", "corruption", "severity")]
    agg_rows: List[Dict[str, Any]] = []
    for (ds, model_name, corr, sev), grp in per_run_df.groupby(
        ["dataset", "model", "corruption", "severity"], sort=False
    ):
        r: Dict[str, Any] = {"dataset": ds, "model": model_name, "corruption": corr, "severity": sev}
        for col in num_cols:
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            r[f"{col}_mean"] = float(np.mean(vals)) if len(vals) > 0 else float("nan")
            r[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        agg_rows.append(r)
    atomic_write_text(dirs["tables"] / "corruption_aggregated.csv", pd.DataFrame(agg_rows).to_csv(index=False))
    atomic_write_text(dirs["tables"] / "corruption_ensemble.csv", pd.DataFrame(ens_rows).to_csv(index=False))

    qual_ds = "pneumoniamnist" if "pneumoniamnist" in cfg["datasets"] else cfg["datasets"][0]
    best_model = select_backbone(qual_ds, cfg, dirs["tables"])
    _save_qualitative_examples(qual_ds, best_model, cfg, dirs, device)
    print(f"[Saved] Corruption tables and qualitative_examples.npz (dataset={qual_ds}, val-selected={best_model})")


if __name__ == "__main__":
    main()
