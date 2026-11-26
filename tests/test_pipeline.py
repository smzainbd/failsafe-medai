"""Offline synthetic unit tests validating mathematical identities, tensor shapes, edge cases, and plumbing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import TransformedSubset, _build_transforms  # noqa: E402
from src.evaluate_safety import (  # noqa: E402
    compute_adaptive_ece,
    compute_aurc_and_selective,
    compute_brier,
    compute_ece,
    conformal_coverage_interval,
    conformal_lac_evaluate,
    ensemble_log_probs,
    fit_temperature,
    holm_bonferroni,
    main as evaluate_safety_main,
    predictive_entropy,
    selective_error_at_coverage,
    sign_flip_permutation_pvalue,
)
from src.export_handoff import main as export_handoff_main  # noqa: E402
from src.make_figures import main as make_figures_main  # noqa: E402
from src.stress_test import CORRUPTION_SPECS, _run_corrupted_inference, apply_corruption_batch  # noqa: E402
from src.utils import (  # noqa: E402
    atomic_npz_save,
    atomic_torch_save,
    compute_run_config_hash,
    ensure_dirs,
    load_config,
    select_backbone,
    set_seed,
)
from src.verify_completion import (  # noqa: E402
    CORE_CORR_COLS,
    CORE_ENS_COLS,
    CORE_SAFETY_COLS,
    check_sanity_warnings,
    main as verify_completion_main,
    verify_pipeline,
)


def test_temperature_bounds_and_brier_range() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 5, size=(100, 4))
    labels = rng.integers(0, 4, size=100)
    t = fit_temperature(logits, labels, bounds=(0.1, 10.0))
    assert 0.1 <= t <= 10.0

    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    brier = compute_brier(probs, labels)
    assert 0.0 <= brier <= 2.0


def test_ece_and_adaptive_ece_bounds() -> None:
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
    labels = np.array([0, 0, 1, 1])
    ece = compute_ece(probs, labels, n_bins=10)
    aece = compute_adaptive_ece(probs, labels, n_bins=10)
    assert 0.0 <= ece <= 1.0
    assert 0.0 <= aece <= 1.0


def test_binary_aurc_equivalence_and_eaurc_nonnegative() -> None:
    rng = np.random.default_rng(7)
    z = rng.normal(0, 2, size=(200, 2))
    y = (z[:, 1] > z[:, 0]).astype(np.int64)
    y[:20] = 1 - y[:20]

    p_raw = np.exp(z - z.max(axis=1, keepdims=True))
    p_raw /= p_raw.sum(axis=1, keepdims=True)
    p_ts = np.exp((z / 2.5) - (z / 2.5).max(axis=1, keepdims=True))
    p_ts /= p_ts.sum(axis=1, keepdims=True)

    res_msp = compute_aurc_and_selective(p_raw, y, 1.0 - np.max(p_raw, axis=1), [1.0, 0.8], pos_class=1)
    res_ent = compute_aurc_and_selective(p_raw, y, predictive_entropy(p_raw), [1.0, 0.8], pos_class=1)
    res_ts = compute_aurc_and_selective(p_ts, y, predictive_entropy(p_ts), [1.0, 0.8], pos_class=1)

    assert np.isclose(res_msp["aurc"], res_ent["aurc"], atol=1e-10)
    assert np.isclose(res_ent["aurc"], res_ts["aurc"], atol=1e-10)
    assert res_ent["e_aurc"] >= -1e-12


def test_aurc_and_aece_order_invariance_under_ties() -> None:
    probs = np.array(
        [[0.99, 0.01]] * 6
        + [[0.99, 0.01]] * 4
        + [[0.70, 0.30]] * 5
        + [[0.30, 0.70]] * 5,
        dtype=np.float64,
    )
    labels = np.array([0] * 6 + [1] * 4 + [0] * 3 + [1] * 2 + [1] * 4 + [0], dtype=np.int64)
    unc = predictive_entropy(probs)

    ref = compute_aurc_and_selective(probs, labels, unc, [1.0, 0.8], pos_class=1)
    ref_aece = compute_adaptive_ece(probs, labels, n_bins=5)
    ref_err80 = selective_error_at_coverage(probs, labels, unc, 0.8)

    rng = np.random.default_rng(123)
    for perm in (np.arange(len(labels))[::-1], rng.permutation(len(labels))):
        res_p = compute_aurc_and_selective(probs[perm], labels[perm], unc[perm], [1.0, 0.8], pos_class=1)
        assert np.isclose(res_p["aurc"], ref["aurc"], atol=1e-12)
        assert np.isclose(res_p["e_aurc"], ref["e_aurc"], atol=1e-12)
        assert np.isclose(res_p["sel_err_80"], ref["sel_err_80"], atol=1e-12)
        assert np.isclose(res_p["sel_fnr_80"], ref["sel_fnr_80"], atol=1e-12)
        assert res_p["e_aurc"] >= -1e-12
        assert np.isclose(compute_adaptive_ece(probs[perm], labels[perm], n_bins=5), ref_aece, atol=1e-12)
        assert np.isclose(selective_error_at_coverage(probs[perm], labels[perm], unc[perm], 0.8), ref_err80, atol=1e-12)


def test_ensemble_log_probs_matches_mean_and_uncapped() -> None:
    logits_list = [
        np.array([[45.0, 0.0], [0.0, 50.0]]),
        np.array([[48.0, 0.0], [0.0, 46.0]]),
        np.array([[42.0, 0.0], [0.0, 44.0]]),
    ]
    temps = [1.0, 1.0, 1.0]
    log_p = ensemble_log_probs(logits_list, temps)
    expected_01 = -42.0 + np.log((1.0 + np.exp(-3.0) + np.exp(-6.0)) / 3.0)
    assert np.isclose(float(log_p[0, 1]), expected_01, atol=1e-12)
    assert float(-log_p[0, 1]) > 40.0
    assert np.allclose(np.sum(np.exp(log_p), axis=1), 1.0, atol=1e-12)

    norm_logits = [np.array([[2.0, 0.5]]), np.array([[1.2, 0.8]]), np.array([[0.9, 1.1]])]
    norm_temps = [1.5, 1.2, 0.8]
    from scipy.special import softmax

    mean_p = np.mean([softmax(lg / t, axis=1) for lg, t in zip(norm_logits, norm_temps)], axis=0)
    assert np.allclose(np.exp(ensemble_log_probs(norm_logits, norm_temps)), mean_p, atol=1e-12)


def test_conformal_coverage_interval_beta_values() -> None:
    b_breast = conformal_coverage_interval(95, 0.10, n_test=156, level=0.90)
    assert np.isclose(b_breast["true_lo"], 0.853, atol=0.002)
    assert np.isclose(b_breast["true_hi"], 0.950, atol=0.002)

    b_blood = conformal_coverage_interval(1113, 0.10, n_test=3421, level=0.90)
    assert np.isclose(b_blood["true_lo"], 0.885, atol=0.002)
    assert np.isclose(b_blood["true_hi"], 0.915, atol=0.002)

    b_edge = conformal_coverage_interval(5, 0.05, n_test=10, level=0.90)
    assert b_edge["true_lo"] == 1.0 and b_edge["true_hi"] == 1.0


def test_conformal_lac_and_mondrian_empty_class_guard() -> None:
    cal_probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.85, 0.15], [0.7, 0.3]])
    cal_labels = np.array([0, 0, 0, 0])  # Class 1 absent -> tests n_y == 0 guard
    test_probs = np.array([[0.95, 0.05], [0.4, 0.6]])
    test_labels = np.array([0, 1])

    lac = conformal_lac_evaluate(cal_probs, cal_labels, test_probs, test_labels, alpha=0.10, mondrian=False)
    mon = conformal_lac_evaluate(cal_probs, cal_labels, test_probs, test_labels, alpha=0.10, mondrian=True)

    assert 0.0 <= lac["coverage"] <= 1.0
    assert np.isclose(lac["empty_set_rate"] + lac["multi_set_rate"] + (1.0 - lac["deferral_rate"]), 1.0)
    assert 0.0 <= mon["coverage"] <= 1.0


def test_sign_flip_and_holm_bonferroni() -> None:
    diffs = np.array([-0.5, -0.4, -0.6, -0.3, -0.7, -0.5, -0.4, -0.6])
    p = sign_flip_permutation_pvalue(diffs, n_flips=2000, seed=0)
    assert 0.0 < p < 0.05
    adj = holm_bonferroni([0.01, 0.04, 0.20])
    assert adj[0] <= adj[1] <= adj[2] <= 1.0


def test_corruptions_range_channel_axis_and_grayscale() -> None:
    set_seed(42)
    x = torch.rand(4, 3, 224, 224)
    for corr in CORRUPTION_SPECS:
        for sev in (1, 2, 3):
            rng = torch.Generator().manual_seed(10000 + sev)
            out = apply_corruption_batch(x, corr, sev, rng=rng)
            assert out.shape == x.shape
            assert float(out.min()) >= 0.0
            assert float(out.max()) <= 1.0

    x_gray = torch.full((2, 3, 32, 32), 0.5)
    rng_g = torch.Generator().manual_seed(10003)
    out_gray = apply_corruption_batch(x_gray, "gaussian_noise", 3, rng=rng_g, grayscale=True)
    assert torch.allclose(out_gray[:, 0], out_gray[:, 1])
    assert torch.allclose(out_gray[:, 0], out_gray[:, 2])

    x_rgb = torch.zeros(2, 3, 16, 16)
    x_rgb[:, 0] = 0.8
    x_rgb[:, 1] = 0.2
    out_lc = apply_corruption_batch(x_rgb, "low_contrast", 2)
    assert torch.allclose(out_lc[:, 0], torch.full_like(out_lc[:, 0], 0.8), atol=1e-5)
    assert torch.allclose(out_lc[:, 1], torch.full_like(out_lc[:, 1], 0.2), atol=1e-5)


def test_corrupted_inference_returns_exact_scored_inputs() -> None:
    class CaptureModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.seen.append(x.detach().cpu())
            return x.mean(dim=(2, 3))[:, :2]

    x = torch.full((6, 3, 16, 16), 0.5)
    y = torch.zeros((6, 1), dtype=torch.int64)
    loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
    model = CaptureModel()
    logits, labels, returned = _run_corrupted_inference(
        model, loader, torch.device("cpu"), use_amp=False, corruption="gaussian_noise", severity=3, grayscale=True, return_inputs=True
    )
    assert logits.shape == (6, 2)
    assert labels.shape == (6,)
    assert returned.shape == (6, 3, 16, 16)
    assert np.allclose(returned[:, 0], returned[:, 1])

    from src.data import IMAGENET_MEAN, IMAGENET_STD

    expected_norm = (returned - np.array(IMAGENET_MEAN)[None, :, None, None]) / np.array(IMAGENET_STD)[None, :, None, None]
    seen_all = torch.cat(model.seen, dim=0).numpy()
    assert np.allclose(seen_all, expected_norm, atol=1e-5)


def test_select_backbone_uses_val_not_test(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    pd.DataFrame(
        [
            {"dataset": "pneumoniamnist", "model": "resnet18", "seed": 42, "best_val_select_auroc": 0.99, "test_auroc": 0.80},
            {"dataset": "pneumoniamnist", "model": "densenet121", "seed": 42, "best_val_select_auroc": 0.90, "test_auroc": 0.99},
            {"dataset": "pneumoniamnist", "model": "convnext_tiny", "seed": 42, "best_val_select_auroc": 0.91, "test_auroc": 0.95},
        ]
    ).to_csv(tmp_path / "training_summary.csv", index=False)
    assert select_backbone("pneumoniamnist", cfg, tmp_path) == "resnet18"

    cfg_override = dict(cfg)
    cfg_override["selected_backbones"] = {"pneumoniamnist": "convnext_tiny"}
    assert select_backbone("pneumoniamnist", cfg_override, tmp_path) == "convnext_tiny"


def test_config_hash_sensitivity_and_atomic_saves(tmp_path: Path) -> None:
    cfg_a = load_config("config.yaml")
    cfg_b = load_config("config.yaml")
    cfg_b["training"] = dict(cfg_b["training"], num_workers=0, eval_batch_size=16)
    h_a = compute_run_config_hash("breastmnist", "resnet18", 42, cfg_a)
    h_b = compute_run_config_hash("breastmnist", "resnet18", 42, cfg_b)
    assert h_a == h_b

    cfg_c = load_config("config.yaml")
    cfg_c["training"] = dict(cfg_c["training"], batch_size=16)
    assert compute_run_config_hash("breastmnist", "resnet18", 42, cfg_c) != h_a

    ckpt_p = tmp_path / "run.pt"
    npz_p = tmp_path / "logits.npz"
    atomic_torch_save({"completed": True, "config_hash": h_a}, ckpt_p)
    atomic_npz_save(npz_p, arr=np.array([1.0, 2.0]), config_hash=np.array(h_a))
    assert ckpt_p.exists() and npz_p.exists()
    with np.load(npz_p) as d:
        assert str(d["config_hash"].item()) == h_a


def test_transformed_subset_and_hflip_config() -> None:
    tf_no_flip = _build_transforms(224, augment=True, normalize=True, allow_hflip=False)
    tf_flip = _build_transforms(224, augment=True, normalize=True, allow_hflip=True)
    assert not any(type(t).__name__ == "RandomHorizontalFlip" for t in tf_no_flip.transforms)
    assert any(type(t).__name__ == "RandomHorizontalFlip" for t in tf_flip.transforms)

    base = [(Image.fromarray(np.full((16, 16, 3), i * 20, dtype=np.uint8)), i) for i in range(4)]
    sub = TransformedSubset(base, [1, 3], transform=_build_transforms(16, augment=False, normalize=False))
    x0, y0 = sub[0]
    assert y0 == 1 and x0.shape == (3, 16, 16)

    # Verify BreastMNIST official pooled counts (546+78=624 -> 374/93/62/95)
    labels = np.array([0] * 168 + [1] * 456)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=0)
    tr_i, rest_i = next(sss1.split(np.zeros(len(labels)), labels))
    sss2 = StratifiedShuffleSplit(n_splits=1, train_size=0.15 / 0.40, random_state=0)
    rv, rc = next(sss2.split(np.zeros(len(rest_i)), labels[rest_i]))
    cal_i = rest_i[rc]
    sss3 = StratifiedShuffleSplit(n_splits=1, train_size=0.10 / 0.25, random_state=0)
    rt, rp = next(sss3.split(np.zeros(len(cal_i)), labels[cal_i]))
    assert (len(tr_i), len(rv), len(rt), len(rp)) == (374, 93, 62, 95)


def test_verify_pipeline_on_synthetic_tree(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    cfg = dict(cfg)
    cfg["paths"] = {k: str(tmp_path / v) for k, v in cfg["paths"].items()}
    dirs = ensure_dirs(cfg)

    for ds in cfg["datasets"]:
        for m in cfg["models"]:
            for s in cfg["seeds"]:
                (dirs["checkpoints"] / f"{ds}_{m}_seed{s}.pt").write_bytes(b"ok")
                np.savez(dirs["logits"] / f"{ds}_{m}_seed{s}.npz", a=np.array([1.0]))

    n_runs = len(cfg["datasets"]) * len(cfg["models"]) * len(cfg["seeds"])
    n_dm = len(cfg["datasets"]) * len(cfg["models"])

    pd.DataFrame(
        [{"dataset": "d", "model": "m", "seed": i, "test_auroc": 0.9, "test_accuracy": 0.9} for i in range(n_runs)]
    ).to_csv(dirs["tables"] / "training_summary.csv", index=False)
    pd.DataFrame([{"auroc": 0.9, "accuracy": 0.9, "e_aurc": 0.01, "lac_010_coverage": 0.9} for _ in range(n_runs)]).to_csv(
        dirs["tables"] / "safety_metrics_per_run.csv", index=False
    )
    pd.DataFrame([{c: 0.9 if "coverage" in c else 0.5 for c in CORE_SAFETY_COLS} for _ in range(n_dm)]).to_csv(
        dirs["tables"] / "safety_metrics_aggregated.csv", index=False
    )
    pd.DataFrame([{c: 0.5 for c in CORE_ENS_COLS} for _ in range(n_dm)]).to_csv(
        dirs["tables"] / "ensemble_and_bootstrap_ci.csv", index=False
    )
    pd.DataFrame(
        [{"accuracy": 0.8, "matched_cov_err_80": 0.1, "conformal_deferral_010": 0.2} for _ in range(n_runs * 13)]
    ).to_csv(dirs["tables"] / "corruption_per_run.csv", index=False)
    pd.DataFrame([{c: 0.5 for c in CORE_CORR_COLS} for _ in range(n_dm * 13)]).to_csv(
        dirs["tables"] / "corruption_aggregated.csv", index=False
    )
    pd.DataFrame(
        [{"accuracy": 0.8, "matched_cov_err_80": 0.1, "conformal_deferral_010": 0.2} for _ in range(n_dm * 13)]
    ).to_csv(dirs["tables"] / "corruption_ensemble.csv", index=False)

    np.savez(dirs["artifacts"] / "risk_coverage_curves.npz", x=np.array([1.0]))
    np.savez(dirs["artifacts"] / "qualitative_examples.npz", x=np.array([1.0]))
    for stem in (
        "fig1_reliability_diagrams",
        "fig2_risk_coverage_curves",
        "fig3_corruption_stress_test",
        "fig4_triage_case_grid",
    ):
        (dirs["figures"] / f"{stem}.png").write_bytes(b"png")
        (dirs["figures"] / f"{stem}.pdf").write_bytes(b"pdf")

    (dirs["handoff"] / "all_metrics.json").write_text(
        json.dumps({"environment": {"clinical_positive_class": {"breastmnist": 0, "pneumoniamnist": 1}}}),
        encoding="utf-8",
    )
    (dirs["handoff"] / "CHAPTER_HANDOFF_REPORT.md").write_text("# Report\n", encoding="utf-8")
    (dirs["handoff"] / "requirements_freeze.txt").write_text("torch==2.7.0\n", encoding="utf-8")

    errors = verify_pipeline(cfg, dirs)
    assert errors == []


def test_export_handoff_strict_json_and_report_contents(tmp_path: Path, monkeypatch) -> None:
    import yaml

    cfg = {
        "datasets": ["breastmnist", "bloodmnist"],
        "clinical_positive_class": {"pneumoniamnist": 1, "breastmnist": 0},
        "disable_hflip_datasets": ["pneumoniamnist"],
        "image_size": 224,
        "models": ["resnet18", "densenet121"],
        "seeds": [42, 123],
        "split_seed": 0,
        "val_select_ratio": 0.15,
        "cal_ts_ratio": 0.35,
        "breastmnist_split": {"train": 0.60, "val_select": 0.15, "cal_ts": 0.10, "cal_cp": 0.15},
        "training": {"epochs": 2, "batch_size": 32, "grad_accum_steps": 1, "eval_batch_size": 64, "lr": 0.0003, "weight_decay": 0.0001, "patience": 6, "num_workers": 0, "use_amp": False},
        "safety": {
            "ece_bins": 10,
            "conformal_alphas": [0.05, 0.10],
            "coverage_targets": [1.0, 0.8],
            "hcwr_thresholds": [0.80],
            "matched_coverage": 0.80,
            "bootstrap_resamples": 10,
            "permutation_flips": 50,
            "temp_bounds": [0.1, 10.0],
        },
        "paths": {
            "data_dir": str(tmp_path / "data"),
            "checkpoints_dir": str(tmp_path / "checkpoints"),
            "logits_dir": str(tmp_path / "logits"),
            "tables_dir": str(tmp_path / "tables"),
            "artifacts_dir": str(tmp_path / "artifacts"),
            "figures_dir": str(tmp_path / "figures"),
            "handoff_dir": str(tmp_path / "handoff"),
            "smoke_test_dir": str(tmp_path / "smoke_test"),
        },
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    dirs = ensure_dirs(cfg)

    rng = np.random.default_rng(11)
    train_rows = []
    for ds, n_cls, n_tr, n_vs, n_ts, n_cp, n_te in [
        ("breastmnist", 2, 374, 93, 62, 95, 156),
        ("bloodmnist", 3, 200, 40, 50, 90, 120),
    ]:
        for m_idx, m in enumerate(cfg["models"]):
            for s in cfg["seeds"]:
                torch.save({"pretrained_cfg": {"architecture": m, "tag": "test"}}, dirs["checkpoints"] / f"{ds}_{m}_seed{s}.pt")
                cal_ts_y = np.arange(n_ts) % n_cls
                cal_cp_y = np.arange(n_cp) % n_cls
                test_y = np.arange(n_te) % n_cls
                def _mk_logits(y_arr):
                    lg = rng.normal(0, 0.5, size=(len(y_arr), n_cls))
                    lg[np.arange(len(y_arr)), y_arr] += 2.0
                    return lg
                np.savez(
                    dirs["logits"] / f"{ds}_{m}_seed{s}.npz",
                    cal_ts_logits=_mk_logits(cal_ts_y),
                    cal_ts_labels=cal_ts_y,
                    cal_cp_logits=_mk_logits(cal_cp_y),
                    cal_cp_labels=cal_cp_y,
                    test_logits=_mk_logits(test_y),
                    test_labels=test_y,
                )
                train_rows.append(
                    {
                        "dataset": ds,
                        "model": m,
                        "seed": s,
                        "best_epoch": 2,
                        "best_val_select_auroc": 0.95 - 0.05 * m_idx,
                        "test_auroc": 0.85,
                        "test_accuracy": 0.85,
                        "test_macro_f1": 0.84,
                        "train_seconds": 1.2,
                        "n_train": n_tr,
                        "n_val_select": n_vs,
                    }
                )
    pd.DataFrame(train_rows).to_csv(dirs["tables"] / "training_summary.csv", index=False)

    monkeypatch.setattr(sys, "argv", ["evaluate_safety.py", "--config", str(cfg_path)])
    evaluate_safety_main()

    safety_per_run = pd.read_csv(dirs["tables"] / "safety_metrics_per_run.csv")
    ens_df = pd.read_csv(dirs["tables"] / "ensemble_and_bootstrap_ci.csv")
    safety_agg = pd.read_csv(dirs["tables"] / "safety_metrics_aggregated.csv")

    # Verify observed delta identity
    for _, er in ens_df.iterrows():
        sr = safety_agg[(safety_agg["dataset"] == er["dataset"]) & (safety_agg["model"] == er["model"])].iloc[0]
        assert np.isclose(er["delta_eaurc_vs_mean_single"], er["ens_e_aurc_ent"] - sr["e_aurc_mean"], atol=1e-12)

    # Synthetic stress-test tables & qualitative grid with 2 silent failures
    conditions = [("clean", 0)] + [(c, sev) for c in CORRUPTION_SPECS for sev in (1, 2, 3)]
    c_run_rows, c_agg_rows, c_ens_rows = [], [], []
    for ds in cfg["datasets"]:
        for m in cfg["models"]:
            for corr, sev in conditions:
                for s in cfg["seeds"]:
                    sr = safety_per_run[(safety_per_run["dataset"] == ds) & (safety_per_run["model"] == m) & (safety_per_run["seed"] == s)].iloc[0]
                    c_run_rows.append(
                        {
                            "dataset": ds,
                            "model": m,
                            "seed": s,
                            "corruption": corr,
                            "severity": sev,
                            "accuracy": sr["accuracy"],
                            "auroc": sr["auroc"],
                            "ece_raw": sr["ece_raw"],
                            "ece_cal": sr["ece_cal"],
                            "adaptive_ece_cal": sr["adaptive_ece_cal"],
                            "mean_entropy": 0.2,
                            "matched_cov_err_80": sr["sel_err_80"],
                            "error_detection_auroc": 0.75,
                            "conformal_deferral_010": sr["lac_010_deferral_rate"],
                            "empty_set_rate_010": sr["lac_010_empty_set_rate"],
                        }
                    )
                c_agg_rows.append(
                    {
                        "dataset": ds,
                        "model": m,
                        "corruption": corr,
                        "severity": sev,
                        "accuracy_mean": 0.85,
                        "auroc_mean": 0.90,
                        "ece_cal_mean": 0.05,
                        "adaptive_ece_cal_mean": 0.05,
                        "mean_entropy_mean": 0.2,
                        "matched_cov_err_80_mean": 0.10,
                        "error_detection_auroc_mean": 0.75,
                        "conformal_deferral_010_mean": 0.15,
                        "empty_set_rate_010_mean": 0.01,
                    }
                )
                c_ens_rows.append(
                    {
                        "dataset": ds,
                        "model": m,
                        "corruption": corr,
                        "severity": sev,
                        "accuracy": 0.88,
                        "matched_cov_err_80": 0.08,
                        "conformal_deferral_010": 0.12,
                    }
                )
    pd.DataFrame(c_run_rows).to_csv(dirs["tables"] / "corruption_per_run.csv", index=False)
    pd.DataFrame(c_agg_rows).to_csv(dirs["tables"] / "corruption_aggregated.csv", index=False)
    pd.DataFrame(c_ens_rows).to_csv(dirs["tables"] / "corruption_ensemble.csv", index=False)

    np.savez(
        dirs["artifacts"] / "qualitative_examples.npz",
        images=np.random.rand(16, 32, 32, 3),
        true_labels=np.array([0] * 14 + [-1, -1]),
        pred_labels=np.array([0] * 12 + [1, 1, -1, -1]),
        confidences=np.array([0.95] * 14 + [np.nan, np.nan]),
        entropies=np.array([0.1] * 14 + [np.nan, np.nan]),
        set_sizes=np.array([1] * 4 + [2] * 8 + [1, 1, -1, -1]),
        valid_mask=np.array([True] * 14 + [False, False]),
        silent_failure_total=np.array([2]),
        label_names=np.array(["Malignant", "Normal"]),
        dataset=np.array(["breastmnist"]),
        model=np.array(["resnet18"]),
        seed=np.array([42]),
        selection_rules=np.array(["Row 4 silent failures: 2/156"]),
    )

    monkeypatch.setattr(sys, "argv", ["make_figures.py", "--config", str(cfg_path)])
    make_figures_main()
    monkeypatch.setattr(sys, "argv", ["export_handoff.py", "--config", str(cfg_path)])
    export_handoff_main()
    monkeypatch.setattr(sys, "argv", ["verify_completion.py", "--config", str(cfg_path)])
    verify_completion_main()

    raw_json = (dirs["handoff"] / "all_metrics.json").read_text(encoding="utf-8")
    assert "NaN" not in raw_json
    parsed = json.loads(raw_json, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))
    assert parsed["environment"]["selected_backbones"]["breastmnist"] == "resnet18"

    report_md = (dirs["handoff"] / "CHAPTER_HANDOFF_REPORT.md").read_text(encoding="utf-8")
    assert "374/93/62/95" in report_md
    assert "LAC Min-Class Cov (α=0.10)" in report_md
    assert "Guo, C." in report_md and "Geifman, Y." in report_md and "Doerrich, S." in report_md
    assert "## 6. Required Citations" in report_md

    v_lines = (dirs["handoff"] / "verification_report.txt").read_text(encoding="utf-8").strip().splitlines()
    assert v_lines[-1] == "PIPELINE PLUMBING & SCHEMA CHECK: PASS"


def test_verify_completion_rejects_nan_json_and_emits_sanity_warnings(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    cfg = dict(cfg)
    cfg["paths"] = {k: str(tmp_path / v) for k, v in cfg["paths"].items()}
    dirs = ensure_dirs(cfg)

    for ds in cfg["datasets"]:
        for m in cfg["models"]:
            for s in cfg["seeds"]:
                (dirs["checkpoints"] / f"{ds}_{m}_seed{s}.pt").write_bytes(b"ok")
                np.savez(dirs["logits"] / f"{ds}_{m}_seed{s}.npz", a=np.array([1.0]))

    n_runs = len(cfg["datasets"]) * len(cfg["models"]) * len(cfg["seeds"])
    n_dm = len(cfg["datasets"]) * len(cfg["models"])
    pd.DataFrame(
        [{"dataset": "breastmnist", "model": "resnet18", "seed": i, "best_epoch": 1, "test_auroc": 0.45, "test_accuracy": 0.5} for i in range(n_runs)]
    ).to_csv(dirs["tables"] / "training_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "dataset": "breastmnist",
                "model": "resnet18",
                "seed": i,
                "auroc": 0.45,
                "accuracy": 0.5,
                "ece_cal": 0.1,
                "adaptive_ece_cal": 0.1,
                "temperature": 10.0,
                "e_aurc": 0.1,
                "lac_010_coverage": 0.6,
                "lac_010_deferral_rate": 0.2,
            }
            for i in range(n_runs)
        ]
    ).to_csv(dirs["tables"] / "safety_metrics_per_run.csv", index=False)
    pd.DataFrame(
        [
            {
                "dataset": "breastmnist",
                "model": "resnet18",
                "n_cal_cp_mean": 95,
                "n_test_mean": 156,
                "lac_005_coverage_mean": 0.70,
                "lac_010_coverage_mean": 0.70,
                **{c: 0.70 if "coverage" in c else 0.5 for c in CORE_SAFETY_COLS if c not in ("lac_005_coverage_mean", "lac_010_coverage_mean")},
            }
            for _ in range(n_dm)
        ]
    ).to_csv(dirs["tables"] / "safety_metrics_aggregated.csv", index=False)
    pd.DataFrame([{**{c: 0.45 if c == "ens_auroc" else 0.5 for c in CORE_ENS_COLS}, "dataset": "breastmnist", "model": "resnet18"} for _ in range(n_dm)]).to_csv(
        dirs["tables"] / "ensemble_and_bootstrap_ci.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "dataset": "breastmnist",
                "model": "resnet18",
                "seed": i,
                "corruption": "clean" if c_idx == 0 else "gaussian_noise",
                "severity": c_idx,
                "accuracy": 0.9 if c_idx == 0 else 0.5,
                "auroc": 0.45,
                "ece_cal": 0.1,
                "adaptive_ece_cal": 0.1,
                "matched_cov_err_80": 0.1,
                "conformal_deferral_010": 0.2,
            }
            for i in range(n_runs)
            for c_idx in range(13)
        ]
    ).to_csv(dirs["tables"] / "corruption_per_run.csv", index=False)
    pd.DataFrame([{c: 0.5 for c in CORE_CORR_COLS} for _ in range(n_dm * 13)]).to_csv(
        dirs["tables"] / "corruption_aggregated.csv", index=False
    )
    pd.DataFrame(
        [{"accuracy": 0.8, "matched_cov_err_80": 0.1, "conformal_deferral_010": 0.2} for _ in range(n_dm * 13)]
    ).to_csv(dirs["tables"] / "corruption_ensemble.csv", index=False)
    np.savez(dirs["artifacts"] / "risk_coverage_curves.npz", x=np.array([1.0]))
    np.savez(dirs["artifacts"] / "qualitative_examples.npz", x=np.array([1.0]))
    for stem in ("fig1_reliability_diagrams", "fig2_risk_coverage_curves", "fig3_corruption_stress_test", "fig4_triage_case_grid"):
        (dirs["figures"] / f"{stem}.png").write_bytes(b"png")
        (dirs["figures"] / f"{stem}.pdf").write_bytes(b"pdf")
    (dirs["handoff"] / "CHAPTER_HANDOFF_REPORT.md").write_text("# Report\n", encoding="utf-8")
    (dirs["handoff"] / "requirements_freeze.txt").write_text("torch==2.7.0\n", encoding="utf-8")
    (dirs["handoff"] / "all_metrics.json").write_text(
        '{"environment":{"clinical_positive_class":{"breastmnist":0,"pneumoniamnist":1}},"x":NaN}',
        encoding="utf-8",
    )

    errors = verify_pipeline(cfg, dirs)
    assert any("Invalid strict JSON" in e for e in errors)

    warnings = check_sanity_warnings(cfg, dirs)
    assert any("best_epoch=1" in w for w in warnings)
    assert any("Temperature stuck" in w for w in warnings)
    assert any("AUROC <= 0.5" in w for w in warnings)
    assert any("Clean coverage" in w for w in warnings)
    assert any("Clean stress-test mismatch" in w for w in warnings)
