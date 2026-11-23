"""Resumable multi-seed trainer and raw logit extractor for MedMNIST+ (224x224)."""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import utils before torch so CUBLAS_WORKSPACE_CONFIG is set prior to CUDA init.
from src.utils import (  # noqa: E402
    atomic_npz_save,
    atomic_torch_save,
    atomic_write_text,
    compute_run_config_hash,
    ensure_dirs,
    get_device,
    load_config,
    set_seed,
)
from src.data import get_dataloaders  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score  # noqa: E402
from tqdm import tqdm  # noqa: E402


def _compute_auroc(probs: np.ndarray, labels: np.ndarray, pos_class: int) -> float:
    num_classes = probs.shape[1]
    if len(np.unique(labels)) < 2:
        return float("nan")
    if num_classes == 2:
        y_bin = (labels == pos_class).astype(int)
        return float(roc_auc_score(y_bin, probs[:, pos_class]))
    return float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))


def _logits_to_probs64(logits: np.ndarray) -> np.ndarray:
    return torch.softmax(torch.from_numpy(np.asarray(logits, dtype=np.float64)), dim=1).numpy()


def _extract_pretrained_cfg(model: nn.Module) -> Dict[str, Any]:
    raw_cfg = getattr(model, "pretrained_cfg", None) or {}
    keys = ("architecture", "tag", "hf_hub_id", "url", "input_size", "mean", "std", "interpolation")
    out: Dict[str, Any] = {}
    for k in keys:
        if k in raw_cfg:
            val = raw_cfg[k]
            if isinstance(val, tuple):
                val = list(val)
            elif hasattr(val, "tolist"):
                val = val.tolist()
            out[k] = val
    return out


@torch.no_grad()
def extract_logits(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    amp_enabled = use_amp and (device.type == "cuda")

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            logits = model(x)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(y.squeeze(-1).numpy())

    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0).astype(np.int64)


def _evaluate_split(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool,
    pos_class: int,
) -> Dict[str, float]:
    logits, labels = extract_logits(model, loader, device, use_amp)
    probs = _logits_to_probs64(logits)
    preds = np.argmax(probs, axis=1)
    return {
        "auroc": _compute_auroc(probs, labels, pos_class),
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def train_single_run(
    dataset_name: str,
    model_name: str,
    seed: int,
    cfg: Dict[str, Any],
    dirs: Dict[str, Path],
    device: torch.device,
    overwrite: bool = False,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    ckpt_path = dirs["checkpoints"] / f"{dataset_name}_{model_name}_seed{seed}.pt"
    logit_path = dirs["logits"] / f"{dataset_name}_{model_name}_seed{seed}.npz"

    run_hash = compute_run_config_hash(dataset_name, model_name, seed, cfg, smoke_test=smoke_test)
    pos_class = int(cfg.get("clinical_positive_class", {}).get(dataset_name, 1))

    if not overwrite and ckpt_path.exists() and logit_path.exists():
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            with np.load(logit_path) as data:
                ckpt_completed = ckpt.get("completed") is True
                ckpt_hash = ckpt.get("config_hash")
                npz_hash = str(data["config_hash"].item()) if "config_hash" in data else None
                if ckpt_completed and ckpt_hash == run_hash and npz_hash == run_hash:
                    test_probs = _logits_to_probs64(data["test_logits"])
                    test_labels = data["test_labels"]
                    test_preds = np.argmax(test_probs, axis=1)
                    print(f"[Skip] {dataset_name} | {model_name} | seed={seed} (config_hash={run_hash}).")
                    return {
                        "dataset": dataset_name,
                        "model": model_name,
                        "seed": seed,
                        "best_epoch": int(ckpt.get("best_epoch", -1)),
                        "best_val_select_auroc": float(ckpt.get("best_val_auroc", float("nan"))),
                        "test_auroc": _compute_auroc(test_probs, test_labels, pos_class),
                        "test_accuracy": float(accuracy_score(test_labels, test_preds)),
                        "test_macro_f1": float(f1_score(test_labels, test_preds, average="macro", zero_division=0)),
                        "train_seconds": float(ckpt.get("train_seconds", 0.0)),
                        "n_train": int(ckpt.get("n_train", -1)),
                        "n_val_select": int(ckpt.get("n_val_select", -1)),
                        "config_hash": run_hash,
                        "resumed": True,
                    }
                print(
                    f"[Re-train] {dataset_name} | {model_name} | seed={seed}: "
                    f"incomplete or config hash mismatch (expected={run_hash}, ckpt={ckpt_hash}, npz={npz_hash})."
                )
        except Exception as exc:
            print(f"[Re-train] {dataset_name} | {model_name} | seed={seed}: unreadable existing artifacts ({exc}).")

    set_seed(seed)
    nw = 0 if smoke_test else int(cfg["training"]["num_workers"])
    loaders, num_classes, _ = get_dataloaders(dataset_name, cfg, normalize_test=True, num_workers=nw, seed=seed)
    n_train = len(loaders["train"].dataset)
    n_val_select = len(loaders["val_select"].dataset)
    use_amp = bool(cfg["training"]["use_amp"])
    grad_accum_steps = max(1, int(cfg["training"].get("grad_accum_steps", 1)))

    epochs = 1 if smoke_test else int(cfg["training"]["epochs"])
    lr = float(cfg["training"]["lr"])
    wd = float(cfg["training"]["weight_decay"])
    patience = int(cfg["training"]["patience"])

    model = timm.create_model(model_name, pretrained=True, num_classes=num_classes).to(device)
    pretrained_cfg = _extract_pretrained_cfg(model)
    criterion = nn.CrossEntropyLoss()  # Unweighted proper scoring rule
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    amp_enabled = use_amp and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_val_auroc = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(loaders["train"])
        pbar = tqdm(loaders["train"], desc=f"{dataset_name}/{model_name}/s{seed} Ep {epoch}/{epochs}", leave=False)
        for step_idx, (x, y) in enumerate(pbar):
            x = x.to(device, non_blocking=True)
            y = y.squeeze(-1).long().to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
                logits = model(x)
                loss = criterion(logits, y)

            scaled_loss = loss / grad_accum_steps
            scaler.scale(scaled_loss).backward()
            if ((step_idx + 1) % grad_accum_steps == 0) or ((step_idx + 1) == n_batches):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            bs = x.size(0)
            running_loss += float(loss.item()) * bs
            n_samples += bs
            pbar.set_postfix(loss=f"{running_loss / max(1, n_samples):.4f}")

        scheduler.step()
        val_metrics = _evaluate_split(model, loaders["val_select"], device, use_amp, pos_class)
        val_auroc = val_metrics["auroc"]
        if np.isnan(val_auroc):
            val_auroc = val_metrics["accuracy"]

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_epoch = epoch
            epochs_no_improve = 0
            atomic_torch_save(
                {
                    "model_state_dict": model.state_dict(),
                    "dataset": dataset_name,
                    "model_name": model_name,
                    "seed": seed,
                    "num_classes": num_classes,
                    "best_epoch": best_epoch,
                    "best_val_auroc": best_val_auroc,
                    "train_seconds": time.time() - t_start,
                    "n_train": n_train,
                    "n_val_select": n_val_select,
                    "config_hash": run_hash,
                    "pretrained_cfg": pretrained_cfg,
                    "completed": False,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[EarlyStop] {dataset_name} | {model_name} | seed={seed} at epoch {epoch} (best={best_epoch})")
                break

    train_seconds = time.time() - t_start
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    best_ckpt["train_seconds"] = train_seconds
    best_ckpt["completed"] = True
    atomic_torch_save(best_ckpt, ckpt_path)
    model.load_state_dict(best_ckpt["model_state_dict"])

    cal_ts_logits, cal_ts_labels = extract_logits(model, loaders["cal_ts"], device, use_amp)
    cal_cp_logits, cal_cp_labels = extract_logits(model, loaders["cal_cp"], device, use_amp)
    test_logits, test_labels = extract_logits(model, loaders["test"], device, use_amp)

    atomic_npz_save(
        logit_path,
        cal_ts_logits=cal_ts_logits,
        cal_ts_labels=cal_ts_labels,
        cal_cp_logits=cal_cp_logits,
        cal_cp_labels=cal_cp_labels,
        test_logits=test_logits,
        test_labels=test_labels,
        config_hash=np.array(run_hash),
    )

    test_probs = _logits_to_probs64(test_logits)
    test_preds = np.argmax(test_probs, axis=1)
    row = {
        "dataset": dataset_name,
        "model": model_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_select_auroc": best_val_auroc,
        "test_auroc": _compute_auroc(test_probs, test_labels, pos_class),
        "test_accuracy": float(accuracy_score(test_labels, test_preds)),
        "test_macro_f1": float(f1_score(test_labels, test_preds, average="macro", zero_division=0)),
        "train_seconds": round(train_seconds, 2),
        "n_train": n_train,
        "n_val_select": n_val_select,
        "config_hash": run_hash,
        "resumed": False,
    }
    print(
        f"[Done] {dataset_name} | {model_name} | seed={seed} | best_ep={best_epoch} | "
        f"test_AUROC={row['test_auroc']:.4f} | test_Acc={row['test_accuracy']:.4f} | {train_seconds:.1f}s"
    )

    del model, optimizer, scheduler, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MedMNIST+ safety benchmark models.")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dirs = ensure_dirs(cfg, smoke_test=args.smoke_test)
    set_seed(int(cfg["seeds"][0]))
    device = get_device(verify_cuda_kernel=True)

    if args.smoke_test:
        datasets = ["breastmnist"]
        models = ["resnet18"]
        seeds = [42]
    else:
        datasets = args.datasets or cfg["datasets"]
        models = args.models or cfg["models"]
        seeds = args.seeds or cfg["seeds"]

    rows: List[Dict[str, Any]] = []
    for ds in datasets:
        for m in models:
            for s in seeds:
                row = train_single_run(
                    ds, m, s, cfg, dirs, device, overwrite=args.overwrite, smoke_test=args.smoke_test
                )
                rows.append(row)

    summary_path = dirs["tables"] / "training_summary.csv"
    new_df = pd.DataFrame(rows)
    if summary_path.exists() and not args.overwrite and not args.smoke_test:
        old_df = pd.read_csv(summary_path)
        merged = pd.concat([old_df, new_df], ignore_index=True)
        merged = merged.drop_duplicates(subset=["dataset", "model", "seed"], keep="last")
        out_df = merged.sort_values(["dataset", "model", "seed"]).reset_index(drop=True)
    else:
        out_df = new_df.sort_values(["dataset", "model", "seed"]).reset_index(drop=True)
    atomic_write_text(summary_path, out_df.to_csv(index=False))
    print(f"[Saved] {summary_path}")


if __name__ == "__main__":
    main()
