"""Shared utilities for seeding, config hashing, atomic I/O, backbone selection, and CUDA checks."""

from __future__ import annotations

import hashlib
import json
import os

# Must be set before importing torch / initializing CUDA for cuBLAS determinism.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import random  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def set_seed(seed: int) -> None:
    """Set best-effort deterministic seeds across Python, NumPy, and PyTorch.

    Note: ``warn_only=True`` permits non-deterministic fallback kernels on GPU,
    so this does not guarantee bit-for-bit reproducibility across all CUDA ops.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_config(path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Load YAML configuration relative to project root if not absolute."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to project root."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_dirs(cfg: Dict[str, Any], smoke_test: bool = False) -> Dict[str, Path]:
    """Create and return all configured output directories under results/."""
    paths_cfg = cfg["paths"]
    out: Dict[str, Path] = {}
    if smoke_test:
        smoke_root = resolve_path(paths_cfg["smoke_test_dir"])
        for sub in ("checkpoints", "logits", "tables"):
            d = smoke_root / sub
            d.mkdir(parents=True, exist_ok=True)
            out[sub] = d
        out["data_dir"] = resolve_path(paths_cfg["data_dir"])
        out["data_dir"].mkdir(parents=True, exist_ok=True)
        return out

    mapping = {
        "data_dir": paths_cfg["data_dir"],
        "checkpoints": paths_cfg["checkpoints_dir"],
        "logits": paths_cfg["logits_dir"],
        "tables": paths_cfg["tables_dir"],
        "artifacts": paths_cfg["artifacts_dir"],
        "figures": paths_cfg["figures_dir"],
        "handoff": paths_cfg["handoff_dir"],
    }
    for k, v in mapping.items():
        d = resolve_path(v)
        d.mkdir(parents=True, exist_ok=True)
        out[k] = d
    return out


def compute_run_config_hash(
    dataset_name: str,
    model_name: str,
    seed: int,
    cfg: Dict[str, Any],
    smoke_test: bool = False,
) -> str:
    """Compute a deterministic hash of all training/data settings affecting a run's outputs."""
    payload = {
        "dataset": dataset_name,
        "model": model_name,
        "seed": int(seed),
        "image_size": int(cfg["image_size"]),
        "split_seed": int(cfg["split_seed"]),
        "val_select_ratio": float(cfg["val_select_ratio"]),
        "cal_ts_ratio": float(cfg["cal_ts_ratio"]),
        "breastmnist_split": cfg.get("breastmnist_split") if dataset_name == "breastmnist" else None,
        "clinical_positive_class": cfg.get("clinical_positive_class", {}).get(dataset_name),
        "disable_hflip": dataset_name in set(cfg.get("disable_hflip_datasets", [])),
        "epochs": 1 if smoke_test else int(cfg["training"]["epochs"]),
        "batch_size": int(cfg["training"]["batch_size"]),
        "grad_accum_steps": int(cfg["training"].get("grad_accum_steps", 1)),
        "lr": float(cfg["training"]["lr"]),
        "weight_decay": float(cfg["training"]["weight_decay"]),
        "patience": int(cfg["training"]["patience"]),
        "use_amp": bool(cfg["training"]["use_amp"]),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def atomic_torch_save(obj: Any, path: Path) -> None:
    """Atomically write a PyTorch checkpoint via a same-directory temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_npz_save(path: Path, **arrays: Any) -> None:
    """Atomically write a NumPy .npz archive using an open file handle and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write a UTF-8 text file via a same-directory temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def select_backbone(dataset_name: str, cfg: Dict[str, Any], tables_dir: Path) -> str:
    """Select backbone using config override or highest mean validation AUROC in training_summary.csv."""
    fixed = cfg.get("selected_backbones", {}).get(dataset_name)
    if fixed is not None and fixed in cfg["models"]:
        return str(fixed)

    summary_path = tables_dir / "training_summary.csv"
    df = pd.read_csv(summary_path)
    sub = df[(df["dataset"] == dataset_name) & (df["model"].isin(cfg["models"]))]
    if sub.empty:
        raise ValueError(f"No rows for dataset '{dataset_name}' in {summary_path}")

    best_model: str | None = None
    best_score = -float("inf")
    for model_name in cfg["models"]:
        m_vals = sub.loc[sub["model"] == model_name, "best_val_select_auroc"].dropna()
        if m_vals.empty:
            continue
        score = float(m_vals.mean())
        if best_model is None or score > best_score:
            best_score = score
            best_model = str(model_name)

    if best_model is None:
        raise ValueError(f"No valid best_val_select_auroc values for dataset '{dataset_name}' in {summary_path}")
    return best_model


def get_git_metadata() -> Dict[str, Any]:
    """Return current git commit SHA and dirty flag if inside a git repository."""
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if rev.returncode != 0:
            return {"git_commit": None, "git_dirty": None}
        commit = rev.stdout.strip() or None
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
        return {"git_commit": commit, "git_dirty": dirty}
    except OSError:
        return {"git_commit": None, "git_dirty": None}


def get_device(verify_cuda_kernel: bool = False) -> torch.device:
    """Return CUDA device if available, else CPU, and log environment details."""
    import medmnist
    import timm

    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        arch_list = torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else []
        print(
            f"[Device] CUDA: {gpu_name} | PyTorch {torch.__version__} | "
            f"CUDA {torch.version.cuda} | timm {timm.__version__} | medmnist {medmnist.__version__}"
        )
        print(f"[Device] Supported CUDA arches: {arch_list}")
        if verify_cuda_kernel:
            a = torch.randn(32, 32, device=device)
            b = torch.randn(32, 32, device=device)
            _ = (a @ b).sum().item()
            print("[Device] CUDA matmul kernel check: OK")
    else:
        device = torch.device("cpu")
        print(
            f"[Device] CPU | PyTorch {torch.__version__} | "
            f"timm {timm.__version__} | medmnist {medmnist.__version__}"
        )
    return device
