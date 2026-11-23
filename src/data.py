"""Leakage-free MedMNIST+ (224x224) dataset splitting and DataLoader pipeline."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import ensure_dirs, load_config, resolve_path  # noqa: E402

import medmnist  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.model_selection import StratifiedShuffleSplit  # noqa: E402
from torch.utils.data import ConcatDataset, DataLoader, Dataset  # noqa: E402
from torchvision import transforms  # noqa: E402

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class TransformedSubset(Dataset):
    """Top-level picklable subset wrapper applying split-specific transforms on a shared dataset."""

    def __init__(
        self,
        dataset: Dataset,
        indices: Sequence[int] | np.ndarray,
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        self.dataset = dataset
        self.indices = [int(i) for i in indices]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[Any, Any]:
        img, target = self.dataset[self.indices[idx]]
        if self.transform is not None:
            img = self.transform(img)
        return img, target


def _build_transforms(
    image_size: int,
    augment: bool,
    normalize: bool,
    allow_hflip: bool = True,
) -> transforms.Compose:
    ops = []
    if augment:
        if allow_hflip:
            ops.append(transforms.RandomHorizontalFlip(p=0.5))
        ops.append(transforms.RandomRotation(degrees=10))
    ops.append(transforms.ToTensor())
    if normalize:
        ops.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return transforms.Compose(ops)


def _needs_download(data_dir: Path, dataset_name: str, image_size: int) -> bool:
    fname = f"{dataset_name}.npz" if int(image_size) == 28 else f"{dataset_name}_{int(image_size)}.npz"
    archive_path = data_dir / fname
    return not archive_path.exists() or archive_path.stat().st_size == 0


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _verify_positive_class(dataset_name: str, cfg: Dict[str, Any], info: Dict[str, Any]) -> None:
    pos_map = cfg.get("clinical_positive_class", {})
    if dataset_name not in pos_map:
        return
    pos_idx = str(pos_map[dataset_name])
    label_dict = info["label"]
    if pos_idx not in label_dict:
        raise ValueError(f"Positive class {pos_idx} missing from medmnist.INFO[{dataset_name}]['label']={label_dict}")
    desc = label_dict[pos_idx].lower()
    if dataset_name == "breastmnist" and "malignant" not in desc:
        raise AssertionError(f"Expected breastmnist class {pos_idx} to be malignant, got '{desc}'")
    if dataset_name == "pneumoniamnist" and "pneumonia" not in desc:
        raise AssertionError(f"Expected pneumoniamnist class {pos_idx} to be pneumonia, got '{desc}'")


def get_dataloaders(
    dataset_name: str,
    cfg: Dict[str, Any],
    normalize_test: bool = True,
    num_workers: int | None = None,
    download: bool | None = None,
    seed: int | None = None,
) -> Tuple[Dict[str, DataLoader], int, Dict[str, str]]:
    """
    Build leakage-free DataLoaders for MedMNIST+ (224x224):
      - breastmnist: pools official train+val (624) into 60/15/10/15 (train/val_select/cal_ts/cal_cp)
        using a single in-memory dataset wrapped with split-specific TransformedSubsets; official test (156) is untouched.
      - pneumoniamnist & bloodmnist: splits official train 85/15 into train/val_select;
        splits official val 35/65 into cal_ts/cal_cp; official test is untouched.
    """
    info = medmnist.INFO[dataset_name]
    _verify_positive_class(dataset_name, cfg, info)

    data_cls = getattr(medmnist, info["python_class"])
    data_dir = resolve_path(cfg["paths"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)

    image_size = int(cfg["image_size"])
    split_seed = int(cfg["split_seed"])
    train_bs = int(cfg["training"]["batch_size"])
    eval_bs = int(cfg["training"].get("eval_batch_size", 64))
    nw = int(cfg["training"]["num_workers"]) if num_workers is None else int(num_workers)
    pin_mem = torch.cuda.is_available()
    persist = nw > 0
    do_download = _needs_download(data_dir, dataset_name, image_size) if download is None else bool(download)
    allow_hflip = dataset_name not in set(cfg.get("disable_hflip_datasets", []))

    tf_aug = _build_transforms(image_size, augment=True, normalize=True, allow_hflip=allow_hflip)
    tf_eval = _build_transforms(image_size, augment=False, normalize=True)
    tf_test = _build_transforms(image_size, augment=False, normalize=normalize_test)

    if dataset_name == "breastmnist":
        tr_base = data_cls(
            split="train", transform=None, download=do_download, size=image_size, as_rgb=True, root=str(data_dir)
        )
        va_base = data_cls(
            split="val", transform=None, download=False, size=image_size, as_rgb=True, root=str(data_dir)
        )

        full_base = ConcatDataset([tr_base, va_base])
        labels = np.concatenate([tr_base.labels, va_base.labels], axis=0).squeeze()

        ratios = cfg["breastmnist_split"]
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=1.0 - float(ratios["train"]), random_state=split_seed)
        train_idx, rest_idx = next(sss1.split(np.zeros(len(labels)), labels))

        rest_labels = labels[rest_idx]
        val_frac_of_rest = float(ratios["val_select"]) / (1.0 - float(ratios["train"]))
        sss2 = StratifiedShuffleSplit(n_splits=1, train_size=val_frac_of_rest, random_state=split_seed)
        rel_val, rel_cal = next(sss2.split(np.zeros(len(rest_labels)), rest_labels))
        val_select_idx = rest_idx[rel_val]
        cal_idx = rest_idx[rel_cal]

        cal_labels = labels[cal_idx]
        ts_frac_of_cal = float(ratios["cal_ts"]) / (float(ratios["cal_ts"]) + float(ratios["cal_cp"]))
        sss3 = StratifiedShuffleSplit(n_splits=1, train_size=ts_frac_of_cal, random_state=split_seed)
        rel_ts, rel_cp = next(sss3.split(np.zeros(len(cal_labels)), cal_labels))
        cal_ts_idx = cal_idx[rel_ts]
        cal_cp_idx = cal_idx[rel_cp]

        train_ds = TransformedSubset(full_base, train_idx, transform=tf_aug)
        val_select_ds = TransformedSubset(full_base, val_select_idx, transform=tf_eval)
        cal_ts_ds = TransformedSubset(full_base, cal_ts_idx, transform=tf_eval)
        cal_cp_ds = TransformedSubset(full_base, cal_cp_idx, transform=tf_eval)
    else:
        tr_base = data_cls(
            split="train", transform=None, download=do_download, size=image_size, as_rgb=True, root=str(data_dir)
        )
        val_base = data_cls(
            split="val", transform=None, download=False, size=image_size, as_rgb=True, root=str(data_dir)
        )

        tr_labels = tr_base.labels.squeeze()
        sss_tr = StratifiedShuffleSplit(
            n_splits=1, test_size=float(cfg["val_select_ratio"]), random_state=split_seed
        )
        train_idx, val_select_idx = next(sss_tr.split(np.zeros(len(tr_labels)), tr_labels))

        val_labels = val_base.labels.squeeze()
        sss_cal = StratifiedShuffleSplit(
            n_splits=1, train_size=float(cfg["cal_ts_ratio"]), random_state=split_seed
        )
        cal_ts_idx, cal_cp_idx = next(sss_cal.split(np.zeros(len(val_labels)), val_labels))

        train_ds = TransformedSubset(tr_base, train_idx, transform=tf_aug)
        val_select_ds = TransformedSubset(tr_base, val_select_idx, transform=tf_eval)
        cal_ts_ds = TransformedSubset(val_base, cal_ts_idx, transform=tf_eval)
        cal_cp_ds = TransformedSubset(val_base, cal_cp_idx, transform=tf_eval)

    test_ds = data_cls(split="test", transform=tf_test, download=False, size=image_size, as_rgb=True, root=str(data_dir))

    drop_last_train = (len(train_ds) % train_bs) == 1
    train_gen = torch.Generator().manual_seed(int(seed)) if seed is not None else None
    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=train_bs,
            shuffle=True,
            drop_last=drop_last_train,
            num_workers=nw,
            pin_memory=pin_mem,
            persistent_workers=persist,
            worker_init_fn=_seed_worker if seed is not None else None,
            generator=train_gen,
        ),
        "val_select": DataLoader(
            val_select_ds,
            batch_size=eval_bs,
            shuffle=False,
            drop_last=False,
            num_workers=nw,
            pin_memory=pin_mem,
            persistent_workers=persist,
        ),
        "cal_ts": DataLoader(
            cal_ts_ds,
            batch_size=eval_bs,
            shuffle=False,
            drop_last=False,
            num_workers=nw,
            pin_memory=pin_mem,
            persistent_workers=persist,
        ),
        "cal_cp": DataLoader(
            cal_cp_ds,
            batch_size=eval_bs,
            shuffle=False,
            drop_last=False,
            num_workers=nw,
            pin_memory=pin_mem,
            persistent_workers=persist,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=eval_bs,
            shuffle=False,
            drop_last=False,
            num_workers=nw,
            pin_memory=pin_mem,
            persistent_workers=persist,
        ),
    }
    num_classes = len(info["label"])
    return loaders, num_classes, info["label"]


def get_test_dataloader(
    dataset_name: str,
    cfg: Dict[str, Any],
    normalize_test: bool = False,
    num_workers: int | None = None,
    download: bool | None = None,
) -> Tuple[DataLoader, int, Dict[str, str]]:
    """Build only the official test DataLoader (avoids loading train/val splits during stress tests)."""
    info = medmnist.INFO[dataset_name]
    _verify_positive_class(dataset_name, cfg, info)

    data_cls = getattr(medmnist, info["python_class"])
    data_dir = resolve_path(cfg["paths"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)

    image_size = int(cfg["image_size"])
    eval_bs = int(cfg["training"].get("eval_batch_size", 64))
    nw = int(cfg["training"]["num_workers"]) if num_workers is None else int(num_workers)
    pin_mem = torch.cuda.is_available()
    persist = nw > 0
    do_download = _needs_download(data_dir, dataset_name, image_size) if download is None else bool(download)

    tf_test = _build_transforms(image_size, augment=False, normalize=normalize_test)
    test_ds = data_cls(
        split="test", transform=tf_test, download=do_download, size=image_size, as_rgb=True, root=str(data_dir)
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_bs,
        shuffle=False,
        drop_last=False,
        num_workers=nw,
        pin_memory=pin_mem,
        persistent_workers=persist,
    )
    return test_loader, len(info["label"]), info["label"]


if __name__ == "__main__":
    cfg = load_config()
    ensure_dirs(cfg)
    for ds_name in cfg["datasets"]:
        loaders, n_cls, lbl_map = get_dataloaders(ds_name, cfg, num_workers=0, download=True)
        sizes = {k: len(v.dataset) for k, v in loaders.items()}
        x, y = next(iter(loaders["train"]))
        print(
            f"[DataCheck] {ds_name} | classes={n_cls} | labels={lbl_map} | "
            f"splits={sizes} | batch_x={tuple(x.shape)} {x.dtype} | batch_y={tuple(y.shape)} {y.dtype}"
        )
