# utils.py
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from typing import List, Tuple
import json
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from config import Config
from sklearn.model_selection import KFold

def create_or_read_kfold_splits(cfg: Config) -> Tuple[List[str], List[str], List[str]]:
    """
    If keep_test_fixed:
      - First carve out a fixed test (test_ratio).
      - Run KFold over the remaining ids and materialize fold files.
    Else:
      - Run KFold over ALL ids; each fold's val is the held-out fold; test is empty.
    Returns the lists for the requested fold_index.
    """
    splits_dir = Path(cfg.data_dir) / cfg.splits_dirname
    splits_dir.mkdir(parents=True, exist_ok=True)

    # If files for this fold already exist, just read them
    fold_tag = f"k{cfg.k_folds}_fold{cfg.fold_index}"
    train_f = splits_dir / f"train_{fold_tag}.txt"
    val_f   = splits_dir / f"val_{fold_tag}.txt"
    test_f  = splits_dir / ("test_fixed.txt" if cfg.keep_test_fixed else f"test_{fold_tag}.txt")

    if train_f.exists() and val_f.exists() and test_f.exists():
        read = lambda p: [l.strip() for l in p.read_text().splitlines() if l.strip()]
        return read(train_f), read(val_f), read(test_f)

    # Build fresh
    ids = discover_ids(cfg)
    assert ids, "No (image, mask) pairs found."

    rng = np.random.RandomState(cfg.seed)
    ids = np.array(ids)

    if cfg.keep_test_fixed:
        # carve out fixed test once
        n = len(ids)
        n_test = int(round(n * cfg.test_ratio))
        perm = rng.permutation(n)
        test_ids = ids[perm[:n_test]]
        pool_ids = ids[perm[n_test:]]
    else:
        test_ids = np.array([], dtype=ids.dtype)
        pool_ids = ids

    # KFold over pool_ids
    kf = KFold(n_splits=cfg.k_folds, shuffle=True, random_state=cfg.seed)
    all_folds = list(kf.split(pool_ids))
    assert 0 <= cfg.fold_index < cfg.k_folds
    train_idx, val_idx = all_folds[cfg.fold_index]
    train_ids = pool_ids[train_idx]
    val_ids   = pool_ids[val_idx]

    # Persist files for reproducibility
    train_f.write_text("\n".join(train_ids))
    val_f.write_text("\n".join(val_ids))
    test_f.write_text("\n".join(test_ids))

    return train_ids.tolist(), val_ids.tolist(), test_ids.tolist()

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dirs(cfg: Config):
    Path(cfg.outputs_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.checkpoints_dir).mkdir(parents=True, exist_ok=True)
    splits_dir = Path(cfg.data_dir) / cfg.splits_dirname
    splits_dir.mkdir(parents=True, exist_ok=True)

def discover_ids(cfg: Config) -> List[str]:
    images_dir = Path(cfg.data_dir) / cfg.images_dirname
    masks_dir  = Path(cfg.data_dir) / cfg.masks_dirname
    ids = []
    for img_path in images_dir.glob(f"*{cfg.image_ext}"):
        stem = img_path.stem
        mask_path = masks_dir / f"{stem}{cfg.mask_stem_suffix}{cfg.mask_ext}"
        if mask_path.exists():
            ids.append(stem)
    ids.sort()
    return ids


def create_or_read_splits(cfg: Config) -> Tuple[List[str], List[str], List[str]]:
    splits_dir = Path(cfg.data_dir) / cfg.splits_dirname
    train_f = splits_dir / "train.txt"
    val_f   = splits_dir / "val.txt"
    test_f  = splits_dir / "test.txt"

    if train_f.exists() and val_f.exists() and test_f.exists():
        read = lambda p: [l.strip() for l in p.read_text().splitlines() if l.strip()]
        return read(train_f), read(val_f), read(test_f)

    ids = discover_ids(cfg)
    assert len(ids) > 0, "No (image, mask) pairs found."

    rng = random.Random(cfg.seed)
    rng.shuffle(ids)

    n = len(ids)
    n_train = int(n * cfg.train_ratio)
    n_val = int(n * cfg.val_ratio)
    train_ids = ids[:n_train]
    val_ids = ids[n_train:n_train+n_val]
    test_ids = ids[n_train+n_val:]

    train_f.write_text("\n".join(train_ids))
    val_f.write_text("\n".join(val_ids))
    test_f.write_text("\n".join(test_ids))
    return train_ids, val_ids, test_ids

class AverageMeter:
    def __init__(self):
        self.reset()
    def reset(self):
        self.sum = 0.0
        self.count = 0
    def update(self, value: float, n: int = 1):
        self.sum += float(value) * n
        self.count += n
    @property
    def avg(self):
        return self.sum / max(self.count, 1)

def save_checkpoint(state: dict, path: str):
    torch.save(state, path)

def save_best_checkpoint(model, optimizer, epoch, best_metric, cfg: Config, path: str):
    payload = {
        "epoch": epoch,
        "best_metric": best_metric,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "cfg": asdict(cfg),
    }
    save_checkpoint(payload, path)

class EarlyStopping:
    def __init__(self, patience: int, mode: str = "max"):
        self.patience = patience
        self.mode = mode
        self.best = None
        self.num_bad = 0
        self.should_stop = False

    def step(self, value: float):
        if self.best is None:
            self.best = value
            return True
        improved = (value > self.best) if self.mode == "max" else (value < self.best)
        if improved:
            self.best = value
            self.num_bad = 0
            return True
        else:
            self.num_bad += 1
            if self.num_bad >= self.patience:
                self.should_stop = True
            return False
