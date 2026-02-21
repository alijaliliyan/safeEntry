# train.py
import os
from pathlib import Path
from typing import Dict
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW, Adam
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from config import Config, num_classes
from model import build_model
from datasets import SegDataset
from transforms import get_train_transforms, get_val_transforms
from losses import get_loss
from metrics import segmentation_metrics
from utils import (
    set_seed, ensure_dirs,
    create_or_read_splits, create_or_read_kfold_splits,
    AverageMeter, save_best_checkpoint, EarlyStopping
)



def make_optimizer(model, cfg: Config):
    if cfg.optimizer.lower() == "adamw":
        return AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    return Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

def make_scheduler(optimizer, cfg: Config):
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    return None

def train_one_epoch(model, loader, optimizer, scaler, criterion, cfg: Config, device) -> float:
    model.train()
    loss_meter = AverageMeter()

    pbar = tqdm(loader, desc="Train", leave=False)
    for images, masks, _ in pbar:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad(set_to_none=True)

        if cfg.mixed_precision:
            with autocast():
                logits = model(images)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            if cfg.grad_clip is not None and cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            if cfg.grad_clip is not None and cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

        bs = images.size(0)
        loss_meter.update(loss.item(), bs)
        pbar.set_postfix(loss=f"{loss_meter.avg:.4f}")

    return loss_meter.avg

@torch.no_grad()
def validate(model, loader, criterion, cfg: Config, device) -> Dict[str, float]:
    model.eval()
    loss_meter = AverageMeter()
    agg = {"miou_sum": 0.0, "mdice_sum": 0.0, "count": 0}

    for images, masks, _ in tqdm(loader, desc="Val", leave=False):
        images = images.to(device)
        masks = masks.to(device)
        logits = model(images)
        loss = criterion(logits, masks)
        loss_meter.update(loss.item(), images.size(0))

        m = segmentation_metrics(logits, masks, cfg)
        agg["miou_sum"] += m["miou"] * images.size(0)
        agg["mdice_sum"] += m["mdice"] * images.size(0)
        agg["count"] += images.size(0)

    metrics = {
        "val_loss": loss_meter.avg,
        "val_miou": agg["miou_sum"] / max(agg["count"], 1),
        "val_mdice": agg["mdice_sum"] / max(agg["count"], 1),
    }
    return metrics

def main():
    cfg = Config()
    set_seed(cfg.seed)
    ensure_dirs(cfg)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Splits
    if cfg.use_kfold:
        train_ids, val_ids, _ = create_or_read_kfold_splits(cfg)
    else:
        train_ids, val_ids, _ = create_or_read_splits(cfg)


    # Datasets / loaders
    train_ds = SegDataset(cfg, train_ids, transforms=get_train_transforms(cfg))
    val_ds   = SegDataset(cfg, val_ids,   transforms=get_val_transforms(cfg))

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=True, drop_last=False)
    val_loader   = DataLoader(val_ds, batch_size=max(1, cfg.batch_size//2), shuffle=False,
                              num_workers=cfg.num_workers, pin_memory=True, drop_last=False)

    # Model / loss / opt
    model = build_model(cfg).to(device)
    criterion = get_loss(cfg)
    optimizer = make_optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, cfg)
    scaler = GradScaler(enabled=cfg.mixed_precision)

    # Early stopping & best saving
    mode = "max" if cfg.monitor in ("miou", "mdice") else "min"
    early = EarlyStopping(patience=cfg.patience, mode=mode)
    best_metric = -float("inf") if mode == "max" else float("inf")
    best_name = Path(cfg.checkpoints_dir) / "best.ckpt"

    for epoch in range(1, cfg.epochs + 1):
        print(f"\nEpoch {epoch}/{cfg.epochs}")
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, criterion, cfg, device)
        val_metrics = validate(model, val_loader, criterion, cfg, device)

        # Scheduler step (epoch-wise)
        if scheduler is not None:
            scheduler.step()

        monitor_value = val_metrics["val_miou"] if cfg.monitor == "miou" else val_metrics["val_mdice"]
        improved = early.step(monitor_value)

        print(f"train_loss={train_loss:.4f}  val_loss={val_metrics['val_loss']:.4f}  "
              f"val_miou={val_metrics['val_miou']:.4f}  val_mdice={val_metrics['val_mdice']:.4f}  "
              f"{cfg.monitor}={'↑' if early.mode=='max' else '↓'} {monitor_value:.4f}  "
              f"best={early.best:.4f}")

        if improved:
            best_metric = monitor_value
            save_best_checkpoint(model, optimizer, epoch, best_metric, cfg, str(best_name))

        if early.should_stop:
            print(f"Early stopping triggered (patience={cfg.patience}).")
            break

    print(f"\nTraining complete. Best {cfg.monitor}: {early.best:.4f}")
    print(f"Best checkpoint saved to: {best_name}")

if __name__ == "__main__":
    main()

# 4) How to run folds
# Option B (fixed test + K-fold on the rest):
# In config.py: use_kfold=True, keep_test_fixed=True, set k_folds=5.
# For each fold: set fold_index=0,1,2,3,4 and run python train.py.
# Option A (pure K-fold, no test):
# use_kfold=True, keep_test_fixed=False, test_ratio ignored (test will be empty).
# If you need patient-wise CV (i.e., keep frames from the same patient together), you’d group by patient ID rather than random KFold. I can show a quick GroupKFold version if you share how patient IDs appear in filenames.
