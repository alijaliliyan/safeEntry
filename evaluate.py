# evaluate.py
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config, num_classes
from model import build_model
from transforms import get_val_transforms
from datasets import SegDataset
from utils import create_or_read_splits

# K-fold support is optional; import if present
try:
    from utils import create_or_read_kfold_splits
except Exception:
    create_or_read_kfold_splits = None


def _load_split_ids(cfg: Config, split: str):
    """
    Returns the list of stems for the requested split.
    If k-fold is enabled in the config and the helper exists, uses the k-fold split.
    """
    if getattr(cfg, "use_kfold", False) and create_or_read_kfold_splits is not None:
        train_ids, val_ids, test_ids = create_or_read_kfold_splits(cfg)
    else:
        train_ids, val_ids, test_ids = create_or_read_splits(cfg)

    if split == "train":
        return train_ids
    if split == "val":
        return val_ids
    if split == "test":
        return test_ids
    raise ValueError("split must be one of: train, val, test")


@torch.no_grad()
def evaluate(
    split: str = "test",
    ckpt_path: str | None = None,
    exclude_background: bool = False,
    batch_size: int | None = None,
    fold_index: int | None = None,
):
    """
    Evaluate a trained checkpoint on a chosen split and print per-class + mean metrics.

    Args:
        split: "train" | "val" | "test"
        ckpt_path: path to checkpoint (.ckpt / .pth). Defaults to checkpoints/best.ckpt
        exclude_background: if True, averages exclude class 0
        batch_size: optional override for eval batch size
        fold_index: when using k-fold, override cfg.fold_index for this run
    """
    cfg = Config()

    # If k-fold is enabled, allow overriding which fold we evaluate.
    if getattr(cfg, "use_kfold", False) and fold_index is not None:
        cfg.fold_index = int(fold_index)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Dataset / loader
    ids = _load_split_ids(cfg, split)
    assert len(ids) > 0, f"No samples found in split={split}."
    ds = SegDataset(cfg, ids, transforms=get_val_transforms(cfg))
    bs = batch_size or max(1, cfg.batch_size // 2)
    loader = DataLoader(
        ds,
        batch_size=bs,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    # Model + checkpoint
    model = build_model(cfg).to(device)
    ckpt_path = ckpt_path or str(Path(cfg.checkpoints_dir) / "best.ckpt")
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model_state", ckpt)  # tolerate plain state_dict
    model.load_state_dict(state, strict=False)
    model.eval()

    # Metric accumulators
    if cfg.task == "binary":
        C = 2
        class_names = ["background", "foreground"]
    else:
        C = num_classes(cfg)
        class_names = cfg.class_names

    tp = np.zeros(C, dtype=np.int64)
    fp = np.zeros(C, dtype=np.int64)
    fn = np.zeros(C, dtype=np.int64)

    # Evaluation loop
    for images, targets, _ in tqdm(loader, desc=f"Eval[{split}]"):
        images = images.to(device)          # [B,3,H,W]
        targets = targets.to(device)        # [B,H,W]
        logits = model(images)              # [B,C,H,W] or [B,1,H,W] (binary)

        if cfg.task == "binary":
            preds = (torch.sigmoid(logits) > 0.5).long().squeeze(1)  # [B,H,W]
            classes_iter = [0, 1]
            valid = torch.ones_like(targets, dtype=torch.bool)
        else:
            preds = torch.argmax(logits, dim=1)                      # [B,H,W]
            classes_iter = list(range(C))
            valid = (targets != cfg.ignore_index)

        for c in classes_iter:
            if exclude_background and c == 0:
                continue
            pred_c = (preds == c) & valid
            targ_c = (targets == c) & valid
            tp[c] += (pred_c & targ_c).sum().item()
            fp[c] += (pred_c & (~targ_c)).sum().item()
            fn[c] += ((~pred_c) & targ_c).sum().item()

    # Compute metrics
    eps = 1e-7
    iou = (tp + eps) / (tp + fp + fn + eps)                 # [C]
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)        # [C]

    active_idxs = list(range(C))
    if exclude_background and 0 in active_idxs:
        active_idxs.remove(0)

    miou = float(np.mean(iou[active_idxs])) if active_idxs else float("nan")
    mdice = float(np.mean(dice[active_idxs])) if active_idxs else float("nan")

    # Pretty print
    print("\nPer-class metrics:")
    print(f"{'Class':<18} {'IoU':>8} {'Dice':>8}   (tp / fp / fn)")
    for c in range(C):
        flag = " (bg excluded)" if (exclude_background and c == 0) else ""
        print(f"{class_names[c]:<18} {iou[c]:8.4f} {dice[c]:8.4f}   ({tp[c]}/{fp[c]}/{fn[c]}){flag}")

    print("\nAverages" + (" (excluding background)" if exclude_background else "") + ":")
    print(f"mIoU : {miou:.4f}")
    print(f"mDice: {mdice:.4f}")

    return {
        "per_class_iou": iou,
        "per_class_dice": dice,
        "miou": miou,
        "mdice": mdice,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--ckpt", type=str, default=None, help="Path to checkpoint (.ckpt/.pth). Defaults to checkpoints/best.ckpt")
    ap.add_argument("--exclude_background", action="store_true", help="Exclude class 0 from mIoU/mDice averages")
    ap.add_argument("--batch_size", type=int, default=None, help="Eval batch size override")
    ap.add_argument("--fold_index", type=int, default=None, help="Override cfg.fold_index when use_kfold=True")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(
        split=args.split,
        ckpt_path=args.ckpt,
        exclude_background=args.exclude_background,
        batch_size=args.batch_size,
        fold_index=args.fold_index,
    )
