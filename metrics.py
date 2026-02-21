# metrics.py
from typing import Dict, List
import torch
from config import Config, num_classes

@torch.no_grad()
def compute_predictions(logits: torch.Tensor, cfg: Config) -> torch.Tensor:
    if cfg.task == "binary":
        probs = torch.sigmoid(logits)
        return (probs > 0.5).long().squeeze(1)  # [B,H,W]
    else:
        return torch.argmax(logits, dim=1)      # [B,H,W]

@torch.no_grad()
def iou_dice_from_confusion(tp: torch.Tensor, fp: torch.Tensor, fn: torch.Tensor, eps: float = 1e-7):
    iou = (tp + eps) / (tp + fp + fn + eps)
    dice = (2*tp + eps) / (2*tp + fp + fn + eps)
    return iou, dice

@torch.no_grad()
def segmentation_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    cfg: Config
) -> Dict[str, float]:
    """
    Returns dict with miou, mdice, and per-class lists (if multiclass).
    """
    preds = compute_predictions(logits, cfg)
    valid = (targets != cfg.ignore_index) if cfg.task == "multiclass" else torch.ones_like(targets, dtype=torch.bool)

    if cfg.task == "binary":
        tp = ((preds == 1) & (targets == 1) & valid).sum().float()
        fp = ((preds == 1) & (targets == 0) & valid).sum().float()
        fn = ((preds == 0) & (targets == 1) & valid).sum().float()
        iou, dice = iou_dice_from_confusion(tp, fp, fn)
        return {"miou": iou.item(), "mdice": dice.item()}

    # multiclass
    C = num_classes(cfg)
    per_iou: List[float] = []
    per_dice: List[float] = []
    for c in range(C):
        tp = ((preds == c) & (targets == c) & valid).sum().float()
        fp = ((preds == c) & (targets != c) & valid).sum().float()
        fn = ((preds != c) & (targets == c) & valid).sum().float()
        iou, dice = iou_dice_from_confusion(tp, fp, fn)
        per_iou.append(iou.item())
        per_dice.append(dice.item())

    miou = sum(per_iou) / C
    mdice = sum(per_dice) / C
    return {"miou": miou, "mdice": mdice}
