# losses.py
from typing import Optional
import torch
import torch.nn.functional as F
from config import Config, num_classes

def soft_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    cfg: Config,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Binary: logits [B,1,H,W], targets [B,1,H,W] in {0,1}
    Multiclass: logits [B,C,H,W], targets [B,H,W] in {0..C-1}, ignore_index handled.
    """
    if cfg.task == "binary":
        probs = torch.sigmoid(logits)
        targets = targets.float()
        intersection = torch.sum(probs * targets, dim=(2,3))
        union = torch.sum(probs, dim=(2,3)) + torch.sum(targets, dim=(2,3))
        dice = (2 * intersection + eps) / (union + eps)
        return 1 - dice.mean()

    # MULTICLASS
    C = num_classes(cfg)
    probs = torch.softmax(logits, dim=1)

    # ignore mask: [B,H,W] -> [B,1,H,W] for broadcasting
    ignore_mask = (targets == cfg.ignore_index)
    targets = targets.clone()
    targets[ignore_mask] = 0  # temporary valid id

    one_hot = F.one_hot(targets.long(), num_classes=C).permute(0, 3, 1, 2).float()  # [B,C,H,W]

    # Zero-out ignored pixels in both tensors so they don't contribute
    ignore_mask4d = ignore_mask.unsqueeze(1)  # [B,1,H,W]
    probs = probs.masked_fill(ignore_mask4d, 0.0)
    one_hot = one_hot.masked_fill(ignore_mask4d, 0.0)

    dims = (0, 2, 3)
    intersection = torch.sum(probs * one_hot, dims)
    cardinality  = torch.sum(probs + one_hot, dims)
    dice = (2. * intersection + eps) / (cardinality + eps)
    return 1 - dice.mean()


def get_loss(cfg: Config):
    """
    Returns a callable criterion that combines CE/BCE with Dice.
    """
    if cfg.task == "binary":
        pos_weight = None
        if cfg.pos_weight is not None:
            pos_weight = torch.tensor([cfg.pos_weight], dtype=torch.float32)
        def criterion(logits, targets):
            # targets [B,H,W] -> [B,1,H,W]
            targets_bin = targets.float().unsqueeze(1)
            bce = F.binary_cross_entropy_with_logits(logits, targets_bin, pos_weight=pos_weight.to(logits.device) if pos_weight is not None else None)
            dice = soft_dice_loss(logits, targets_bin, cfg)
            return cfg.ce_weight * bce + cfg.dice_weight * dice
        return criterion

    # multiclass
    ignore_index = cfg.ignore_index
    def criterion(logits, targets):
        ce = F.cross_entropy(logits, targets.long(), ignore_index=ignore_index)
        dice = soft_dice_loss(logits, targets, cfg)
        return cfg.ce_weight * ce + cfg.dice_weight * dice
    return criterion
