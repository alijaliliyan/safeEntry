# model.py
from typing import Optional
import torch
import segmentation_models_pytorch as smp
from config import Config, num_classes

def build_model(cfg: Config) -> torch.nn.Module:
    classes = num_classes(cfg)
    model = smp.DeepLabV3Plus(
        encoder_name=cfg.encoder_name,
        encoder_weights=cfg.encoder_weights,
        in_channels=3,
        classes=classes,    # 1 for binary (with sigmoid), C for multiclass (with softmax)
    )
    return model

def freeze_encoder(model: torch.nn.Module, freeze_bn: bool = True) -> None:
    if hasattr(model, "encoder"):
        for p in model.encoder.parameters():
            p.requires_grad = False
        if freeze_bn:
            for m in model.encoder.modules():
                if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.SyncBatchNorm)):
                    m.eval()
                    for p in m.parameters():
                        p.requires_grad = False
