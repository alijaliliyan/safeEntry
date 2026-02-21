# config.py
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional

@dataclass
class Config:
    # ---------- Paths ----------
    data_dir: str = "/content/drive/MyDrive/U_Net"
    images_dirname: str = "train_images"
    masks_dirname: str = "train_masks"
    splits_dirname: str = "deeplabv3plus_splits"
    outputs_dir: str = "deeplabv3plus_outputs"
    checkpoints_dir: str = "/content/drive/MyDrive/U_Net/deeplabv3plus_checkpoints"

    image_ext: str = ".jpg"
    mask_ext: str = ".png"
    mask_stem_suffix: str = "_mask"

    # ---------- Data ----------
    img_size: Tuple[int, int] = (512, 512)
    task: str = "multiclass"   # <- your task
    class_names: List[str] = field(default_factory=lambda: [
        "background", "sheet", "rectus", "peritoneum"
    ])
    ignore_index: int = 255

    # Your palette → ids (from your message)
    color2id: Dict[Tuple[int, int, int], int] = field(default_factory=lambda: {
        (0, 0, 0): 0,        # Background
        (51, 221, 255): 1,   # sheet
        (250, 50, 83): 2,    # Rectus
        (102, 255, 102): 3,  # Peritoneum
    })

    # ---------- Splits ----------
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1

    seed: int = 42
    num_workers: int = 4

    # ---------- Model ----------
    architecture: str = "DeepLabV3Plus"
    encoder_name: str = "resnet50"        # try 'timm-efficientnet-b3' later
    encoder_weights: Optional[str] = "imagenet"

    # ---------- Train ----------
    epochs: int = 10
    batch_size: int = 4
    lr: float = 3e-4
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    warmup_epochs: int = 0
    mixed_precision: bool = True
    grad_clip: float = 1.0
    patience: int = 10
    monitor: str = "miou"                 # track mIoU on val

    # ---------- Loss ----------
    dice_weight: float = 1.0
    ce_weight: float = 1.0
    pos_weight: Optional[float] = None    # (unused in multiclass)

    # ---------- Augment toggles (used by transforms.py) ----------
    use_hflip: bool = True
    use_vflip: bool = False
    use_scale_rotate: bool = True
    use_color: bool = True
    use_elastic: bool = False

    # K-fold settings
    use_kfold: bool = False
    k_folds: int = 5
    fold_index: int = 0          # which fold to run (0..k_folds-1)
    keep_test_fixed: bool = True # Option B; set False for Option A

def num_classes(cfg: Config) -> int:
    return 1 if cfg.task == "binary" else len(cfg.class_names)



# 4) How to run folds
# Option B (fixed test + K-fold on the rest):
# In config.py: use_kfold=True, keep_test_fixed=True, set k_folds=5.
# For each fold: set fold_index=0,1,2,3,4 and run python train.py.
# Option A (pure K-fold, no test):
# use_kfold=True, keep_test_fixed=False, test_ratio ignored (test will be empty).
# If you need patient-wise CV (i.e., keep frames from the same patient together), you’d group by patient ID rather than random KFold. I can show a quick GroupKFold version if you share how patient IDs appear in filenames.
