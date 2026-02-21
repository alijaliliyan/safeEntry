# transforms.py
from typing import Tuple
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from config import Config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

def get_train_transforms(cfg: Config) -> A.Compose:
    H, W = cfg.img_size
    aug = [
        A.Resize(H, W, interpolation=cv2.INTER_LINEAR),
    ]
    if cfg.use_hflip:
        aug.append(A.HorizontalFlip(p=0.5))
    if cfg.use_vflip:
        aug.append(A.VerticalFlip(p=0.5))
    if cfg.use_scale_rotate:
        aug.append(A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.2, rotate_limit=15,
                                      border_mode=cv2.BORDER_REFLECT_101, p=0.5))
    if cfg.use_color:
        aug += [
            A.RandomBrightnessContrast(p=0.3),
            A.ColorJitter(p=0.2),
            A.GaussNoise(var_limit=(5.0, 25.0), p=0.2)
        ]
    if cfg.use_elastic:
        aug.append(A.ElasticTransform(alpha=20, sigma=5, alpha_affine=10, p=0.2))
    aug += [
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ]
    return A.Compose(aug)

def get_val_transforms(cfg: Config) -> A.Compose:
    H, W = cfg.img_size
    return A.Compose([
        A.Resize(H, W, interpolation=cv2.INTER_LINEAR),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

def get_test_transforms(cfg: Config) -> A.Compose:
    return get_val_transforms(cfg)
