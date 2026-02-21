# datasets.py
from pathlib import Path
from typing import List, Optional, Tuple, Dict
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from config import Config

def _rgb_palette_to_ids(mask_rgb: np.ndarray, color2id: Dict[Tuple[int,int,int], int]) -> np.ndarray:
    """Vectorized RGB->class id mapping using packed integers."""
    h, w, _ = mask_rgb.shape
    if not color2id:
        raise ValueError(
            "Mask has 3 channels (RGB) but no color2id mapping provided in config.color2id."
        )
    # pack RGB into 24-bit integers
    packed = (mask_rgb[..., 0].astype(np.int64) << 16) + (mask_rgb[..., 1].astype(np.int64) << 8) + mask_rgb[..., 2].astype(np.int64)
    key_to_id = { (r<<16)+(g<<8)+b: cid for (r,g,b), cid in color2id.items() }
    ids = np.full((h, w), fill_value=255, dtype=np.uint8)
    # Map each unique color present
    for val in np.unique(packed):
        cid = key_to_id.get(int(val), 255)
        ids[packed == val] = cid
    return ids

class SegDataset(Dataset):
    def __init__(
        self,
        cfg: Config,
        ids: List[str],
        transforms=None,
    ):
        self.cfg = cfg
        self.ids = ids
        self.transforms = transforms

        self.images_dir = Path(cfg.data_dir) / cfg.images_dirname
        self.masks_dir = Path(cfg.data_dir) / cfg.masks_dirname

    def __len__(self):
        return len(self.ids)

    def _read_image(self, img_path: Path) -> np.ndarray:
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def _read_mask(self, mask_path: Path) -> np.ndarray:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")

        # Handle 2D (class ids) or RGB palette masks
        if mask.ndim == 2:
            # already class ids (uint8)
            return mask.astype(np.uint8)
        elif mask.ndim == 3 and mask.shape[2] == 3:
            # RGB palette-coded
            return _rgb_palette_to_ids(mask, self.cfg.color2id)
        else:
            raise ValueError(f"Unsupported mask shape {mask.shape} for {mask_path}")

    def __getitem__(self, index):
        stem = self.ids[index]
        img_path = self.images_dir / f"{stem}{self.cfg.image_ext}"
        mask_path = self.masks_dir  / f"{stem}{self.cfg.mask_stem_suffix}{self.cfg.mask_ext}"

        image = self._read_image(img_path)
        mask = self._read_mask(mask_path)

        # Albumentations expects masks as HxW
        if self.transforms is not None:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]
        else:
            # HWC -> CHW float32 [0,1]
            image = torch.from_numpy(image.transpose(2,0,1)).float() / 255.0
            mask = torch.from_numpy(mask)

        return image, mask, stem
