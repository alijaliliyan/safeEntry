# infer.py
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from tqdm import tqdm

from config import Config, num_classes
from model import build_model
from transforms import get_val_transforms
from utils import discover_ids


def _invert_palette(color2id):
    # returns list id->(r,g,b); fills missing with black
    if not color2id:
        return None
    max_id = max(color2id.values())
    id2color = [(0, 0, 0)] * (max_id + 1)
    for (r, g, b), cid in color2id.items():
        if cid < len(id2color):
            id2color[cid] = (r, g, b)
    return id2color


@torch.no_grad()
def infer(ckpt_path=None, split=None, in_dir=None, out_dir=None,
          colorize=False, overlay=False, alpha=0.5, limit=None):
    cfg = Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # figure out which images to run on (stems)
    if split is not None:
        # use stems from data/splits/<split>.txt
        from utils import create_or_read_splits
        try:
            from utils import create_or_read_kfold_splits
        except Exception:
            create_or_read_kfold_splits = None

        if getattr(cfg, "use_kfold", False) and create_or_read_kfold_splits is not None:
            train_ids, val_ids, test_ids = create_or_read_kfold_splits(cfg)
        else:
            train_ids, val_ids, test_ids = create_or_read_splits(cfg)
        stems = {"train": train_ids, "val": val_ids, "test": test_ids}[split]
    else:
        # discover from in_dir (images folder)
        if in_dir is None:
            in_dir = str(Path(cfg.data_dir) / cfg.images_dirname)
        stems = [Path(p).stem for p in sorted(Path(in_dir).glob(f"*{cfg.image_ext}"))]

    if limit is not None:
        stems = stems[:limit]
    assert len(stems) > 0, "No images found to run inference on."

    # output directory
    out_dir = Path(out_dir or (Path(cfg.outputs_dir) / "preds"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if colorize:
        (out_dir / "color").mkdir(parents=True, exist_ok=True)
    if overlay:
        (out_dir / "overlay").mkdir(parents=True, exist_ok=True)

    # model
    model = build_model(cfg).to(device)
    ckpt_path = ckpt_path or str(Path(cfg.checkpoints_dir) / "best.ckpt")
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state, strict=False)
    model.eval()

    # transforms and palette
    tfm = get_val_transforms(cfg)
    id2color = _invert_palette(cfg.color2id)

    # run
    img_root = Path(cfg.data_dir) / cfg.images_dirname
    mask_suffix = getattr(cfg, "mask_stem_suffix", "")
    for stem in tqdm(stems, desc="Infer"):
        img_path = img_root / f"{stem}{cfg.image_ext}"
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            # skip if image path is elsewhere (when using in_dir explicitly)
            img_bgr = cv2.imread(str(Path(in_dir) / f"{stem}{cfg.image_ext}"), cv2.IMREAD_COLOR)
            if img_bgr is None:
                print(f"Warning: cannot read image for stem {stem}, skipping.")
                continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        sample = tfm(image=img_rgb)
        image = sample["image"].unsqueeze(0).to(device)  # [1,3,H,W]

        logits = model(image)
        if cfg.task == "binary":
            pred = (torch.sigmoid(logits) > 0.5).long().squeeze(1)[0]  # [H,W]
        else:
            pred = torch.argmax(logits, dim=1)[0]                      # [H,W]
        pred_np = pred.detach().cpu().numpy().astype(np.uint8)

        # save class-id mask
        out_mask = out_dir / f"{stem}.png"
        cv2.imwrite(str(out_mask), pred_np)

        # save colorized mask (optional)
        if colorize and id2color is not None:
            color = np.zeros((*pred_np.shape, 3), dtype=np.uint8)
            for cid, (r, g, b) in enumerate(id2color):
                color[pred_np == cid] = (r, g, b)
            cv2.imwrite(str(out_dir / "color" / f"{stem}.png"), cv2.cvtColor(color, cv2.COLOR_RGB2BGR))

        # save overlay (optional)
        if overlay and id2color is not None:
            color = np.zeros((*pred_np.shape, 3), dtype=np.uint8)
            for cid, (r, g, b) in enumerate(id2color):
                color[pred_np == cid] = (r, g, b)
            color_bgr = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
            over = cv2.addWeighted(img_bgr, 1.0, color_bgr, float(alpha), 0.0)
            cv2.imwrite(str(out_dir / "overlay" / f"{stem}.jpg"), over)

    print(f"\nDone. Saved to: {out_dir.resolve()}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=None, help="Path to checkpoint (default: checkpoints/best.ckpt)")
    ap.add_argument("--split", type=str, default=None, choices=["train", "val", "test"], help="Evaluate only this split; otherwise discover from images folder")
    ap.add_argument("--in_dir", type=str, default=None, help="Images folder (used if --split is not set)")
    ap.add_argument("--out_dir", type=str, default=None, help="Output folder for predictions")
    ap.add_argument("--colorize", action="store_true", help="Also save colorized masks")
    ap.add_argument("--overlay", action="store_true", help="Also save overlay (image + color mask)")
    ap.add_argument("--alpha", type=float, default=0.5, help="Overlay opacity for the mask")
    ap.add_argument("--limit", type=int, default=None, help="Process only the first N images")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    infer(
        ckpt_path=args.ckpt,
        split=args.split,
        in_dir=args.in_dir,
        out_dir=args.out_dir,
        colorize=args.colorize,
        overlay=args.overlay,
        alpha=args.alpha,
        limit=args.limit,
    )
