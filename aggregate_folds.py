# aggregate_folds.py
import argparse
from pathlib import Path
import numpy as np

from evaluate import evaluate  # uses the patched version above
from config import Config

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints_dir", type=str, default="checkpoints",
                    help="Parent dir containing k{K}_fold{idx}/best.ckpt")
    ap.add_argument("--k_folds", type=int, default=5)
    ap.add_argument("--split", type=str, default="val", choices=["val", "test"])
    ap.add_argument("--exclude_background", action="store_true")
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--pattern", type=str, default="k{k}_fold{f}/best.ckpt",
                    help="Subpath pattern under checkpoints_dir")
    args = ap.parse_args()

    cfg = Config()
    C = len(cfg.class_names) if cfg.task == "multiclass" else 2

    per_fold_miou = []
    per_fold_mdice = []
    per_fold_iou = []   # list of arrays [C]
    per_fold_dice = []  # list of arrays [C]

    for f in range(args.k_folds):
        ckpt_rel = args.pattern.format(k=args.k_folds, f=f)
        ckpt = Path(args.checkpoints_dir) / ckpt_rel
        if not ckpt.exists():
            print(f"[WARN] Missing checkpoint for fold {f}: {ckpt}")
            continue

        print(f"\n---- Fold {f} ----")
        res = evaluate(
            split=args.split,
            ckpt_path=str(ckpt),
            exclude_background=args.exclude_background,
            batch_size=args.batch_size,
            fold_index=f,  # ensures correct val split per fold
        )
        per_fold_miou.append(res["miou"])
        per_fold_mdice.append(res["mdice"])
        per_fold_iou.append(res["per_class_iou"])
        per_fold_dice.append(res["per_class_dice"])

    if not per_fold_miou:
        print("No folds evaluated. Check paths and k_folds.")
        return

    # Convert to arrays
    miou = np.array(per_fold_miou)
    mdice = np.array(per_fold_mdice)
    iou = np.stack(per_fold_iou, axis=0)    # [F, C]
    dice = np.stack(per_fold_dice, axis=0)  # [F, C]

    # Means and stds
    miou_mean, miou_std = miou.mean(), miou.std(ddof=1)
    mdice_mean, mdice_std = mdice.mean(), mdice.std(ddof=1)

    print("\n===== Cross-fold summary =====")
    print(f"mIoU : {miou_mean:.4f} ± {miou_std:.4f}  (N={len(miou)})")
    print(f"mDice: {mdice_mean:.4f} ± {mdice_std:.4f}  (N={len(mdice)})")

    # Per-class
    names = (cfg.class_names if cfg.task == "multiclass" else ["background","foreground"])
    print("\nPer-class (mean ± SD across folds):")
    for c, name in enumerate(names):
        print(f"{name:<18} IoU: {iou[:,c].mean():.4f} ± {iou[:,c].std(ddof=1):.4f} | "
              f"Dice: {dice[:,c].mean():.4f} ± {dice[:,c].std(ddof=1):.4f}")

if __name__ == "__main__":
    main()