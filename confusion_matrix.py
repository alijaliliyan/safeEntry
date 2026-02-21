"""
Normalized Confusion Matrix (%) for Multiclass Semantic Segmentation

What this script does:
- Loads ground-truth and predicted segmentation masks (integer class IDs per pixel)
- Computes pixel-wise confusion matrix
- Normalizes by true class (row-wise) to percentages
- Optionally aggregates across multiple folds
- Saves a publication-ready figure (PNG) + the raw matrices (NPY/CSV)

You will later tailor:
- paths
- how you load masks (png, npy, etc.)
- class names and IDs
"""

import os
import glob
from typing import List, Tuple, Optional, Dict

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from PIL import Image
try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable



# ----------------------------
# 1) CONFIGURATION
# ----------------------------

# IMPORTANT: Update these to match your classes (IDs must match your masks)
CLASS_ID_TO_NAME: Dict[int, str] = {
    0: "Background",
    1: "Sheet",
    2: "Rectus",
    3: "Peritoneum",
}

COLOR2ID = {
    (0, 0, 0): 0,        # Background
    (51, 221, 255): 1,   # Sheet
    (250, 50, 83): 2,    # Rectus
    (102, 255, 102): 3,  # Peritoneum
}

# If you want a fixed order (recommended for paper figures)
CLASS_ORDER: List[int] = [0, 1, 2, 3]  # background, sheet, muscle, peritoneum

# Optional: ignore pixels with these IDs (e.g., 255 in some datasets means "void")
IGNORE_LABELS: Optional[List[int]] = None  # e.g., [255]


# ----------------------------
# 2) UTILITIES
# ----------------------------
import cv2


def load_mask_as_int(path: str) -> np.ndarray:
    """
    Load RGB mask and convert to class ID mask.
    """
    with Image.open(path) as img:
        img_np = np.array(img.convert("RGB"))

    h, w, _ = img_np.shape
    mask = np.zeros((h, w), dtype=np.uint8)

    for color, class_id in COLOR2ID.items():
        matches = np.all(img_np == color, axis=-1)
        mask[matches] = class_id

    return mask


def list_pairs(gt_dir: str, pred_dir: str, pattern: str = "*.png") -> List[Tuple[str, str]]:
    """
    Create pairs by matching filenames between gt_dir and pred_dir.
    Assumes same basename in both dirs.
    """
    gt_paths = sorted(glob.glob(os.path.join(gt_dir, pattern)))
    pairs = []
    for gt_path in tqdm(
        gt_paths,
        desc="Matching GT/Pred files",
        unit="file",
        dynamic_ncols=True
    ):
        base = os.path.basename(gt_path)
        pred_path = os.path.join(pred_dir, base)
        if os.path.exists(pred_path):
            pairs.append((gt_path, pred_path))
        else:
            print(f"[WARN] Missing prediction for: {base}")
    if not pairs:
        raise FileNotFoundError("No GT/pred pairs found. Check directories and pattern.")
    return pairs


def flatten_and_filter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    valid_class_ids: List[int],
    ignore_labels: Optional[List[int]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Flatten arrays and filter out ignore labels and any unexpected class IDs.
    """
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    yt = y_true.reshape(-1).astype(np.int64)
    yp = y_pred.reshape(-1).astype(np.int64)

    mask = np.ones_like(yt, dtype=bool)

    if ignore_labels:
        for ig in ignore_labels:
            mask &= (yt != ig)

    # Keep only pixels whose true label is in known classes
    mask &= np.isin(yt, valid_class_ids)

    # Keep only pixels whose predicted label is in known classes
    mask &= np.isin(yp, valid_class_ids)

    return yt[mask], yp[mask]


def compute_confusion_matrix_percent(
    y_true_all: np.ndarray,
    y_pred_all: np.ndarray,
    class_order: List[int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      cm_counts: raw confusion counts
      cm_percent: row-normalized confusion matrix (%)
    """
    cm_counts = confusion_matrix(
        y_true_all, y_pred_all, labels=class_order
    ).astype(np.float64)

    row_sums = cm_counts.sum(axis=1, keepdims=True)
    # Avoid division by zero for classes not present
    row_sums[row_sums == 0] = 1.0
    cm_percent = (cm_counts / row_sums) * 100.0

    return cm_counts, cm_percent


def normalize_confusion_matrix_counts(cm_counts: np.ndarray) -> np.ndarray:
    """
    Convert raw confusion counts to row-wise percentages.
    """
    cm_counts = cm_counts.astype(np.float64)
    row_sums = cm_counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return (cm_counts / row_sums) * 100.0


def plot_confusion_matrix_percent(
    cm_percent: np.ndarray,
    class_order: List[int],
    class_id_to_name: Dict[int, str],
    title: str = "Normalized Confusion Matrix (%)",
    figsize: Tuple[int, int] = (8, 6),
    save_path: Optional[str] = None,
    dpi: int = 300,
    annotate: bool = True
) -> None:
    """
    Plots a row-normalized confusion matrix (%).
    """
    labels = [class_id_to_name[c] for c in class_order]

    plt.figure(figsize=figsize)
    im = plt.imshow(cm_percent, interpolation="nearest")
    plt.title(title)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
    plt.yticks(np.arange(len(labels)), labels)

    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")

    if annotate:
        # Choose text color based on background intensity
        thresh = (cm_percent.max() + cm_percent.min()) / 2.0
        for i in range(cm_percent.shape[0]):
            for j in range(cm_percent.shape[1]):
                val = cm_percent[i, j]
                color = "white" if val > thresh else "black"
                plt.text(j, i, f"{val:.1f}", ha="center", va="center", color=color)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"[OK] Saved figure to: {save_path}")

    # plt.show()


def resize_pred_to_gt(pred_mask: np.ndarray, gt_mask: np.ndarray) -> np.ndarray:
    """
    Resize predicted class-ID mask to match GT size using nearest-neighbor interpolation.
    pred_mask: (Hp, Wp) int
    gt_mask:   (Hg, Wg) int
    """
    if pred_mask.shape[:2] == gt_mask.shape[:2]:
        return pred_mask

    hg, wg = gt_mask.shape[:2]
    # cv2 expects (width, height)
    return cv2.resize(pred_mask, (wg, hg), interpolation=cv2.INTER_NEAREST)

# ----------------------------
# 3) MAIN WORKFLOWS
# ----------------------------

def compute_cm_for_single_split(
    gt_dir: str,
    pred_dir: str,
    pattern: str = "*.png",
    class_order: List[int] = CLASS_ORDER,
    ignore_labels: Optional[List[int]] = IGNORE_LABELS
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute CM for a single split (e.g., one fold or one test set).
    """
    pairs = list_pairs(gt_dir, pred_dir, pattern=pattern)
    valid_ids = list(class_order)

    cm_counts = np.zeros((len(class_order), len(class_order)), dtype=np.float64)

    for gt_path, pred_path in tqdm(
        pairs,
        desc="Processing single split",
        unit="image",
        dynamic_ncols=True
    ):
        gt = load_mask_as_int(gt_path)
        pr = load_mask_as_int(pred_path)

        pr = resize_pred_to_gt(pr, gt)

        yt, yp = flatten_and_filter(
            gt, pr, valid_class_ids=valid_ids, ignore_labels=ignore_labels
        )

        cm_counts += confusion_matrix(yt, yp, labels=class_order)

    cm_percent = normalize_confusion_matrix_counts(cm_counts)

    return cm_counts, cm_percent


def compute_cm_across_folds(
    folds: List[Tuple[str, str]],
    pattern: str = "*.png",
    class_order: List[int] = CLASS_ORDER,
    ignore_labels: Optional[List[int]] = IGNORE_LABELS,
    mode: str = "global"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute CM across folds.

    folds: list of (gt_dir, pred_dir) per fold

    mode:
      - "global": concatenate all predictions across folds, then compute a single CM
      - "mean": compute per-fold cm_percent then average percentages (less common)
    """
    if mode not in {"global", "mean"}:
        raise ValueError("mode must be 'global' or 'mean'")

    if mode == "global":
        valid_ids = list(class_order)
        cm_counts = np.zeros((len(class_order), len(class_order)), dtype=np.float64)

        for fold_idx, (gt_dir, pred_dir) in enumerate(
            tqdm(folds, desc="Processing folds", unit="fold", dynamic_ncols=True)
        ):
            pairs = list_pairs(gt_dir, pred_dir, pattern=pattern)
            for gt_path, pred_path in tqdm(
                pairs,
                desc=f"Fold {fold_idx + 1}",
                unit="image",
                leave=False,
                dynamic_ncols=True
            ):
                gt = load_mask_as_int(gt_path)
                pr = load_mask_as_int(pred_path)
                
                pr = resize_pred_to_gt(pr, gt)
                if pr.shape != gt.shape:
                    print(f"[WARN] Still mismatched after resize: GT={gt.shape}, Pred={pr.shape}")

                yt, yp = flatten_and_filter(
                    gt, pr, valid_class_ids=valid_ids, ignore_labels=ignore_labels
                )
                cm_counts += confusion_matrix(yt, yp, labels=class_order)

        cm_percent = normalize_confusion_matrix_counts(cm_counts)
        return cm_counts, cm_percent

    # mode == "mean"
    cm_percent_list = []
    cm_counts_list = []

    for gt_dir, pred_dir in tqdm(
        folds,
        desc="Processing folds (mean mode)",
        unit="fold",
        dynamic_ncols=True
    ):
        cm_counts, cm_percent = compute_cm_for_single_split(
            gt_dir, pred_dir, pattern=pattern, class_order=class_order, ignore_labels=ignore_labels
        )
        cm_counts_list.append(cm_counts)
        cm_percent_list.append(cm_percent)

    # Mean of per-fold percentages
    cm_percent_mean = np.mean(np.stack(cm_percent_list, axis=0), axis=0)
    # Sum of counts (optional, useful for reference)
    cm_counts_sum = np.sum(np.stack(cm_counts_list, axis=0), axis=0)

    return cm_counts_sum, cm_percent_mean


def save_matrices(
    cm_counts: np.ndarray,
    cm_percent: np.ndarray,
    out_dir: str,
    prefix: str = "confusion_matrix"
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, f"{prefix}_counts.npy"), cm_counts)
    np.save(os.path.join(out_dir, f"{prefix}_percent.npy"), cm_percent)

    # Also save CSV for easy editing in Excel
    counts_csv = os.path.join(out_dir, f"{prefix}_counts.csv")
    percent_csv = os.path.join(out_dir, f"{prefix}_percent.csv")

    np.savetxt(counts_csv, cm_counts, delimiter=",", fmt="%.0f")
    np.savetxt(percent_csv, cm_percent, delimiter=",", fmt="%.6f")

    print(f"[OK] Saved matrices to: {out_dir}")


# ----------------------------
# 4) EXAMPLE USAGE
# ----------------------------

if __name__ == "__main__":
    """
    Example usage patterns.

    Option A: Single test split:
      cm_counts, cm_percent = compute_cm_for_single_split(gt_dir, pred_dir)

    Option B: 5-fold aggregation:
      folds = [
        ("path/to/fold1/gt", "path/to/fold1/pred"),
        ("path/to/fold2/gt", "path/to/fold2/pred"),
        ...
      ]
      cm_counts, cm_percent = compute_cm_across_folds(folds, mode="global")
    """

    # --- Choose one option below and fill the paths ---

    # OPTION A (single split)
    # gt_dir = "PATH/TO/GT"
    # pred_dir = "PATH/TO/PRED"
    # cm_counts, cm_percent = compute_cm_for_single_split(gt_dir, pred_dir, pattern="*.png")

    # OPTION B (across folds)
    folds = [
        ("/Users/alijaliliyan/Downloads/train_masks_copy", "/Users/alijaliliyan/Downloads/preds1"),
        ("/Users/alijaliliyan/Downloads/train_masks_copy", "/Users/alijaliliyan/Downloads/preds2"),
        ("/Users/alijaliliyan/Downloads/train_masks_copy", "/Users/alijaliliyan/Downloads/preds3"),
        ("/Users/alijaliliyan/Downloads/train_masks_copy", "/Users/alijaliliyan/Downloads/preds4"),
        ("/Users/alijaliliyan/Downloads/train_masks_copy", "/Users/alijaliliyan/Downloads/preds5"),
    ]
    cm_counts, cm_percent = compute_cm_across_folds(
        folds,
        pattern="*.png",
        mode="global"  # recommended
    )

    # Save matrices + figure
    out_dir = "/Users/alijaliliyan/Downloads/cm_output"
    save_matrices(cm_counts, cm_percent, out_dir=out_dir, prefix="cm")

    fig_path = os.path.join(out_dir, "Figure_confusion_matrix_percent.png")
    plot_confusion_matrix_percent(
        cm_percent=cm_percent,
        class_order=CLASS_ORDER,
        class_id_to_name=CLASS_ID_TO_NAME,
        title="Normalized Confusion Matrix (%)",
        figsize=(7.5, 6),
        save_path=fig_path,
        dpi=300,
        annotate=True
    )
