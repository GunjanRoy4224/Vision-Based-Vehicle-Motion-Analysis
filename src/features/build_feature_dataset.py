"""
build_feature_dataset.py
========================
Purpose:
    For every consecutive frame pair (frame_i, frame_i+1) in every
    annotated video, compute basic optical flow features and attach
    the ground-truth label for frame_i.

    Output is feature_dataset.csv — the single file that all
    subsequent ML phases (feature selection, model training) will use.

Feature set (Phase 3 — basic):
    mean_dx         Mean horizontal flow displacement across all pixels
    mean_dy         Mean vertical flow displacement across all pixels
    mean_magnitude  Mean per-pixel flow magnitude
    std_magnitude   Std deviation of per-pixel flow magnitude

    These 4 features are sufficient to train a first model.
    Phase 4 will add histogram, divergence, and spatial features.

Label assignment rule:
    The label for frame pair (i, i+1) is the label of frame i.
    Rationale: the flow describes what happened AT frame i.

Usage:
    # First, expand annotations to frame level:
    python src/annotation/image_annotations.py

    # Then build the feature dataset:
    python src/features/build_feature_dataset.py

Output:
    data/final/feature_dataset.csv

Schema:
    video_id       str   e.g. '0000'
    frame          int   index of the earlier frame in the pair (frame i)
    mean_dx        float mean horizontal flow
    mean_dy        float mean vertical flow
    mean_magnitude float mean flow magnitude
    std_magnitude  float std of flow magnitude
    label          str   one of AHEAD / HALTED / BACKWARDS / SHARP_LEFT / SHARP_RIGHT

Dependencies:
    pip install opencv-python numpy pandas tqdm
"""

import sys
import csv
import time
import numpy as np
import cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.dataset_loader import (
    RAW_DATA_DIR,
    FINAL_DIR,
    get_frame_paths,
)
from src.optical_flow.farneback import (
    compute_flow_from_bgr,
    get_flow_components,
)
from src.annotation.image_annotations import (
    load_frame_labels,
    get_annotated_video_ids,
)


# ─────────────────────────────────────────────
# OUTPUT CONFIGURATION
# ─────────────────────────────────────────────

FEATURE_DATASET_FILE = FINAL_DIR / "feature_dataset.csv"

FEATURE_COLUMNS = [
    "video_id",
    "frame",
    "mean_dx",
    "mean_dy",
    "mean_magnitude",
    "std_magnitude",
    "label",
]


# ─────────────────────────────────────────────
# FEATURE EXTRACTION — ONE FRAME PAIR
# ─────────────────────────────────────────────

def extract_basic_features(flow: np.ndarray) -> dict:
    """
    Extract the 4 basic motion features from one optical flow array.

    These features are computed over ALL pixels in the flow field.

    Physical interpretation:
        mean_dx
            Average horizontal pixel displacement.
            Positive → scene moves right (vehicle turning left).
            Negative → scene moves left  (vehicle turning right).
            Near zero for AHEAD/HALTED/BACKWARDS.

        mean_dy
            Average vertical pixel displacement.
            Positive → scene moves down  (vehicle moving AHEAD —
                        far objects expand downward in a forward-facing camera).
            Negative → scene moves up    (vehicle REVERSING).
            Near zero for HALTED.

        mean_magnitude
            Average speed of pixel motion.
            High   → vehicle moving fast.
            Near 0 → vehicle HALTED.
            Cannot distinguish AHEAD from BACKWARDS alone —
            need mean_dy sign for that.

        std_magnitude
            Spread of motion speeds across the frame.
            High std → heterogeneous motion (e.g. turning — near objects
                        move faster than far ones, creating large variance).
            Low std  → uniform motion (clean AHEAD or HALTED).

    Args:
        flow: np.ndarray (H, W, 2), float32 — output of compute_flow_from_bgr

    Returns:
        dict with keys: mean_dx, mean_dy, mean_magnitude, std_magnitude
        All values are Python floats, rounded to 6 decimal places.
    """
    dx, dy, magnitude, _ = get_flow_components(flow)

    return {
        "mean_dx":        round(float(dx.mean()),        6),
        "mean_dy":        round(float(dy.mean()),        6),
        "mean_magnitude": round(float(magnitude.mean()), 6),
        "std_magnitude":  round(float(magnitude.std()),  6),
    }


# ─────────────────────────────────────────────
# PROCESS ONE VIDEO
# ─────────────────────────────────────────────

def process_video(video_id: str,
                  label_lookup: dict,
                  verbose: bool = True) -> list[dict]:
    """
    Compute optical flow features for every consecutive frame pair
    in one video, and attach the ground-truth label.

    Frame pairs and labels:
        Pair (frame 0, frame 1) → label of frame 0
        Pair (frame 1, frame 2) → label of frame 1
        ...
        Pair (frame N-2, frame N-1) → label of frame N-2

    The last frame (N-1) is never the "earlier" frame in a pair,
    so it produces no feature row. This is expected.

    Unlabeled frames:
        If frame i has no label in label_lookup, it is SKIPPED silently.
        This handles gaps in annotation (unannotated segments).

    Args:
        video_id     : e.g. '0000'
        label_lookup : dict from load_frame_labels(), keyed (video_id, frame_int)
        verbose      : print progress to console

    Returns:
        List of feature row dicts (one per labeled frame pair)
    """
    video_dir   = RAW_DATA_DIR / video_id
    frame_paths = get_frame_paths(video_dir)
    n_frames    = len(frame_paths)

    if n_frames < 2:
        if verbose:
            print(f"  [{video_id}] Skipped — fewer than 2 frames.")
        return []

    rows          = []
    skipped_label = 0
    skipped_read  = 0
    t_start       = time.time()

    # Load first frame outside the loop to avoid redundant disk reads
    prev_bgr = cv2.imread(str(frame_paths[0]))
    if prev_bgr is None:
        if verbose:
            print(f"  [{video_id}] ERROR — Cannot read frame 0.")
        return []

    for i in range(1, n_frames):
        curr_bgr = cv2.imread(str(frame_paths[i]))
        if curr_bgr is None:
            skipped_read += 1
            prev_bgr = None   # break the chain — next pair also invalid
            continue

        if prev_bgr is None:
            # Previous frame was unreadable — skip this pair too
            prev_bgr = curr_bgr
            continue

        # Check if frame i-1 (the "earlier" frame) has a label
        frame_idx = i - 1
        label_key = (video_id, frame_idx)

        if label_key not in label_lookup:
            skipped_label += 1
            prev_bgr = curr_bgr
            continue

        label = label_lookup[label_key]

        # Compute optical flow: prev → curr
        flow     = compute_flow_from_bgr(prev_bgr, curr_bgr)
        features = extract_basic_features(flow)

        rows.append({
            "video_id":       video_id,
            "frame":          frame_idx,
            **features,
            "label":          label,
        })

        prev_bgr = curr_bgr

        # Progress indicator every 100 frames
        if verbose and i % 100 == 0:
            elapsed = time.time() - t_start
            fps_est = i / elapsed if elapsed > 0 else 0
            print(f"  [{video_id}]  {i:>4}/{n_frames-1}  "
                  f"({fps_est:.1f} frame-pairs/sec)")

    elapsed = time.time() - t_start
    if verbose:
        print(f"  [{video_id}]  Done — {len(rows)} rows  |  "
              f"skipped_label={skipped_label}  "
              f"skipped_read={skipped_read}  "
              f"({elapsed:.1f}s)")

    return rows


# ─────────────────────────────────────────────
# SAVE / LOAD FEATURE DATASET
# ─────────────────────────────────────────────

def save_feature_dataset(rows: list[dict]) -> None:
    """
    Write all feature rows to FEATURE_DATASET_FILE as CSV.

    Args:
        rows: List of feature dicts (output of process_video calls)
    """
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    with open(FEATURE_DATASET_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FEATURE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n  Saved {len(rows)} rows → {FEATURE_DATASET_FILE}")


def load_feature_dataset() -> "pd.DataFrame":
    """
    Load feature_dataset.csv as a pandas DataFrame.
    Convenience function for notebooks and model training scripts.

    Returns:
        pd.DataFrame with columns matching FEATURE_COLUMNS
    """
    import pandas as pd
    if not FEATURE_DATASET_FILE.exists():
        raise FileNotFoundError(
            f"feature_dataset.csv not found at {FEATURE_DATASET_FILE}\n"
            "Run: python src/features/build_feature_dataset.py"
        )
    df = pd.read_csv(FEATURE_DATASET_FILE)
    df["frame"] = df["frame"].astype(int)
    return df


# ─────────────────────────────────────────────
# DATASET SUMMARY
# ─────────────────────────────────────────────

def print_dataset_summary(rows: list[dict]) -> None:
    """
    Print class distribution and basic statistics of the built dataset.
    """
    from collections import Counter
    import numpy as np

    if not rows:
        print("  WARNING: Dataset is empty.")
        return

    labels     = [r["label"]          for r in rows]
    magnitudes = [r["mean_magnitude"]  for r in rows]
    label_counts = Counter(labels)

    print("\n" + "=" * 60)
    print("  FEATURE DATASET SUMMARY")
    print("=" * 60)
    print(f"  Total rows (frame pairs) : {len(rows)}")
    print(f"  Videos processed         : "
          f"{len(set(r['video_id'] for r in rows))}")
    print()
    print("  Class distribution:")

    total = len(rows)
    for state in ["AHEAD", "HALTED", "BACKWARDS", "SHARP_LEFT", "SHARP_RIGHT"]:
        count = label_counts.get(state, 0)
        pct   = 100 * count / total if total > 0 else 0
        bar   = "█" * min(35, count // 5)
        warn  = "  ⚠" if count < 100 else ""
        print(f"  {state:<15} {count:>5} ({pct:4.1f}%)  {bar}{warn}")

    print()
    print("  Feature value ranges:")
    for feat in ["mean_dx", "mean_dy", "mean_magnitude", "std_magnitude"]:
        vals = np.array([r[feat] for r in rows])
        print(f"  {feat:<20} min={vals.min():>8.4f}  "
              f"max={vals.max():>8.4f}  "
              f"mean={vals.mean():>8.4f}")
    print("=" * 60 + "\n")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\nbuild_feature_dataset.py — Phase 3 Feature Builder")
    print(f"  Output : {FEATURE_DATASET_FILE}\n")

    # ── Step 1: Load frame-level labels ──────────────────────────────────────
    print("Step 1/3 — Loading frame-level labels from frame_labels.csv...")
    try:
        label_lookup = load_frame_labels()
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        sys.exit(1)

    annotated_videos = get_annotated_video_ids()
    if not annotated_videos:
        print("ERROR: No annotated videos found. Run image_annotations.py first.")
        sys.exit(1)

    print(f"  Found labels for {len(annotated_videos)} videos: "
          f"{annotated_videos}\n")

    # ── Step 2: Process each video ────────────────────────────────────────────
    print("Step 2/3 — Computing optical flow features per frame pair...")
    print("  (This will take several minutes — ~3–5 sec per 100 frames)\n")

    all_rows = []
    for video_id in annotated_videos:
        print(f"\n  ── Video {video_id} ──")
        rows = process_video(video_id, label_lookup, verbose=True)
        all_rows.extend(rows)

    # ── Step 3: Save ──────────────────────────────────────────────────────────
    print("\nStep 3/3 — Saving feature_dataset.csv...")
    save_feature_dataset(all_rows)

    # ── Summary ───────────────────────────────────────────────────────────────
    print_dataset_summary(all_rows)

    print("  Next step:")
    print("  Run the EDA notebook (Phase 6) or proceed to Phase 4")
    print("  to add more features before model training.\n")


if __name__ == "__main__":
    main()
