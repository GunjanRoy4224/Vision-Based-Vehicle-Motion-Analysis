"""
build_feature_dataset_v2.py
============================
Purpose:
    Build feature_dataset_v2.csv by computing ALL feature groups
    (V1 basic + direction histogram + spatial + divergence) for
    every annotated frame pair.

    The output CSV contains every feature from all groups so that
    train_rf.py can select any subset for experiments 1, 2, and 3
    without recomputing flow.

Output:
    data/final/feature_dataset_v2.csv

Schema:
    video_id         str
    frame            int

    -- V1 features --
    mean_dx          float
    mean_dy          float
    mean_magnitude   float
    std_magnitude    float

    -- Direction histogram features --
    dir_bin_0        float  (fraction of pixels in [0°, 45°))
    dir_bin_1        float  (fraction of pixels in [45°, 90°))
    dir_bin_2        float  ...
    dir_bin_3        float
    dir_bin_4        float
    dir_bin_5        float
    dir_bin_6        float
    dir_bin_7        float

    -- Spatial features --
    mean_dx_left     float
    mean_dx_right    float
    mean_dy_top      float
    mean_dy_bottom   float
    mean_mag_left    float
    mean_mag_right   float
    mean_dx_asym     float
    mean_mag_asym    float

    -- Divergence features --
    mean_divergence  float
    std_divergence   float
    pos_div_ratio    float

    label            str

Usage:
    python src/features/build_feature_dataset_v2.py

Dependencies:
    pip install opencv-python numpy pandas tqdm
"""

import sys
import csv
import time
import cv2
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.dataset_loader     import RAW_DATA_DIR, FINAL_DIR, get_frame_paths
from src.optical_flow.farneback   import compute_flow_from_bgr
from src.annotation.image_annotations import load_frame_labels, get_annotated_video_ids
from src.features.motion_features     import extract_motion_features,    MOTION_FEATURE_NAMES
from src.features.histogram_features  import extract_histogram_features,  HISTOGRAM_FEATURE_NAMES
from src.features.spatial_features    import extract_spatial_features,    SPATIAL_FEATURE_NAMES
from src.features.divergence_features import extract_divergence_features, DIVERGENCE_FEATURE_NAMES
from src.features.temporal_features   import (
    add_temporal_features, verify_no_cross_video_leakage,
    TEMPORAL_FEATURE_NAMES,
)


# ─────────────────────────────────────────────
# OUTPUT CONFIGURATION
# ─────────────────────────────────────────────

FEATURE_DATASET_V2_FILE = FINAL_DIR / "feature_dataset_v2.csv"

ALL_FEATURE_NAMES = (
    MOTION_FEATURE_NAMES +
    HISTOGRAM_FEATURE_NAMES +
    SPATIAL_FEATURE_NAMES +
    DIVERGENCE_FEATURE_NAMES
)

# Temporal features are kept SEPARATE from ALL_FEATURE_NAMES because they
# require a second pass over each video's already-built rows (see
# add_temporal_features() in temporal_features.py) rather than being
# computable per-frame-pair like the other four groups. They are added
# to CSV_COLUMNS explicitly below and exposed as their own experiment
# (exp4_temporal) rather than folded silently into exp3_all, so that
# exp3_all results remain exactly reproducible as the frozen reference.
ALL_FEATURE_NAMES_WITH_TEMPORAL = ALL_FEATURE_NAMES + TEMPORAL_FEATURE_NAMES

CSV_COLUMNS = ["video_id", "frame"] + ALL_FEATURE_NAMES_WITH_TEMPORAL + ["label"]

# Feature group membership — used by train_rf.py to select experiments
FEATURE_GROUPS = {
    "v1":        MOTION_FEATURE_NAMES,
    "histogram": HISTOGRAM_FEATURE_NAMES,
    "spatial":   SPATIAL_FEATURE_NAMES,
    "divergence":DIVERGENCE_FEATURE_NAMES,
    "temporal":  TEMPORAL_FEATURE_NAMES,
}

# Named experiment configurations
EXPERIMENTS = {
    "exp1_baseline": (
        MOTION_FEATURE_NAMES
    ),
    "exp2_v1_hist_spatial": (
        MOTION_FEATURE_NAMES +
        HISTOGRAM_FEATURE_NAMES +
        SPATIAL_FEATURE_NAMES
    ),
    "exp3_all": (
        ALL_FEATURE_NAMES
    ),
    "exp4_temporal": (
        ALL_FEATURE_NAMES +
        TEMPORAL_FEATURE_NAMES
    ),
}


# ─────────────────────────────────────────────
# FEATURE EXTRACTION — ONE FRAME PAIR
# ─────────────────────────────────────────────

def extract_all_features(flow: np.ndarray) -> dict:
    """
    Extract all feature groups from a single flow array.

    This is the single function called per frame pair in the pipeline.
    It calls each feature module and merges the results.

    Args:
        flow: np.ndarray (H, W, 2), float32

    Returns:
        dict of all features — keys match ALL_FEATURE_NAMES
    """
    features = {}
    features.update(extract_motion_features(flow))
    features.update(extract_histogram_features(flow))
    features.update(extract_spatial_features(flow))
    features.update(extract_divergence_features(flow))
    return features


# ─────────────────────────────────────────────
# PROCESS ONE VIDEO
# ─────────────────────────────────────────────

def process_video(video_id: str,
                  label_lookup: dict,
                  verbose: bool = True) -> list[dict]:
    """
    Compute all features for every consecutive labeled frame pair in one video.

    This is identical in structure to the Phase 3 process_video() but calls
    extract_all_features() instead of extract_basic_features().

    Args:
        video_id     : e.g. '0000'
        label_lookup : {(video_id, frame_int): label_str}
        verbose      : print progress

    Returns:
        List of row dicts — one per labeled frame pair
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
    t_start       = time.time()

    prev_bgr = cv2.imread(str(frame_paths[0]))
    if prev_bgr is None:
        if verbose:
            print(f"  [{video_id}] ERROR — Cannot read frame 0.")
        return []

    for i in range(1, n_frames):
        curr_bgr = cv2.imread(str(frame_paths[i]))
        if curr_bgr is None:
            prev_bgr = None
            continue

        if prev_bgr is None:
            prev_bgr = curr_bgr
            continue

        frame_idx = i - 1
        label_key = (video_id, frame_idx)

        if label_key not in label_lookup:
            skipped_label += 1
            prev_bgr = curr_bgr
            continue

        label = label_lookup[label_key]

        flow     = compute_flow_from_bgr(prev_bgr, curr_bgr)
        features = extract_all_features(flow)

        rows.append({
            "video_id": video_id,
            "frame":    frame_idx,
            **features,
            "label":    label,
        })

        prev_bgr = curr_bgr

        if verbose and i % 100 == 0:
            elapsed = time.time() - t_start
            fps_est = i / elapsed if elapsed > 0 else 0
            print(f"  [{video_id}]  {i:>4}/{n_frames-1}  "
                  f"({fps_est:.1f} pairs/sec)")

    elapsed = time.time() - t_start
    if verbose:
        print(f"  [{video_id}]  Done — {len(rows)} rows  "
              f"skipped_label={skipped_label}  ({elapsed:.1f}s)")

    return rows


# ─────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────

def save_feature_dataset_v2(rows: list[dict]) -> None:
    """Save all rows to feature_dataset_v2.csv (including temporal columns)."""
    import pandas as pd

    FINAL_DIR.mkdir(parents=True, exist_ok=True)

    # Round all float feature values to 6dp for compact file size.
    # Must cover ALL_FEATURE_NAMES_WITH_TEMPORAL — the original code
    # only rounded ALL_FEATURE_NAMES, silently leaving temporal features
    # unrounded and producing inconsistent column widths in the CSV.
    all_features_to_round = ALL_FEATURE_NAMES_WITH_TEMPORAL
    for row in rows:
        for key in all_features_to_round:
            if key in row:
                row[key] = round(float(row[key]), 6)

    with open(FEATURE_DATASET_V2_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    n_features = len(ALL_FEATURE_NAMES_WITH_TEMPORAL)
    print(f"\n  Saved {len(rows):,} rows × {n_features} features")
    print(f"  ({len(ALL_FEATURE_NAMES)} base + {len(TEMPORAL_FEATURE_NAMES)} temporal)")
    print(f"  → {FEATURE_DATASET_V2_FILE}")


def load_feature_dataset_v2(experiment: str = "exp3_all") -> "tuple[pd.DataFrame, list]":
    """
    Load feature_dataset_v2.csv and return (DataFrame, feature_column_list)
    for the specified experiment.

    Args:
        experiment: one of 'exp1_baseline', 'exp2_v1_hist_spatial', 'exp3_all'

    Returns:
        (df, feature_cols)
        df           : full DataFrame
        feature_cols : list of column names to use as model input for this experiment
    """
    import pandas as pd

    if not FEATURE_DATASET_V2_FILE.exists():
        raise FileNotFoundError(
            f"feature_dataset_v2.csv not found.\n"
            "Run: python src/features/build_feature_dataset_v2.py"
        )

    if experiment not in EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment '{experiment}'. "
            f"Choose from: {list(EXPERIMENTS.keys())}"
        )

    df = pd.read_csv(FEATURE_DATASET_V2_FILE)
    df["frame"] = df["frame"].astype(int)

    feature_cols = list(EXPERIMENTS[experiment])
    return df, feature_cols


# ─────────────────────────────────────────────
# DATASET SUMMARY
# ─────────────────────────────────────────────

def print_v2_summary(rows: list[dict]) -> None:
    """Print feature count, class distribution, and value ranges."""
    from collections import Counter
    import numpy as np

    if not rows:
        print("  WARNING: No rows generated.")
        return

    labels = [r["label"] for r in rows]
    counts = Counter(labels)
    total  = len(rows)

    print("\n" + "=" * 65)
    print("  FEATURE DATASET V2 SUMMARY  (with temporal features)")
    print("=" * 65)
    print(f"  Total rows        : {total:,}")
    print(f"  Total features    : {len(ALL_FEATURE_NAMES_WITH_TEMPORAL)}")
    print(f"  Feature groups    : V1({len(MOTION_FEATURE_NAMES)})  "
          f"Histogram({len(HISTOGRAM_FEATURE_NAMES)})  "
          f"Spatial({len(SPATIAL_FEATURE_NAMES)})  "
          f"Divergence({len(DIVERGENCE_FEATURE_NAMES)})  "
          f"Temporal({len(TEMPORAL_FEATURE_NAMES)})")

    print("\n  Class distribution:")
    for cls in ["AHEAD", "HALTED", "SHARP_LEFT", "SHARP_RIGHT", "BACKWARDS"]:
        n   = counts.get(cls, 0)
        pct = 100 * n / total if total else 0
        bar = "█" * min(35, n // 10)
        print(f"  {cls:<15} {n:>6,}  ({pct:4.1f}%)  {bar}")

    print("\n  Sample feature value ranges (base features):")
    for feat in ALL_FEATURE_NAMES[:6]:
        vals = np.array([r[feat] for r in rows])
        print(f"  {feat:<22} [{vals.min():>9.4f}, {vals.max():>9.4f}]  "
              f"mean={vals.mean():>8.4f}")

    print("\n  Temporal feature value ranges:")
    for feat in TEMPORAL_FEATURE_NAMES:
        vals = np.array([r[feat] for r in rows])
        print(f"  {feat:<25} [{vals.min():>9.4f}, {vals.max():>9.4f}]  "
              f"mean={vals.mean():>8.4f}")
    print("=" * 65 + "\n")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\nbuild_feature_dataset_v2.py — Phase 4 + Temporal Features")
    print(f"  Base features     : {len(ALL_FEATURE_NAMES)}")
    print(f"  Temporal features : {len(TEMPORAL_FEATURE_NAMES)}")
    print(f"  Total features    : {len(ALL_FEATURE_NAMES_WITH_TEMPORAL)}")
    print(f"  Output            : {FEATURE_DATASET_V2_FILE}\n")

    # ── Load labels ───────────────────────────────────────────────────────────
    print("Step 1/4 — Loading frame-level labels...")
    try:
        label_lookup = load_frame_labels()
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    annotated_videos = get_annotated_video_ids()
    print(f"  {len(annotated_videos)} annotated videos: {annotated_videos}\n")

    # ── Process videos (base features) ───────────────────────────────────────
    print("Step 2/4 — Computing base features per frame pair...")
    print("  (4 basic + 8 histogram + 8 spatial + 3 divergence per pair)\n")

    all_rows = []
    for video_id in annotated_videos:
        print(f"\n  ── Video {video_id} ──")
        rows = process_video(video_id, label_lookup, verbose=True)
        all_rows.extend(rows)

    print(f"\n  Total rows after base pass: {len(all_rows):,}")

    # ── Temporal second pass ─────────────────────────────────────────────────
    # This MUST happen after ALL videos have been processed — not inside
    # process_video() — because add_temporal_features() groups by video_id
    # and needs every video's rows present in one DataFrame call to
    # correctly isolate each video's rolling window.
    print("\nStep 3/4 — Computing rolling temporal features (second pass)...")
    print(f"  Features: {TEMPORAL_FEATURE_NAMES}")

    import pandas as pd

    rows_df = pd.DataFrame(all_rows)

    # Ensure video_id is consistently zero-padded before groupby
    rows_df["video_id"] = rows_df["video_id"].astype(str).str.zfill(4)

    rows_df = add_temporal_features(rows_df)

    # Verify no cross-video window leakage before saving
    print("\n  Verifying no cross-video leakage...")
    verify_no_cross_video_leakage(rows_df)

    # Convert back to list[dict] for save_feature_dataset_v2
    all_rows = rows_df.to_dict(orient="records")

    # ── Save ─────────────────────────────────────────────────────────────────
    print("\nStep 4/4 — Saving feature_dataset_v2.csv...")
    save_feature_dataset_v2(all_rows)
    print_v2_summary(all_rows)

    print("  Experiment configurations available:")
    for exp_name, cols in EXPERIMENTS.items():
        print(f"    {exp_name:<30} ({len(cols)} features)")
    print()
    print("  Recommended run order:")
    print("  python src/models/train_rf.py --experiment exp3_all --split split_v2")
    print("  python src/models/train_rf.py --experiment exp4_temporal --split split_v2")


if __name__ == "__main__":
    main()
