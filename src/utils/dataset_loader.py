"""
dataset_loader.py
=================
Purpose:
    Central utility module for loading and inspecting the raw dataset.
    Every other script in this project imports from here.
    Never hardcode paths anywhere else — always use this module.

Inputs:
    RAW_DATA_DIR — path to the raw/ folder containing video subfolders

Outputs:
    - Sorted list of video folder paths
    - Sorted list of frame paths per video
    - Dataset statistics dictionary
    - Individual frame as numpy array (BGR)
"""

import os
import cv2
import numpy as np
from pathlib import Path


# ─────────────────────────────────────────────
# PATH CONFIGURATION 
# ─────────────────────────────────────────────

RAW_DATA_DIR = Path(r"D:\DS Projects\Vehical state classifier\data\raw")

# Derived paths 
PROJECT_ROOT  = RAW_DATA_DIR.parent.parent
DATA_DIR      = RAW_DATA_DIR.parent
PROCESSED_DIR = DATA_DIR / "processed"
LABELS_DIR    = PROCESSED_DIR / "labels"
FEATURES_DIR  = PROCESSED_DIR / "features"
FLOW_DIR      = PROCESSED_DIR / "optical_flow"
FINAL_DIR     = DATA_DIR / "final"
OUTPUTS_DIR   = PROJECT_ROOT / "outputs"

# Annotation file 
ANNOTATIONS_FILE = DATA_DIR / "annotations.csv"


# ─────────────────────────────────────────────
# CORE FUNCTIONS
# ─────────────────────────────────────────────

def get_video_dirs() -> list[Path]:
    """ Returns a sorted list of all video subdirectory Paths inside RAW_DATA_DIR.
    Only includes directories, skips any stray files. """
    
    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(
            f"RAW_DATA_DIR not found: {RAW_DATA_DIR}\n"
            "Check the path in dataset_loader.py"
        )

    dirs = sorted([
        d for d in RAW_DATA_DIR.iterdir()
        if d.is_dir()
    ])

    if len(dirs) == 0:
        raise ValueError(f"No subdirectories found in {RAW_DATA_DIR}")

    return dirs


def get_frame_paths(video_dir: Path) -> list[Path]:
    """ Returns a sorted list of all .png frame paths inside a video directory.
    Sorted by filename so frames are in correct temporal order. """
    
    frames = sorted([
        f for f in video_dir.iterdir()
        if f.is_file() and f.suffix.lower() == ".png"
    ])
    return frames


def load_frame(frame_path: Path) -> np.ndarray:
    """
    Loads a single frame as a BGR numpy array using OpenCV.

    Args:
        frame_path (Path): Path to a .png frame

    Returns:
        np.ndarray: Image array of shape (H, W, 3), dtype uint8, BGR color

    Raises:
        ValueError: If the image cannot be read (corrupt or missing)
    """
    img = cv2.imread(str(frame_path))
    if img is None:
        raise ValueError(f"Could not read image: {frame_path}")
    return img


def load_frame_gray(frame_path: Path) -> np.ndarray:
    """
    Loads a single frame as a grayscale numpy array.
    Grayscale is required for optical flow computation.

    Args:
        frame_path (Path): Path to a .png frame

    Returns:
        np.ndarray: Grayscale array of shape (H, W), dtype uint8
    """
    img = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {frame_path}")
    return img


# ─────────────────────────────────────────────
# STATISTICS FUNCTIONS
# ─────────────────────────────────────────────

def get_dataset_statistics() -> dict:
    """
    Scans the entire dataset and returns a comprehensive statistics dictionary.

    This is the function that powers the data_understanding notebook.
    It collects: video count, per-video frame counts, image dimensions,
    and flags any anomalies (empty folders, dimension mismatches).

    Returns:
        dict with keys:
            num_videos          (int)
            video_ids           (list of str)
            frames_per_video    (dict: video_id -> frame_count)
            total_frames        (int)
            min_frames          (int)
            max_frames          (int)
            mean_frames         (float)
            dimensions          (dict: video_id -> (H, W, C) or "empty")
            unique_dimensions   (set of tuples)
            empty_videos        (list of str)
            dimension_mismatch  (bool)
    """
    video_dirs = get_video_dirs()

    stats = {
        "num_videos":         len(video_dirs),
        "video_ids":          [],
        "frames_per_video":   {},
        "total_frames":       0,
        "min_frames":         None,
        "max_frames":         None,
        "mean_frames":        None,
        "dimensions":         {},
        "unique_dimensions":  set(),
        "empty_videos":       [],
        "dimension_mismatch": False,
    }

    for video_dir in video_dirs:
        vid_id = video_dir.name
        stats["video_ids"].append(vid_id)

        frame_paths = get_frame_paths(video_dir)
        n_frames = len(frame_paths)
        stats["frames_per_video"][vid_id] = n_frames
        stats["total_frames"] += n_frames

        if n_frames == 0:
            stats["empty_videos"].append(vid_id)
            stats["dimensions"][vid_id] = "empty"
            continue

        # Sample the first frame to get dimensions
        # We do NOT load all frames — that would be slow and wasteful
        try:
            first_frame = load_frame(frame_paths[0])
            h, w, c = first_frame.shape
            stats["dimensions"][vid_id] = (h, w, c)
            stats["unique_dimensions"].add((h, w, c))
        except ValueError as e:
            stats["dimensions"][vid_id] = f"error: {e}"

    # Compute aggregate frame statistics
    frame_counts = [
        v for v in stats["frames_per_video"].values() if v > 0
    ]
    if frame_counts:
        stats["min_frames"]  = min(frame_counts)
        stats["max_frames"]  = max(frame_counts)
        stats["mean_frames"] = round(np.mean(frame_counts), 1)

    # Flag dimension mismatch — critical for pipeline design
    valid_dims = {
        d for d in stats["unique_dimensions"]
        if isinstance(d, tuple)
    }
    stats["dimension_mismatch"] = len(valid_dims) > 1
    stats["unique_dimensions"]  = valid_dims   # convert set for display

    return stats


def print_statistics(stats: dict) -> None:
    """
    Pretty-prints the statistics dictionary to the console.
    Useful for quick checks in scripts.

    Args:
        stats (dict): Output of get_dataset_statistics()
    """
    print("=" * 55)
    print("  DATASET STATISTICS")
    print("=" * 55)
    print(f"  Total videos      : {stats['num_videos']}")
    print(f"  Total frames      : {stats['total_frames']}")
    print(f"  Min frames/video  : {stats['min_frames']}")
    print(f"  Max frames/video  : {stats['max_frames']}")
    print(f"  Mean frames/video : {stats['mean_frames']}")
    print(f"  Unique dimensions : {stats['unique_dimensions']}")
    print(f"  Dimension mismatch: {stats['dimension_mismatch']}")
    print(f"  Empty videos      : {stats['empty_videos'] or 'None'}")
    print("-" * 55)
    print(f"  {'Video ID':<12} {'Frames':>8}  {'Dimensions'}")
    print(f"  {'-'*10:<12} {'-'*6:>8}  {'-'*20}")
    for vid_id in stats["video_ids"]:
        n = stats["frames_per_video"][vid_id]
        d = stats["dimensions"].get(vid_id, "?")
        print(f"  {vid_id:<12} {n:>8}  {d}")
    print("=" * 55)


# ──────────────────
# QUICK SELF-TEST
# ──────────────────

if __name__ == "__main__":
    print(f"\nRAW_DATA_DIR: {RAW_DATA_DIR}")
    print(f"Exists      : {RAW_DATA_DIR.exists()}\n")

    try:
        stats = get_dataset_statistics()
        print_statistics(stats)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}")
