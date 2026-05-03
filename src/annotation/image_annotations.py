"""
image_annotations.py
====================
Purpose:
    Convert segment-level annotations (annotations.csv) into
    frame-level labels — one row per frame.

Usage:
    python src/annotation/image_annotations.py

Output:
    data/processed/labels/frame_labels.csv

Also provides:
    load_frame_labels(video_id)  — returns dict {frame_int: label_str}
    Used by build_feature_dataset.py
"""

import csv
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.dataset_loader import (
    ANNOTATIONS_FILE,
    LABELS_DIR,
    get_frame_paths,
    RAW_DATA_DIR,
)

# Output file
FRAME_LABELS_FILE = LABELS_DIR / "frame_labels.csv"
FRAME_LABEL_COLS  = ["video_id", "frame", "label"]

VALID_STATES = {"AHEAD", "HALTED", "BACKWARDS", "SHARP_LEFT", "SHARP_RIGHT"}


# ─────────────────────────────────────────────
# LOAD ANNOTATIONS
# ─────────────────────────────────────────────

def load_segment_annotations() -> list[dict]:
    
    if not ANNOTATIONS_FILE.exists():
        raise FileNotFoundError(
            f"annotations.csv not found at: {ANNOTATIONS_FILE}\n"
            "Run the annotator first:\n"
            "  python src/annotation/segment_annotator.py --video 0000"
        )

    rows = []
    with open(ANNOTATIONS_FILE, newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader, start=2):   # line 1 = header
            # Validate state
            state = row["state"].strip()
            if state not in VALID_STATES:
                raise ValueError(
                    f"Unknown state '{state}' on line {i} of annotations.csv.\n"
                    f"Valid states: {VALID_STATES}"
                )
            rows.append({
                "video_id":    row["video_id"].strip(),
                "start_frame": int(row["start_frame"]),
                "end_frame":   int(row["end_frame"]),
                "state":       state,
            })

    return rows


# ─────────────────────────────────────────────
# EXPAND SEGMENTS → FRAME LABELS
# ─────────────────────────────────────────────

def expand_segments_to_frames(segments: list[dict]) -> list[dict]:
    
    # Group by video
    by_video = defaultdict(list)
    for seg in segments:
        by_video[seg["video_id"]].append(seg)

    frame_rows = []

    for video_id, vid_segs in sorted(by_video.items()):
        # Sort segments by start frame within this video
        vid_segs_sorted = sorted(vid_segs, key=lambda s: s["start_frame"])

        # Overlap detection
        covered = {}   # frame_int → state that already claimed it
        for seg in vid_segs_sorted:
            for f in range(seg["start_frame"], seg["end_frame"] + 1):
                if f in covered:
                    raise ValueError(
                        f"Overlap detected in video {video_id}: "
                        f"frame {f} claimed by both "
                        f"'{covered[f]}' and '{seg['state']}'.\n"
                        "Fix annotations.csv to remove the overlap."
                    )
                covered[f] = seg["state"]

        # Expand
        for seg in vid_segs_sorted:
            for f in range(seg["start_frame"], seg["end_frame"] + 1):
                frame_rows.append({
                    "video_id": video_id,
                    "frame":    f,
                    "label":    seg["state"],
                })

    # Sort globally
    frame_rows.sort(key=lambda r: (r["video_id"], r["frame"]))
    return frame_rows


# ─────────────────────────────────────────────
# COVERAGE REPORT
# ─────────────────────────────────────────────

def print_coverage_report(frame_rows: list[dict]) -> None:
    """
    Print a per-video, per-class coverage report.
    Flags gaps (unannotated frames) and class imbalance.
    """
    from collections import Counter

    # Group by video
    by_video = defaultdict(list)
    for row in frame_rows:
        by_video[row["video_id"]].append(row)

    print("\n" + "=" * 65)
    print("  ANNOTATION COVERAGE REPORT")
    print("=" * 65)

    total_class_counts = Counter()

    for video_id in sorted(by_video.keys()):
        rows     = by_video[video_id]
        frames   = get_frame_paths(RAW_DATA_DIR / video_id)
        n_actual = len(frames)
        n_labeled = len(rows)
        n_gaps    = n_actual - n_labeled
        labels    = Counter(r["label"] for r in rows)

        coverage_pct = 100 * n_labeled / n_actual if n_actual > 0 else 0
        gap_warn     = " ⚠ GAPS" if n_gaps > 0 else " ✓"

        print(f"\n  Video {video_id}: {n_labeled}/{n_actual} frames "
              f"({coverage_pct:.1f}% coverage){gap_warn}")

        for state in sorted(VALID_STATES):
            count = labels.get(state, 0)
            bar   = "▪" * min(30, count // 5)
            print(f"    {state:<15} {count:>5}  {bar}")
            total_class_counts[state] += count

    print("\n" + "-" * 65)
    print("  TOTAL CLASS DISTRIBUTION ACROSS ALL ANNOTATED VIDEOS")
    print("-" * 65)
    total = sum(total_class_counts.values())

    for state in sorted(VALID_STATES):
        count = total_class_counts.get(state, 0)
        pct   = 100 * count / total if total > 0 else 0
        bar   = "█" * min(40, count // 10)
        warn  = "  ⚠ LOW — annotate more" if count < 300 else ""
        print(f"  {state:<15} {count:>6} ({pct:4.1f}%)  {bar}{warn}")

    print(f"\n  Total labeled frames : {total}")
    print("=" * 65 + "\n")


# ─────────────────────────────────────────────
# SAVE FRAME LABELS
# ─────────────────────────────────────────────

def save_frame_labels(frame_rows: list[dict]) -> None:
    """
    Save frame-level labels to FRAME_LABELS_FILE.

    Args:
        frame_rows: List of {video_id, frame, label} dicts
    """
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(FRAME_LABELS_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FRAME_LABEL_COLS)
        writer.writeheader()
        writer.writerows(frame_rows)
    print(f"  Saved {len(frame_rows)} frame labels → {FRAME_LABELS_FILE}")


# ─────────────────────────────────────────────
# PUBLIC API — used by build_feature_dataset.py
# ─────────────────────────────────────────────

def load_frame_labels(video_id: str = None) -> dict:
    """
    Load frame labels from FRAME_LABELS_FILE as a fast-lookup dictionary.

    Args:
        video_id: If given, return labels only for this video.
                  If None, return labels for ALL videos.

    Returns:
        dict keyed by (video_id, frame_int) → label_str
        Example: {('0000', 5): 'AHEAD', ('0000', 6): 'SHARP_LEFT', ...}

    Raises:
        FileNotFoundError if frame_labels.csv hasn't been generated yet.
    """
    if not FRAME_LABELS_FILE.exists():
        raise FileNotFoundError(
            f"frame_labels.csv not found at {FRAME_LABELS_FILE}\n"
            "Run this script first:\n"
            "  python src/annotation/image_annotations.py"
        )

    lookup = {}
    with open(FRAME_LABELS_FILE, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vid = row["video_id"]
            if video_id is not None and vid != video_id:
                continue
            key = (vid, int(row["frame"]))
            lookup[key] = row["label"]

    return lookup


def get_annotated_video_ids() -> list[str]:
    """
    Return sorted list of video IDs that have frame labels.
    Used by build_feature_dataset.py to know which videos to process.
    """
    if not FRAME_LABELS_FILE.exists():
        return []
    video_ids = set()
    with open(FRAME_LABELS_FILE, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            video_ids.add(row["video_id"])
    return sorted(video_ids)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\nimage_annotations.py — Segment → Frame Label Expander")
    print(f"  Reading  : {ANNOTATIONS_FILE}")
    print(f"  Writing  : {FRAME_LABELS_FILE}\n")

    # Step 1: load
    print("  Step 1/3 — Loading segment annotations...")
    segments = load_segment_annotations()
    print(f"  Found {len(segments)} segments across "
          f"{len(set(s['video_id'] for s in segments))} videos.")

    # Step 2: expand
    print("  Step 2/3 — Expanding to frame-level labels...")
    frame_rows = expand_segments_to_frames(segments)
    print(f"  Expanded to {len(frame_rows)} frame-level labels.")

    # Step 3: save
    print("  Step 3/3 — Saving frame_labels.csv...")
    save_frame_labels(frame_rows)

    # Report
    print_coverage_report(frame_rows)


if __name__ == "__main__":
    main()
