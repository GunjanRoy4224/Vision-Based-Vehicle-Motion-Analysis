"""
segment_generator.py
=====================
Purpose:
    Convert a per-frame prediction sequence into segment-level output
    by run-length encoding consecutive frames with the same predicted state.

    Input  (per-frame):
        frame   predicted_state
        0       AHEAD
        1       AHEAD
        2       AHEAD
        3       SHARP_LEFT
        4       SHARP_LEFT
        5       AHEAD

    Output (segment-level):
        From_image_no  To_image_no  Vehicle_state
        0              2            AHEAD
        3              4            SHARP_LEFT
        5              5            AHEAD

    This module is imported by run_inference.py. It can also be run
    standalone to convert any frame CSV into a segment CSV.

Usage:
    # Standalone:
    python src/postprocessing/segment_generator.py \
        --frames outputs/predictions/image_predictions/0007_frames.csv \
        --out    outputs/predictions/segment_predictions/0007_segments.csv

Dependencies:
    pandas (already installed)
"""

import sys
import argparse
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.dataset_loader import PROJECT_ROOT

IMAGE_PRED_DIR   = PROJECT_ROOT / "outputs" / "image_predictions"
SEGMENT_PRED_DIR = PROJECT_ROOT / "outputs" / "segment_predictions"


# ─────────────────────────────────────────────
# CORE FUNCTION
# ─────────────────────────────────────────────

def frames_to_segments(frame_col:  list[int],
                        state_col:  list[str]) -> list[dict]:
    """
    Run-length encode a sequence of per-frame predictions into segments.

    Consecutive frames with the same predicted state are merged into
    one segment. A single-frame segment (where From == To) is valid
    and is written as-is.

    Args:
        frame_col : List of frame indices in temporal order (integers)
        state_col : List of predicted state strings, same length

    Returns:
        List of dicts with keys: From_image_no, To_image_no, Vehicle_state
        Sorted by From_image_no ascending.
    """
    if len(frame_col) == 0:
        return []

    segments = []
    seg_start = frame_col[0]
    seg_state = state_col[0]

    for i in range(1, len(frame_col)):
        if state_col[i] != seg_state:
            segments.append({
                "From_image_no": seg_start,
                "To_image_no":   frame_col[i - 1],
                "Vehicle_state": seg_state,
            })
            seg_start = frame_col[i]
            seg_state = state_col[i]

    # Append final segment
    segments.append({
        "From_image_no": seg_start,
        "To_image_no":   frame_col[-1],
        "Vehicle_state": seg_state,
    })

    return segments


def generate_segment_csv(frames_csv_path: Path,
                          segments_csv_path: Path) -> pd.DataFrame:
    """
    Load a per-frame CSV and write the corresponding segment CSV.

    Expected input columns: Image_no, Vehicle_state
    Output columns: From_image_no, To_image_no, Vehicle_state

    Args:
        frames_csv_path   : Path to per-frame predictions CSV
        segments_csv_path : Path to write segment predictions CSV

    Returns:
        DataFrame of segments (also written to segments_csv_path)
    """
    df = pd.read_csv(frames_csv_path)

    required = {"Image_no", "Vehicle_state"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(
            f"frames CSV missing columns: {missing}\n"
            f"Found: {list(df.columns)}"
        )

    df = df.sort_values("Image_no").reset_index(drop=True)

    segments = frames_to_segments(
        df["Image_no"].tolist(),
        df["Vehicle_state"].tolist(),
    )

    seg_df = pd.DataFrame(segments,
                           columns=["From_image_no",
                                    "To_image_no",
                                    "Vehicle_state"])

    segments_csv_path.parent.mkdir(parents=True, exist_ok=True)
    seg_df.to_csv(segments_csv_path, index=False)
    return seg_df


def print_segment_summary(seg_df: pd.DataFrame, video_id: str = "") -> None:
    """Print a compact segment summary to console."""
    label = f"Video {video_id}" if video_id else "Segments"
    print(f"\n  {label} — {len(seg_df)} segments:")
    print(f"  {'From':>8}  {'To':>8}  {'State':<15}  {'Length':>7}")
    print("  " + "-" * 45)
    for _, row in seg_df.iterrows():
        length = row["To_image_no"] - row["From_image_no"] + 1
        print(f"  {row['From_image_no']:>8}  {row['To_image_no']:>8}  "
              f"{row['Vehicle_state']:<15}  {length:>7}")


# ─────────────────────────────────────────────
# STANDALONE ENTRY POINT
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Convert per-frame prediction CSV to segment CSV"
    )
    parser.add_argument(
        "--frames", type=str, required=True,
        help="Path to per-frame CSV (columns: Image_no, Vehicle_state)"
    )
    parser.add_argument(
        "--out", type=str, required=True,
        help="Path to write segment CSV"
    )
    args = parser.parse_args()

    frames_path   = Path(args.frames)
    segments_path = Path(args.out)

    print(f"\nsegment_generator.py")
    print(f"  Input  : {frames_path}")
    print(f"  Output : {segments_path}")

    seg_df = generate_segment_csv(frames_path, segments_path)
    print_segment_summary(seg_df)
    print(f"\n  Saved {len(seg_df)} segments → {segments_path}")


if __name__ == "__main__":
    main()
