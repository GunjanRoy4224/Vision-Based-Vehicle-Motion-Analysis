"""
design_split.py
================
Purpose:
    Design a class-aware video-level train/val/test split that guarantees
    SHARP_LEFT, SHARP_RIGHT, and HALTED all appear in train, validation,
    AND test — something the original sorted-order split did not check for.

    Per explicit instruction: Video 0020 is forced into TRAIN.
    Rationale logged at runtime (see _explain_0020_decision below) —
    0020 was flagged in the Phase 2 report as having visibly weaker left
    turns than other training examples. Moving it to train (rather than
    test) means the model is exposed to this "softer" turning style
    during learning instead of being evaluated against an out-of-
    distribution example it never saw a version of.

Algorithm:
    1. Load the Step 1 distribution table.
    2. Identify minority-bearing videos (any SHARP_LEFT or SHARP_RIGHT > 0).
    3. Force 0020 into TRAIN (explicit instruction).
    4. Greedily assign remaining minority-bearing videos round-robin,
       ordered by descending rare-class contribution, ensuring every
       split receives at least one LEFT-bearing and one RIGHT-bearing
       video.
    5. Fill remaining (majority-only) videos to balance total video
       count roughly 12/3/4 (train/val/test).
    6. Validate: assert SHARP_LEFT, SHARP_RIGHT, HALTED counts > 0 in
       all three splits. If not, raise a clear error rather than
       silently producing an invalid split.
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from src.analysis.video_class_distribution import (
    load_frame_labels_df,
    build_distribution_table,
    OUTPUT_CSV as DISTRIBUTION_CSV,
)
from src.utils.dataset_loader import DATA_DIR

SPLIT_FILE = DATA_DIR / "splits" / "split_v2.json"

# Explicit instruction for this iteration
FORCE_TRAIN = ["0020"]

TARGET_TRAIN_VIDEOS = 12
TARGET_VAL_VIDEOS   = 3
# remainder -> test


def _explain_0020_decision() -> None:
    print("\n  DECISION: Video 0020 → forced into TRAIN.")
    print("  Reason: Phase 2 error analysis noted that 0020's left turns are")
    print("  visibly weaker than other training examples. Placing it in TRAIN")
    print("  exposes the model to this softer turning style during learning,")
    print("  rather than evaluating against a turning style never seen in any form.")


def load_distribution() -> pd.DataFrame:
    """Load (or regenerate) the Step 1 distribution table."""
    if DISTRIBUTION_CSV.exists():
        pivot = pd.read_csv(DISTRIBUTION_CSV, index_col=0)
        # CSV loses dtype/zero-padding info on video_id index sometimes;
        # re-coerce to zero-padded 4-digit strings for safety.
        pivot.index = [str(v).zfill(4) for v in pivot.index]
        return pivot
    print("  distribution CSV not found — regenerating from frame_labels.csv...")
    df = load_frame_labels_df()
    return build_distribution_table(df)


def design_split(pivot: pd.DataFrame) -> dict:
    
    all_videos = list(pivot.index)

    left_col  = "SHARP_LEFT"  if "SHARP_LEFT"  in pivot.columns else None
    right_col = "SHARP_RIGHT" if "SHARP_RIGHT" in pivot.columns else None

    def bearing_videos(col, exclude=()):
        if col is None:
            return []
        vids = [v for v in all_videos if pivot.loc[v, col] > 0 and v not in exclude]
        return sorted(vids, key=lambda v: -pivot.loc[v, col])

    train, val, test = [], [], []

    # ── Step A: force explicit assignments ───────────────────────────────────
    for v in FORCE_TRAIN:
        train.append(v)

    # ── Step B1: round-robin SHARP_LEFT-bearing videos independently ─────────
    # Guarantees at least one LEFT video reaches each of train/val/test
    # (assuming >= 3 LEFT-bearing videos remain outside FORCE_TRAIN).
    left_videos = bearing_videos(left_col, exclude=FORCE_TRAIN)
    left_cycle  = [test, val, train, test, val]   # test FIRST — protect it explicitly
    for i, v in enumerate(left_videos):
        target = left_cycle[i % len(left_cycle)]
        target.append(v)

    # ── Step B2: round-robin SHARP_RIGHT-bearing videos independently ────────
    # Exclude videos already assigned in Step A/B1 to avoid double-placement;
    # their split is already fixed.
    already_assigned = set(train + val + test)
    right_videos = bearing_videos(right_col, exclude=already_assigned)
    right_cycle  = [test, val, train, test, val]  # test FIRST — protect it explicitly
    for i, v in enumerate(right_videos):
        target = right_cycle[i % len(right_cycle)]
        target.append(v)

    # ── Step C: fill remaining majority-only videos ──────────────────────────
    remaining = [v for v in all_videos if v not in train + val + test]
    for v in remaining:
        if len(train) < TARGET_TRAIN_VIDEOS:
            train.append(v)
        elif len(val) < TARGET_VAL_VIDEOS:
            val.append(v)
        else:
            test.append(v)

    return {
        "train": sorted(set(train)),
        "val":   sorted(set(val)),
        "test":  sorted(set(test)),
    }


def validate_split(pivot: pd.DataFrame, split: dict) -> dict:
    """
    Verify that SHARP_LEFT, SHARP_RIGHT, and HALTED all have > 0 frames
    in train, val, AND test. Returns a per-split-per-class count summary
    and raises AssertionError with a clear message if validation fails.

    Args:
        pivot: video_id x class count table
        split: {"train": [...], "val": [...], "test": [...]}

    Returns:
        dict of dicts: {split_name: {class_name: count}}
    """
    required_classes = [c for c in ["SHARP_LEFT", "SHARP_RIGHT", "HALTED"]
                        if c in pivot.columns]

    summary = {}
    failures = []

    for split_name, video_ids in split.items():
        valid_ids = [v for v in video_ids if v in pivot.index]
        sub = pivot.loc[valid_ids]
        class_counts = {c: int(sub[c].sum()) for c in pivot.columns if c != "total"}
        summary[split_name] = class_counts

        for cls in required_classes:
            if class_counts.get(cls, 0) == 0:
                failures.append((split_name, cls))

    if failures:
        msg = "Split validation FAILED:\n"
        for split_name, cls in failures:
            msg += f"  - {cls} has ZERO frames in '{split_name}' split.\n"
        raise AssertionError(msg)

    return summary


def print_split_report(pivot: pd.DataFrame, split: dict, summary: dict) -> None:
    print("\n" + "=" * 70)
    print("  SPLIT_V2 — VIDEO ASSIGNMENT")
    print("=" * 70)
    for split_name in ["train", "val", "test"]:
        vids = split[split_name]
        print(f"\n  {split_name.upper():<6} ({len(vids)} videos): {vids}")

    print("\n" + "=" * 70)
    print("  CLASS COVERAGE VALIDATION  (frame counts per split)")
    print("=" * 70)
    class_cols = [c for c in pivot.columns if c != "total"]
    header = f"  {'Split':<8}" + "".join(f"{c:>14}" for c in class_cols)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for split_name in ["train", "val", "test"]:
        counts = summary[split_name]
        line = f"  {split_name:<8}" + "".join(
            f"{counts.get(c, 0):>14}" for c in class_cols
        )
        print(line)

    print("\n  ✓ All required classes (SHARP_LEFT, SHARP_RIGHT, HALTED) present")
    print("    in train, val, AND test.")
    print("=" * 70 + "\n")


def save_split(split: dict) -> None:
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SPLIT_FILE, "w") as f:
        json.dump(split, f, indent=2)
    print(f"  Saved split definition → {SPLIT_FILE}")


def _attempt_auto_fix(pivot: pd.DataFrame, split: dict, failures: list) -> dict:
    
    split = {k: list(v) for k, v in split.items()}   # deep-ish copy

    for split_name, cls in failures:
        # Find candidate donor videos: bear this class, sit in a split
        # OTHER than split_name, and that other split has > 1 video
        # bearing this class (so removing one doesn't zero it out there).
        candidates = []
        for donor_name in ["train", "val", "test"]:
            if donor_name == split_name:
                continue
            donor_videos = split[donor_name]
            bearing = [v for v in donor_videos
                      if v in pivot.index and pivot.loc[v, cls] > 0]
            if len(bearing) > 1:   # spare capacity exists
                # Prefer the smallest contributor to minimize disruption
                bearing_sorted = sorted(bearing, key=lambda v: pivot.loc[v, cls])
                candidates.append((donor_name, bearing_sorted[0]))

        if not candidates:
            print(f"  ✗ AUTO-FIX FAILED for ({split_name}, {cls}): "
                  f"no donor split has spare {cls}-bearing videos.")
            continue

        # Pick the donor with the most spare capacity for this class
        donor_name, donor_video = candidates[0]
        split[donor_name].remove(donor_video)
        split[split_name].append(donor_video)
        print(f"  AUTO-FIX: moved video {donor_video} from '{donor_name}' "
              f"to '{split_name}' to restore {cls} coverage.")

    return split


def main():
    print("\ndesign_split.py — Step 2: Class-Aware Split Design")

    pivot = load_distribution()
    _explain_0020_decision()

    split = design_split(pivot)

    try:
        summary = validate_split(pivot, split)
    except AssertionError as e:
        print(f"\n  ✗ {e}")
        print("  Attempting automatic correction before giving up...\n")

        # Re-derive the specific failures to target the auto-fix
        required_classes = [c for c in ["SHARP_LEFT", "SHARP_RIGHT", "HALTED"]
                            if c in pivot.columns]
        failures = []
        for split_name, video_ids in split.items():
            valid_ids = [v for v in video_ids if v in pivot.index]
            sub = pivot.loc[valid_ids]
            for cls in required_classes:
                if sub[cls].sum() == 0:
                    failures.append((split_name, cls))

        split = _attempt_auto_fix(pivot, split, failures)

        try:
            summary = validate_split(pivot, split)
            print("\n  ✓ Auto-fix succeeded. Proceeding with corrected split.\n")
        except AssertionError as e2:
            print(f"\n  ✗ Auto-fix could not fully resolve the issue: {e2}")
            print("  Manual adjustment required — edit FORCE_TRAIN or the")
            print("  round-robin logic in design_split() and re-run.")
            sys.exit(1)

    print_split_report(pivot, split, summary)
    save_split(split)

    print("  Next step: run validate_split_report.py (Step 3) for a")
    print("  standalone confirmation report, then retrain (Step 4).")


if __name__ == "__main__":
    main()
