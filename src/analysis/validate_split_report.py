"""
validate_split_report.py
=========================
Purpose:
    Standalone verification of split_v2.json — independent of the
    design_split.py logic that created it. This script re-derives
    class coverage from scratch and produces a presentation-ready
    report confirming (or denying) that the split meets all
    requirements:
        - Video-level separation preserved (no video in 2+ splits)
        - SHARP_LEFT present in train, val, AND test
        - SHARP_RIGHT present in train, val, AND test
        - HALTED present in train, val, AND test
        - No video appears in more than one split (leakage check)

    Why this is a separate script from design_split.py:
    design_split.py both CREATES and validates the split in one run.
    This script re-checks an already-saved split_v2.json independently,
    which matters if split_v2.json is ever hand-edited after creation —
    we want a way to re-verify it without re-running the design logic.

"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from src.annotation.image_annotations import FRAME_LABELS_FILE
from src.utils.dataset_loader import DATA_DIR, PROJECT_ROOT

SPLIT_FILE = DATA_DIR / "splits" / "split_v2.json"
REPORT_CSV = PROJECT_ROOT / "outputs" / "analysis" / "split_v2_validation_report.csv"

REQUIRED_CLASSES = ["SHARP_LEFT", "SHARP_RIGHT", "HALTED"]


def load_split() -> dict:
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"split_v2.json not found at {SPLIT_FILE}\n"
            "Run: python src/analysis/design_split.py"
        )
    with open(SPLIT_FILE) as f:
        return json.load(f)


def check_no_overlap(split: dict) -> tuple[bool, list]:
  
    train_set = set(str(v).zfill(4) for v in split["train"])
    val_set   = set(str(v).zfill(4) for v in split["val"])
    test_set  = set(str(v).zfill(4) for v in split["test"])

    overlap_tv = train_set & val_set
    overlap_tt = train_set & test_set
    overlap_vt = val_set   & test_set

    all_overlaps = overlap_tv | overlap_tt | overlap_vt
    return len(all_overlaps) == 0, sorted(all_overlaps)


def check_class_coverage(df: pd.DataFrame, split: dict) -> pd.DataFrame:
  
    df = df.copy()
    df["video_id"] = df["video_id"].astype(str).str.zfill(4)

    rows = []
    for split_name, video_ids in split.items():
        normalized_ids = [str(v).zfill(4) for v in video_ids]
        sub = df[df["video_id"].isin(normalized_ids)]
        row = {"split": split_name}
        for cls in REQUIRED_CLASSES:
            row[cls] = int((sub["label"] == cls).sum())
        row["total_frames"] = len(sub)
        row["n_videos"]     = len(video_ids)
        rows.append(row)
    return pd.DataFrame(rows).set_index("split")


def main():
    print("\nvalidate_split_report.py — Step 3: Independent Split Validation")

    split = load_split()
    df    = pd.read_csv(FRAME_LABELS_FILE)

    print("\n" + "=" * 65)
    print("  CHECK 1 — NO VIDEO-LEVEL LEAKAGE")
    print("=" * 65)
    no_overlap, overlaps = check_no_overlap(split)
    if no_overlap:
        print("  ✓ PASS — no video appears in more than one split.")
    else:
        print(f"  ✗ FAIL — videos in multiple splits: {overlaps}")

    print("\n" + "=" * 65)
    print("  CHECK 2 — CLASS COVERAGE (train / val / test)")
    print("=" * 65)
    coverage = check_class_coverage(df, split)
    print(coverage.to_string())

    all_pass = no_overlap
    print()
    for cls in REQUIRED_CLASSES:
        zero_splits = coverage.index[coverage[cls] == 0].tolist()
        if zero_splits:
            print(f"  ✗ FAIL — {cls} has ZERO frames in: {zero_splits}")
            all_pass = False
        else:
            counts = coverage[cls].to_dict()
            print(f"  ✓ PASS — {cls} present in all splits: {counts}")

    print("\n" + "=" * 65)
    if all_pass:
        print("  ✓ OVERALL: split_v2.json is VALID and ready for training.")
    else:
        print("  ✗ OVERALL: split_v2.json FAILED validation. Do not train on it.")
        print("    Re-run design_split.py with adjusted logic.")
    print("=" * 65 + "\n")

    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(REPORT_CSV)
    print(f"  Report saved → {REPORT_CSV}")

    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
