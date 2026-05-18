"""
boundary_error_analysis.py
===========================
Purpose:
    Determine whether model errors are concentrated near the start or
    end of annotated segments. If errors cluster at boundaries, the
    primary cause is label ambiguity (transition frames are genuinely
    ambiguous between two states) rather than feature inadequacy.

    This distinction is critical for deciding the next intervention:
        Boundary-concentrated errors → relabel transition frames
        Distributed errors           → improve features or model

    Implementation is pure diagnostic — no model retraining, no new
    features, no split changes. Reuses existing loaders throughout.

Inputs:
    annotations.csv                       (segment boundaries)
    outputs/analysis/misclassified_samples.csv  (from error_analysis.py)
    data/processed/splits/split_v2.json            (to restrict to test videos)

Outputs:
    outputs/analysis/boundary_error_report.md
    outputs/figures/boundary_error_distribution.png

Usage:
    python src/analysis/boundary_error_analysis.py

Dependencies:
    pandas, numpy, matplotlib (all already installed)
"""

import sys
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.dataset_loader       import ANNOTATIONS_FILE, PROJECT_ROOT
from src.models.train_rf             import load_split_v2
from src.annotation.image_annotations import FRAME_LABELS_FILE

ANALYSIS_DIR  = PROJECT_ROOT / "outputs" / "analysis"
FIGURES_DIR   = PROJECT_ROOT / "outputs" / "figures"
MISCLASS_CSV  = ANALYSIS_DIR / "misclassified_samples.csv"

BOUNDARY_THRESHOLDS = [5, 10, 20]
CLASS_ORDER         = ["AHEAD", "HALTED", "SHARP_LEFT", "SHARP_RIGHT"]


# ─────────────────────────────────────────────
# LOAD INPUTS
# ─────────────────────────────────────────────

def load_annotations() -> pd.DataFrame:
    """
    Load annotations.csv and return a clean segment DataFrame.
    Excludes BACKWARDS synthetic segments (video IDs starting with 'b').

    Returns:
        pd.DataFrame with columns:
            video_id, start_frame, end_frame, state, segment_length
    """
    if not ANNOTATIONS_FILE.exists():
        raise FileNotFoundError(
            f"annotations.csv not found at {ANNOTATIONS_FILE}\n"
            "Run the annotator first."
        )
    df = pd.read_csv(ANNOTATIONS_FILE)
    df.columns = df.columns.str.strip()

    # Normalise column names (handle 'from_frame'/'to_frame' variants)
    rename_map = {}
    if "from_frame" in df.columns:
        rename_map["from_frame"] = "start_frame"
    if "to_frame" in df.columns:
        rename_map["to_frame"] = "end_frame"
    if rename_map:
        df = df.rename(columns=rename_map)

    df["video_id"] = (
    df["video_id"]
      .astype(int)
      .astype(str)
      .str.zfill(4)
      )
    df["start_frame"]  = df["start_frame"].astype(int)
    df["end_frame"]    = df["end_frame"].astype(int)

    # Exclude synthetic BACKWARDS videos
    df = df[~df["video_id"].str.startswith("b")].copy()

    df["segment_length"] = df["end_frame"] - df["start_frame"] + 1
    return df.reset_index(drop=True)


def load_misclassified() -> pd.DataFrame:
    """
    Load misclassified_samples.csv produced by error_analysis.py.

    Returns:
        pd.DataFrame with columns:
            video_id, frame, true_label, predicted_label
    """
    if not MISCLASS_CSV.exists():
        raise FileNotFoundError(
            f"misclassified_samples.csv not found at {MISCLASS_CSV}\n"
            "Run error_analysis.py first:\n"
            "  python src/analysis/error_analysis.py"
        )
    df = pd.read_csv(MISCLASS_CSV)
    df["video_id"] = df["video_id"].astype(str).str.zfill(4)
    df["frame"]    = df["frame"].astype(int)
    return df


def load_all_test_frames(split_v2: dict) -> pd.DataFrame:
    """
    Load all labeled frames belonging to test videos from frame_labels.csv.
    Used to compute the denominator (total correctly classified frames)
    without rerunning the model.

    Returns:
        pd.DataFrame with columns: video_id, frame, label
    """
    if not FRAME_LABELS_FILE.exists():
        raise FileNotFoundError(
            f"frame_labels.csv not found at {FRAME_LABELS_FILE}\n"
            "Run: python src/annotation/image_annotations.py"
        )
    df = pd.read_csv(FRAME_LABELS_FILE)
    df["video_id"] = df["video_id"].astype(str).str.zfill(4)
    df["frame"]    = df["frame"].astype(int)

    test_vids = [str(v).zfill(4) for v in split_v2["test"]]
    return df[df["video_id"].isin(test_vids)].reset_index(drop=True)


# ─────────────────────────────────────────────
# BOUNDARY DISTANCE COMPUTATION
# ─────────────────────────────────────────────

def assign_boundary_distances(df_frames:  pd.DataFrame,
                               df_segments: pd.DataFrame) -> pd.DataFrame:
    """
    For each frame in df_frames, find its containing segment and compute:
        distance_from_start : frame - segment_start_frame
        distance_from_end   : segment_end_frame - frame
        segment_length      : length of the segment in frames
        state               : annotated state of the segment

    Frames not covered by any annotation are dropped (they have no
    ground-truth segment to measure distance from).

    Args:
        df_frames  : all test frames (video_id, frame, label)
        df_segments: annotation segments (video_id, start_frame,
                     end_frame, state, segment_length)

    Returns:
        df_frames enriched with boundary distance columns.
    """
    # Build a lookup: (video_id, frame) → segment row
    # Efficient approach: for each video, map each frame to its segment
    result_rows = []

    for video_id, vid_frames in df_frames.groupby("video_id"):
        vid_segs = df_segments[df_segments["video_id"] == video_id]
        if vid_segs.empty:
            continue

        for _, seg in vid_segs.iterrows():
            mask = (
                (vid_frames["frame"] >= seg["start_frame"]) &
                (vid_frames["frame"] <= seg["end_frame"])
            )
            matched = vid_frames[mask].copy()
            if matched.empty:
                continue

            matched["distance_from_start"] = (
                matched["frame"] - seg["start_frame"]
            )
            matched["distance_from_end"] = (
                seg["end_frame"] - matched["frame"]
            )
            matched["segment_length"] = seg["segment_length"]
            matched["segment_state"]  = seg["state"]
            result_rows.append(matched)

    if not result_rows:
        return pd.DataFrame()

    return pd.concat(result_rows, ignore_index=True)


# ─────────────────────────────────────────────
# ERROR BOUNDARY ANALYSIS
# ─────────────────────────────────────────────

def compute_boundary_stats(df_enriched:   pd.DataFrame,
                            df_misclass:   pd.DataFrame) -> dict:
    """
    Count how many errors fall within N frames of a segment boundary.

    Args:
        df_enriched : all test frames with boundary distances
        df_misclass : misclassified frames (video_id, frame, true_label)

    Returns:
        Nested dict:
            stats["overall"][threshold] = {"error_count", "error_pct",
                                           "correct_count"}
            stats["per_class"][class_name][threshold] = same
            stats["raw"] = merged DataFrame (for plotting)
    """
    # Merge misclassification flag onto enriched frame table
    df_err_keys = df_misclass[["video_id", "frame"]].copy()
    df_err_keys["is_error"] = True

    df_merged = df_enriched.merge(
        df_err_keys, on=["video_id", "frame"], how="left"
    )
    df_merged["is_error"] = df_merged["is_error"].fillna(False)

    total_errors   = df_merged["is_error"].sum()
    total_frames   = len(df_merged)
    total_correct  = total_frames - total_errors

    stats = {
        "overall":   {},
        "per_class": {cls: {} for cls in CLASS_ORDER},
        "total_errors":  int(total_errors),
        "total_frames":  int(total_frames),
        "total_correct": int(total_correct),
        "raw":           df_merged,
    }

    def _near_boundary(sub: pd.DataFrame, thresh: int) -> pd.Series:
        """True for rows within `thresh` frames of either boundary."""
        return (
            (sub["distance_from_start"] < thresh) |
            (sub["distance_from_end"]   < thresh)
        )

    # ── Overall stats ─────────────────────────────────────────────────────
    for thresh in BOUNDARY_THRESHOLDS:
        near     = _near_boundary(df_merged, thresh)
        err_near = (df_merged["is_error"] & near).sum()
        pct_of_errors = (100 * err_near / total_errors) if total_errors > 0 else 0.0
        pct_of_near   = (100 * err_near / near.sum())   if near.sum()   > 0 else 0.0
        stats["overall"][thresh] = {
            "error_count":      int(err_near),
            "error_pct_of_all": round(pct_of_errors, 1),
            "frames_near":      int(near.sum()),
            "pct_of_near":      round(pct_of_near,   1),
        }

    # ── Per-class stats ───────────────────────────────────────────────────
    for cls in CLASS_ORDER:
        cls_mask = df_merged["segment_state"] == cls
        sub_cls  = df_merged[cls_mask]
        cls_errors = sub_cls["is_error"].sum()

        for thresh in BOUNDARY_THRESHOLDS:
            near     = _near_boundary(sub_cls, thresh)
            err_near = (sub_cls["is_error"] & near).sum()
            pct      = (100 * err_near / cls_errors) if cls_errors > 0 else 0.0
            stats["per_class"][cls][thresh] = {
                "total_errors": int(cls_errors),
                "error_near":   int(err_near),
                "pct_of_class": round(pct, 1),
            }

    return stats


# ─────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────

def plot_boundary_distribution(df_merged: pd.DataFrame) -> None:
    """
    Two-panel histogram:
        Top panel   : distribution of distance_from_start for all errors
        Bottom panel: distance_from_end for all errors
    A vertical line marks each threshold (5, 10, 20 frames).
    """
    df_errors = df_merged[df_merged["is_error"]].copy()
    if df_errors.empty:
        print("  No errors to plot.")
        return

    # Cap distances at 50 for readability (long segments have many frames)
    cap = 50
    dist_start = df_errors["distance_from_start"].clip(upper=cap)
    dist_end   = df_errors["distance_from_end"].clip(upper=cap)

    fig = plt.figure(figsize=(14, 9))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

    colors_cls = {
        "AHEAD":       "#2196F3",
        "HALTED":      "#F44336",
        "SHARP_LEFT":  "#FF9800",
        "SHARP_RIGHT": "#9C27B0",
    }

    # ── Panel 1: overall distance from start ──────────────────────────────
    ax0 = fig.add_subplot(gs[0, :])
    bins = range(0, cap + 2, 1)
    ax0.hist(dist_start, bins=bins, color="steelblue", edgecolor="none",
             alpha=0.8, label="All errors")
    for thresh, col in zip(BOUNDARY_THRESHOLDS, ["tomato", "orange", "gold"]):
        ax0.axvline(thresh, color=col, linestyle="--", linewidth=1.5,
                    label=f"Threshold = {thresh}")
    ax0.set_xlabel("Distance from Segment START (frames, capped at 50)")
    ax0.set_ylabel("Error count")
    ax0.set_title(
        "Error Distribution by Distance from Segment START\n"
        "(spike near 0 = errors cluster at segment beginnings)",
        fontweight="bold"
    )
    ax0.legend(fontsize=8)

    # ── Panel 2: overall distance from end ────────────────────────────────
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.hist(dist_end, bins=bins, color="darkorange", edgecolor="none",
             alpha=0.8)
    for thresh, col in zip(BOUNDARY_THRESHOLDS, ["tomato", "orange", "gold"]):
        ax1.axvline(thresh, color=col, linestyle="--", linewidth=1.5)
    ax1.set_xlabel("Distance from Segment END (frames, capped at 50)")
    ax1.set_ylabel("Error count")
    ax1.set_title("Error Distribution by Distance from Segment END",
                   fontweight="bold")

    # ── Panel 3: per-class distance from start ────────────────────────────
    ax2 = fig.add_subplot(gs[1, 1])
    for cls in CLASS_ORDER:
        cls_errs = df_errors[df_errors["segment_state"] == cls]
        if cls_errs.empty:
            continue
        d = cls_errs["distance_from_start"].clip(upper=cap)
        ax2.hist(d.values, bins=range(0, 26, 1),
                 alpha=0.55, label=cls,
                 color=colors_cls.get(cls, "gray"),
                 edgecolor="none")
    for thresh, col in zip([5, 10], ["tomato", "orange"]):
        ax2.axvline(thresh, color=col, linestyle="--", linewidth=1.2)
    ax2.set_xlabel("Distance from Segment START (frames 0–25)")
    ax2.set_ylabel("Error count")
    ax2.set_title("Per-Class Errors Near Segment START\n(first 25 frames)",
                   fontweight="bold")
    ax2.legend(fontsize=7)

    plt.suptitle(
        "Boundary Error Distribution Analysis\n"
        "Champion LR Model — exp4_temporal — split_v2 test set",
        fontsize=13, fontweight="bold"
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / "boundary_error_distribution.png"
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved → {path.name}")


# ─────────────────────────────────────────────
# MARKDOWN REPORT
# ─────────────────────────────────────────────

def write_report(stats: dict, df_segments: pd.DataFrame) -> None:
    """
    Write the structured boundary error analysis markdown report.
    Answers the five diagnostic questions explicitly.
    """
    total_errors  = stats["total_errors"]
    total_frames  = stats["total_frames"]
    total_correct = stats["total_correct"]

    # ── Derive key metrics for conclusions ────────────────────────────────
    pct_within_10_start = stats["overall"][10]["error_pct_of_all"]
    pct_within_5_start  = stats["overall"][5]["error_pct_of_all"]

    # Combine start + end within 10 frames (union — some frames are within
    # 10 of both boundaries in short segments, but we count them once)
    df_raw     = stats["raw"]
    df_err_raw = df_raw[df_raw["is_error"]]
    near_either_10 = (
        (df_err_raw["distance_from_start"] < 10) |
        (df_err_raw["distance_from_end"]   < 10)
    ).sum()
    pct_near_either_10 = round(100 * near_either_10 / total_errors, 1) \
        if total_errors > 0 else 0.0

    # Expected random baseline: what % of ALL frames are within 10 of a boundary?
    all_near_10 = (
        (df_raw["distance_from_start"] < 10) |
        (df_raw["distance_from_end"]   < 10)
    ).sum()
    baseline_pct_10 = round(100 * all_near_10 / total_frames, 1) \
        if total_frames > 0 else 0.0

    concentration_ratio = (pct_near_either_10 / baseline_pct_10) \
        if baseline_pct_10 > 0 else 1.0

    lines = [
        "# Boundary Error Analysis Report",
        "## Champion Model: Logistic Regression — exp4_temporal — split_v2",
        "",
        "---",
        "",
        "## 1. Summary Statistics",
        "",
        f"| Property | Value |",
        f"|---|---|",
        f"| Total test frames | {total_frames:,} |",
        f"| Total errors (smoothed) | {total_errors:,} "
          f"({100*total_errors/total_frames:.1f}%) |",
        f"| Total correct | {total_correct:,} |",
        f"| Annotated segments analysed | {len(df_segments):,} |",
        "",
        "---",
        "",
        "## 2. Overall Boundary Concentration",
        "",
        "Errors within N frames of a segment boundary "
        "(START or END), as % of all errors:",
        "",
        "| Threshold | Errors Near Boundary | % of All Errors | "
          "% of All Frames at Same Distance | Concentration Ratio |",
        "|---|---|---|---|---|",
    ]

    for thresh in BOUNDARY_THRESHOLDS:
        o      = stats["overall"][thresh]
        # Frames within thresh of either boundary (all frames, not just errors)
        df_raw_t = df_raw.copy()
        near_all = (
            (df_raw_t["distance_from_start"] < thresh) |
            (df_raw_t["distance_from_end"]   < thresh)
        ).sum()
        base_pct = round(100 * near_all / total_frames, 1) if total_frames > 0 else 0
        ratio    = round(o["error_pct_of_all"] / base_pct, 2) if base_pct > 0 else "n/a"
        lines.append(
            f"| ±{thresh} frames | {o['error_count']:,} | "
            f"{o['error_pct_of_all']}% | {base_pct}% | {ratio}× |"
        )

    lines += [
        "",
        "> **Concentration ratio > 1.5** suggests non-random clustering.",
        f"> **±10 frame window covers {pct_near_either_10}% of errors "
          f"but only {baseline_pct_10}% of all frames** → ratio = "
          f"{concentration_ratio:.2f}×",
        "",
        "---",
        "",
        "## 3. Per-Class Boundary Error Table",
        "",
        "| Class | Total Errors | First5 | First10 | First20 | "
          "Last5 | Last10 | Last20 |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for cls in CLASS_ORDER:
        pc = stats["per_class"][cls]
        if not pc:
            continue
        total_cls = pc[5]["total_errors"]
        row = f"| {cls} | {total_cls} "
        for thresh in BOUNDARY_THRESHOLDS:
            row += f"| {pc[thresh]['error_near']} ({pc[thresh]['pct_of_class']}%) "
        # Last N frames = distance_from_end
        df_cls = df_err_raw[df_err_raw["segment_state"] == cls]
        for thresh in BOUNDARY_THRESHOLDS:
            n_last   = (df_cls["distance_from_end"] < thresh).sum()
            pct_last = round(100 * n_last / total_cls, 1) if total_cls > 0 else 0
            row += f"| {n_last} ({pct_last}%) "
        row += "|"
        lines.append(row)

    lines += [
        "",
        "---",
        "",
        "## 4. Conclusions",
        "",
        "### Q1: Are errors concentrated near segment boundaries?",
        "",
    ]

    if concentration_ratio >= 2.0:
        q1 = (
            f"**YES — strongly.** Errors are {concentration_ratio:.1f}× more "
            f"concentrated within ±10 frames of a boundary than expected by "
            "chance. This is a strong signal that transition frames between "
            "vehicle states are driving a disproportionate share of "
            "misclassifications."
        )
    elif concentration_ratio >= 1.5:
        q1 = (
            f"**YES — moderately.** Errors are {concentration_ratio:.1f}× more "
            "concentrated near boundaries than chance. Boundary ambiguity is "
            "a contributing factor but not the sole cause of errors."
        )
    else:
        q1 = (
            f"**NO.** Errors are distributed roughly uniformly across segment "
            f"positions (ratio = {concentration_ratio:.2f}×, close to 1.0). "
            "Label boundary ambiguity is NOT the primary error driver."
        )

    lines += [
        q1,
        "",
        "### Q2: What percentage of errors occur within 10 frames of a boundary?",
        "",
        f"**{pct_near_either_10}%** of all errors occur within 10 frames of "
        "either a segment start or segment end. For context, only "
        f"{baseline_pct_10}% of all test frames are within 10 frames of a "
        "boundary — so the error rate in boundary regions is "
        f"{concentration_ratio:.1f}× higher than in interior frames.",
        "",
        "### Q3: Is annotation ambiguity likely?",
        "",
    ]

    if concentration_ratio >= 1.8:
        q3 = (
            "**YES — annotation ambiguity is likely a significant factor.** "
            "The boundary concentration pattern is consistent with frames "
            "near state transitions being annotated as one class but "
            "displaying optical-flow patterns closer to the adjacent class. "
            "For example, a frame 2 positions before a SHARP_LEFT segment "
            "starts may already show slight directional bias but is labeled "
            "AHEAD — the model's prediction of SHARP_LEFT would be "
            "technically reasonable but counted as an error."
        )
    elif concentration_ratio >= 1.3:
        q3 = (
            "**POSSIBLY.** Moderate boundary concentration suggests annotation "
            "ambiguity plays a role, particularly for SHARP_LEFT and "
            "SHARP_RIGHT which have sharp perceptual transitions. However, "
            "it is not the dominant error driver — other factors (feature "
            "limitations, class imbalance) also contribute."
        )
    else:
        q3 = (
            "**UNLIKELY to be the primary cause.** Errors are distributed "
            "across segment interiors as well as boundaries, suggesting "
            "annotation quality is not the main bottleneck."
        )

    lines += [
        q3,
        "",
        "### Q4: Would relabeling transition frames likely improve Macro F1?",
        "",
    ]

    if concentration_ratio >= 1.8 and pct_near_either_10 >= 30:
        q4 = (
            "**YES — relabeling is likely to improve Macro F1.** "
            f"With {pct_near_either_10}% of errors within ±10 frames of a "
            "boundary, adding a short 'transition buffer' (discarding or "
            "separately annotating the 3–5 frames on each side of every "
            "state boundary) during training would remove the most ambiguous "
            "frames. Estimated impact: **+0.02–0.05 Macro F1**, with "
            "confidence proportional to how cleanly the transition frames "
            "can be identified."
        )
    elif concentration_ratio >= 1.3:
        q4 = (
            "**POSSIBLY — moderate expected gain.** Relabeling the transition "
            "frames most confidently misclassified (check "
            "`misclassified_samples.csv` for frames with "
            "`distance_from_start < 5` or `distance_from_end < 5`) may "
            "recover 1–2 pp of Macro F1. Lower confidence than a strongly "
            "concentrated result."
        )
    else:
        q4 = (
            "**UNLIKELY to be the highest-ROI intervention.** Relabeling "
            "boundary frames would address only a small fraction of total "
            "errors. Feature improvements or additional SHARP class "
            "annotations are more likely to improve Macro F1."
        )

    lines += [
        q4,
        "",
        "---",
        "",
        "## 5. Recommended Actions",
        "",
        "| Priority | Action | Justification |",
        "|---|---|---|",
    ]

    if concentration_ratio >= 1.8:
        actions = [
            ("HIGH", "Add 3-frame transition buffer: exclude frames within 3 of any boundary from training",
             f"Boundary concentration ratio = {concentration_ratio:.1f}×"),
            ("MED",  "Re-examine annotations for SHARP_LEFT segments < 20 frames long",
             "Short segments have high boundary/interior ratio — most frames are ambiguous"),
            ("MED",  "Increase smoothing window to 9 or 11",
             "Wider window covers more transition frames and applies majority vote over them"),
        ]
    else:
        actions = [
            ("MED",  "Review SHARP_LEFT/RIGHT per-class boundary stats above for targeted fix",
             f"Overall ratio = {concentration_ratio:.1f}× — class-specific ratios may be higher"),
            ("LOW",  "Add transition buffer only for SHARP_LEFT (highest confusion class)",
             "Targeted intervention minimises risk of removing valid training data"),
        ]

    for priority, action, justification in actions:
        lines.append(f"| {priority} | {action} | {justification} |")

    lines += [
        "",
        "---",
        "",
        "*Report generated by src/analysis/boundary_error_analysis.py*",
    ]

    path = ANALYSIS_DIR / "boundary_error_report.md"
    path.write_text(
    "\n".join(lines),
    encoding="utf-8")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\nboundary_error_analysis.py — Pure Diagnostic")
    print("  No model retraining. No new features. Analysis only.\n")

    # ── Load inputs ───────────────────────────────────────────────────────
    print("Loading inputs...")
    split_v2     = load_split_v2()
    df_segments  = load_annotations()
    df_misclass  = load_misclassified()
    df_all_test  = load_all_test_frames(split_v2)

    # Restrict segments to test videos only
    test_vids    = [str(v).zfill(4) for v in split_v2["test"]]
    df_segs_test = df_segments[
        df_segments["video_id"].isin(test_vids)
    ].copy()

    print(f"  Test videos          : {test_vids}")
    print(f"  Test frames          : {len(df_all_test):,}")
    print(f"  Misclassified frames : {len(df_misclass):,}")
    print(f"  Segments in test set : {len(df_segs_test):,}")

    # ── Compute boundary distances ────────────────────────────────────────
    print("\nAssigning boundary distances to test frames...")
    df_enriched = assign_boundary_distances(df_all_test, df_segs_test)
    if df_enriched.empty:
        print("ERROR: No frames matched to segments. Check video_id format "
              "consistency between frame_labels.csv and annotations.csv.")
        sys.exit(1)
    print(f"  Matched {len(df_enriched):,} frames to annotated segments.")

    # ── Compute statistics ────────────────────────────────────────────────
    print("\nComputing boundary error statistics...")
    stats = compute_boundary_stats(df_enriched, df_misclass)

    # ── Print summary to console ──────────────────────────────────────────
    print(f"\n{'='*62}")
    print(f"  BOUNDARY ERROR SUMMARY")
    print(f"{'='*62}")
    print(f"  Total test errors : {stats['total_errors']:,}")
    print(f"  Total test frames : {stats['total_frames']:,}")
    print()
    print(f"  {'Threshold':<15} {'Errors Near':>12}  {'% of Errors':>12}  {'All Frames Near':>16}")
    print(f"  {'-'*13:<15} {'-'*10:>12}  {'-'*10:>12}  {'-'*14:>16}")
    for thresh in BOUNDARY_THRESHOLDS:
        o       = stats["overall"][thresh]
        df_raw_ = stats["raw"]
        near_all = (
            (df_raw_["distance_from_start"] < thresh) |
            (df_raw_["distance_from_end"]   < thresh)
        ).sum()
        base_pct = round(100 * near_all / stats["total_frames"], 1)
        print(f"  {f'±{thresh} frames':<15} {o['error_count']:>12,}  "
              f"{o['error_pct_of_all']:>11.1f}%  {base_pct:>15.1f}%")

    print(f"\n  Per-class error counts near segment START (first 10 frames):")
    for cls in CLASS_ORDER:
        pc = stats["per_class"].get(cls, {})
        if not pc or 10 not in pc:
            continue
        total = pc[10]["total_errors"]
        near  = pc[10]["error_near"]
        pct   = pc[10]["pct_of_class"]
        print(f"    {cls:<15} total={total:>4}  near={near:>4} ({pct:>5.1f}%)")
    print(f"{'='*62}")

    # ── Generate outputs ──────────────────────────────────────────────────
    print("\nGenerating visualization...")
    plot_boundary_distribution(stats["raw"])

    print("Writing report...")
    write_report(stats, df_segs_test)

    print(f"\n{'='*55}")
    print(f"  BOUNDARY ANALYSIS COMPLETE")
    print(f"  Outputs:")
    print(f"    {ANALYSIS_DIR / 'boundary_error_report.md'}")
    print(f"    {FIGURES_DIR  / 'boundary_error_distribution.png'}")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
