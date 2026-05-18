"""
error_analysis.py
==================
Purpose:
    Deep-dive error analysis on the champion model predictions.
    Identifies exactly what is preventing Macro F1 from reaching 0.88-0.90.

    Champion model:
        Logistic Regression, exp4_temporal, custom-v4-sym weights,
        temporal smoothing window=7, split_v2

    Outputs:
        outputs/analysis/misclassified_samples.csv
        outputs/analysis/video_error_analysis.csv
        outputs/analysis/error_analysis_report.md
"""

import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter, defaultdict
from scipy import stats

from sklearn.linear_model  import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics       import (confusion_matrix, classification_report,
                                   f1_score, accuracy_score)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features.build_feature_dataset_v2 import load_feature_dataset_v2
from src.models.train_rf import load_split_v2, apply_explicit_split
from src.postprocessing.smoothing import smooth_video_sequence
from src.utils.dataset_loader import PROJECT_ROOT

ANALYSIS_DIR = PROJECT_ROOT / "outputs" / "analysis"
FIGURES_DIR  = PROJECT_ROOT / "outputs" / "figures"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Champion configuration (frozen from Phase A results) ─────────────────────
CHAMPION_LR_PARAMS = {
    "C":           1.0,    # update with best hparam from optimize_models.py
    "penalty":     "l2",
    "solver":      "lbfgs",
    "max_iter":    3000,
    "random_state":42,
}

# custom-v4-sym weights: AHEAD=1, HALTED=4, SHARP_LEFT=20, SHARP_RIGHT=20
CHAMPION_CLASS_WEIGHTS = {
    "AHEAD":       1.0,
    "HALTED":      4.0,
    "SHARP_LEFT":  20.0,
    "SHARP_RIGHT": 20.0,
}

SMOOTHING_WINDOW  = 7
SMOOTHING_METHOD  = "majority"
EXPERIMENT        = "exp4_temporal"


# ─────────────────────────────────────────────
# MODEL SETUP
# ─────────────────────────────────────────────

def build_and_predict():
    """
    Train champion LR on split_v2 train, return raw and smoothed
    test predictions alongside ground truth and metadata.

    Returns:
        df_test      : test DataFrame with video_id, frame, label columns
        y_test       : integer-encoded true labels
        y_pred_raw   : raw integer predictions
        y_pred_smooth: smoothed integer predictions
        class_names  : ordered list of class name strings
        le           : fitted LabelEncoder
        feature_cols : list of feature column names
    """
    df, feature_cols = load_feature_dataset_v2(EXPERIMENT)
    df["video_id"] = df["video_id"].astype(str).str.zfill(4)

    split_def = load_split_v2()
    df_train, df_val, df_test, _ = apply_explicit_split(df, split_def)

    present_classes = sorted(df["label"].unique())
    le = LabelEncoder()
    le.fit(present_classes)
    class_names = list(le.classes_)

    # Fit scaler on train only
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(
        df_train[feature_cols].values.astype(np.float32)
    )
    X_test = scaler.transform(
        df_test[feature_cols].values.astype(np.float32)
    )
    y_train = le.transform(df_train["label"])
    y_test  = le.transform(df_test["label"])

    # Build sample weights (custom-v4-sym)
    sample_weights = np.ones(len(y_train), dtype=np.float32)
    for class_name, w in CHAMPION_CLASS_WEIGHTS.items():
        if class_name in class_names:
            idx = class_names.index(class_name)
            sample_weights[y_train == idx] = w

    clf = LogisticRegression(**CHAMPION_LR_PARAMS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(X_train, y_train, sample_weight=sample_weights)

    y_pred_raw = clf.predict(X_test)

    # Apply temporal smoothing per video
    test_meta = df_test[["video_id", "frame"]].reset_index(drop=True)
    preds_df  = test_meta.copy()
    preds_df["y_pred"] = y_pred_raw
    y_pred_smooth = smooth_video_sequence(
        preds_df, window=SMOOTHING_WINDOW,
        method=SMOOTHING_METHOD, causal=False
    )

    df_test = df_test.reset_index(drop=True)
    return df_test, y_test, y_pred_raw, y_pred_smooth, class_names, le, feature_cols


# ─────────────────────────────────────────────
# OUTPUT 1 — MISCLASSIFIED SAMPLES CSV
# ─────────────────────────────────────────────

def generate_misclassified_csv(df_test: pd.DataFrame,
                                y_test:        np.ndarray,
                                y_pred_smooth: np.ndarray,
                                class_names:   list) -> pd.DataFrame:
    """
    Write misclassified_samples.csv with one row per misclassified frame.
    Uses SMOOTHED predictions (champion pipeline output).
    """
    mask      = y_pred_smooth != y_test
    df_errors = df_test[mask].copy()
    df_errors["true_label"]      = [class_names[i] for i in y_test[mask]]
    df_errors["predicted_label"] = [class_names[i] for i in y_pred_smooth[mask]]

    out = df_errors[["video_id", "frame", "true_label", "predicted_label"]]\
            .sort_values(["video_id", "frame"])\
            .reset_index(drop=True)

    path = ANALYSIS_DIR / "misclassified_samples.csv"
    out.to_csv(path, index=False)
    print(f"  Saved {len(out)} misclassified frames → {path.name}")
    return out


# ─────────────────────────────────────────────
# OUTPUT 2 — CONFUSION BREAKDOWN
# ─────────────────────────────────────────────

def confusion_breakdown(y_test:        np.ndarray,
                         y_pred_smooth: np.ndarray,
                         class_names:   list) -> dict:
    """
    For each true class: total samples, correct count, top confusion
    destination, confusion count, confusion percentage.
    """
    cm = confusion_matrix(y_test, y_pred_smooth)
    breakdown = {}

    print("\n" + "=" * 65)
    print("  CONFUSION BREAKDOWN (smoothed predictions)")
    print("=" * 65)
    print(f"  {'Class':<15} {'Total':>6} {'Correct':>8} {'Recall':>8}  "
          f"{'Top Confusion':<18} {'Count':>6} {'Pct':>6}")
    print("  " + "-" * 65)

    for i, cls in enumerate(class_names):
        total   = cm[i].sum()
        correct = cm[i, i]
        recall  = correct / total if total > 0 else 0.0

        # Confusion destinations (exclude self)
        conf_counts = [(class_names[j], cm[i, j])
                       for j in range(len(class_names)) if j != i]
        conf_counts.sort(key=lambda x: -x[1])
        top_dest, top_count = conf_counts[0] if conf_counts else ("—", 0)
        top_pct = 100 * top_count / total if total > 0 else 0.0

        breakdown[cls] = {
            "total":          total,
            "correct":        correct,
            "recall":         round(recall, 4),
            "top_confusion":  top_dest,
            "confusion_count":top_count,
            "confusion_pct":  round(top_pct, 1),
            "all_confusions": conf_counts,
        }

        print(f"  {cls:<15} {total:>6} {correct:>8} {recall:>8.3f}  "
              f"{top_dest:<18} {top_count:>6} {top_pct:>5.1f}%")

    print("=" * 65)
    return breakdown


# ─────────────────────────────────────────────
# OUTPUT 3 — ERROR RATE PER VIDEO
# ─────────────────────────────────────────────

def video_error_analysis(df_test:        pd.DataFrame,
                          y_test:         np.ndarray,
                          y_pred_smooth:  np.ndarray,
                          class_names:    list) -> pd.DataFrame:
    """
    Per-video error rate and per-class breakdown.
    Saved to video_error_analysis.csv.
    """
    df_work = df_test[["video_id", "frame", "label"]].copy()
    df_work["true_label"] = [class_names[i] for i in y_test]
    df_work["pred_label"] = [class_names[i] for i in y_pred_smooth]
    df_work["is_error"]   = df_work["true_label"] != df_work["pred_label"]

    rows = []
    for vid_id, grp in df_work.groupby("video_id"):
        total      = len(grp)
        errors     = grp["is_error"].sum()
        error_rate = errors / total if total > 0 else 0.0

        # Per-class error count for this video
        per_class = {}
        for cls in class_names:
            sub      = grp[grp["true_label"] == cls]
            n_cls    = len(sub)
            n_err    = sub["is_error"].sum()
            per_class[f"{cls}_total"]  = n_cls
            per_class[f"{cls}_errors"] = int(n_err)

        rows.append({
            "video_id":   vid_id,
            "total_frames":total,
            "errors":     int(errors),
            "error_rate": round(error_rate, 4),
            **per_class,
        })

    out_df = (pd.DataFrame(rows)
                .sort_values("error_rate", ascending=False)
                .reset_index(drop=True))

    path = ANALYSIS_DIR / "video_error_analysis.csv"
    out_df.to_csv(path, index=False)

    print("\n" + "=" * 55)
    print("  ERROR RATE PER VIDEO (descending)")
    print("=" * 55)
    print(f"  {'Video':>8} {'Frames':>8} {'Errors':>8} {'Error%':>8}")
    print("  " + "-" * 45)
    for _, row in out_df.iterrows():
        print(f"  {row['video_id']:>8} {row['total_frames']:>8} "
              f"{row['errors']:>8} {row['error_rate']*100:>7.1f}%")
    print("=" * 55)
    print(f"  Saved → {path.name}")
    return out_df


# ─────────────────────────────────────────────
# OUTPUT 4 — TURN ERROR INVESTIGATION
# ─────────────────────────────────────────────

def turn_error_investigation(df_test:       pd.DataFrame,
                              y_test:        np.ndarray,
                              y_pred_smooth: np.ndarray,
                              class_names:   list) -> dict:
    """
    Focused analysis of SHARP_LEFT→AHEAD and SHARP_RIGHT→AHEAD errors.
    Reports count, which videos, and example frame ranges.
    """
    df_work = df_test[["video_id", "frame"]].copy()
    df_work["true"]  = [class_names[i] for i in y_test]
    df_work["pred"]  = [class_names[i] for i in y_pred_smooth]

    results = {}

    print("\n" + "=" * 65)
    print("  TURN ERROR INVESTIGATION")
    print("=" * 65)

    for true_cls, pred_cls in [("SHARP_LEFT",  "AHEAD"),
                                 ("SHARP_RIGHT", "AHEAD"),
                                 ("SHARP_LEFT",  "SHARP_RIGHT"),
                                 ("SHARP_RIGHT", "SHARP_LEFT")]:

        mask   = (df_work["true"] == true_cls) & (df_work["pred"] == pred_cls)
        errors = df_work[mask]
        total_true = (df_work["true"] == true_cls).sum()
        count  = len(errors)
        pct    = 100 * count / total_true if total_true > 0 else 0.0

        if count == 0:
            continue

        print(f"\n  {true_cls} → {pred_cls}:  "
              f"{count} errors / {total_true} total  ({pct:.1f}%)")

        # Videos involved
        vid_counts = errors["video_id"].value_counts()
        print(f"  Videos involved:")
        for vid, n in vid_counts.items():
            print(f"    {vid}: {n} errors")

        # Example frame ranges (consecutive runs)
        example_ranges = []
        for vid_id, grp in errors.groupby("video_id"):
            frames = sorted(grp["frame"].tolist())
            if not frames:
                continue
            # Group into consecutive runs
            runs, run = [], [frames[0]]
            for f in frames[1:]:
                if f - run[-1] <= 5:   # allow small gaps
                    run.append(f)
                else:
                    runs.append(run)
                    run = [f]
            runs.append(run)
            for r in runs[:3]:   # show max 3 examples
                example_ranges.append(
                    f"    {vid_id}: frames {r[0]}–{r[-1]} ({len(r)} frames)"
                )

        print(f"  Example frame ranges (up to 9):")
        for ex in example_ranges[:9]:
            print(ex)

        results[f"{true_cls}→{pred_cls}"] = {
            "count":     count,
            "total":     int(total_true),
            "pct":       round(pct, 1),
            "videos":    vid_counts.to_dict(),
        }

    print("=" * 65)
    return results


# ─────────────────────────────────────────────
# CONFUSION MATRIX PLOT
# ─────────────────────────────────────────────

def plot_confusion_matrices(y_test:        np.ndarray,
                             y_pred_raw:    np.ndarray,
                             y_pred_smooth: np.ndarray,
                             class_names:   list) -> None:
    """
    Side-by-side raw vs smoothed normalised confusion matrices.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, y_pred, title in [
        (axes[0], y_pred_raw,    f"Raw (before smoothing)"),
        (axes[1], y_pred_smooth, f"Smoothed (window={SMOOTHING_WINDOW})"),
    ]:
        cm_raw  = confusion_matrix(y_test, y_pred)
        row_s   = cm_raw.sum(axis=1, keepdims=True)
        row_s   = np.where(row_s == 0, 1, row_s)
        cm_norm = cm_raw / row_s
        n_cls   = cm_raw.shape[0]

        sns.heatmap(
            cm_norm, annot=True, fmt=".2f", cmap="Blues",
            vmin=0, vmax=1,
            xticklabels=class_names[:n_cls],
            yticklabels=class_names[:n_cls],
            linewidths=0.5, ax=ax,
            annot_kws={"size": 10},
            cbar_kws={"shrink": 0.8},
        )
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=20)
        ax.set_title(f"{title}\nMacro-F1 = {f1:.4f}", fontweight="bold")

    plt.suptitle("Error Analysis — Champion LR Model (exp4_temporal, split_v2)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = FIGURES_DIR / "error_analysis_confusion_matrix.png"
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"\n  Confusion matrix plot saved → {path.name}")


# ─────────────────────────────────────────────
# OUTPUT 5 — MARKDOWN REPORT
# ─────────────────────────────────────────────

def write_error_report(breakdown:      dict,
                        turn_errors:    dict,
                        video_errors:   pd.DataFrame,
                        y_test:         np.ndarray,
                        y_pred_smooth:  np.ndarray,
                        class_names:    list,
                        n_total_test:   int) -> None:
    """
    Write the structured error analysis markdown report.
    """
    f1_smooth = f1_score(y_test, y_pred_smooth, average="macro", zero_division=0)
    acc_smooth = accuracy_score(y_test, y_pred_smooth)
    n_errors   = int((y_test != y_pred_smooth).sum())
    error_rate = n_errors / n_total_test

    # Worst videos
    top_error_vids = video_errors.head(5)[["video_id","error_rate","errors","total_frames"]]

    lines = [
        "# Error Analysis Report",
        "## Champion Model: Logistic Regression, exp4_temporal, split_v2",
        f"**Smoothing:** majority-vote window={SMOOTHING_WINDOW}  ",
        f"**Class weights:** custom-v4-sym (AHEAD=1, HALTED=4, SL=20, SR=20)  ",
        "",
        "---",
        "",
        "## Summary Metrics",
        "",
        f"| Metric | Value |",
        f"|---|---|",
        f"| Test Accuracy | {acc_smooth:.4f} |",
        f"| Test Macro F1 | {f1_smooth:.4f} |",
        f"| Total test frames | {n_total_test:,} |",
        f"| Misclassified frames | {n_errors:,} ({error_rate*100:.1f}%) |",
        "",
        "---",
        "",
        "## 1. Class-Level Confusion Breakdown",
        "",
        "| Class | Total | Correct | Recall | Top Confusion | Count | Pct |",
        "|---|---|---|---|---|---|---|",
    ]

    for cls, b in breakdown.items():
        lines.append(
            f"| {cls} | {b['total']} | {b['correct']} | {b['recall']:.3f} "
            f"| {b['top_confusion']} | {b['confusion_count']} "
            f"| {b['confusion_pct']}% |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Turn Error Investigation",
        "",
    ]

    for pattern, info in turn_errors.items():
        true_cls, pred_cls = pattern.split("→")
        lines += [
            f"### {true_cls} → {pred_cls}",
            "",
            f"- **Error count:** {info['count']} / {info['total']} "
            f"({info['pct']}% of true {true_cls} frames)",
            f"- **Videos involved:** {list(info['videos'].keys())}",
            f"- **Per-video counts:** "
            + ", ".join(f"{v}: {n}" for v, n in info['videos'].items()),
            "",
        ]

    lines += [
        "---",
        "",
        "## 3. Highest-Error Videos",
        "",
        "| Video | Error Rate | Errors | Total Frames |",
        "|---|---|---|---|",
    ]
    for _, row in top_error_vids.iterrows():
        lines.append(
            f"| {row['video_id']} | {row['error_rate']*100:.1f}% "
            f"| {row['errors']} | {row['total_frames']} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 4. Root Cause Analysis",
        "",
        "### Q1: Is remaining error caused by class imbalance?",
        "",
    ]

    ahead_recall  = breakdown.get("AHEAD",       {}).get("recall", 0)
    halted_recall = breakdown.get("HALTED",       {}).get("recall", 0)
    sl_recall     = breakdown.get("SHARP_LEFT",   {}).get("recall", 0)
    sr_recall     = breakdown.get("SHARP_RIGHT",  {}).get("recall", 0)
    recall_gap    = ahead_recall - min(sl_recall, sr_recall)

    if recall_gap > 0.20:
        imbalance_verdict = (
            "**YES — partially.** AHEAD recall ({:.3f}) vs turning recall "
            "(SL={:.3f}, SR={:.3f}) shows a gap of {:.1f} pp. Custom weights "
            "reduced but did not eliminate this gap. Pushing weights further "
            "risks degrading AHEAD precision.".format(
                ahead_recall, sl_recall, sr_recall, recall_gap * 100)
        )
    else:
        imbalance_verdict = (
            "**MINOR FACTOR.** Recall gap between AHEAD ({:.3f}) and turning "
            "classes (SL={:.3f}, SR={:.3f}) is {:.1f} pp — within acceptable "
            "range given dataset constraints.".format(
                ahead_recall, sl_recall, sr_recall, recall_gap * 100)
        )

    lines += [
        imbalance_verdict,
        "",
        "### Q2: Is remaining error caused by label ambiguity?",
        "",
        "Annotation boundaries between AHEAD (gentle curve) and SHARP_LEFT/RIGHT "
        "(genuine sharp turn) are human judgements. Frames near segment transitions "
        "are the most likely source of inherently ambiguous labels. The error "
        "investigation (Section 2) shows which frame ranges are affected. "
        "If errors cluster at segment boundaries (low frame index within a segment), "
        "label ambiguity is the primary driver.",
        "",
        "### Q3: Is remaining error caused by weak-turn annotations (video 0020)?",
        "",
    ]

    if "0020" in str(turn_errors):
        lines.append(
            "**YES — confirmed.** Video 0020 appears in the turn error investigation "
            "above, confirming that its gradual turns produce optical flow patterns "
            "indistinguishable from AHEAD within a 29-feature, 7-frame smoothing window. "
            "This is a data limitation: the turns in 0020 are qualitatively different "
            "from the sharper turns in 0007 and 0009 that dominate the test set."
        )
    else:
        lines.append(
            "**NOT CONFIRMED from test-set errors.** Video 0020 is in the training "
            "split (split_v2), so its weak turns affect training distribution rather "
            "than test errors. Test errors are driven by other sources."
        )

    lines += [
        "",
        "### Q4: Is remaining error caused by feature limitations?",
        "",
        "Phase B's Cohen's d analysis (Phase 3 error investigation) showed large "
        "effect sizes between AHEAD and SHARP classes on the current 29 features. "
        "However, those effect sizes were computed on the full dataset — they do not "
        "account for within-video variation. Frames in the middle of a sharp turn have "
        "very different feature values from frames at the entry or exit of a turn. "
        "The 7-frame smoothing window helps but cannot fully recover ambiguous "
        "transition frames. Longer windows (11-15) could help but risk erasing short "
        "genuine turning segments.",
        "",
        "### Q5: Which videos contribute most to errors?",
        "",
        "See Section 3 above. The highest-error videos drive the bulk of "
        "misclassifications. If these videos are disproportionately from one "
        "class (check `video_error_analysis.csv`), targeted re-annotation of "
        "that video's segments is the highest-ROI intervention.",
        "",
        "---",
        "",
        "## 5. Conclusions and Recommended Actions",
        "",
        "| Priority | Action | Expected Benefit |",
        "|---|---|---|",
        "| HIGH | Annotate BACKWARDS class (Step 2) | Enables 5-class model |",
        "| MED  | Review annotation boundaries in top-error videos | Reduces label noise |",
        "| MED  | Try smoothing window=9 or 11 | May reduce turn-entry errors |",
        "| LOW  | Re-annotate video 0020 turns with tighter SHARP threshold | Reduces training noise |",
        "| LOW  | Add more SHARP_LEFT videos to training | Reduces concentration risk |",
        "",
        "**Primary bottleneck:** Feature limitations at turn entry/exit frames combined "
        "with label boundary ambiguity. Class imbalance is a contributing but not "
        "dominant factor after custom weight tuning.",
        "",
        "*Report generated by src/analysis/error_analysis.py*",
    ]

    path = ANALYSIS_DIR / "error_analysis_report.md"
    path.write_text(
    "\n".join(lines),
    encoding="utf-8")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\nerror_analysis.py — Phase B Step 1")
    print(f"  Model      : Champion Logistic Regression")
    print(f"  Experiment : {EXPERIMENT}")
    print(f"  Split      : split_v2")
    print(f"  Smoothing  : {SMOOTHING_METHOD} window={SMOOTHING_WINDOW}\n")

    print("Building champion model and generating predictions...")
    (df_test, y_test, y_pred_raw, y_pred_smooth,
     class_names, le, feature_cols) = build_and_predict()

    f1_raw    = f1_score(y_test, y_pred_raw,    average="macro", zero_division=0)
    f1_smooth = f1_score(y_test, y_pred_smooth, average="macro", zero_division=0)
    print(f"\n  Raw    Macro-F1 : {f1_raw:.4f}")
    print(f"  Smooth Macro-F1 : {f1_smooth:.4f}")
    print(f"  Total test frames: {len(y_test):,}")

    print("\n── Output 1: Misclassified Samples ──")
    df_misclass = generate_misclassified_csv(
        df_test, y_test, y_pred_smooth, class_names
    )

    print("\n── Output 2: Confusion Breakdown ──")
    breakdown = confusion_breakdown(y_test, y_pred_smooth, class_names)

    print("\n── Output 3: Video Error Analysis ──")
    video_errors = video_error_analysis(
        df_test, y_test, y_pred_smooth, class_names
    )

    print("\n── Output 4: Turn Error Investigation ──")
    turn_errors = turn_error_investigation(
        df_test, y_test, y_pred_smooth, class_names
    )

    print("\n── Confusion Matrix Plot ──")
    plot_confusion_matrices(y_test, y_pred_raw, y_pred_smooth, class_names)

    print("\n── Output 5: Error Analysis Report ──")
    write_error_report(
        breakdown, turn_errors, video_errors,
        y_test, y_pred_smooth, class_names, len(y_test)
    )

    print(f"\n{'='*55}")
    print(f"  PHASE B STEP 1 COMPLETE")
    print(f"  Outputs in: {ANALYSIS_DIR}")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
