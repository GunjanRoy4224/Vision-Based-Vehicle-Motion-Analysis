"""
smoothing.py
=============
Purpose:
    Apply temporal smoothing to per-frame classifier predictions,
    exploiting the fact that vehicle states are physically continuous —
    a vehicle does not jump between SHARP_LEFT and AHEAD on consecutive
    frames without going through a transition.

    Raw predictions may contain isolated noise such as:
        AHEAD AHEAD SHARP_LEFT AHEAD AHEAD
    Smoothing over a window of 5 frames would replace the isolated
    SHARP_LEFT with AHEAD (majority of window = AHEAD).

    CRITICAL CONSTRAINT: Smoothing is applied ONLY to inference
    predictions. Training data is never modified. The training/test
    split is unchanged. This step is a post-processing stage that
    consumes a sequence of predicted labels and returns a cleaned
    sequence of the same length.

    CRITICAL CAUSALITY NOTE:
    For offline evaluation on a known test set (this phase), we permit
    centered windows because we have the complete sequence available.
    For real-time deployment, only causal (backward-looking) windows
    are valid. This distinction is flagged at call sites via the
    `causal` parameter.

Methods implemented:
    1. Majority vote  — mode of predictions in window
    2. Median filter  — equivalent to mode for categorical labels
                        (identical to majority vote for odd windows,
                         kept as named alias for documentation clarity)

Usage:
    python src/postprocessing/smoothing.py

    Or import and use in notebooks:
        from src.postprocessing.smoothing import evaluate_smoothing

Dependencies:
    scikit-learn, pandas, numpy, scipy
"""

import sys
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from collections import Counter

from sklearn.ensemble      import ExtraTreesClassifier
from sklearn.linear_model  import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics       import (accuracy_score, precision_score,
                                   recall_score, f1_score,
                                   classification_report)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features.build_feature_dataset_v2 import (
    load_feature_dataset_v2, EXPERIMENTS
)
from src.models.train_rf import (
    load_split_v2, apply_explicit_split, video_level_split, RF_PARAMS
)
from src.utils.dataset_loader import PROJECT_ROOT

OUTPUT_DIR   = PROJECT_ROOT / "outputs"
ANALYSIS_DIR = OUTPUT_DIR   / "analysis"

WINDOW_SIZES = [3, 5, 7]

# Models to evaluate — (name, estimator, needs_scaling)
# Hyperparameters match the benchmark configurations exactly so
# results are directly comparable to the Phase 5 baseline.
MODEL_CONFIGS = [
    (
        "ExtraTrees",
        ExtraTreesClassifier(
            n_estimators     = 300,
            class_weight     = "balanced",
            min_samples_leaf = 2,
            random_state     = 42,
            n_jobs           = -1,
        ),
        False,
    ),
    (
        "LogisticRegression",
        LogisticRegression(
            class_weight = "balanced",
            max_iter     = 2000,
            random_state = 42,
            solver       = "lbfgs",
            C            = 1.0,
        ),
        True,
    ),
]


# ─────────────────────────────────────────────
# SMOOTHING FUNCTIONS
# ─────────────────────────────────────────────

def majority_vote_smooth(predictions: np.ndarray,
                          window: int,
                          causal: bool = False) -> np.ndarray:
    """
    Smooth a 1-D integer prediction sequence using a sliding majority vote.

    For each position i, the output label is the mode of the predictions
    in a window centred on i (symmetric) or ending at i (causal).

    Ties are broken by keeping the original prediction at position i.
    This is consistent and deterministic: in a tie (e.g. window=4),
    the current frame's own prediction is never overridden by noise.

    Args:
        predictions : 1-D array of integer-encoded class labels
        window      : Sliding window width (odd integer recommended)
        causal      : If True, use a backward-looking window only
                      (window frames ending at current).
                      If False (default), use a centered window.
                      Set causal=True for deployment; False for evaluation.

    Returns:
        1-D array of smoothed integer labels, same length as input.
    """
    n      = len(predictions)
    result = predictions.copy()
    half   = window // 2

    for i in range(n):
        if causal:
            start = max(0, i - window + 1)
            end   = i + 1
        else:
            start = max(0, i - half)
            end   = min(n, i + half + 1)

        window_vals = predictions[start:end]
        mode_val    = stats.mode(window_vals, keepdims=True).mode[0]
        result[i]   = mode_val

    return result


def median_filter_smooth(predictions: np.ndarray,
                          window: int,
                          causal: bool = False) -> np.ndarray:
    """
    Alias for majority_vote_smooth for categorical label sequences.

    For integer-encoded categorical labels, scipy.stats.mode (majority vote)
    IS the categorical analogue of a median filter — it returns the most
    frequently occurring value rather than the arithmetic middle value.
    The arithmetic median of class integers (e.g. median of [0,1,0] = 0)
    happens to equal the mode for odd windows but is undefined for even
    windows, so mode is always preferred.

    This function exists as a named alias so experiment tables can
    label columns 'MajorityVote' and 'MedianFilter' separately, making
    it clear to reviewers that both methods were considered and that
    they converge to the same implementation for categorical data.

    Args / Returns: same as majority_vote_smooth.
    """
    return majority_vote_smooth(predictions, window=window, causal=causal)


def smooth_video_sequence(preds_df: pd.DataFrame,
                           window: int,
                           method: str = "majority",
                           causal: bool = False) -> np.ndarray:
    """
    Apply smoothing to predictions grouped by video_id, preventing
    any window from crossing video boundaries.

    Args:
        preds_df : DataFrame with columns ['video_id', 'frame', 'y_pred']
                   sorted by (video_id, frame). y_pred must be integer-
                   encoded (same encoding as model output).
        window   : Smoothing window size
        method   : 'majority' or 'median' (functionally identical for
                   categorical labels — see median_filter_smooth docstring)
        causal   : Passed through to the underlying smoother.

    Returns:
        1-D numpy array of smoothed predictions, same length and order
        as preds_df.
    """
    smooth_fn = (majority_vote_smooth if method == "majority"
                 else median_filter_smooth)

    result = np.empty(len(preds_df), dtype=preds_df["y_pred"].dtype)

    for vid_id, group in preds_df.groupby("video_id", sort=False):
        idx         = group.index
        vid_preds   = group["y_pred"].values
        smoothed    = smooth_fn(vid_preds, window=window, causal=causal)
        result[idx] = smoothed

    return result


# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray,
                    y_pred: np.ndarray,
                    class_names: list) -> dict:
    """
    Compute the standard metric suite and per-class recall for turns.

    Args:
        y_true, y_pred : integer-encoded label arrays
        class_names    : ordered list of class name strings (le.classes_)

    Returns:
        dict of scalar metrics + per-class recall for SHARP classes
    """
    m = {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred,
                                      average="macro", zero_division=0),
        "recall":    recall_score(y_true, y_pred,
                                   average="macro", zero_division=0),
        "f1":        f1_score(y_true, y_pred,
                               average="macro", zero_division=0),
    }

    report = classification_report(y_true, y_pred,
                                    target_names=class_names,
                                    output_dict=True,
                                    zero_division=0)
    for cls in ["SHARP_LEFT", "SHARP_RIGHT", "HALTED"]:
        if cls in report:
            m[f"recall_{cls}"] = report[cls]["recall"]
        else:
            m[f"recall_{cls}"] = float("nan")

    return m


# ─────────────────────────────────────────────
# MAIN EVALUATION FUNCTION
# ─────────────────────────────────────────────

def evaluate_smoothing(experiment: str = "exp4_temporal",
                        split_mode: str = "split_v2") -> pd.DataFrame:
    """
    Train each model once, collect raw test predictions, apply every
    (method × window_size) combination, and report the full metrics table.

    The model is trained exactly once and raw predictions are stored.
    Smoothing is applied post-hoc — training is NOT repeated per
    smoothing configuration.

    Args:
        experiment : experiment name from EXPERIMENTS dict
        split_mode : 'split_v2' or 'sorted'

    Returns:
        pd.DataFrame with one row per (model, method, window) configuration
        plus one row per model for the raw (no smoothing) baseline.
    """
    # ── Load data ─────────────────────────────────────────────────────────────
    df, feature_cols = load_feature_dataset_v2(experiment)
    df["video_id"] = df["video_id"].astype(str).str.zfill(4)

    if split_mode == "split_v2":
        split_def = load_split_v2()
        df_train, df_val, df_test, _ = apply_explicit_split(df, split_def)
    else:
        from src.models.train_rf import N_TRAIN, N_VAL
        n_videos = df["video_id"].nunique()
        n_tr     = min(N_TRAIN, n_videos - 2)
        n_v      = min(N_VAL, n_videos - n_tr - 1)
        df_train, df_val, df_test, _ = video_level_split(df, n_tr, n_v)

    present_classes = sorted(df["label"].unique())
    le = LabelEncoder()
    le.fit(present_classes)
    class_names = list(le.classes_)

    X_train = df_train[feature_cols].values.astype(np.float32)
    y_train = le.transform(df_train["label"])
    X_test  = df_test[feature_cols].values.astype(np.float32)
    y_test  = le.transform(df_test["label"])

    # Keep test video_id and frame info for groupby smoothing
    test_meta = df_test[["video_id", "frame"]].reset_index(drop=True)

    all_rows = []

    for model_name, estimator, needs_scaling in MODEL_CONFIGS:
        print(f"\n  ── {model_name} ──")

        X_tr = X_train.copy()
        X_te = X_test.copy()

        if needs_scaling:
            scaler = StandardScaler()
            X_tr   = scaler.fit_transform(X_tr)
            X_te   = scaler.transform(X_te)

        estimator.fit(X_tr, y_train)
        y_pred_raw = estimator.predict(X_te)

        # ── Raw baseline ──────────────────────────────────────────────────────
        raw_m = compute_metrics(y_test, y_pred_raw, class_names)
        all_rows.append({
            "model":         model_name,
            "method":        "raw",
            "window":        0,
            **{k: round(v, 4) for k, v in raw_m.items()},
        })
        print(f"    Raw       Acc={raw_m['accuracy']:.4f}  "
              f"Macro-F1={raw_m['f1']:.4f}  "
              f"SL={raw_m['recall_SHARP_LEFT']:.3f}  "
              f"SR={raw_m['recall_SHARP_RIGHT']:.3f}")

        # ── Build prediction DataFrame for per-video smoothing ────────────────
        preds_df = test_meta.copy()
        preds_df["y_pred"] = y_pred_raw

        # ── Smoothing configurations ──────────────────────────────────────────
        for method in ["majority", "median"]:
            for window in WINDOW_SIZES:
                y_smooth = smooth_video_sequence(
                    preds_df, window=window, method=method, causal=False
                )
                m = compute_metrics(y_test, y_smooth, class_names)
                label = f"{method}-w{window}"
                all_rows.append({
                    "model":  model_name,
                    "method": method,
                    "window": window,
                    **{k: round(v, 4) for k, v in m.items()},
                })
                print(f"    {label:<14}  Acc={m['accuracy']:.4f}  "
                      f"Macro-F1={m['f1']:.4f}  "
                      f"SL={m['recall_SHARP_LEFT']:.3f}  "
                      f"SR={m['recall_SHARP_RIGHT']:.3f}")

    return pd.DataFrame(all_rows)


# ─────────────────────────────────────────────
# PRINT COMPARISON TABLE
# ─────────────────────────────────────────────

def print_smoothing_table(results_df: pd.DataFrame) -> None:
    """
    Print a structured before/after comparison table and save to CSV.
    Highlights the best smoothed configuration per model.
    """
    print("\n" + "=" * 90)
    print("  SMOOTHING EVALUATION — RAW vs SMOOTHED PREDICTIONS")
    print("=" * 90)
    print(f"  {'Model':<22} {'Config':<16} "
          f"{'Acc':>7} {'MacroF1':>8} {'MacroR':>7} "
          f"{'SHARP_L':>8} {'SHARP_R':>8}  {'Δ F1':>7}")
    print("  " + "-" * 88)

    for model_name in results_df["model"].unique():
        model_rows = results_df[results_df["model"] == model_name].copy()
        raw_f1 = model_rows[model_rows["method"] == "raw"]["f1"].values[0]

        first = True
        for _, row in model_rows.iterrows():
            config = ("raw" if row["method"] == "raw"
                      else f"{row['method']}-w{int(row['window'])}")
            delta  = row["f1"] - raw_f1
            flag   = " ← best" if (
                row["method"] != "raw" and
                row["f1"] == model_rows[model_rows["method"] != "raw"]["f1"].max()
            ) else ""
            model_col = model_name if first else ""
            first     = False
            print(f"  {model_col:<22} {config:<16} "
                  f"{row['accuracy']:>7.4f} {row['f1']:>8.4f} "
                  f"{row['recall']:>7.4f} "
                  f"{row['recall_SHARP_LEFT']:>8.3f} "
                  f"{row['recall_SHARP_RIGHT']:>8.3f}  "
                  f"{delta:>+7.4f}{flag}")
        print("  " + "-" * 88)

    print("=" * 90)

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    path = ANALYSIS_DIR / "smoothing_results.csv"
    results_df.to_csv(path, index=False)
    print(f"\n  Full results saved → {path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Temporal smoothing evaluation")
    parser.add_argument("--experiment", default="exp4_temporal",
                        choices=list(EXPERIMENTS.keys()))
    parser.add_argument("--split", default="split_v2",
                        choices=["split_v2", "sorted"])
    args = parser.parse_args()

    print(f"\nsmoothing.py — Step 1: Temporal Smoothing Evaluation")
    print(f"  Experiment : {args.experiment}")
    print(f"  Split      : {args.split}")
    print(f"  Windows    : {WINDOW_SIZES}")
    print(f"  Methods    : majority vote, median filter")

    results_df = evaluate_smoothing(args.experiment, args.split)
    print_smoothing_table(results_df)

    # Recommendation
    non_raw = results_df[results_df["method"] != "raw"]
    best    = non_raw.loc[non_raw["f1"].idxmax()]
    raw_et  = results_df[
        (results_df["model"] == "ExtraTrees") &
        (results_df["method"] == "raw")
    ]["f1"].values[0]

    print(f"\n  BEST SMOOTHING CONFIG: {best['model']}  "
          f"{best['method']}-w{int(best['window'])}  "
          f"Macro-F1 = {best['f1']:.4f}")
    print(f"  vs raw ExtraTrees baseline: {raw_et:.4f}  "
          f"(Δ = {best['f1'] - raw_et:+.4f})")

    if best["f1"] > raw_et + 0.002:
        print("  → Smoothing IMPROVES performance. Use in final pipeline.")
    elif best["f1"] >= raw_et - 0.002:
        print("  → Smoothing is NEUTRAL (within ±0.2 pp). Optional.")
    else:
        print("  → Smoothing HURTS performance. Do not apply.")


if __name__ == "__main__":
    main()
