"""
train_rf.py  (V3 — multi-experiment + split_v2 support)
=========================================================
Purpose:
    Train and evaluate a Random Forest on any defined feature experiment.
    Produces accuracy, precision, recall, macro F1, confusion matrix,
    and feature importances.

    Experiments:
        exp1_baseline           4 features  (V1 only)
        exp2_v1_hist_spatial   20 features  (V1 + histogram + spatial)
        exp3_all               23 features  (all base feature groups)
        exp4_temporal          29 features  (exp3 + 6 rolling temporal)

    Split modes:
        --split sorted     Original sequential video split (legacy baseline)
        --split split_v2   Class-aware split from design_split.py (default)

Usage:
    python src/models/train_rf.py --experiment exp4_temporal --split split_v2
    python src/models/train_rf.py --experiment exp3_all --split split_v2
    python src/models/train_rf.py --all-experiments --split split_v2
    python src/models/train_rf.py --experiment exp1_baseline --dataset v1

    The --dataset flag selects which CSV to load:
        --dataset v1   uses feature_dataset.csv      (Phase 3 file, 4 features)
        --dataset v2   uses feature_dataset_v2.csv   (Phase 4 file, default)

Outputs:
    outputs/figures/rf_{experiment}.png
    outputs/figures/rf_importance_{experiment}.png
    Console: full metrics table + top-10 feature importances

Dependencies:
    pip install scikit-learn pandas numpy matplotlib seaborn
"""

import sys
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    confusion_matrix, classification_report,
)
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features.build_feature_dataset import (
    load_feature_dataset, FEATURE_DATASET_FILE
)
from src.features.build_feature_dataset_v2 import (
    load_feature_dataset_v2,
    FEATURE_DATASET_V2_FILE,
    EXPERIMENTS,
)
from src.utils.dataset_loader import DATA_DIR

SPLIT_V2_FILE = DATA_DIR / "processed" / "splits" / "split_v2.json"


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

V1_FEATURES = ["mean_dx", "mean_dy", "mean_magnitude", "std_magnitude"]

N_TRAIN = 12
N_VAL   = 3

RF_PARAMS = dict(
    n_estimators     = 300,
    max_depth        = None,
    min_samples_leaf = 2,
    class_weight     = "balanced",
    random_state     = 42,
    n_jobs           = -1,
)

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs"


# ─────────────────────────────────────────────
# SPLIT UTILITIES
# ─────────────────────────────────────────────

def video_level_split(df: pd.DataFrame, n_train: int, n_val: int):
    """
    Assign videos to splits by sorted order.
    Used for the legacy baseline and --split sorted mode.
    """
    all_videos = sorted(df["video_id"].unique())
    train_vids = all_videos[:n_train]
    val_vids   = all_videos[n_train : n_train + n_val]
    test_vids  = all_videos[n_train + n_val :]
    return (
        df[df["video_id"].isin(train_vids)].copy(),
        df[df["video_id"].isin(val_vids)].copy(),
        df[df["video_id"].isin(test_vids)].copy(),
        {"train": list(train_vids),
         "val":   list(val_vids),
         "test":  list(test_vids)},
    )


def load_split_v2() -> dict:
    """
    Load the class-aware video split produced by design_split.py.

    Returns:
        dict: {"train": [...], "val": [...], "test": [...]} — zero-padded strings

    Raises:
        FileNotFoundError if split_v2.json does not exist.
    """
    if not SPLIT_V2_FILE.exists():
        raise FileNotFoundError(
            f"split_v2.json not found at {SPLIT_V2_FILE}\n"
            "Run: python src/analysis/design_split.py"
        )
    with open(SPLIT_V2_FILE) as f:
        return json.load(f)


def apply_explicit_split(df: pd.DataFrame, split: dict):
    """
    Partition df using an explicit video_id -> split mapping from
    split_v2.json rather than the sorted-order heuristic.

    Normalises video_id to zero-padded 4-digit strings on both sides
    to prevent int/str dtype mismatches from silently producing empty
    partitions.

    Args:
        df    : full feature DataFrame with a 'video_id' column
        split : {"train": [...], "val": [...], "test": [...]}

    Returns:
        (df_train, df_val, df_test, split_info)
    """
    df = df.copy()
    df["video_id"] = df["video_id"].astype(str).str.zfill(4)

    train_vids = [str(v).zfill(4) for v in split["train"]]
    val_vids   = [str(v).zfill(4) for v in split["val"]]
    test_vids  = [str(v).zfill(4) for v in split["test"]]

    df_train = df[df["video_id"].isin(train_vids)].copy()
    df_val   = df[df["video_id"].isin(val_vids)].copy()
    df_test  = df[df["video_id"].isin(test_vids)].copy()

    return df_train, df_val, df_test, {
        "train": train_vids,
        "val":   val_vids,
        "test":  test_vids,
    }


# ─────────────────────────────────────────────
# TRAIN + EVALUATE
# ─────────────────────────────────────────────

def run_experiment(df: pd.DataFrame,
                   feature_cols: list,
                   experiment_name: str,
                   explicit_split: dict = None) -> dict:
    """
    Execute one full train/val/test cycle.

    Args:
        df              : feature DataFrame (from load_feature_dataset_v2)
        feature_cols    : list of column names to use as model input
        experiment_name : label for this run (used in output filenames)
        explicit_split  : if provided, uses apply_explicit_split() with this dict.
                          Pass load_split_v2() here for class-aware splits.
                          If None, falls back to sorted video_level_split().

    Returns:
        Results dict with metrics, confusion matrices, and importances.
    """
    present_classes = sorted(df["label"].unique())

    if explicit_split is not None:
        df_train, df_val, df_test, split_info = apply_explicit_split(
            df, explicit_split
        )
    else:
        n_videos = df["video_id"].nunique()
        n_train  = min(N_TRAIN, n_videos - 2)
        n_val    = min(N_VAL,   n_videos - n_train - 1)
        df_train, df_val, df_test, split_info = video_level_split(
            df, n_train, n_val
        )

    le = LabelEncoder()
    le.fit(present_classes)
    class_names = list(le.classes_)

    X_train = df_train[feature_cols].values
    y_train = le.transform(df_train["label"])
    X_val   = df_val[feature_cols].values
    y_val   = le.transform(df_val["label"])
    X_test  = df_test[feature_cols].values
    y_test  = le.transform(df_test["label"])

    print(f"  Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")
    print(f"  Classes: {class_names}")

    clf = RandomForestClassifier(**RF_PARAMS)
    clf.fit(X_train, y_train)

    def _metrics(X, y_true, split_label):
        y_pred = clf.predict(X)
        return {
            "split":     split_label,
            "accuracy":  accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred,
                                          average="macro", zero_division=0),
            "recall":    recall_score(y_true, y_pred,
                                       average="macro", zero_division=0),
            "f1":        f1_score(y_true, y_pred,
                                   average="macro", zero_division=0),
            "cm":        confusion_matrix(y_true, y_pred),
            "y_true":    y_true,
            "y_pred":    y_pred,
            "report":    classification_report(
                y_true, y_pred, target_names=class_names, zero_division=0
            ),
        }

    val_m  = _metrics(X_val,  y_val,  "Validation")
    test_m = _metrics(X_test, y_test, "Test")

    importances = clf.feature_importances_
    imp_std     = np.std(
        [t.feature_importances_ for t in clf.estimators_], axis=0
    )

    return {
        "experiment":   experiment_name,
        "feature_cols": feature_cols,
        "class_names":  class_names,
        "val":          val_m,
        "test":         test_m,
        "importances":  importances,
        "imp_std":      imp_std,
        "clf":          clf,
        "split_info":   split_info,
    }


# ─────────────────────────────────────────────
# PRINT RESULTS
# ─────────────────────────────────────────────

def print_results(res: dict) -> None:
    exp  = res["experiment"]
    val  = res["val"]
    test = res["test"]

    print(f"\n{'='*62}")
    print(f"  EXPERIMENT: {exp}  ({len(res['feature_cols'])} features)")
    print(f"{'='*62}")
    print(f"  {'Metric':<20} {'Validation':>12}  {'Test':>10}")
    print(f"  {'-'*18:<20} {'-'*10:>12}  {'-'*8:>10}")
    for metric in ["accuracy", "precision", "recall", "f1"]:
        v = val[metric]
        t = test[metric]
        print(f"  {metric.capitalize():<20} {v:>12.4f}  {t:>10.4f}")

    print(f"\n  Test Classification Report:")
    print(res["test"]["report"])

    print("  Feature importances (top 10):")
    cols  = res["feature_cols"]
    imps  = res["importances"]
    order = np.argsort(imps)[::-1]
    for rank, idx in enumerate(order[:10], 1):
        print(f"    {rank:>2}. {cols[idx]:<25} "
              f"{imps[idx]:.4f} ± {res['imp_std'][idx]:.4f}")


# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────

def save_confusion_matrix(res: dict) -> None:
    exp         = res["experiment"]
    class_names = res["class_names"]
    save_path   = OUTPUT_DIR / "confusion_matrices" / f"rf_{exp}.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, m, title in [
        (axes[0], res["val"],  "Validation"),
        (axes[1], res["test"], "Test"),
    ]:
        raw_cm   = m["cm"]
        row_sums = raw_cm.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        norm_cm  = raw_cm / row_sums
        n_cls    = raw_cm.shape[0]
        present  = class_names[:n_cls]

        sns.heatmap(
            norm_cm, annot=True, fmt=".2f",
            cmap="Blues", vmin=0, vmax=1,
            xticklabels=present, yticklabels=present,
            linewidths=0.5, ax=ax,
            annot_kws={"size": 10},
            cbar_kws={"shrink": 0.8},
        )
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("True",      fontsize=10)
        ax.tick_params(axis="x", rotation=20)
        ax.set_title(
            f"{title}\nAcc={m['accuracy']:.3f}  Macro-F1={m['f1']:.3f}",
            fontweight="bold", fontsize=10,
        )

    plt.suptitle(
        f"RF Confusion Matrix — {exp}\n"
        "(rows=true class, diagonal=correct, off-diagonal=confusion)",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    print(f"\n  Confusion matrix → {save_path}")
    plt.show()


def save_feature_importance(res: dict) -> None:
    exp       = res["experiment"]
    cols      = res["feature_cols"]
    imps      = res["importances"]
    std       = res["imp_std"]
    order     = np.argsort(imps)[::-1]
    save_path = OUTPUT_DIR / "figures" / f"rf_importance_{exp}.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    top_n     = min(15, len(cols))
    top_order = order[:top_n]

    fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.45)))
    ax.barh(
        range(top_n),
        imps[top_order],
        xerr=std[top_order],
        color="steelblue", edgecolor="white",
        error_kw={"ecolor": "gray", "linewidth": 1},
    )
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([cols[i] for i in top_order], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Impurity Decrease")
    ax.set_title(f"RF Feature Importances — {exp}\n(top {top_n})",
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    print(f"  Feature importance → {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# COMPARISON TABLE (--all-experiments)
# ─────────────────────────────────────────────

def print_comparison_table(all_results: list) -> None:
    print("\n" + "=" * 75)
    print("  EXPERIMENT COMPARISON TABLE")
    print("=" * 75)
    print(f"  {'Experiment':<32} {'Feats':>5}  "
          f"{'Val Acc':>8}  {'Val F1':>7}  "
          f"{'Test Acc':>9}  {'Test F1':>8}")
    print(f"  {'-'*30:<32} {'-'*4:>5}  "
          f"{'-'*7:>8}  {'-'*6:>7}  "
          f"{'-'*8:>9}  {'-'*7:>8}")

    best_test_f1 = max(r["test"]["f1"] for r in all_results)

    for res in all_results:
        n    = len(res["feature_cols"])
        va   = res["val"]["accuracy"]
        vf   = res["val"]["f1"]
        ta   = res["test"]["accuracy"]
        tf   = res["test"]["f1"]
        flag = " ← best" if abs(tf - best_test_f1) < 1e-6 else ""
        print(f"  {res['experiment']:<32} {n:>5}  "
              f"{va:>8.4f}  {vf:>7.4f}  "
              f"{ta:>9.4f}  {tf:>8.4f}{flag}")

    print("=" * 75)

    baseline_f1 = all_results[0]["test"]["f1"]
    improvement = best_test_f1 - baseline_f1
    print(f"\n  Baseline  Test Macro-F1 : {baseline_f1:.4f}")
    print(f"  Best      Test Macro-F1 : {best_test_f1:.4f}")
    print(f"  Total improvement       : {improvement:+.4f} "
          f"({improvement*100:.1f} pp)")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="RF Experiment Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/models/train_rf.py --experiment exp4_temporal --split split_v2
  python src/models/train_rf.py --experiment exp3_all --split split_v2
  python src/models/train_rf.py --all-experiments --split split_v2
  python src/models/train_rf.py --experiment exp1_baseline --dataset v1
        """
    )
    parser.add_argument(
        "--experiment", type=str, default="exp4_temporal",
        choices=list(EXPERIMENTS.keys()),
        help="Which feature experiment to run.",
    )
    parser.add_argument(
        "--all-experiments", action="store_true",
        help="Run all experiments and print comparison table.",
    )
    parser.add_argument(
        "--dataset", type=str, default="v2", choices=["v1", "v2"],
        help="v1 = feature_dataset.csv (4 features); v2 = feature_dataset_v2.csv (default).",
    )
    parser.add_argument(
        "--split", type=str, default="split_v2",
        choices=["sorted", "split_v2"],
        help=(
            "sorted   = original sequential video split (legacy baseline).\n"
            "split_v2 = class-aware split from design_split.py (default)."
        ),
    )
    args = parser.parse_args()

    # ── Resolve split ─────────────────────────────────────────────────────────
    explicit_split = None
    if args.split == "split_v2":
        explicit_split = load_split_v2()
        print(f"\nUsing class-aware split_v2.json:")
        print(f"  Train : {explicit_split['train']}")
        print(f"  Val   : {explicit_split['val']}")
        print(f"  Test  : {explicit_split['test']}")

    # ── Run all experiments ───────────────────────────────────────────────────
    if args.all_experiments:
        print("\nRunning all experiments on feature_dataset_v2.csv...\n")
        all_results = []
        for exp_name, feat_cols in EXPERIMENTS.items():
            suffix    = "_splitv2" if explicit_split is not None else ""
            run_label = f"{exp_name}{suffix}"
            print(f"\n{'─'*55}")
            print(f"  Starting: {run_label}  ({len(feat_cols)} features)")
            print(f"{'─'*55}")
            df, feature_cols = load_feature_dataset_v2(exp_name)
            res = run_experiment(
                df, feature_cols, run_label,
                explicit_split=explicit_split,
            )
            print_results(res)
            save_confusion_matrix(res)
            save_feature_importance(res)
            all_results.append(res)

        print_comparison_table(all_results)

    # ── Run single experiment ─────────────────────────────────────────────────
    else:
        exp_name = args.experiment
        suffix   = "_splitv2" if explicit_split is not None else ""
        run_label = f"{exp_name}{suffix}"
        print(f"\ntrain_rf.py — Experiment: {run_label}")

        if args.dataset == "v1":
            print(f"Loading V1 dataset: {FEATURE_DATASET_FILE}")
            df           = load_feature_dataset()
            feature_cols = V1_FEATURES
            run_label    = "exp1_baseline_v1csv"
        else:
            df, feature_cols = load_feature_dataset_v2(exp_name)

        res = run_experiment(
            df, feature_cols, run_label,
            explicit_split=explicit_split,
        )
        print_results(res)
        save_confusion_matrix(res)
        save_feature_importance(res)


if __name__ == "__main__":
    main()
