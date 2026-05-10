"""
benchmark_models.py
====================
Purpose:
    Compare five classifiers on the same feature set, split, and
    evaluation protocol so that any performance difference is
    attributable only to the model, not to data or split variation.

    Models compared:
        Logistic Regression     linear baseline; needs StandardScaler
        ExtraTrees              faster/more random variant of RF
        Random Forest           current best model (reference)
        GradientBoosting        sklearn's GBDT (no install needed)
        XGBoost                 if installed; gracefully skipped if not

    All models:
        - Use class_weight='balanced' (or equivalent) for imbalance
        - Use the same split loaded from split_v2.json
        - Are evaluated with the same metric suite

    Important: LR and SVM are scale-sensitive. A StandardScaler is
    fitted on TRAIN ONLY and applied to val/test — never fitted on
    the full dataset, which would leak test-set statistics.

Usage:
    python src/models/benchmark_models.py --experiment exp4_temporal --split split_v2
    python src/models/benchmark_models.py --experiment exp3_all --split split_v2

Output:
    outputs/analysis/model_benchmark_{experiment}.csv
    outputs/confusion_matrices/benchmark_{model}_{experiment}.png
    Console: comparison table sorted by test Macro F1

Dependencies:
    pip install scikit-learn pandas numpy matplotlib seaborn
    pip install xgboost  (optional)
"""

import sys
import json
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import (RandomForestClassifier,
                                     ExtraTreesClassifier,
                                     GradientBoostingClassifier)
from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.metrics         import (accuracy_score, precision_score,
                                     recall_score, f1_score,
                                     confusion_matrix, classification_report)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features.build_feature_dataset_v2 import (
    load_feature_dataset_v2, EXPERIMENTS
)
from src.models.train_rf import load_split_v2, apply_explicit_split, video_level_split
from src.utils.dataset_loader import PROJECT_ROOT, DATA_DIR

OUTPUT_DIR   = PROJECT_ROOT / "outputs"
ANALYSIS_DIR = OUTPUT_DIR / "analysis"
CM_DIR       = OUTPUT_DIR / "confusion_matrices"

N_TRAIN = 12
N_VAL   = 3


# ─────────────────────────────────────────────
# MODEL REGISTRY
# ─────────────────────────────────────────────

def build_model_registry() -> dict:
    """
    Return a dict of {model_name: (estimator, needs_scaling)}.

    needs_scaling=True means a StandardScaler will be fitted on the
    train split and applied to val/test before this model trains.
    Tree-based models (RF, ET, GBM, XGB) don't need scaling.
    """
    registry = {}

    # ── Logistic Regression ───────────────────────────────────────────────────
    registry["LogisticRegression"] = (
        LogisticRegression(
            class_weight = "balanced",
            max_iter     = 2000,
            random_state = 42,
            solver       = "lbfgs",
            C            = 1.0,
        ),
        True,   # needs scaling
    )

    # ── Extra Trees ───────────────────────────────────────────────────────────
    registry["ExtraTrees"] = (
        ExtraTreesClassifier(
            n_estimators     = 300,
            class_weight     = "balanced",
            min_samples_leaf = 2,
            random_state     = 42,
            n_jobs           = -1,
        ),
        False,
    )

    # ── Random Forest (reference) ─────────────────────────────────────────────
    registry["RandomForest"] = (
        RandomForestClassifier(
            n_estimators     = 300,
            class_weight     = "balanced",
            min_samples_leaf = 2,
            random_state     = 42,
            n_jobs           = -1,
        ),
        False,
    )

    # ── Gradient Boosting ─────────────────────────────────────────────────────
    # sklearn GBM doesn't support class_weight — use sample_weight instead.
    # We compute sample weights in run_benchmark() based on class frequencies.
    registry["GradientBoosting"] = (
        GradientBoostingClassifier(
            n_estimators    = 200,
            max_depth       = 4,
            learning_rate   = 0.1,
            subsample       = 0.8,
            random_state    = 42,
        ),
        False,
    )

    # ── XGBoost (optional) ────────────────────────────────────────────────────
    try:
        from xgboost import XGBClassifier
        registry["XGBoost"] = (
            XGBClassifier(
                n_estimators    = 200,
                max_depth       = 4,
                learning_rate   = 0.1,
                subsample       = 0.8,
                random_state    = 42,
                use_label_encoder = False,
                eval_metric     = "mlogloss",
                n_jobs          = -1,
                verbosity       = 0,
            ),
            False,
        )
    except ImportError:
        print("  NOTE: xgboost not installed — skipping XGBoost.")
        print("        To include: pip install xgboost\n")

    return registry


# ─────────────────────────────────────────────
# SAMPLE WEIGHTS FOR GBM
# ─────────────────────────────────────────────

def make_sample_weights(y_train: np.ndarray) -> np.ndarray:
    """
    Compute per-sample inverse-frequency weights for GradientBoosting,
    which does not natively support class_weight='balanced'.

    This replicates what class_weight='balanced' does internally in
    sklearn's other estimators.
    """
    counts = Counter(y_train)
    total  = len(y_train)
    n_classes = len(counts)
    weights = np.array([
        total / (n_classes * counts[y]) for y in y_train
    ])
    return weights


# ─────────────────────────────────────────────
# SINGLE MODEL EVALUATION
# ─────────────────────────────────────────────

def evaluate_model(name: str,
                   estimator,
                   needs_scaling: bool,
                   X_train, y_train,
                   X_val,   y_val,
                   X_test,  y_test,
                   class_names: list) -> dict:
    """
    Train one model and evaluate it on val + test splits.

    Returns a results dict consistent with the format used in train_rf.py
    so the same plotting utilities can be reused.
    """
    print(f"\n  ── {name} ──")

    # Scale if needed (fit on train only)
    if needs_scaling:
        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val   = scaler.transform(X_val)
        X_test  = scaler.transform(X_test)
        print("    Scaling applied (fit on train only).")

    # Compute sample weights for GBM
    fit_kwargs = {}
    if name == "GradientBoosting":
        fit_kwargs["sample_weight"] = make_sample_weights(y_train)

    # XGBoost needs integer labels 0..N-1
    if name == "XGBoost":
        fit_kwargs["sample_weight"] = make_sample_weights(y_train)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # suppress convergence warnings
        estimator.fit(X_train, y_train, **fit_kwargs)
    print("    Training complete.")

    def _metrics(X, y_true, split_label):
        y_pred = estimator.predict(X)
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
                y_true, y_pred, target_names=class_names, zero_division=0),
        }

    val_m  = _metrics(X_val,  y_val,  "Validation")
    test_m = _metrics(X_test, y_test, "Test")

    print(f"    Val  Acc={val_m['accuracy']:.3f}  "
          f"Macro-F1={val_m['f1']:.3f}")
    print(f"    Test Acc={test_m['accuracy']:.3f}  "
          f"Macro-F1={test_m['f1']:.3f}")

    # Per-class recall for turns (the critical metric)
    label_list = list(class_names)
    for cls in ["SHARP_LEFT", "SHARP_RIGHT"]:
        if cls in label_list:
            idx = label_list.index(cls)
            cm  = test_m["cm"]
            if cm[idx].sum() > 0:
                recall_cls = cm[idx, idx] / cm[idx].sum()
                print(f"    Test {cls} recall: {recall_cls:.3f}")

    return {
        "model":       name,
        "val":         val_m,
        "test":        test_m,
        "estimator":   estimator,
    }


# ─────────────────────────────────────────────
# CONFUSION MATRIX PLOTS
# ─────────────────────────────────────────────

def save_cm(result: dict, class_names: list, experiment: str) -> None:
    """Save a normalised confusion matrix for one model's test split."""
    name   = result["model"]
    test_m = result["test"]
    cm_raw = test_m["cm"]
    row_s  = cm_raw.sum(axis=1, keepdims=True)
    row_s  = np.where(row_s == 0, 1, row_s)
    cm_n   = cm_raw / row_s

    n_cls   = cm_raw.shape[0]
    present = class_names[:n_cls]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm_n, annot=True, fmt=".2f", cmap="Blues",
                vmin=0, vmax=1,
                xticklabels=present, yticklabels=present,
                linewidths=0.5, ax=ax,
                annot_kws={"size": 9},
                cbar_kws={"shrink": 0.8})
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("True",      fontsize=9)
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    ax.tick_params(axis="y", rotation=0,  labelsize=8)
    ax.set_title(
        f"{name} — Test Set\n"
        f"Acc={test_m['accuracy']:.3f}  Macro-F1={test_m['f1']:.3f}",
        fontsize=10, fontweight="bold"
    )
    plt.tight_layout()
    path = CM_DIR / f"benchmark_{name}_{experiment}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"    CM saved → {path.name}")


# ─────────────────────────────────────────────
# COMPARISON TABLE
# ─────────────────────────────────────────────

def print_and_save_comparison(results: list[dict], experiment: str) -> None:
    """Print a ranked comparison table and save to CSV."""
    rows = []
    for r in results:
        rows.append({
            "model":       r["model"],
            "val_acc":     r["val"]["accuracy"],
            "val_f1":      r["val"]["f1"],
            "test_acc":    r["test"]["accuracy"],
            "test_f1":     r["test"]["f1"],
            "test_prec":   r["test"]["precision"],
            "test_recall": r["test"]["recall"],
        })

    comp_df = (pd.DataFrame(rows)
                 .sort_values("test_f1", ascending=False)
                 .reset_index(drop=True))

    print("\n" + "=" * 78)
    print(f"  MODEL BENCHMARK — {experiment}")
    print("=" * 78)
    print(f"  {'Model':<22} {'Val Acc':>8} {'Val F1':>7} "
          f"{'Test Acc':>9} {'Test F1':>8} {'Test P':>7} {'Test R':>7}")
    print(f"  {'-'*20:<22} {'-'*6:>8} {'-'*6:>7} "
          f"{'-'*8:>9} {'-'*7:>8} {'-'*6:>7} {'-'*6:>7}")

    for _, row in comp_df.iterrows():
        flag = " ← best" if row.name == 0 else ""
        print(f"  {row['model']:<22} {row['val_acc']:>8.4f} {row['val_f1']:>7.4f} "
              f"{row['test_acc']:>9.4f} {row['test_f1']:>8.4f} "
              f"{row['test_prec']:>7.4f} {row['test_recall']:>7.4f}{flag}")

    print("=" * 78)

    # Per-class recall for turns across all models
    print(f"\n  SHARP TURN RECALL (the critical metric):")
    print(f"  {'Model':<22} {'SHARP_LEFT':>12} {'SHARP_RIGHT':>12}")
    print(f"  {'-'*20:<22} {'-'*10:>12} {'-'*10:>12}")
    for r in results:
        name       = r["model"]
        cm         = r["test"]["cm"]
        label_list = list(sorted(set(
            [l for res in results for l in ["SHARP_LEFT","SHARP_RIGHT"]]
        )))
        # Reconstruct from classification report
        report_str = r["test"]["report"]
        sl_recall  = _extract_recall_from_report(report_str, "SHARP_LEFT")
        sr_recall  = _extract_recall_from_report(report_str, "SHARP_RIGHT")
        print(f"  {name:<22} {sl_recall:>12} {sr_recall:>12}")

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = ANALYSIS_DIR / f"model_benchmark_{experiment}.csv"
    comp_df.to_csv(csv_path, index=False)
    print(f"\n  Comparison table saved → {csv_path}")


def _extract_recall_from_report(report_str: str, class_name: str) -> str:
    """Extract a class's recall from a classification_report string."""
    for line in report_str.split("\n"):
        if class_name in line:
            parts = line.split()
            # format: class_name  precision  recall  f1  support
            if len(parts) >= 4:
                return parts[2]   # recall column
    return "n/a"


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def run_benchmark(experiment: str, split_mode: str) -> None:
    print(f"\nbenchmark_models.py")
    print(f"  Experiment : {experiment}")
    print(f"  Split      : {split_mode}\n")

    # ── Load data ─────────────────────────────────────────────────────────────
    df, feature_cols = load_feature_dataset_v2(experiment)
    df["video_id"] = df["video_id"].astype(str).str.zfill(4)
    present_classes = sorted(df["label"].unique())
    print(f"  Classes: {present_classes}")
    print(f"  Features: {len(feature_cols)}")

    # ── Split ─────────────────────────────────────────────────────────────────
    if split_mode == "split_v2":
        split_def = load_split_v2()
        df_train, df_val, df_test, _ = apply_explicit_split(df, split_def)
    else:
        n_videos = df["video_id"].nunique()
        n_train  = min(N_TRAIN, n_videos - 2)
        n_val    = min(N_VAL,   n_videos - n_train - 1)
        df_train, df_val, df_test, _ = video_level_split(df, n_train, n_val)

    # ── Encode ────────────────────────────────────────────────────────────────
    le = LabelEncoder()
    le.fit(present_classes)
    class_names = list(le.classes_)

    X_train = df_train[feature_cols].values.astype(np.float32)
    y_train = le.transform(df_train["label"])
    X_val   = df_val[feature_cols].values.astype(np.float32)
    y_val   = le.transform(df_val["label"])
    X_test  = df_test[feature_cols].values.astype(np.float32)
    y_test  = le.transform(df_test["label"])

    print(f"\n  Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")

    # ── Run all models ────────────────────────────────────────────────────────
    registry = build_model_registry()
    results  = []

    print(f"\n  Running {len(registry)} models...\n")
    for name, (estimator, needs_scaling) in registry.items():
        res = evaluate_model(
            name, estimator, needs_scaling,
            X_train.copy(), y_train,
            X_val.copy(),   y_val,
            X_test.copy(),  y_test,
            class_names,
        )
        results.append(res)
        save_cm(res, class_names, experiment)

    # ── Summary ───────────────────────────────────────────────────────────────
    print_and_save_comparison(results, experiment)

    # Best model recommendation
    best = max(results, key=lambda r: r["test"]["f1"])
    print(f"\n  RECOMMENDATION: {best['model']} achieved the best Test Macro-F1 "
          f"({best['test']['f1']:.4f})")
    print("  Use this as the final model in the inference pipeline.")


def main():
    parser = argparse.ArgumentParser(description="Multi-model benchmark")
    parser.add_argument("--experiment", type=str, default="exp4_temporal",
                        choices=list(EXPERIMENTS.keys()))
    parser.add_argument("--split", type=str, default="split_v2",
                        choices=["sorted", "split_v2"])
    args = parser.parse_args()
    run_benchmark(args.experiment, args.split)


if __name__ == "__main__":
    main()
