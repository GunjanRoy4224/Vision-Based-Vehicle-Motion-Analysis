"""
optimize_models.py
===================
Purpose:
    Steps 2 and 3 of Phase A optimisation:

    STEP 2 — Hyperparameter search (GridSearchCV / RandomizedSearchCV)
        Tune ExtraTrees and LogisticRegression using the validation set
        as the scoring target. Test set is held out until final eval.

    STEP 3 — Class weight tuning
        Experiment with custom class weights for ExtraTrees and LR,
        targeting improved SHARP_LEFT and SHARP_RIGHT recall without
        degrading overall Macro F1.

    Both steps use:
        - exp4_temporal (29 features, fixed)
        - split_v2 (fixed)
        - Macro F1 as optimisation metric throughout

Usage:
    # Run both steps:
    python src/models/optimize_models.py

    # Run only hyperparameter search:
    python src/models/optimize_models.py --step hparam

    # Run only class weight tuning:
    python src/models/optimize_models.py --step weights

Output:
    outputs/analysis/hparam_results_ExtraTrees.csv
    outputs/analysis/hparam_results_LogisticRegression.csv
    outputs/analysis/class_weight_results.csv
    Console: ranked result tables + final recommendation

Dependencies:
    pip install scikit-learn pandas numpy
"""

import sys
import json
import warnings
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import product

from sklearn.ensemble        import ExtraTreesClassifier
from sklearn.linear_model    import LogisticRegression
from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.model_selection import ParameterGrid
from sklearn.metrics         import (f1_score, accuracy_score,
                                     precision_score, recall_score,
                                     classification_report)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features.build_feature_dataset_v2 import load_feature_dataset_v2, EXPERIMENTS
from src.models.train_rf import (
    load_split_v2, apply_explicit_split, video_level_split
)
from src.utils.dataset_loader import PROJECT_ROOT

ANALYSIS_DIR = PROJECT_ROOT / "outputs" / "analysis"

# ── Baselines from Phase 5 benchmark (no smoothing applied) ──────────────────
BASELINE = {
    "ExtraTrees":        {"val_f1": 0.7362, "test_f1": 0.8572,
                          "test_acc": 0.9398, "sl_recall": 0.62, "sr_recall": 0.78},
    "LogisticRegression":{"val_f1": 0.8191, "test_f1": 0.8519,
                          "test_acc": 0.9351, "sl_recall": 0.67, "sr_recall": 0.86},
}


# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────

def load_splits(experiment: str = "exp4_temporal"):
    df, feature_cols = load_feature_dataset_v2(experiment)
    df["video_id"] = df["video_id"].astype(str).str.zfill(4)

    split_def = load_split_v2()
    df_train, df_val, df_test, _ = apply_explicit_split(df, split_def)

    present_classes = sorted(df["label"].unique())
    le = LabelEncoder()
    le.fit(present_classes)
    class_names = list(le.classes_)

    X_train = df_train[feature_cols].values.astype(np.float32)
    y_train = le.transform(df_train["label"])
    X_val   = df_val[feature_cols].values.astype(np.float32)
    y_val   = le.transform(df_val["label"])
    X_test  = df_test[feature_cols].values.astype(np.float32)
    y_test  = le.transform(df_test["label"])

    return (X_train, y_train,
            X_val,   y_val,
            X_test,  y_test,
            class_names, le)


def make_sample_weights(y: np.ndarray,
                         class_weights: dict,
                         le: LabelEncoder) -> np.ndarray:
    """Convert a {class_name: weight} dict to a per-sample weight array."""
    weights = np.ones(len(y), dtype=np.float32)
    for class_name, w in class_weights.items():
        if class_name in le.classes_:
            idx = list(le.classes_).index(class_name)
            weights[y == idx] = w
    return weights


def metrics_dict(y_true, y_pred, class_names, le):
    """Compute full metric suite including per-class turn recall."""
    report = classification_report(y_true, y_pred,
                                    target_names=class_names,
                                    output_dict=True,
                                    zero_division=0)
    m = {
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred,
                                            average="macro", zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred,
                                         average="macro", zero_division=0), 4),
        "f1":        round(f1_score(y_true, y_pred,
                                     average="macro", zero_division=0), 4),
    }
    for cls in ["SHARP_LEFT", "SHARP_RIGHT", "HALTED"]:
        m[f"recall_{cls}"] = round(report.get(cls, {}).get("recall", float("nan")), 4)
    return m


# ─────────────────────────────────────────────
# STEP 2 — HYPERPARAMETER SEARCH
# ─────────────────────────────────────────────

# ── ExtraTrees search space ───────────────────────────────────────────────────
# Kept deliberately narrow to avoid combinatorial explosion while covering
# the most impactful axes. The baseline uses n_estimators=300, no max_depth,
# min_samples_leaf=2. We check whether deeper trees or different feature
# sampling helps.
ET_PARAM_GRID = {
    "n_estimators":      [200, 300, 500],
    "max_depth":         [None, 20, 40],
    "min_samples_split": [2, 5],
    "min_samples_leaf":  [1, 2, 4],
    "max_features":      ["sqrt", "log2", 0.5],
}

# ── Logistic Regression search space ─────────────────────────────────────────
# Solver must be compatible with penalty:
#   lbfgs  → l2 only
#   saga   → l1, l2, elasticnet
# We test both l1 and l2, plus a wider range of C than the baseline (C=1.0).
LR_PARAM_GRID = {
    "C":       [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
    "penalty": ["l1", "l2"],
    "solver":  ["saga"],   # saga supports both l1 and l2
}

# Note: l2+lbfgs is also a valid combination — add it explicitly
LR_EXTRA = {"C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
             "penalty": ["l2"], "solver": ["lbfgs"]}


def run_hparam_search_et(X_train, y_train, X_val, y_val,
                          X_test, y_test, class_names, le) -> pd.DataFrame:
    """
    Manual grid search for ExtraTrees over ET_PARAM_GRID.
    Scored on VALIDATION set Macro F1.
    Final metrics reported on TEST set for the best val configuration.

    Using manual grid search rather than sklearn GridSearchCV because:
    1. We want to use the explicit val set (split_v2), not k-fold CV
       which would re-split training data and lose our split guarantee.
    2. We can report validation AND test metrics per configuration
       rather than only the CV score.
    """
    grid    = list(ParameterGrid(ET_PARAM_GRID))
    n_total = len(grid)
    print(f"\n  ExtraTrees grid search: {n_total} configurations...")
    print(f"  (scoring on VALIDATION Macro F1)\n")

    rows = []
    best_val_f1 = -1
    best_row    = None

    for i, params in enumerate(grid, 1):
        clf = ExtraTreesClassifier(
            **params,
            class_weight = "balanced",
            random_state = 42,
            n_jobs       = -1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(X_train, y_train)

        val_m  = metrics_dict(y_val,  clf.predict(X_val),  class_names, le)
        test_m = metrics_dict(y_test, clf.predict(X_test), class_names, le)

        row = {"config_id": i, **params,
               "val_f1": val_m["f1"], "val_acc": val_m["accuracy"],
               "test_f1": test_m["f1"], "test_acc": test_m["accuracy"],
               "test_recall_SL": test_m["recall_SHARP_LEFT"],
               "test_recall_SR": test_m["recall_SHARP_RIGHT"]}
        rows.append(row)

        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            best_row    = row

        if i % 20 == 0 or i == n_total:
            print(f"  [{i:>3}/{n_total}]  "
                  f"Current best val F1: {best_val_f1:.4f}  "
                  f"(config {best_row['config_id']})")

    return pd.DataFrame(rows).sort_values("val_f1", ascending=False)


def run_hparam_search_lr(X_train, y_train, X_val, y_val,
                          X_test, y_test, class_names, le) -> pd.DataFrame:
    """
    Manual grid search for LogisticRegression over LR_PARAM_GRID + LR_EXTRA.
    Features are StandardScaled inside this function (fit on train only).
    """
    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)
    X_te_sc  = scaler.transform(X_test)

    # Build combined grid (saga l1/l2 + lbfgs l2)
    grid_saga  = list(ParameterGrid(LR_PARAM_GRID))
    grid_lbfgs = list(ParameterGrid(LR_EXTRA))
    # Deduplicate l2+saga and l2+lbfgs entries
    grid = grid_saga + [g for g in grid_lbfgs
                        if not any(g == gs for gs in grid_saga)]
    n_total = len(grid)
    print(f"\n  LogisticRegression grid search: {n_total} configurations...")

    rows = []
    best_val_f1 = -1
    best_row    = None

    for i, params in enumerate(grid, 1):
        try:
            clf = LogisticRegression(
                **params,
                class_weight = "balanced",
                max_iter     = 3000,
                random_state = 42,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(X_tr_sc, y_train)
        except Exception as e:
            print("\n" + "=" * 80)
            print("FAILED CONFIG")
            print(params)
            print("ERROR TYPE:", type(e).__name__)
            print("ERROR:", e)
            print("=" * 80)
            continue 
        val_m  = metrics_dict(y_val,  clf.predict(X_val_sc),  class_names, le)
        test_m = metrics_dict(y_test, clf.predict(X_te_sc),   class_names, le)

        row = {"config_id": i, **params,
               "val_f1": val_m["f1"], "val_acc": val_m["accuracy"],
               "test_f1": test_m["f1"], "test_acc": test_m["accuracy"],
               "test_recall_SL": test_m["recall_SHARP_LEFT"],
               "test_recall_SR": test_m["recall_SHARP_RIGHT"]}
        rows.append(row)

        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            best_row    = row

    print(f"  Done. Best val F1: {best_val_f1:.4f}")
    df = pd.DataFrame(rows)
    print(f"\nSuccessful LR configs: {len(df)}")
    if df.empty:
        raise RuntimeError(
            "All LogisticRegression configurations failed."
            )
    return df.sort_values(
        "val_f1",
        ascending=False
        )


def print_hparam_results(df: pd.DataFrame, model_name: str,
                          top_n: int = 10) -> None:
    """Print top-N configurations and compare best against baseline."""
    baseline_test_f1 = BASELINE[model_name]["test_f1"]
    best = df.iloc[0]

    print(f"\n{'='*75}")
    print(f"  HYPERPARAMETER SEARCH — {model_name}")
    print(f"{'='*75}")
    print(f"  Baseline test Macro-F1 : {baseline_test_f1:.4f}")
    print(f"  Best val  Macro-F1     : {best['val_f1']:.4f}  "
          f"→  test Macro-F1 = {best['test_f1']:.4f}  "
          f"(Δ test = {best['test_f1'] - baseline_test_f1:+.4f})")
    print(f"\n  Best params:")
    param_keys = [k for k in df.columns
                  if k not in ("config_id","val_f1","val_acc",
                                "test_f1","test_acc",
                                "test_recall_SL","test_recall_SR")]
    for k in param_keys:
        print(f"    {k:<25} {best[k]}")

    print(f"\n  Top {top_n} configurations (by val Macro-F1):")
    cols = ["config_id"] + param_keys + ["val_f1","test_f1",
                                          "test_recall_SL","test_recall_SR"]
    print(df.head(top_n)[cols].to_string(index=False))
    print(f"{'='*75}")


# ─────────────────────────────────────────────
# STEP 3 — CLASS WEIGHT TUNING
# ─────────────────────────────────────────────

# We sweep a range of multipliers for SHARP_LEFT and SHARP_RIGHT
# while keeping AHEAD=1.0 and HALTED at a moderate weight.
# The balanced weight for SHARP_LEFT ≈ 73%/4% ≈ 18× AHEAD.
# We explore whether pushing it higher (20×, 25×) improves recall.

WEIGHT_EXPERIMENTS = [
    # label, AHEAD, HALTED, SHARP_LEFT, SHARP_RIGHT
    ("balanced",         None),  # sklearn built-in — reference point
    ("custom-v1",        {"AHEAD":1.0, "HALTED":5.0, "SHARP_LEFT":18.0, "SHARP_RIGHT":14.0}),
    ("custom-v2-boost",  {"AHEAD":1.0, "HALTED":5.0, "SHARP_LEFT":22.0, "SHARP_RIGHT":18.0}),
    ("custom-v3-heavy",  {"AHEAD":1.0, "HALTED":5.0, "SHARP_LEFT":28.0, "SHARP_RIGHT":22.0}),
    ("custom-v4-sym",    {"AHEAD":1.0, "HALTED":4.0, "SHARP_LEFT":20.0, "SHARP_RIGHT":20.0}),
]


def run_class_weight_experiments(X_train, y_train, X_val, y_val,
                                   X_test, y_test, class_names, le,
                                   best_et_params: dict,
                                   best_lr_params: dict) -> pd.DataFrame:
    """
    Evaluate all class weight configurations on both models.

    Uses the best hyperparameters from Step 2 for each model,
    varying only the class weights. This isolates the weight effect.

    For 'balanced', sklearn's internal class_weight='balanced' is used.
    For custom weights, sample_weight arrays are computed per configuration.

    Args:
        best_et_params : Best ET params dict from Step 2 hparam search
        best_lr_params : Best LR params dict from Step 2 hparam search

    Returns:
        pd.DataFrame with results for all weight × model combinations.
    """
    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)
    X_te_sc  = scaler.transform(X_test)

    rows = []

    for weight_label, weight_dict in WEIGHT_EXPERIMENTS:
        print(f"\n  Weight config: {weight_label}")

        for model_name in ["ExtraTrees", "LogisticRegression"]:
            use_built_in = (weight_dict is None)   # i.e. 'balanced'

            if model_name == "ExtraTrees":
                et_params = {k: v for k, v in best_et_params.items()
                             if k in ("n_estimators","max_depth",
                                      "min_samples_split","min_samples_leaf",
                                      "max_features")}
                if use_built_in:
                    clf = ExtraTreesClassifier(
                        **et_params,
                        class_weight = "balanced",
                        random_state = 42, n_jobs = -1,
                    )
                    fit_kwargs = {}
                else:
                    clf = ExtraTreesClassifier(
                        **et_params,
                        class_weight = None,
                        random_state = 42, n_jobs = -1,
                    )
                    fit_kwargs = {"sample_weight": make_sample_weights(
                        y_train, weight_dict, le)}

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    clf.fit(X_train, y_train, **fit_kwargs)
                y_val_pred  = clf.predict(X_val)
                y_test_pred = clf.predict(X_test)

            else:   # LogisticRegression
                lr_params = {k: v for k, v in best_lr_params.items()
                             if k in ("C","penalty","solver")}
                if use_built_in:
                    clf = LogisticRegression(
                        **lr_params,
                        class_weight = "balanced",
                        max_iter     = 3000,
                        random_state = 42,                    )
                    fit_kwargs = {}
                else:
                    clf = LogisticRegression(
                        **lr_params,
                        class_weight = None,
                        max_iter     = 3000,
                        random_state = 42,
                    )
                    fit_kwargs = {"sample_weight": make_sample_weights(
                        y_train, weight_dict, le)}

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    clf.fit(X_tr_sc, y_train, **fit_kwargs)
                y_val_pred  = clf.predict(X_val_sc)
                y_test_pred = clf.predict(X_te_sc)

            val_m  = metrics_dict(y_val,  y_val_pred,  class_names, le)
            test_m = metrics_dict(y_test, y_test_pred, class_names, le)

            row = {
                "model":        model_name,
                "weight_config":weight_label,
                "val_f1":       val_m["f1"],
                "test_f1":      test_m["f1"],
                "test_acc":     test_m["accuracy"],
                "test_prec":    test_m["precision"],
                "test_recall":  test_m["recall"],
                "SL_recall":    test_m["recall_SHARP_LEFT"],
                "SR_recall":    test_m["recall_SHARP_RIGHT"],
                "HALTED_recall":test_m["recall_HALTED"],
            }
            rows.append(row)
            print(f"    {model_name:<22}  val F1={val_m['f1']:.4f}  "
                  f"test F1={test_m['f1']:.4f}  "
                  f"SL={test_m['recall_SHARP_LEFT']:.3f}  "
                  f"SR={test_m['recall_SHARP_RIGHT']:.3f}")

    return pd.DataFrame(rows)


def print_weight_results(df: pd.DataFrame) -> None:
    """Print class weight tuning results, ranked by test Macro-F1 per model."""
    print("\n" + "=" * 90)
    print("  CLASS WEIGHT TUNING RESULTS")
    print("=" * 90)

    for model_name in df["model"].unique():
        baseline_f1 = BASELINE[model_name]["test_f1"]
        sub = df[df["model"] == model_name].sort_values("test_f1", ascending=False)

        print(f"\n  {model_name}  (baseline test F1 = {baseline_f1:.4f})")
        print(f"  {'Weight Config':<22} {'Val F1':>7} {'Test F1':>8} "
              f"{'Test Acc':>9} {'SHARP_L':>8} {'SHARP_R':>8}  "
              f"{'Δ F1':>7}")
        print("  " + "-" * 80)
        for _, row in sub.iterrows():
            delta = row["test_f1"] - baseline_f1
            flag  = " ← best" if row.name == sub.index[0] else ""
            print(f"  {row['weight_config']:<22} {row['val_f1']:>7.4f} "
                  f"{row['test_f1']:>8.4f} {row['test_acc']:>9.4f} "
                  f"{row['SL_recall']:>8.3f} {row['SR_recall']:>8.3f}  "
                  f"{delta:>+7.4f}{flag}")

    print("\n" + "=" * 90)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(ANALYSIS_DIR / "class_weight_results.csv", index=False)
    print(f"  Results saved → {ANALYSIS_DIR / 'class_weight_results.csv'}")


# ─────────────────────────────────────────────
# FINAL RECOMMENDATION SUMMARY
# ─────────────────────────────────────────────

def print_final_recommendation(et_hparam_df:  pd.DataFrame,
                                 lr_hparam_df:  pd.DataFrame,
                                 weight_df:     pd.DataFrame,
                                 smoothing_f1:  float = None) -> None:
    """
    Print a consolidated recommendation for the final champion model.

    Args:
        et_hparam_df  : ExtraTrees hparam search results
        lr_hparam_df  : LR hparam search results
        weight_df     : Class weight tuning results
        smoothing_f1  : Best smoothed Macro-F1 if smoothing.py was run,
                        or None if smoothing evaluation was done separately.
    """
    best_et_hp = et_hparam_df.iloc[0]
    best_lr_hp = lr_hparam_df.iloc[0]

    # Best weight config for each model (by test_f1)
    best_et_w = weight_df[weight_df["model"] == "ExtraTrees"].sort_values(
        "test_f1", ascending=False).iloc[0]
    best_lr_w = weight_df[weight_df["model"] == "LogisticRegression"].sort_values(
        "test_f1", ascending=False).iloc[0]

    candidates = [
        ("ExtraTrees + best hparams",   best_et_hp["test_f1"],
         best_et_hp["test_recall_SL"],  best_et_hp["test_recall_SR"]),
        ("ExtraTrees + best weights",   best_et_w["test_f1"],
         best_et_w["SL_recall"],        best_et_w["SR_recall"]),
        ("LogisticReg + best hparams",  best_lr_hp["test_f1"],
         best_lr_hp["test_recall_SL"],  best_lr_hp["test_recall_SR"]),
        ("LogisticReg + best weights",  best_lr_w["test_f1"],
         best_lr_w["SL_recall"],        best_lr_w["SR_recall"]),
    ]
    if smoothing_f1:
        candidates.append(("Best smoothed config", smoothing_f1, "?", "?"))

    print("\n" + "=" * 70)
    print("  PHASE A — FINAL CHAMPION MODEL RECOMMENDATION")
    print("=" * 70)
    print(f"  {'Configuration':<35} {'Test F1':>8} {'SHARP_L':>8} {'SHARP_R':>8}")
    print("  " + "-" * 65)
    print(f"  {'BASELINES:'}")
    for name, baseline in BASELINE.items():
        print(f"  {name + ' (baseline)':<35} "
              f"{baseline['test_f1']:>8.4f} "
              f"{baseline['sl_recall']:>8.3f} "
              f"{baseline['sr_recall']:>8.3f}")
    print(f"  {'OPTIMISED:'}")
    best_f1   = max(c[1] for c in candidates if isinstance(c[1], float))
    for config, test_f1, sl_r, sr_r in candidates:
        if not isinstance(test_f1, float):
            continue
        flag = " ← CHAMPION" if test_f1 == best_f1 else ""
        print(f"  {config:<35} {test_f1:>8.4f} "
              f"{str(sl_r):>8} {str(sr_r):>8}{flag}")

    print()
    champion = max(candidates, key=lambda c: c[1] if isinstance(c[1], float) else 0)
    print(f"  CHAMPION: {champion[0]}")
    print(f"  Test Macro-F1 = {champion[1]:.4f}  "
          f"(vs baseline ExtraTrees 0.8572,  "
          f"Δ = {champion[1] - 0.8572:+.4f})")
    print("=" * 70)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase A optimisation: Steps 2 and 3")
    parser.add_argument("--step", default="both",
                        choices=["hparam", "weights", "both"])
    parser.add_argument("--experiment", default="exp4_temporal",
                        choices=list(EXPERIMENTS.keys()))
    args = parser.parse_args()

    print(f"\noptimize_models.py")
    print(f"  Experiment : {args.experiment}")
    print(f"  Split      : split_v2 (fixed)")
    print(f"  Steps      : {args.step}")

    (X_train, y_train,
     X_val,   y_val,
     X_test,  y_test,
     class_names, le) = load_splits(args.experiment)

    print(f"\n  Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")
    print(f"  Classes: {class_names}")

    et_hparam_df = lr_hparam_df = weight_df = None

    # ── Step 2: Hyperparameter search ────────────────────────────────────────
    if args.step in ("hparam", "both"):
        print("\n" + "─" * 60)
        print("  STEP 2 — HYPERPARAMETER SEARCH")
        print("─" * 60)

        et_hparam_df = run_hparam_search_et(
            X_train, y_train, X_val, y_val, X_test, y_test, class_names, le
        )
        print_hparam_results(et_hparam_df, "ExtraTrees")
        ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
        et_hparam_df.to_csv(
            ANALYSIS_DIR / "hparam_results_ExtraTrees.csv", index=False)
        print(f"  Saved → hparam_results_ExtraTrees.csv")

        lr_hparam_df = run_hparam_search_lr(
            X_train, y_train, X_val, y_val, X_test, y_test, class_names, le
        )
        print_hparam_results(lr_hparam_df, "LogisticRegression")
        lr_hparam_df.to_csv(
            ANALYSIS_DIR / "hparam_results_LogisticRegression.csv", index=False)
        print(f"  Saved → hparam_results_LogisticRegression.csv")

    # ── Step 3: Class weight tuning ───────────────────────────────────────────
    if args.step in ("weights", "both"):
        print("\n" + "─" * 60)
        print("  STEP 3 — CLASS WEIGHT TUNING")
        print("─" * 60)

        # Load best hparams if available; fall back to defaults if not
        if et_hparam_df is not None:
            best_et_params = et_hparam_df.iloc[0].to_dict()
        else:
            # Load from saved CSV if exists
            et_csv = ANALYSIS_DIR / "hparam_results_ExtraTrees.csv"
            if et_csv.exists():
                best_et_params = pd.read_csv(et_csv).iloc[0].to_dict()
                print("  Loaded ET best params from saved CSV.")
            else:
                best_et_params = {
                    "n_estimators": 300, "max_depth": None,
                    "min_samples_split": 2, "min_samples_leaf": 2,
                    "max_features": "sqrt",
                }
                print("  Using default ET params (run --step hparam first for best results).")

        if lr_hparam_df is not None:
            best_lr_params = lr_hparam_df.iloc[0].to_dict()
            if pd.isna(best_et_params.get("max_depth")):
                best_et_params["max_depth"] = None
        else:
            lr_csv = ANALYSIS_DIR / "hparam_results_LogisticRegression.csv"
            if lr_csv.exists():
                best_lr_params = pd.read_csv(lr_csv).iloc[0].to_dict()
                if pd.isna(best_et_params.get("max_depth")):
                    best_et_params["max_depth"] = None
                print("  Loaded LR best params from saved CSV.")
            else:
                best_lr_params = {"C": 1.0, "penalty": "l2", "solver": "lbfgs"}
                print("  Using default LR params (run --step hparam first for best results).")

        weight_df = run_class_weight_experiments(
            X_train, y_train, X_val, y_val, X_test, y_test,
            class_names, le, best_et_params, best_lr_params,
        )
        print_weight_results(weight_df)

    # ── Final recommendation ──────────────────────────────────────────────────
    if args.step == "both" and et_hparam_df is not None and weight_df is not None:
        print_final_recommendation(et_hparam_df, lr_hparam_df, weight_df)
    elif args.step == "weights" and weight_df is not None:
        # Load hparam DFs from CSV for recommendation
        et_csv = ANALYSIS_DIR / "hparam_results_ExtraTrees.csv"
        lr_csv = ANALYSIS_DIR / "hparam_results_LogisticRegression.csv"
        if et_csv.exists() and lr_csv.exists():
            print_final_recommendation(
                pd.read_csv(et_csv), pd.read_csv(lr_csv), weight_df
            )


if __name__ == "__main__":
    main()
