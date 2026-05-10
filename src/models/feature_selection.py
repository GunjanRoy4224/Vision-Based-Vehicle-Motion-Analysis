"""
feature_selection.py
=====================
Purpose:
    Identify redundant or low-value features from the exp4_temporal
    feature set (29 features: 23 base + 6 temporal) using two
    independent analyses:

    1. Correlation filtering — pairs with |r| > CORR_THRESHOLD
    2. RF importance ranking — features in the bottom quartile

    A feature is ONLY recommended for removal if it satisfies BOTH:
    (a) it is in a high-correlation pair with another feature, AND
    (b) it has LOWER importance than its correlated partner.

    This conservative rule avoids removing features that are correlated
    but still jointly useful for splitting on minority classes.

    After identifying candidates, re-trains RF with and without them
    and reports the Macro-F1 delta. Features are only removed in the
    final recommendation if removal does NOT decrease Macro-F1.

Usage:
    python src/models/feature_selection.py --experiment exp4_temporal --split split_v2

Output:
    outputs/figures/feature_corr_matrix_exp4.png
    outputs/figures/feature_importance_ranked_exp4.png
    outputs/analysis/feature_selection_report.csv
    Console: removal candidates + before/after F1 comparison

Dependencies:
    pip install scikit-learn pandas numpy matplotlib seaborn
"""

import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.ensemble    import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics     import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features.build_feature_dataset_v2 import (
    load_feature_dataset_v2, EXPERIMENTS
)
from src.models.train_rf import (
    load_split_v2, apply_explicit_split,
    video_level_split, RF_PARAMS
)
from src.utils.dataset_loader import PROJECT_ROOT

OUTPUT_DIR   = PROJECT_ROOT / "outputs"
FIGURES_DIR  = OUTPUT_DIR / "figures"
ANALYSIS_DIR = OUTPUT_DIR / "analysis"

CORR_THRESHOLD   = 0.85   # |r| above this → flag as highly correlated
IMPORTANCE_Q     = 0.25   # bottom quartile importance → flag as low-value

N_TRAIN = 12
N_VAL   = 3


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def get_splits(df, split_mode):
    df = df.copy()
    df["video_id"] = df["video_id"].astype(str).str.zfill(4)
    if split_mode == "split_v2":
        df_train, df_val, df_test, _ = apply_explicit_split(df, load_split_v2())
    else:
        n_videos = df["video_id"].nunique()
        n_train  = min(N_TRAIN, n_videos - 2)
        n_val    = min(N_VAL, n_videos - n_train - 1)
        df_train, df_val, df_test, _ = video_level_split(df, n_train, n_val)
    return df_train, df_val, df_test


def quick_rf_f1(X_train, y_train, X_test, y_test) -> float:
    """Train RF and return test Macro-F1."""
    clf = RandomForestClassifier(**RF_PARAMS)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    return f1_score(y_test, y_pred, average="macro", zero_division=0)


# ─────────────────────────────────────────────
# ANALYSIS 1 — CORRELATION MATRIX
# ─────────────────────────────────────────────

def correlation_analysis(df_train: pd.DataFrame,
                          feature_cols: list,
                          experiment: str) -> list[tuple]:
    """
    Compute Pearson correlation matrix on TRAIN data only and flag
    any pair with |r| > CORR_THRESHOLD.

    Returns:
        List of (feat_a, feat_b, r_value) tuples for flagged pairs,
        sorted by descending |r|.
    """
    corr = df_train[feature_cols].corr()

    # Plot
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(10, len(feature_cols)//2),
                                     max(9,  len(feature_cols)//2)))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=len(feature_cols) <= 15,
                fmt=".2f", cmap="coolwarm", center=0,
                vmin=-1, vmax=1, linewidths=0.3, ax=ax,
                annot_kws={"size": 7})
    ax.set_title(f"Feature Correlation Matrix — {experiment}\n"
                  f"(lower triangle; |r|>{CORR_THRESHOLD} flagged)",
                  fontweight="bold")
    plt.tight_layout()
    path = FIGURES_DIR / f"feature_corr_matrix_{experiment}.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Correlation matrix saved → {path.name}")

    # Collect flagged pairs (lower triangle only to avoid duplicates)
    flagged = []
    n = len(feature_cols)
    for i in range(n):
        for j in range(i + 1, n):
            r = corr.iloc[i, j]
            if abs(r) > CORR_THRESHOLD:
                flagged.append((feature_cols[i], feature_cols[j], round(r, 4)))

    flagged.sort(key=lambda x: -abs(x[2]))
    return flagged


# ─────────────────────────────────────────────
# ANALYSIS 2 — IMPORTANCE RANKING
# ─────────────────────────────────────────────

def importance_analysis(X_train, y_train,
                         feature_cols: list,
                         experiment: str) -> pd.DataFrame:
    """
    Fit RF on training data, compute importance, return sorted DataFrame.
    """
    clf = RandomForestClassifier(**RF_PARAMS)
    clf.fit(X_train, y_train)

    imp_std = np.std([t.feature_importances_ for t in clf.estimators_], axis=0)
    imp_df  = pd.DataFrame({
        "feature":    feature_cols,
        "importance": clf.feature_importances_,
        "std":        imp_std,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    imp_df["rank"] = imp_df.index + 1

    # Quartile threshold
    q_threshold = imp_df["importance"].quantile(IMPORTANCE_Q)
    imp_df["low_importance"] = imp_df["importance"] < q_threshold

    # Plot top-all (or top 25 if very many features)
    n_show = min(len(feature_cols), 30)
    top_df = imp_df.head(n_show)

    fig, ax = plt.subplots(figsize=(9, max(5, n_show * 0.4)))
    colors = ["tomato" if low else "steelblue"
              for low in top_df["low_importance"]]
    ax.barh(top_df["feature"], top_df["importance"],
            xerr=top_df["std"], color=colors, edgecolor="white",
            error_kw={"ecolor": "gray", "linewidth": 0.8})
    ax.invert_yaxis()
    ax.axvline(q_threshold, color="tomato", linestyle="--", linewidth=1,
               label=f"Bottom {int(IMPORTANCE_Q*100)}th pct threshold")
    ax.set_xlabel("Mean Impurity Decrease")
    ax.set_title(f"Feature Importance — {experiment}\n"
                  f"(red = bottom {int(IMPORTANCE_Q*100)}th percentile)",
                  fontweight="bold")
    ax.legend(fontsize=9)
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"feature_importance_ranked_{experiment}.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Importance plot saved → {path.name}")

    return imp_df


# ─────────────────────────────────────────────
# COMBINED REMOVAL DECISION
# ─────────────────────────────────────────────

def identify_removal_candidates(flagged_corr: list[tuple],
                                 imp_df: pd.DataFrame) -> list[str]:
    """
    Apply the conservative two-condition removal rule:
        Remove feature X only if:
        (a) X is in a high-correlation pair with Y, AND
        (b) X has LOWER importance than Y.

    Returns:
        Sorted list of feature names recommended for removal.
    """
    importance_lookup = dict(zip(imp_df["feature"], imp_df["importance"]))
    candidates = set()

    for feat_a, feat_b, r in flagged_corr:
        imp_a = importance_lookup.get(feat_a, 0)
        imp_b = importance_lookup.get(feat_b, 0)
        # Remove whichever has lower importance
        weaker = feat_a if imp_a < imp_b else feat_b
        candidates.add(weaker)

    return sorted(candidates)


# ─────────────────────────────────────────────
# BEFORE / AFTER F1 COMPARISON
# ─────────────────────────────────────────────

def compare_with_without_removal(df_train, df_val, df_test,
                                   feature_cols: list,
                                   removal_candidates: list,
                                   experiment: str) -> dict:
    """
    Re-train RF with all features vs. with candidates removed.
    Reports test Macro-F1 delta.

    The candidates are only confirmed for removal if delta >= -0.002
    (i.e. removal does not decrease F1 by more than 0.2 pp — within noise).
    """
    le = LabelEncoder()
    all_labels = sorted(set(df_train["label"]) |
                        set(df_val["label"])   |
                        set(df_test["label"]))
    le.fit(all_labels)

    def arrays(feature_list):
        X_tr = df_train[feature_list].values.astype(np.float32)
        y_tr = le.transform(df_train["label"])
        X_te = df_test[feature_list].values.astype(np.float32)
        y_te = le.transform(df_test["label"])
        return X_tr, y_tr, X_te, y_te

    print("\n  Comparing RF: all features vs. with candidates removed...")
    X_tr, y_tr, X_te, y_te = arrays(feature_cols)
    f1_full = quick_rf_f1(X_tr, y_tr, X_te, y_te)
    print(f"    Full feature set ({len(feature_cols)} features): Test Macro-F1 = {f1_full:.4f}")

    reduced_cols = [f for f in feature_cols if f not in removal_candidates]
    f1_reduced   = 0.0
    if reduced_cols and removal_candidates:
        X_tr, y_tr, X_te, y_te = arrays(reduced_cols)
        f1_reduced = quick_rf_f1(X_tr, y_tr, X_te, y_te)
        delta = f1_reduced - f1_full
        print(f"    Reduced set ({len(reduced_cols)} features, "
              f"removed {len(removal_candidates)}): "
              f"Test Macro-F1 = {f1_reduced:.4f}  "
              f"(Δ = {delta:+.4f})")

        if delta >= -0.002:
            verdict = "SAFE TO REMOVE"
            print(f"    → Verdict: {verdict} — F1 within noise threshold.")
        else:
            verdict = "DO NOT REMOVE"
            print(f"    → Verdict: {verdict} — removal hurts F1 by "
                  f"{abs(delta)*100:.2f} pp. Keep all features.")
    else:
        delta   = 0.0
        verdict = "NO CANDIDATES" if not removal_candidates else "NO REMAINING FEATURES"
        print(f"    → {verdict}")

    return {
        "f1_full":          f1_full,
        "f1_reduced":       f1_reduced,
        "delta":            round(f1_reduced - f1_full, 4) if removal_candidates else 0,
        "verdict":          verdict,
        "features_removed": removal_candidates,
        "features_kept":    reduced_cols,
    }


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Feature selection analysis")
    parser.add_argument("--experiment", type=str, default="exp4_temporal",
                        choices=list(EXPERIMENTS.keys()))
    parser.add_argument("--split", type=str, default="split_v2",
                        choices=["sorted", "split_v2"])
    args = parser.parse_args()

    experiment = args.experiment
    print(f"\nfeature_selection.py")
    print(f"  Experiment : {experiment}")
    print(f"  Split      : {args.split}\n")

    # ── Load ─────────────────────────────────────────────────────────────────
    df, feature_cols = load_feature_dataset_v2(experiment)
    df_train, df_val, df_test = get_splits(df, args.split)

    present_classes = sorted(df["label"].unique())
    le = LabelEncoder()
    le.fit(present_classes)

    X_train = df_train[feature_cols].values.astype(np.float32)
    y_train = le.transform(df_train["label"])

    print(f"  Features   : {len(feature_cols)}")
    print(f"  Train rows : {len(X_train):,}")

    # ── Analysis 1: Correlation ───────────────────────────────────────────────
    print("\n── Analysis 1: Correlation Matrix ──")
    flagged_pairs = correlation_analysis(df_train, feature_cols, experiment)
    if flagged_pairs:
        print(f"  Flagged {len(flagged_pairs)} high-correlation pairs (|r| > {CORR_THRESHOLD}):")
        for a, b, r in flagged_pairs:
            print(f"    {a:<28} ↔ {b:<28}  r={r:+.4f}")
    else:
        print(f"  No pairs exceed |r| > {CORR_THRESHOLD}. All features appear independent.")

    # ── Analysis 2: Importance ────────────────────────────────────────────────
    print("\n── Analysis 2: Feature Importance Ranking ──")
    imp_df = importance_analysis(X_train, y_train, feature_cols, experiment)
    print(f"\n  Top 10 features:")
    print(imp_df.head(10)[["rank","feature","importance","low_importance"]].to_string(index=False))
    low_imp = imp_df[imp_df["low_importance"]]["feature"].tolist()
    if low_imp:
        print(f"\n  Low-importance features (bottom {int(IMPORTANCE_Q*100)}th pct): {low_imp}")
    else:
        print("  No features in the low-importance quartile.")

    # ── Combined decision ─────────────────────────────────────────────────────
    print("\n── Combined Removal Decision ──")
    candidates = identify_removal_candidates(flagged_pairs, imp_df)
    if candidates:
        print(f"  Removal candidates (correlated + low-importance): {candidates}")
    else:
        print("  No features meet BOTH removal conditions.")
        print("  Recommendation: retain all features.")

    # ── Before / after comparison ─────────────────────────────────────────────
    comparison = compare_with_without_removal(
        df_train, df_val, df_test,
        feature_cols, candidates, experiment
    )

    # ── Save report ───────────────────────────────────────────────────────────
    report_rows = []
    for _, row in imp_df.iterrows():
        corr_partner = next(
            (f"{b}(r={r})" if row["feature"] == a else f"{a}(r={r})"
             for a, b, r in flagged_pairs
             if row["feature"] in (a, b)),
            ""
        )
        report_rows.append({
            "rank":          row["rank"],
            "feature":       row["feature"],
            "importance":    round(row["importance"], 6),
            "low_importance":row["low_importance"],
            "corr_partner":  corr_partner,
            "removal_candidate": row["feature"] in candidates,
        })

    report_df = pd.DataFrame(report_rows)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = ANALYSIS_DIR / f"feature_selection_report_{experiment}.csv"
    report_df.to_csv(report_path, index=False)
    print(f"\n  Full report saved → {report_path}")

    # ── Final recommendation ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  FEATURE SELECTION — FINAL RECOMMENDATION")
    print("=" * 60)
    print(f"  Experiment        : {experiment}")
    print(f"  Total features    : {len(feature_cols)}")
    print(f"  Removal candidates: {candidates or 'None'}")
    print(f"  Verdict           : {comparison['verdict']}")
    print(f"  F1 (full)         : {comparison['f1_full']:.4f}")
    if candidates:
        print(f"  F1 (reduced)      : {comparison['f1_reduced']:.4f}  "
              f"(Δ = {comparison['delta']:+.4f})")
    if comparison["verdict"] == "SAFE TO REMOVE":
        print(f"\n  KEEP: {comparison['features_kept']}")
        print(f"  DROP: {comparison['features_removed']}")
    else:
        print(f"\n  Keep all {len(feature_cols)} features for the final model.")
    print("=" * 60)


if __name__ == "__main__":
    main()
