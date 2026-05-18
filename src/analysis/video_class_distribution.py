"""
video_class_distribution.py
============================
Purpose:
    Audit how each vehicle state class is distributed across videos.
    Produces the table:
        video_id | AHEAD | HALTED | SHARP_LEFT | SHARP_RIGHT
    plus each video's percentage contribution to each class total.

    This is the evidence base for designing split_v2 (Step 2) — we need
    the complete distribution, not just the SHARP_LEFT/SHARP_RIGHT numbers
    already surfaced in the Phase 2 report, before deciding which videos
    go to train/val/test.

Why percentage contribution matters more than raw counts:
    Video A with 200 SHARP_LEFT frames out of a 5000-frame video is a
    very different signal than Video B with 200 SHARP_LEFT frames out
    of a 250-frame video. The percentage-of-class-total view (e.g.
    "55.9% of all SHARP_LEFT comes from video 0007") is what actually
    drives the concentration risk, and that's what we report here.

"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.annotation.image_annotations import FRAME_LABELS_FILE
from src.utils.dataset_loader import PROJECT_ROOT

OUTPUT_CSV = PROJECT_ROOT / "outputs" / "analysis" / "video_class_distribution.csv"
OUTPUT_FIG = PROJECT_ROOT / "outputs" / "figures"  / "video_class_distribution.png"

CLASS_ORDER = ["AHEAD", "HALTED", "SHARP_LEFT", "SHARP_RIGHT", "BACKWARDS"]

# A class is flagged as "concentrated" if any single video holds
# more than this fraction of the class's total frame count.
CONCENTRATION_THRESHOLD = 0.40


def load_frame_labels_df() -> pd.DataFrame:
  
    if not FRAME_LABELS_FILE.exists():
        raise FileNotFoundError(
            f"frame_labels.csv not found at {FRAME_LABELS_FILE}\n"
            "Run: python src/annotation/image_annotations.py"
        )
    df = pd.read_csv(FRAME_LABELS_FILE)
    return df


def build_distribution_table(df: pd.DataFrame) -> pd.DataFrame:
    
    pivot = df.pivot_table(
        index="video_id",
        columns="label",
        values="frame",
        aggfunc="count",
        fill_value=0,
    )

    # Ensure all expected classes appear as columns even if count is 0
    for cls in CLASS_ORDER:
        if cls not in pivot.columns:
            pivot[cls] = 0

    pivot = pivot[[c for c in CLASS_ORDER if c in pivot.columns]]
    pivot["total"] = pivot.sum(axis=1)
    pivot = pivot.sort_index()
    return pivot


def compute_concentration(pivot: pd.DataFrame) -> pd.DataFrame:
   
    class_cols = [c for c in CLASS_ORDER if c in pivot.columns]
    class_totals = pivot[class_cols].sum(axis=0)

    pct = pivot[class_cols].copy()
    for cls in class_cols:
        total = class_totals[cls]
        pct[cls] = (pivot[cls] / total * 100) if total > 0 else 0.0

    return pct.round(1)


def print_distribution_report(pivot: pd.DataFrame, pct: pd.DataFrame) -> None:
    """
    Print the full distribution table and flag concentration risks.
    """
    class_cols = [c for c in CLASS_ORDER if c in pivot.columns]

    print("\n" + "=" * 80)
    print("  VIDEO-LEVEL CLASS DISTRIBUTION  (raw frame counts)")
    print("=" * 80)
    header = f"  {'video_id':<10}" + "".join(f"{c:>14}" for c in class_cols) + f"{'total':>10}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for vid, row in pivot.iterrows():
        line = f"  {vid:<10}" + "".join(f"{int(row[c]):>14}" for c in class_cols) + f"{int(row['total']):>10}"
        print(line)

    print("\n" + "=" * 80)
    print("  CLASS TOTALS")
    print("=" * 80)
    for cls in class_cols:
        print(f"  {cls:<15} {int(pivot[cls].sum()):>6}")

    print("\n" + "=" * 80)
    print("  CONCENTRATION REPORT  (% of class total per video)")
    print(f"  Flagging any video contributing > {CONCENTRATION_THRESHOLD*100:.0f}% of a class")
    print("=" * 80)

    any_flag = False
    for cls in class_cols:
        if pivot[cls].sum() == 0:
            print(f"\n  {cls}: NO EXAMPLES IN DATASET — cannot evaluate this class.")
            any_flag = True
            continue

        col = pct[cls].sort_values(ascending=False)
        col = col[col > 0]   # only show videos that contain this class
        print(f"\n  {cls}  (total={int(pivot[cls].sum())} frames across "
              f"{len(col)} videos):")
        for vid, p in col.items():
            warn = "  ⚠ CONCENTRATED" if p > CONCENTRATION_THRESHOLD * 100 else ""
            print(f"    {vid:<10} {p:>6.1f}%{warn}")
            if p > CONCENTRATION_THRESHOLD * 100:
                any_flag = True

    print("\n" + "=" * 80)
    if any_flag:
        print("  ⚠ ACTION REQUIRED: One or more classes show concentration risk")
        print("    or zero examples. This must inform the split_v2 design (Step 2).")
    else:
        print("  ✓ No severe concentration detected.")
    print("=" * 80 + "\n")


def plot_distribution(pivot: pd.DataFrame, save_path: Path) -> None:
   
    class_cols = [c for c in CLASS_ORDER if c in pivot.columns and pivot[c].sum() > 0]
    colors = {
        "AHEAD":       "#2196F3",
        "HALTED":      "#F44336",
        "SHARP_LEFT":  "#FF9800",
        "SHARP_RIGHT": "#9C27B0",
        "BACKWARDS":   "#4CAF50",
    }

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))

    # ── Panel 1: full stacked bars (dominated by AHEAD) ─────────────────────
    bottom = np.zeros(len(pivot))
    for cls in class_cols:
        axes[0].bar(pivot.index, pivot[cls].values, bottom=bottom,
                    label=cls, color=colors.get(cls, "gray"),
                    edgecolor="white", linewidth=0.3)
        bottom += pivot[cls].values
    axes[0].set_title("Frame Count per Video, Stacked by Class", fontweight="bold")
    axes[0].set_ylabel("Frame count")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].legend(fontsize=9)

    # ── Panel 2: minority classes only (zoomed, AHEAD/HALTED excluded) ──────
    minority_cols = [c for c in class_cols if c not in ("AHEAD", "HALTED")]
    if minority_cols:
        bottom = np.zeros(len(pivot))
        for cls in minority_cols:
            axes[1].bar(pivot.index, pivot[cls].values, bottom=bottom,
                        label=cls, color=colors.get(cls, "gray"),
                        edgecolor="white", linewidth=0.3)
            bottom += pivot[cls].values
        axes[1].set_title(
            "Minority Class Frame Count per Video (SHARP_LEFT / SHARP_RIGHT / BACKWARDS)\n"
            "Zoomed view — this is where concentration risk is visible",
            fontweight="bold"
        )
        axes[1].set_ylabel("Frame count")
        axes[1].set_xlabel("Video ID")
        axes[1].tick_params(axis="x", rotation=45)
        axes[1].legend(fontsize=9)

    plt.suptitle("Video-Level Class Distribution Audit", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    print(f"  Figure saved → {save_path}")
    plt.show()


def main():
    print("\nvideo_class_distribution.py — Step 1 Audit")

    df    = load_frame_labels_df()
    pivot = build_distribution_table(df)
    pct   = compute_concentration(pivot)

    print_distribution_report(pivot, pct)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pivot.to_csv(OUTPUT_CSV)
    print(f"  Distribution table saved → {OUTPUT_CSV}")

    plot_distribution(pivot, OUTPUT_FIG)

    print("\n  Next step: review this table, then run design_split.py (Step 2)")


if __name__ == "__main__":
    main()
