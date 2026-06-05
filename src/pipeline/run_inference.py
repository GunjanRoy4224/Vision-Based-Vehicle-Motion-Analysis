"""
run_inference.py
=================
Purpose:
    End-to-end inference pipeline for the Vehicle State Classifier.
    Takes a folder of unseen PNG frames and produces two output CSVs
    with no annotation, no split, and no ground-truth required.

    Champion configuration (frozen from Phase A + annotation fix):
        Model    : Logistic Regression
        Weights  : custom-v4-sym (AHEAD=1, HALTED=4, SL=20, SR=20)
        Features : exp4_temporal (29 features)
        Smoothing: majority-vote window=7
        Train    : split_v2 training videos (fixed)

    Output files per video:
        outputs/predictions/image_predictions/{video_id}_frames.csv
            Columns: Image_no, Vehicle_state

        outputs/predictions/segment_predictions/{video_id}_segments.csv
            Columns: From_image_no, To_image_no, Vehicle_state

Usage:
    # Single video:
    python src/pipeline/run_inference.py --video 0005

    # Multiple videos:
    python src/pipeline/run_inference.py --video 0005 0010 0020

    # All videos not in split_v2 (true unseen):
    python src/pipeline/run_inference.py --unseen-only

    # Any video by explicit folder path:
    python src/pipeline/run_inference.py --video-dir "D:/data/my_video"

    # Retrain model on every run (default: retrain each time for reproducibility):
    python src/pipeline/run_inference.py --video 0005

    # Skip retraining, load saved model (faster for batch inference):
    python src/pipeline/run_inference.py --video 0005 --load-model

Dependencies:
    pip install scikit-learn pandas numpy opencv-python joblib
"""

import sys
import json
import warnings
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.dataset_loader import (
    RAW_DATA_DIR, PROJECT_ROOT, DATA_DIR,
    get_frame_paths,
)
from src.optical_flow.farneback import (
    compute_flow_from_bgr, preprocess,
)
from src.features.motion_features     import extract_motion_features
from src.features.histogram_features  import extract_histogram_features
from src.features.spatial_features    import extract_spatial_features
from src.features.divergence_features import extract_divergence_features
from src.features.temporal_features   import (
    add_temporal_features, TEMPORAL_FEATURE_NAMES
)
from src.features.build_feature_dataset_v2 import (
    load_feature_dataset_v2, ALL_FEATURE_NAMES
)
from src.models.train_rf import load_split_v2, apply_explicit_split
from src.postprocessing.smoothing import smooth_video_sequence
from src.postprocessing.segment_generator import (
    generate_segment_csv, print_segment_summary
)

import cv2

# ── Output directories ────────────────────────────────────────────────────────
IMAGE_PRED_DIR   = PROJECT_ROOT / "outputs" / "prediction" / "image_predictions"
SEGMENT_PRED_DIR = PROJECT_ROOT / "outputs" / "prediction" / "segment_predictions"
MODEL_CACHE_DIR  = PROJECT_ROOT / "models" / "trained"

IMAGE_PRED_DIR.mkdir(parents=True, exist_ok=True)
SEGMENT_PRED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── Champion configuration (frozen) ──────────────────────────────────────────
EXPERIMENT       = "exp4_temporal"
SMOOTHING_WINDOW = 7
SMOOTHING_METHOD = "majority"

CHAMPION_LR_PARAMS = {
    "C":            1.0,
    "penalty":      "l2",
    "solver":       "lbfgs",
    "max_iter":     3000,
    "random_state": 42,
}

CHAMPION_CLASS_WEIGHTS = {
    "AHEAD":       1.0,
    "HALTED":      4.0,
    "SHARP_LEFT":  20.0,
    "SHARP_RIGHT": 20.0,
}

FEATURE_COLS = list(ALL_FEATURE_NAMES) + TEMPORAL_FEATURE_NAMES


# ─────────────────────────────────────────────
# STEP A — TRAIN CHAMPION MODEL
# ─────────────────────────────────────────────

def train_champion_model():
   
    from sklearn.linear_model  import LogisticRegression
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    print("  Training champion model on split_v2 training data...")

    df, feature_cols_v2 = load_feature_dataset_v2(EXPERIMENT)
    df["video_id"] = df["video_id"].astype(str).str.zfill(4)

    split_def = load_split_v2()
    df_train, _, _, _ = apply_explicit_split(df, split_def)

    present_classes = sorted(df["label"].unique())
    le          = LabelEncoder()
    le.fit(present_classes)
    class_names = list(le.classes_)

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(
        df_train[FEATURE_COLS].values.astype(np.float32)
    )
    y_train = le.transform(df_train["label"])

    # Build sample weights (custom-v4-sym)
    sample_weights = np.ones(len(y_train), dtype=np.float32)
    for cls_name, w in CHAMPION_CLASS_WEIGHTS.items():
        if cls_name in class_names:
            idx = class_names.index(cls_name)
            sample_weights[y_train == idx] = w

    clf = LogisticRegression(**CHAMPION_LR_PARAMS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(X_train, y_train, sample_weight=sample_weights)

    print(f"  Model trained. Classes: {class_names}")
    return clf, scaler, le, class_names


def save_model(clf, scaler, le) -> None:
    
    try:
        import joblib
        joblib.dump(clf,    MODEL_CACHE_DIR / "champion_lr.pkl")
        joblib.dump(scaler, MODEL_CACHE_DIR / "champion_scaler.pkl")
        joblib.dump(le,     MODEL_CACHE_DIR / "champion_le.pkl")
        print(f"  Model saved → {MODEL_CACHE_DIR}")
    except ImportError:
        print("  NOTE: joblib not available — model not cached. "
              "pip install joblib to enable.")


def load_model():
    
    import joblib
    required = ["champion_lr.pkl", "champion_scaler.pkl", "champion_le.pkl"]
    for r in required:
        if not (MODEL_CACHE_DIR / r).exists():
            raise FileNotFoundError(
                f"Cached model not found: {MODEL_CACHE_DIR / r}\n"
                "Run without --load-model first to train and save."
            )
    clf    = joblib.load(MODEL_CACHE_DIR / "champion_lr.pkl")
    scaler = joblib.load(MODEL_CACHE_DIR / "champion_scaler.pkl")
    le     = joblib.load(MODEL_CACHE_DIR / "champion_le.pkl")
    class_names = list(le.classes_)
    print(f"  Loaded cached model from {MODEL_CACHE_DIR}")
    return clf, scaler, le, class_names


# ─────────────────────────────────────────────
# STEP B — FEATURE EXTRACTION (ONE VIDEO)
# ─────────────────────────────────────────────

def extract_features_for_video(video_dir: Path) -> pd.DataFrame:
    
    frame_paths = get_frame_paths(video_dir)
    video_id    = video_dir.name
    n_frames    = len(frame_paths)

    if n_frames < 2:
        print(f"  WARNING: {video_id} has <2 frames — skipping.")
        return pd.DataFrame()

    rows     = []
    prev_bgr = cv2.imread(str(frame_paths[0]))
    if prev_bgr is None:
        print(f"  ERROR: Cannot read first frame of {video_id}")
        return pd.DataFrame()

    for i in range(1, n_frames):
        curr_bgr = cv2.imread(str(frame_paths[i]))
        if curr_bgr is None or prev_bgr is None:
            prev_bgr = curr_bgr
            continue

        flow     = compute_flow_from_bgr(prev_bgr, curr_bgr)
        features = {}
        features.update(extract_motion_features(flow))
        features.update(extract_histogram_features(flow))
        features.update(extract_spatial_features(flow))
        features.update(extract_divergence_features(flow))

        rows.append({
            "video_id": video_id,
            "frame":    i - 1,        # label convention: flow i→i+1 labeled as frame i
            **features,
        })
        prev_bgr = curr_bgr

        if i % 100 == 0:
            print(f"  [{video_id}] {i}/{n_frames-1} frame pairs processed")

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # Add temporal rolling features (per-video — single video here,
    # so no cross-video contamination is possible)
    df = add_temporal_features(df)

    return df


# ─────────────────────────────────────────────
# STEP C — PREDICT + SMOOTH
# ─────────────────────────────────────────────

def predict_video(df_features: pd.DataFrame,
                   clf, scaler, le,
                   class_names: list) -> pd.DataFrame:
    
    X = scaler.transform(df_features[FEATURE_COLS].values.astype(np.float32))
    y_raw = clf.predict(X)

    # Apply per-video smoothing
    preds_df = df_features[["video_id", "frame"]].copy()
    preds_df = preds_df.rename(columns={"frame": "frame"})
    preds_df["y_pred"] = y_raw

    y_smooth = smooth_video_sequence(
        preds_df, window=SMOOTHING_WINDOW,
        method=SMOOTHING_METHOD, causal=False
    )

    # Decode to string labels
    state_labels = le.inverse_transform(y_smooth)

    result = pd.DataFrame({
        "Image_no":      df_features["frame"].values,
        "Vehicle_state": state_labels,
    })

    return result


# ─────────────────────────────────────────────
# STEP D — WRITE OUTPUT CSVs
# ─────────────────────────────────────────────

def write_outputs(video_id:    str,
                   frames_df:  pd.DataFrame) -> tuple[Path, Path]:
   
    # Per-frame CSV
    frames_path = IMAGE_PRED_DIR / f"{video_id}_frames.csv"
    frames_df.to_csv(frames_path, index=False)

    # Segment CSV (run-length encoded)
    segments_path = SEGMENT_PRED_DIR / f"{video_id}_segments.csv"
    seg_df = generate_segment_csv(frames_path, segments_path)

    return frames_path, segments_path, seg_df


# ─────────────────────────────────────────────
# FULL PIPELINE FOR ONE VIDEO
# ─────────────────────────────────────────────

def run_pipeline_for_video(video_id:    str,
                             clf,         scaler, le,
                             class_names: list,
                             video_dir:   Path = None) -> dict:
   
    if video_dir is None:
        video_dir = RAW_DATA_DIR / video_id

    if not video_dir.exists():
        print(f"  ERROR: Video folder not found: {video_dir}")
        return {}

    print(f"\n{'─'*55}")
    print(f"  Processing video: {video_id}")
    print(f"{'─'*55}")

    # B: Extract features
    print("  Extracting optical flow features...")
    df_features = extract_features_for_video(video_dir)
    if df_features.empty:
        print(f"  SKIPPED: No features extracted for {video_id}")
        return {}

    n_pairs = len(df_features)
    print(f"  Features computed: {n_pairs} frame pairs  "
          f"({len(FEATURE_COLS)} features each)")

    # C: Predict + smooth
    print("  Running champion model + smoothing...")
    frames_df = predict_video(df_features, clf, scaler, le, class_names)

    # State distribution summary
    state_counts = frames_df["Vehicle_state"].value_counts()
    print(f"  Prediction distribution:")
    for state, count in state_counts.items():
        pct = 100 * count / len(frames_df)
        print(f"    {state:<15} {count:>5} ({pct:4.1f}%)")

    # D: Write CSVs
    frames_path, segments_path, seg_df = write_outputs(video_id, frames_df)
    print(f"\n  Saved: {frames_path.name}")
    print(f"  Saved: {segments_path.name}")
    print_segment_summary(seg_df, video_id)

    return {
        "video_id":      video_id,
        "n_frame_pairs": n_pairs,
        "n_segments":    len(seg_df),
        "frames_path":   frames_path,
        "segments_path": segments_path,
    }


# ─────────────────────────────────────────────
# IDENTIFY UNSEEN VIDEOS
# ─────────────────────────────────────────────

def get_unseen_video_ids() -> list[str]:
    
    split_def    = load_split_v2()
    known_vids   = set(split_def["train"] +
                       split_def["val"]   +
                       split_def["test"])
    known_vids   = {str(v).zfill(4) for v in known_vids}

    all_dirs     = sorted([
        d.name for d in RAW_DATA_DIR.iterdir()
        if d.is_dir() and not d.name.startswith("b")
    ])

    unseen = [v for v in all_dirs if v not in known_vids]
    return unseen


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Vehicle State Classifier — Inference Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/pipeline/run_inference.py --video 0005
  python src/pipeline/run_inference.py --video 0005 0010
  python src/pipeline/run_inference.py --unseen-only
  python src/pipeline/run_inference.py --video 0005 --load-model
        """
    )
    parser.add_argument(
        "--video", nargs="+", type=str, default=None,
        help="One or more video IDs to run inference on (e.g. 0005 0010)"
    )
    parser.add_argument(
        "--video-dir", type=str, default=None,
        help="Explicit path to a video folder (for non-standard locations)"
    )
    parser.add_argument(
        "--unseen-only", action="store_true",
        help="Run inference on all videos not in split_v2"
    )
    parser.add_argument(
        "--load-model", action="store_true",
        help="Load previously saved model instead of retraining"
    )
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  VEHICLE STATE CLASSIFIER — INFERENCE PIPELINE")
    print("=" * 60)
    print(f"  Model      : Logistic Regression (custom-v4-sym weights)")
    print(f"  Features   : exp4_temporal (29 features)")
    print(f"  Smoothing  : majority-vote window={SMOOTHING_WINDOW}")
    print(f"  Train split: split_v2")
    print("=" * 60)

    # ── Train or load model ───────────────────────────────────────────────────
    if args.load_model:
        clf, scaler, le, class_names = load_model()
    else:
        clf, scaler, le, class_names = train_champion_model()
        save_model(clf, scaler, le)

    # ── Resolve video list ────────────────────────────────────────────────────
    if args.video_dir:
        video_dir = Path(args.video_dir)
        video_id  = video_dir.name.zfill(4)
        video_list = [(video_id, video_dir)]

    elif args.unseen_only:
        unseen = get_unseen_video_ids()
        if not unseen:
            print("\n  No unseen videos found. All videos are in split_v2.")
            return
        print(f"\n  Unseen videos: {unseen}")
        video_list = [(v, RAW_DATA_DIR / v) for v in unseen]

    elif args.video:
        video_list = [
            (str(v).zfill(4), RAW_DATA_DIR / str(v).zfill(4))
            for v in args.video
        ]

    else:
        parser.print_help()
        print("\n  ERROR: Specify --video, --unseen-only, or --video-dir")
        return

    # ── Run pipeline for each video ───────────────────────────────────────────
    results = []
    for video_id, video_dir in video_list:
        result = run_pipeline_for_video(
            video_id, clf, scaler, le, class_names,
            video_dir=video_dir,
        )
        if result:
            results.append(result)

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  INFERENCE COMPLETE — {len(results)} video(s) processed")
    print("=" * 60)
    print(f"  {'Video':<10} {'Pairs':>7} {'Segments':>10}  Output files")
    print("  " + "-" * 55)
    for r in results:
        print(f"  {r['video_id']:<10} {r['n_frame_pairs']:>7} "
              f"{r['n_segments']:>10}  "
              f"{r['frames_path'].name}, "
              f"{r['segments_path'].name}")
    print()
    print(f"  Per-frame CSVs  → {IMAGE_PRED_DIR}")
    print(f"  Segment CSVs    → {SEGMENT_PRED_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
