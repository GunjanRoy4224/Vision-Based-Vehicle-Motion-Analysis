"""
Recruiter-Ready Interactive Demonstration Dashboard
Project: Vision-Based Vehicle Motion Analysis
Reuses existing src/ optical flow, 29-feature extraction, Logistic Regression
inference config, and temporal smoothing modules without modifying src/.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.design_split import design_split, load_distribution
from src.features.build_feature_dataset_v2 import load_feature_dataset_v2
from src.features.divergence_features import extract_divergence_features
from src.features.histogram_features import extract_histogram_features
from src.features.motion_features import extract_motion_features
from src.features.spatial_features import extract_spatial_features
from src.features.temporal_features import add_temporal_features
from src.models.train_rf import apply_explicit_split
from src.optical_flow.farneback import compute_flow, preprocess
from src.pipeline.run_inference import (
    CHAMPION_CLASS_WEIGHTS,
    CHAMPION_LR_PARAMS,
    EXPERIMENT,
    FEATURE_COLS,
    SMOOTHING_METHOD,
    SMOOTHING_WINDOW,
)
from src.postprocessing.smoothing import smooth_video_sequence

ANALYSIS_DIR = REPO_ROOT / "outputs" / "analysis"

CLASS_COLORS = {
    "AHEAD": "#2563eb",
    "HALTED": "#64748b",
    "SHARP_LEFT": "#d97706",
    "SHARP_RIGHT": "#dc2626",
}

CLASS_DESCRIPTIONS = {
    "AHEAD": "Forward vehicle motion along the lane/road.",
    "HALTED": "Vehicle stationary or near-zero optical flow.",
    "SHARP_LEFT": "Pronounced leftward turning / yaw maneuver.",
    "SHARP_RIGHT": "Pronounced rightward turning / yaw maneuver.",
}

MAX_UPLOAD_MB = 25
MAX_FRAMES_CAP = 300
DEFAULT_MAX_FRAMES = 240


# -----------------------------------------------------------------------------
# Page Config & Restrained Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Vehicle Motion Analysis | Demo Dashboard",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1200px; }
        .hero-card {
            background: linear-gradient(135deg, #f8fafc 0%, #ecfeff 100%);
            border: 1px solid #cffafe;
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
        }
        .hero-title { font-size: 1.65rem; font-weight: 700; color: #0f172a; margin: 0 0 0.35rem 0; }
        .hero-sub { font-size: 0.98rem; color: #334155; margin: 0; line-height: 1.5; }
        .badge-row { margin-top: 0.75rem; display: flex; flex-wrap: wrap; gap: 0.45rem; }
        .badge {
            display: inline-block;
            background: #ffffff;
            border: 1px solid #cbd5e1;
            color: #1e293b;
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .notice-box {
            background: #eff6ff;
            border-left: 4px solid #2563eb;
            padding: 0.75rem 1rem;
            border-radius: 6px;
            color: #1e3a8a;
            font-size: 0.9rem;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Isolated Adapter: Fit Final Logistic Regression Pipeline In-Memory
# (Reconstructs split_v2 deterministically via design_split.py if split_v2.json is absent)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_champion_pipeline():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    feat_csv = REPO_ROOT / "data" / "final" / "feature_dataset_v2.csv"
    try:
        df, _ = load_feature_dataset_v2(EXPERIMENT)
    except FileNotFoundError:
        df = pd.read_csv(feat_csv)
        df["frame"] = df["frame"].astype(int)
    df["video_id"] = df["video_id"].astype(str).str.zfill(4)

    split_file = REPO_ROOT / "data" / "processed" / "splits" / "split_v2.json"
    if split_file.exists():
        from src.models.train_rf import load_split_v2

        split_def = load_split_v2()
    else:
        dist_csv = REPO_ROOT / "outputs" / "analysis" / "video_class_distribution.csv"
        if dist_csv.exists():
            pivot = pd.read_csv(dist_csv, index_col=0)
            pivot.index = [str(v).zfill(4) for v in pivot.index]
        else:
            pivot = load_distribution()
        split_def = design_split(pivot)

    df_train, _, _, _ = apply_explicit_split(df, split_def)

    present_classes = sorted(df["label"].unique())
    le = LabelEncoder()
    le.fit(present_classes)
    class_names = list(le.classes_)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(df_train[FEATURE_COLS].values.astype(np.float32))
    y_train = le.transform(df_train["label"])

    sample_weights = df_train["label"].map(CHAMPION_CLASS_WEIGHTS).values.astype(np.float32)

    clf = LogisticRegression(**CHAMPION_LR_PARAMS)
    clf.fit(X_train, y_train, sample_weight=sample_weights)
    return clf, scaler, le, class_names, len(df_train)


@st.cache_data
def load_training_feature_benchmarks() -> pd.DataFrame:
    """Compute AHEAD vs HALTED reference ranges from committed feature_dataset_v2.csv."""
    feat_csv = REPO_ROOT / "data" / "final" / "feature_dataset_v2.csv"
    df = pd.read_csv(feat_csv)
    key_cols = [
        "mean_magnitude",
        "mean_dy",
        "mean_dx",
        "mean_divergence",
        "pos_div_ratio",
        "rolling_mean_magnitude_5",
    ]
    rows = []
    for col in key_cols:
        ahead_s = df.loc[df["label"] == "AHEAD", col]
        halted_s = df.loc[df["label"] == "HALTED", col]
        rows.append(
            {
                "Feature": col,
                "Train AHEAD (p05–p95)": f"{ahead_s.quantile(0.05):.3f} to {ahead_s.quantile(0.95):.3f}",
                "Train AHEAD (Mean)": round(float(ahead_s.mean()), 3),
                "Train HALTED (p05–p95)": f"{halted_s.quantile(0.05):.3f} to {halted_s.quantile(0.95):.3f}",
                "Train HALTED (Mean)": round(float(halted_s.mean()), 3),
                "_ahead_p05": float(ahead_s.quantile(0.05)),
            }
        )
    return pd.DataFrame(rows)


def flow_to_hsv_rgb(flow: np.ndarray) -> np.ndarray:
    """Convert dense optical flow (H, W, 2) to an RGB visualization."""
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def run_video_inference(video_bytes: bytes, max_frames: int, frame_stride: int):
    """Extract frames, compute Farneback flow + 29 features, predict & smooth."""
    clf, scaler, le, class_names, _ = load_champion_pipeline()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise ValueError("Could not decode the uploaded video file.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        sampled_bgr = []
        raw_indices = []
        idx = 0
        while len(sampled_bgr) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % frame_stride == 0:
                sampled_bgr.append(frame)
                raw_indices.append(idx)
            idx += 1
        cap.release()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if len(sampled_bgr) < 2:
        raise ValueError("Video must contain at least 2 readable frames to compute optical flow.")

    rows = []
    sample_visuals = []
    prev_bgr = sampled_bgr[0]
    prev_gray = preprocess(prev_bgr)

    # Pick up to 3 evenly spaced indices for optical flow snapshots
    n_pairs = len(sampled_bgr) - 1
    snapshot_indices = set(np.linspace(0, n_pairs - 1, num=min(3, n_pairs), dtype=int).tolist())

    for i in range(n_pairs):
        curr_bgr = sampled_bgr[i + 1]
        curr_gray = preprocess(curr_bgr)
        flow = compute_flow(prev_gray, curr_gray)

        feats = {}
        feats.update(extract_motion_features(flow))
        feats.update(extract_histogram_features(flow))
        feats.update(extract_spatial_features(flow))
        feats.update(extract_divergence_features(flow))
        feats["video_id"] = "uploaded"
        feats["frame"] = raw_indices[i + 1]
        rows.append(feats)

        if i in snapshot_indices:
            rgb_frame = cv2.cvtColor(cv2.resize(curr_bgr, (640, 370)), cv2.COLOR_BGR2RGB)
            flow_rgb = flow_to_hsv_rgb(flow)
            sample_visuals.append((raw_indices[i + 1], rgb_frame, flow_rgb, float(feats["mean_magnitude"])))

        prev_gray = curr_gray

    df_feats = pd.DataFrame(rows).sort_values(["video_id", "frame"]).reset_index(drop=True)
    df_feats = add_temporal_features(df_feats)

    X = scaler.transform(df_feats[FEATURE_COLS].values.astype(np.float32))
    raw_idx = clf.predict(X)
    raw_probs = clf.predict_proba(X)
    raw_labels = le.inverse_transform(raw_idx)

    df_pred = pd.DataFrame(
        {
            "video_id": "uploaded",
            "frame": df_feats["frame"].astype(int),
            "time_sec": np.round(df_feats["frame"].astype(float) / fps, 2),
            "raw_pred": raw_labels,
            "mean_magnitude": df_feats["mean_magnitude"].round(4),
            "mean_dx": df_feats["mean_dx"].round(4),
            "mean_dy": df_feats["mean_dy"].round(4),
            "mean_divergence": df_feats["mean_divergence"].round(4),
            "pos_div_ratio": df_feats["pos_div_ratio"].round(4),
        }
    )
    for ci, cname in enumerate(class_names):
        df_pred[f"prob_{cname}"] = np.round(raw_probs[:, ci], 4)

    smooth_input = pd.DataFrame(
        {
            "video_id": "uploaded",
            "y_pred": raw_idx,
        }
    )
    smoothed_idx = smooth_video_sequence(
        smooth_input,
        window=SMOOTHING_WINDOW,
        method=SMOOTHING_METHOD,
        causal=False,
    )
    df_pred["smoothed_pred"] = le.inverse_transform(smoothed_idx)

    class_mapping = {str(c): int(le.transform([c])[0]) for c in class_names}
    return df_pred, df_feats, sample_visuals, fps, total_raw_frames, class_mapping


def plot_timeline(df_pred: pd.DataFrame):
    """Color-coded timeline comparing raw vs. 7-frame centered smoothed predictions."""
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 2.9), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    times = df_pred["time_sec"].values
    step = np.median(np.diff(times)) if len(times) > 1 else 0.04

    for ax, col, title in [
        (axes[0], "raw_pred", "Raw Frame-Wise Prediction (Before 7-Frame Smoothing)"),
        (axes[1], "smoothed_pred", "Final Prediction (After 7-Frame Centered Smoothing, causal=False)"),
    ]:
        for t, lbl in zip(times, df_pred[col].values):
            ax.axvspan(t - step / 2, t + step / 2, color=CLASS_COLORS.get(lbl, "#94a3b8"), alpha=0.9)
        ax.set_yticks([])
        ax.set_title(title, fontsize=9.5, fontweight="bold", loc="left", pad=3)

    axes[1].set_xlabel("Timestamp (seconds)", fontsize=9)
    patches = [mpatches.Patch(color=c, label=k) for k, c in CLASS_COLORS.items()]
    fig.legend(handles=patches, loc="upper center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return fig


def plot_flow_magnitude(df_pred: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10.5, 2.4))
    ax.plot(df_pred["frame"], df_pred["mean_magnitude"], color="#0f766e", linewidth=1.5, label="Mean Optical Flow Magnitude")
    ax.plot(df_pred["frame"], df_pred["mean_dx"], color="#2563eb", linewidth=1.2, alpha=0.8, label="Mean Horizontal Flow (dx)")
    ax.axhline(0, color="#94a3b8", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Video Frame Index", fontsize=9)
    ax.set_ylabel("Flow (px/frame)", fontsize=9)
    ax.set_title("Extracted Farneback Optical-Flow Dynamics", fontsize=9.5, fontweight="bold", loc="left")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    return fig


# -----------------------------------------------------------------------------
# Sidebar Navigation & Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Navigation")
    section = st.radio(
        "Go to section",
        [
            "Project Overview",
            "Interactive Video Demo",
            "Model Performance",
            "Methodology & Limitations",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.caption(
        "Final Pipeline: Logistic Regression + 29 Farneback Optical-Flow Features + "
        "7-Frame Centered Majority Smoothing (causal=False)."
    )


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">Vision-Based Vehicle Motion Analysis</div>
        <p class="hero-sub">
            Dashcam vehicle ego-motion classification (<strong>AHEAD</strong>, <strong>HALTED</strong>,
            <strong>SHARP_LEFT</strong>, <strong>SHARP_RIGHT</strong>) using dense Farneback optical flow,
            29 engineered features, and temporal smoothing.
        </p>
        <div class="badge-row">
            <span class="badge">OpenCV Farneback Optical Flow</span>
            <span class="badge">29 Engineered Features</span>
            <span class="badge">Logistic Regression (1:4:20:20 Weights)</span>
            <span class="badge">94.31% Test Accuracy | 87.26% Macro-F1</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Section A: Project Overview
# -----------------------------------------------------------------------------
if section == "Project Overview":
    st.subheader("Problem & Pipeline")
    col1, col2 = st.columns([1.25, 1.0], gap="large")

    with col1:
        st.markdown(
            """
            This project classifies dashcam vehicle motion states purely from monocular RGB video frames,
            without GPS, IMU, steering-angle telemetry, or camera calibration.

            **End-to-End Inference Pipeline:**
            1. **Preprocessing:** Resize frames to `640 x 370` grayscale.
            2. **Dense Optical Flow:** Compute Farneback optical flow between consecutive frames.
            3. **Feature Engineering (`exp4_temporal`):** Extract **29 features** across 5 groups:
               global motion (4), 8-bin direction histograms (8), left/right/top/bottom spatial asymmetry (8),
               flow divergence (3), and causal rolling temporal averages (6).
            4. **Classification:** `StandardScaler` + `LogisticRegression` trained with `custom-v4-sym` sample weights
               (`AHEAD=1, HALTED=4, SHARP_LEFT=20, SHARP_RIGHT=20`).
            5. **Post-Processing:** 7-frame centered majority-vote smoothing (`causal=False`).
            """
        )

    with col2:
        st.markdown("**Four Target Motion Classes**")
        for cls, desc in CLASS_DESCRIPTIONS.items():
            st.markdown(
                f"<div style='border-left: 4px solid {CLASS_COLORS[cls]}; padding: 0.45rem 0.75rem; "
                f"margin-bottom: 0.5rem; background: #f8fafc; border-radius: 4px;'>"
                f"<strong style='color:#0f172a;'>{cls}</strong><br><span style='font-size:0.88rem; color:#475569;'>{desc}</span></div>",
                unsafe_allow_html=True,
            )


# -----------------------------------------------------------------------------
# Section B & C: Interactive Video Demo & Prediction Visualisation
# -----------------------------------------------------------------------------
elif section == "Interactive Video Demo":
    st.subheader("Interactive Dashcam Video Inference")

    with st.expander("How to Try This Demo", expanded=True):
        st.markdown(
            f"- **Supported formats:** Short forward-facing driving videos (`.mp4`, `.avi`, `.mov`, `.mkv`) up to **{MAX_UPLOAD_MB} MB** supported by OpenCV's video decoder.\n"
            "- **Internal processing:** The app decodes the uploaded video into sequential frames in memory and runs the Farneback optical-flow + 29-feature pipeline.\n"
            "- **Best results:** Use a short, stable front-facing dashcam clip.\n"
            "- **Note:** Predictions on newly uploaded, unlabelled videos are **demonstrations**, not measured accuracy."
        )

    with st.expander("Advanced Video Processing", expanded=False):
        max_frames = st.slider(
            "Max Frames to Process",
            min_value=60,
            max_value=MAX_FRAMES_CAP,
            value=DEFAULT_MAX_FRAMES,
            step=30,
            help="Maximum number of sequential frames processed for one uploaded video (default 240, max 300). Excess frames beyond this cap are truncated.",
        )
        frame_stride = st.slider(
            "Frame Stride (Experimental if > 1)",
            min_value=1,
            max_value=5,
            value=1,
            help="Interval between selected frames. Default = 1 processes every consecutive frame. Stride > 1 changes the time interval between frames, affecting optical flow and temporal features.",
        )
        if frame_stride > 1:
            st.warning(
                "Experimental setting: Frame stride > 1 alters the inter-frame interval used by Farneback optical flow "
                "and rolling temporal features and has not been validated against the benchmarked pipeline."
            )

    uploaded_video = st.file_uploader(
        "Upload a short dashcam video (MP4, AVI, MOV, MKV)",
        type=["mp4", "avi", "mov", "mkv"],
    )

    if uploaded_video is not None:
        size_mb = len(uploaded_video.getvalue()) / (1024 * 1024)
        if size_mb > MAX_UPLOAD_MB:
            st.error(f"File size ({size_mb:.1f} MB) exceeds the {MAX_UPLOAD_MB} MB limit.")
        else:
            st.video(uploaded_video)
            if st.button("Run Motion Analysis Pipeline", type="primary"):
                with st.spinner("Computing Farneback optical flow, 29 features, and predictions..."):
                    try:
                        df_pred, df_feats, sample_visuals, fps, total_raw, class_mapping = run_video_inference(
                            uploaded_video.getvalue(), max_frames=max_frames, frame_stride=frame_stride
                        )
                    except Exception as exc:
                        st.error(f"Video processing failed: {exc}")
                        df_pred = None

                if df_pred is not None:
                    st.success(
                        f"Processed **{len(df_pred)}** consecutive optical-flow pairs chronologically "
                        f"(stride: `{frame_stride}`, video FPS: `{fps:.2f}`, total raw frames reported: `{total_raw}`)."
                    )

                    # Timeline & Flow Dynamics
                    st.markdown("#### Predicted Vehicle State Over Time (Raw vs. 7-Frame Smoothed)")
                    fig_tl = plot_timeline(df_pred)
                    st.pyplot(fig_tl, use_container_width=True)
                    plt.close(fig_tl)

                    fig_fl = plot_flow_magnitude(df_pred)
                    st.pyplot(fig_fl, use_container_width=True)
                    plt.close(fig_fl)

                    # Class Distribution Summary (Raw vs. Smoothed)
                    st.markdown("#### Frame Counts & Percentages (Raw vs. Smoothed)")
                    raw_counts = df_pred["raw_pred"].value_counts()
                    sm_counts = df_pred["smoothed_pred"].value_counts()
                    n_total = len(df_pred)
                    dist_rows = []
                    for cls in ["AHEAD", "HALTED", "SHARP_LEFT", "SHARP_RIGHT"]:
                        rc = int(raw_counts.get(cls, 0))
                        sc = int(sm_counts.get(cls, 0))
                        dist_rows.append(
                            {
                                "Class": cls,
                                "Raw Frames": rc,
                                "Raw %": f"{(rc / n_total * 100) if n_total else 0.0:.1f}%",
                                "Smoothed Frames": sc,
                                "Smoothed %": f"{(sc / n_total * 100) if n_total else 0.0:.1f}%",
                            }
                        )
                    st.dataframe(pd.DataFrame(dist_rows), use_container_width=True, hide_index=True)

                    # Per-Frame Motion Statistics & Distribution Mismatch Check
                    st.markdown("#### Motion Diagnostics & Training Feature Comparison")
                    bench_df = load_training_feature_benchmarks()
                    comp_rows = []
                    mismatch_flags = []
                    for _, brow in bench_df.iterrows():
                        col_name = brow["Feature"]
                        v_series = df_feats[col_name]
                        v_mean = float(v_series.mean())
                        comp_rows.append(
                            {
                                "Feature": col_name,
                                "Uploaded Min": round(float(v_series.min()), 3),
                                "Uploaded Mean": round(v_mean, 3),
                                "Uploaded Max": round(float(v_series.max()), 3),
                                "Train AHEAD (p05–p95)": brow["Train AHEAD (p05–p95)"],
                                "Train AHEAD (Mean)": brow["Train AHEAD (Mean)"],
                                "Train HALTED (p05–p95)": brow["Train HALTED (p05–p95)"],
                            }
                        )
                        if col_name in ("mean_magnitude", "rolling_mean_magnitude_5") and v_mean < brow["_ahead_p05"]:
                            mismatch_flags.append(
                                f"`{col_name}` mean (`{v_mean:.3f}`) is below the 5th percentile of training `AHEAD` "
                                f"(`{brow['_ahead_p05']:.3f}`), overlapping the training `HALTED` range."
                            )
                    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

                    if mismatch_flags:
                        st.warning(
                            "**Distribution Mismatch Detected:** " + " ".join(mismatch_flags) + " "
                            "Because the training dataset (`~25 FPS` urban/textured dashcam clips) has much higher `AHEAD` "
                            "optical flow (`mean_magnitude` = 8.08 px/frame) and `HALTED` carries a `4.0x` class weight, "
                            "low-flow highway or smooth/high-FPS footage can fall into the `HALTED` decision region."
                        )

                    with st.expander("Pipeline & Class-Index Verification", expanded=False):
                        st.write(f"**LabelEncoder Class Mapping:** `{class_mapping}` (confirms `HALTED` = index `{class_mapping.get('HALTED')}`)")
                        st.write(f"**Exact Feature Count & Order:** `{len(FEATURE_COLS)}` features (`exp4_temporal`)")
                        st.code(", ".join(FEATURE_COLS))

                    # Optical Flow Snapshots
                    if sample_visuals:
                        st.markdown("#### Optical-Flow Visualizations (Sampled Video Frames)")
                        vis_cols = st.columns(len(sample_visuals))
                        for col, (f_idx, rgb_f, flow_f, mag_val) in zip(vis_cols, sample_visuals):
                            with col:
                                st.image(rgb_f, caption=f"Frame {f_idx}", use_container_width=True)
                                st.image(flow_f, caption=f"Farneback HSV Flow (mean mag: {mag_val:.2f})", use_container_width=True)

                    # Table & CSV Download
                    st.markdown("#### Frame-Wise Predictions & Class Probabilities")
                    st.dataframe(df_pred, use_container_width=True, height=260)
                    csv_bytes = df_pred.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Download Prediction CSV",
                        data=csv_bytes,
                        file_name="vehicle_motion_predictions.csv",
                        mime="text/csv",
                    )


# -----------------------------------------------------------------------------
# Section D: Model Performance (Committed Artifacts Only)
# -----------------------------------------------------------------------------
elif section == "Model Performance":
    st.subheader("Final Selected Inference Pipeline — Held-Out Test Performance")
    st.markdown(
        "**Final selected model:** Logistic Regression &nbsp;|&nbsp; "
        "**Feature set:** 29 engineered features (`exp4_temporal`) &nbsp;|&nbsp; "
        "**Class weighting:** `custom-v4-sym` &nbsp;|&nbsp; "
        "**Temporal smoothing:** Seven-frame majority vote (`causal=False`) &nbsp;|&nbsp; "
        "**Evaluation:** Held-out `split_v2` test set (`outputs/analysis/error_analysis_report.md`)"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy", "94.31%")
    m2.metric("Test Macro F1", "87.26%")
    m3.metric("Test Frames", "2,972")
    m4.metric("Misclassified Frames", "169")

    st.info(
        "Disclosure: Seven-frame majority-vote smoothing uses centered context (`causal=False`). "
        "This 94.31% accuracy / 87.26% macro F1 result reflects offline sequence processing, not a causal real-time benchmark."
    )

    st.markdown("#### Per-Class Recall (Final Selected Inference Pipeline)")
    recall_rows = [
        {"Class": "AHEAD", "Recall (%)": 95.7, "Recall": "95.7%"},
        {"Class": "HALTED", "Recall (%)": 93.2, "Recall": "93.2%"},
        {"Class": "SHARP_LEFT", "Recall (%)": 83.5, "Recall": "83.5%"},
        {"Class": "SHARP_RIGHT", "Recall (%)": 87.2, "Recall": "87.2%"},
    ]
    recall_df = pd.DataFrame(recall_rows)[["Class", "Recall"]]

    c_tbl, c_bar = st.columns([1.0, 1.3], gap="large")
    with c_tbl:
        st.dataframe(recall_df, use_container_width=True, hide_index=True)
    with c_bar:
        fig_rec, ax_rec = plt.subplots(figsize=(5.5, 2.5))
        classes_r = [r["Class"] for r in recall_rows]
        vals_r = [r["Recall (%)"] for r in recall_rows]
        colors_r = [CLASS_COLORS[c] for c in classes_r]
        bars = ax_rec.barh(classes_r[::-1], vals_r[::-1], color=colors_r[::-1], height=0.55)
        ax_rec.set_xlim(0, 108)
        ax_rec.set_xlabel("Recall (%)", fontsize=9)
        ax_rec.set_title("Final Pipeline Per-Class Test Recall", fontsize=9.5, fontweight="bold")
        ax_rec.grid(axis="x", linestyle="--", alpha=0.35)
        for bar in bars:
            w = bar.get_width()
            ax_rec.text(w + 1.2, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5, fontweight="bold")
        fig_rec.tight_layout()
        st.pyplot(fig_rec, use_container_width=True)
        plt.close(fig_rec)

    st.divider()
    with st.expander("Earlier Model Benchmark — Historical Reference", expanded=False):
        st.caption(
            "Source: `outputs/analysis/model_benchmark_exp4_temporal.csv` (raw predictions with `class_weight='balanced'`). "
            "This earlier benchmark predates the final `custom-v4-sym` class weighting and seven-frame smoothing inference "
            "configuration and must not be mixed with the final 94.31% / 87.26% pipeline metrics above. "
            "(`class_weight_results.csv` and `smoothing_results.csv` are omitted from the primary view because their "
            "`C=0.01` / `class_weight='balanced'` configurations do not match the final `C=1.0` inference pipeline.)"
        )
        bench_path = ANALYSIS_DIR / "model_benchmark_exp4_temporal.csv"
        if bench_path.exists():
            bench_raw = pd.read_csv(bench_path)
            bench_disp = pd.DataFrame(
                {
                    "Earlier Benchmark Model": bench_raw["model"],
                    "Test Accuracy": (bench_raw["test_acc"] * 100).map(lambda v: f"{v:.2f}%"),
                    "Macro F1": (bench_raw["test_f1"] * 100).map(lambda v: f"{v:.2f}%"),
                }
            )
            st.dataframe(bench_disp, use_container_width=True, hide_index=True)
        else:
            st.info("Earlier benchmark CSV not found.")


# -----------------------------------------------------------------------------
# Section E: Methodology & Limitations
# -----------------------------------------------------------------------------
elif section == "Methodology & Limitations":
    st.subheader("Methodology & Technical Limitations")
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown(
            """
            #### Optical Flow & 29 Engineered Features (`exp4_temporal`)
            - **Farneback Dense Optical Flow:** Estimates per-pixel motion `(dx, dy)` between consecutive `640x370` grayscale frames.
            - **Global Motion (4):** `mean_dx`, `mean_dy`, `mean_magnitude`, `std_magnitude`.
            - **Direction Histogram (8):** 8 angular bins (45° sectors) for pixels above `0.5` px/frame magnitude.
            - **Spatial Asymmetry (8):** Left/right/top/bottom flow means and left–right asymmetry (`mean_dx_asym`, `mean_mag_asym`) to capture turning yaw.
            - **Divergence (3):** `mean_divergence`, `std_divergence`, `pos_div_ratio` (`ddx/dx + ddy/dy`) to capture forward expansion.
            - **Temporal Rolling Stats (6):** Causal rolling means (`window = 3, 5`) of key flow features.
            """
        )

    with col2:
        st.markdown(
            """
            #### Explicit Limitations & Disclosures
            - **Non-Causal Temporal Smoothing (`causal=False`):** The 7-frame majority-vote smoothing uses **centered context** (3 frames before + current + 3 frames after). Therefore, the reported `94.31%` accuracy / `87.26%` Macro-F1 is **offline/buffered** evaluation, **not** strictly causal real-time inference.
            - **No Auxiliary Sensors:** Uses monocular RGB frames only—no GPS, IMU, CAN-bus steering angle, or camera intrinsics/calibration.
            - **Transition Boundary Errors:** Error analysis (`outputs/analysis/boundary_error_report.md`) shows **53.3%** of all 169 misclassifications occur within `+/-10` frames of a motion-state transition.
            - **Video-Level Split:** Evaluated on 4 held-out test videos (`split_v2`, 2,972 frame pairs); generalization to unseen camera mounts, night/rain conditions, or different focal lengths is untested.
            """
        )
