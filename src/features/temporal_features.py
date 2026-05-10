"""
temporal_features.py
=====================
Purpose:
    Compute rolling (causal) temporal context features over a sequence
    of per-frame base features WITHIN a single video.

    Why this is a separate module from motion_features.py / histogram_features.py
    / spatial_features.py / divergence_features.py:
    Those four modules all share the same contract — one flow array in,
    one feature dict out, no knowledge of neighboring frames. Rolling
    features fundamentally need the WHOLE per-video sequence of already-
    computed base features before they can produce a single row's rolling
    value. That's a different shape of function (sequence -> sequence),
    so it gets its own module rather than being forced into the
    single-frame-pair contract the other four modules rely on.

Motivation (from Experiment 3 error analysis):
    Cohen's d showed AHEAD and SHARP_LEFT are well-separated on
    instantaneous features, yet the model still confuses them in
    practice. Investigation found that some turning videos (notably
    0020) contain GRADUAL turns rather than sharp ones — a single
    frame's optical flow during a gradual turn can look like a weak
    AHEAD frame. The discriminating signal is not "what does this
    frame look like" but "what has the motion been doing over the
    last few frames" — i.e. is dx consistently drifting in one
    direction (a sustained turn) or noisy/symmetric (AHEAD)?

    Rolling means smooth out single-frame noise and reveal sustained
    directional trends that one frame alone cannot show.

CRITICAL CAUSALITY CONSTRAINT:
    All rolling windows use ONLY past and current frames within the
    SAME video — never future frames, and never frames from a
    different video. This matters for two separate reasons:

    1. No future leakage: at inference time on an unseen video, we
       only ever have past frames available when classifying the
       current one. A centered or future-looking window would give
       the model information it cannot have in deployment.

    2. No cross-video contamination: rows from different videos are
       adjacent in the flat feature_dataset.csv (video 0006's last
       row sits right above video 0007's first row). A naive
       pandas .rolling() call on the whole DataFrame would compute a
       rolling mean that blends frames from two unrelated videos at
       every video boundary. This module explicitly groups by
       video_id before rolling to prevent that.

Output features (6):
    rolling_mean_dx_3            3-frame causal rolling mean of mean_dx
    rolling_mean_dx_5            5-frame causal rolling mean of mean_dx
    rolling_mean_magnitude_3     3-frame causal rolling mean of mean_magnitude
    rolling_mean_magnitude_5     5-frame causal rolling mean of mean_magnitude
    rolling_mean_dx_left_5       5-frame causal rolling mean of mean_dx_left
    rolling_mean_dx_right_5      5-frame causal rolling mean of mean_dx_right

Edge handling:
    For the first (window-1) frames of each video, fewer than `window`
    past frames exist. pandas .rolling(window, min_periods=1) handles
    this by averaging over however many frames ARE available (1, 2, ...
    up to window). This is preferred over leaving NaN, which would
    require dropping early frames of every video and losing valid
    training rows.

Input:
    A pandas DataFrame already containing the base feature columns
    (mean_dx, mean_magnitude, mean_dx_left, mean_dx_right), sorted by
    (video_id, frame), as produced by build_feature_dataset_v2.py's
    row-collection loop.

Dependencies:
    pandas, numpy
"""

import pandas as pd
import numpy as np

TEMPORAL_FEATURE_NAMES = [
    "rolling_mean_dx_3",
    "rolling_mean_dx_5",
    "rolling_mean_magnitude_3",
    "rolling_mean_magnitude_5",
    "rolling_mean_dx_left_5",
    "rolling_mean_dx_right_5",
]

# (source_column, window_size) pairs defining each rolling feature,
# in the same order as TEMPORAL_FEATURE_NAMES above.
_ROLLING_SPECS = [
    ("mean_dx",        3),
    ("mean_dx",        5),
    ("mean_magnitude", 3),
    ("mean_magnitude", 5),
    ("mean_dx_left",   5),
    ("mean_dx_right",  5),
]


def add_temporal_features(rows_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add 6 rolling temporal context columns to a feature DataFrame.

    Must be called AFTER all base features (motion, histogram, spatial,
    divergence) have been computed for every frame pair in every video,
    and the DataFrame must contain a 'video_id' and 'frame' column.

    Args:
        rows_df: DataFrame with at least columns:
                 video_id, frame, mean_dx, mean_magnitude,
                 mean_dx_left, mean_dx_right
                 (one row per labeled frame pair, as built by
                 build_feature_dataset_v2.py's process_video loop)

    Returns:
        Same DataFrame with 6 new rolling feature columns appended.
        Row order and row count are unchanged.

    Raises:
        KeyError if any required source column is missing — this is
        intentional: rolling features depend on spatial features
        (mean_dx_left, mean_dx_right) already existing, so this
        function must run after extract_spatial_features() output
        is present in the row.
    """
    required_cols = {"video_id", "frame", "mean_dx", "mean_magnitude",
                     "mean_dx_left", "mean_dx_right"}
    missing = required_cols - set(rows_df.columns)
    if missing:
        raise KeyError(
            f"add_temporal_features() requires columns {sorted(missing)} "
            "to already exist. Run base feature extraction first."
        )

    df = rows_df.copy()

    # Sort by (video_id, frame) to guarantee correct temporal order.
    # This is essential — rolling() respects row order, not the frame
    # column's values, so if rows arrive out of order the rolling
    # window would silently compute garbage.
    df = df.sort_values(["video_id", "frame"]).reset_index(drop=True)

    for feature_name, (source_col, window) in zip(TEMPORAL_FEATURE_NAMES, _ROLLING_SPECS):
        # groupby('video_id') ensures the rolling window NEVER crosses
        # a video boundary — pandas resets the window at each group start.
        # min_periods=1 means early frames (fewer than `window` past
        # frames available) use whatever history exists rather than NaN.
        df[feature_name] = (
            df.groupby("video_id")[source_col]
              .transform(lambda s: s.rolling(window=window, min_periods=1).mean())
        )

    return df


def verify_no_cross_video_leakage(df: pd.DataFrame, sample_size: int = 5) -> bool:
    """
    Sanity-check utility: verify that the first frame of each video's
    rolling features equal that video's own first-frame base feature
    value (since with min_periods=1, a window of size N at the very
    first frame should equal just that single frame's value — if it
    doesn't, the window incorrectly pulled in a previous video's data).

    Args:
        df: DataFrame after add_temporal_features() has been applied
        sample_size: number of videos to spot-check

    Returns:
        True if all checks pass, False otherwise (prints details on failure)
    """
    df_sorted = df.sort_values(["video_id", "frame"])
    video_ids = df_sorted["video_id"].unique()[:sample_size]

    all_passed = True
    for vid in video_ids:
        first_row = df_sorted[df_sorted["video_id"] == vid].iloc[0]
        # At the first frame of a video, rolling_mean_dx_3 must equal
        # mean_dx exactly (window of 1 available frame = itself).
        expected = first_row["mean_dx"]
        actual   = first_row["rolling_mean_dx_3"]
        if not np.isclose(expected, actual, atol=1e-9):
            print(f"  ✗ LEAKAGE SUSPECTED in video {vid}: "
                  f"first-frame rolling_mean_dx_3={actual:.6f} != "
                  f"mean_dx={expected:.6f}")
            all_passed = False

    if all_passed:
        print(f"  ✓ No cross-video leakage detected "
              f"(checked {len(video_ids)} videos' first frames).")
    return all_passed
