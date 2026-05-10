"""
histogram_features.py
=====================
Purpose:
    Extract a normalized 8-bin direction histogram from an optical flow field.

    For each pixel, we compute the angle of its (dx, dy) flow vector and
    bin that angle into one of 8 directional sectors (each 45° wide).
    We then normalize the bin counts to sum to 1, giving the proportion
    of pixels moving in each direction.

    Why this helps:
        Global statistics like mean_dx see the AVERAGE direction.
        But AHEAD motion has flow vectors pointing in MANY directions
        (radiating outward from the vanishing point):
            - Top-left area flows toward top-left
            - Bottom-right area flows toward bottom-right
            - Center has near-zero flow
        → The histogram is broad / multi-modal.

        Turning motion has most flow vectors pointing in ONE direction
        (the frame sweeps in a single rotational direction):
            - SHARP_LEFT: most vectors point rightward (90°–135° region)
            - SHARP_RIGHT: most vectors point leftward (270°–315° region)
        → The histogram is narrow / uni-modal with a dominant bin.

        HALTED has near-zero magnitude everywhere — histogram is
        essentially uniform noise across all bins.

    This is the single most important Phase 4 feature group for
    separating AHEAD from SHARP_LEFT / SHARP_RIGHT.

Output features (8):
    dir_bin_0   fraction of pixels with angle in [  0°,  45°)
    dir_bin_1   fraction of pixels with angle in [ 45°,  90°)
    dir_bin_2   fraction of pixels with angle in [ 90°, 135°)
    dir_bin_3   fraction of pixels with angle in [135°, 180°)
    dir_bin_4   fraction of pixels with angle in [180°, 225°)
    dir_bin_5   fraction of pixels with angle in [225°, 270°)
    dir_bin_6   fraction of pixels with angle in [270°, 315°)
    dir_bin_7   fraction of pixels with angle in [315°, 360°)

Input:
    flow: np.ndarray (H, W, 2), float32

"""

import numpy as np
import cv2

N_BINS = 8
BIN_SIZE_DEG = 360 / N_BINS   # 45°

HISTOGRAM_FEATURE_NAMES = [f"dir_bin_{i}" for i in range(N_BINS)]


def extract_histogram_features(flow: np.ndarray,
                                magnitude_threshold: float = 0.5) -> dict:
    """
    Implementation steps:
        1. Compute per-pixel (magnitude, angle) from (dx, dy)
        2. Mask pixels below magnitude threshold (exclude noise)
        3. Bin the angles of remaining pixels into 8 equal sectors
        4. Normalize bin counts by total pixel count (not just active pixels)
           so that a HALTED scene (few active pixels) produces small values
           in all bins rather than a spuriously uniform histogram

    Args:
        flow                : np.ndarray (H, W, 2), float32
        magnitude_threshold : Pixels with magnitude below this are excluded.
                              Default 0.5 pixels/frame filters sub-pixel noise.

    Returns:
        dict with keys dir_bin_0 through dir_bin_7, values in [0, 1]
        Values sum to <= 1 (less if many pixels are below threshold)
    """
    dx = flow[..., 0]
    dy = flow[..., 1]

    # cv2.cartToPolar returns angle in [0, 360) when angleInDegrees=True
    magnitude, angle = cv2.cartToPolar(dx, dy, angleInDegrees=True)

    total_pixels = magnitude.size   # H * W

    # Mask: only pixels with meaningful motion
    active_mask = magnitude > magnitude_threshold
    active_angles = angle[active_mask]

    # Initialize all bins to zero
    bins = np.zeros(N_BINS, dtype=np.float64)

    if active_angles.size > 0:
        # np.floor(angle / 45) gives bin index 0–7
        # clip to [0, 7] to handle the edge case angle==360.0
        bin_indices = np.clip(
            np.floor(active_angles / BIN_SIZE_DEG).astype(int),
            0, N_BINS - 1
        )
        for b in range(N_BINS):
            bins[b] = np.sum(bin_indices == b)

    # Normalize by total pixels so the feature scales with scene activity
    bins = bins / total_pixels

    return {f"dir_bin_{i}": float(bins[i]) for i in range(N_BINS)}


def compute_histogram_entropy(histogram_features: dict) -> float:
    """
    Compute Shannon entropy of the direction histogram.

    High entropy → flow directions are spread across many bins (AHEAD or HALTED)
    Low entropy  → flow concentrated in few bins (SHARP turn)

    This is a useful diagnostic feature but is NOT included in the
    feature dataset by default — it can be added in further phases.

    Args:
        histogram_features: dict output of extract_histogram_features()

    Returns:
        float: entropy in bits (0 = all flow in one bin, log2(8)=3 = uniform)
    """
    values = np.array([histogram_features[f"dir_bin_{i}"] for i in range(N_BINS)])
    total  = values.sum()
    if total < 1e-9:
        return 0.0   # no active pixels = undefined entropy, return 0
    probs  = values / total
    probs  = probs[probs > 0]   # avoid log(0)
    return float(-np.sum(probs * np.log2(probs)))
