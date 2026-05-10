"""
spatial_features.py
===================
Purpose:
    Capture the SPATIAL STRUCTURE of optical flow by computing motion
    statistics separately for image sub-regions.

    Why global statistics fail for turning detection:
        Global mean_dx for a SHARP_LEFT turn is positive.
        But global mean_dx for a fast AHEAD drive with a slight right-curve
        is ALSO slightly positive.
        A global statistic cannot tell these apart.

    Why spatial features succeed:
        In a SHARP_LEFT turn:
            LEFT half of image:  flow vectors point LEFT (toward center)
            RIGHT half of image: flow vectors point RIGHT (away from center)
            → mean_dx_left < 0,  mean_dx_right >> 0
            → ASYMMETRY: mean_dx_right - mean_dx_left is large and positive

        In AHEAD motion:
            LEFT half:  flow vectors point left-and-down
            RIGHT half: flow vectors point right-and-down
            → mean_dx_left < 0,  mean_dx_right > 0  (symmetric)
            → ASYMMETRY is SMALL because both sides are roughly equal

        In SHARP_RIGHT turn:
            LEFT half:  flow vectors strongly leftward
            RIGHT half: flow vectors mildly rightward or also leftward
            → mean_dx_left << 0, mean_dx_right ≈ 0
            → ASYMMETRY is large and negative

    The LEFT vs RIGHT asymmetry is the strongest new discriminator for turns.

Regions:
    left_half   : columns 0   to W//2
    right_half  : columns W//2 to W
    top_half    : rows    0   to H//2
    bottom_half : rows    H//2 to H

Output features (8):
    mean_dx_left     mean horizontal flow in left half
    mean_dx_right    mean horizontal flow in right half
    mean_dy_top      mean vertical flow in top half
    mean_dy_bottom   mean vertical flow in bottom half
    mean_mag_left    mean flow magnitude in left half
    mean_mag_right   mean flow magnitude in right half
    mean_dx_asym     mean_dx_right - mean_dx_left  (asymmetry signal)
    mean_mag_asym    mean_mag_right - mean_mag_left

Input:
    flow: np.ndarray (H, W, 2), float32

"""

import numpy as np
import cv2

SPATIAL_FEATURE_NAMES = [
    "mean_dx_left",
    "mean_dx_right",
    "mean_dy_top",
    "mean_dy_bottom",
    "mean_mag_left",
    "mean_mag_right",
    "mean_dx_asym",
    "mean_mag_asym",
]


def extract_spatial_features(flow: np.ndarray) -> dict:
    
    H, W = flow.shape[:2]
    mid_w = W // 2
    mid_h = H // 2

    dx = flow[..., 0]
    dy = flow[..., 1]
    magnitude, _ = cv2.cartToPolar(dx, dy)

    # ── Left / Right splits ────────────────────────────────────────────────
    dx_left   = dx[:, :mid_w]
    dx_right  = dx[:, mid_w:]
    mag_left  = magnitude[:, :mid_w]
    mag_right = magnitude[:, mid_w:]

    mean_dx_left  = float(dx_left.mean())
    mean_dx_right = float(dx_right.mean())
    mean_mag_left  = float(mag_left.mean())
    mean_mag_right = float(mag_right.mean())

    # ── Top / Bottom splits ────────────────────────────────────────────────
    dy_top    = dy[:mid_h, :]
    dy_bottom = dy[mid_h:, :]

    mean_dy_top    = float(dy_top.mean())
    mean_dy_bottom = float(dy_bottom.mean())

    # ── Asymmetry features ─────────────────────────────────────────────────
    mean_dx_asym  = mean_dx_right  - mean_dx_left
    mean_mag_asym = mean_mag_right - mean_mag_left

    return {
        "mean_dx_left":   mean_dx_left,
        "mean_dx_right":  mean_dx_right,
        "mean_dy_top":    mean_dy_top,
        "mean_dy_bottom": mean_dy_bottom,
        "mean_mag_left":  mean_mag_left,
        "mean_mag_right": mean_mag_right,
        "mean_dx_asym":   mean_dx_asym,
        "mean_mag_asym":  mean_mag_asym,
    }
