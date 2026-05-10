"""
divergence_features.py
======================
Purpose:
    Compute the divergence of the optical flow field — a scalar field
    that measures whether flow is locally expanding or contracting.

    Mathematical definition:
        div(F) = ∂dx/∂x + ∂dy/∂y

        Where:
            ∂dx/∂x = how much the horizontal flow changes as we move right
            ∂dy/∂y = how much the vertical flow changes as we move down

    Physical interpretation for a forward-facing dashcam:

        AHEAD (vehicle moving forward):
            The scene expands radially outward from the vanishing point.
            Near-center pixels have near-zero flow.
            Peripheral pixels have strong outward flow.
            → Flow is DIVERGING from the center.
            → div(F) > 0 across most of the frame.
            → Mean divergence is POSITIVE.

        BACKWARDS (vehicle reversing):
            The scene contracts inward toward the vanishing point.
            → Flow is CONVERGING toward the center.
            → div(F) < 0 across most of the frame.
            → Mean divergence is NEGATIVE.
            This is theoretically the best feature for BACKWARDS detection
            once BACKWARDS examples are annotated.

        HALTED:
            Near-zero flow everywhere.
            → div(F) ≈ 0.
            → Mean divergence is near zero.

        SHARP TURN:
            Flow is rotational rather than radial.
            In pure rotation, divergence is near zero because
            the expansion in one direction is cancelled by
            contraction in the perpendicular direction.
            → Mean divergence is near zero (lower than AHEAD).

    Summary of expected values:
        AHEAD:       mean_divergence > 0   (expansion)
        BACKWARDS:   mean_divergence < 0   (contraction)  [when annotated]
        HALTED:      mean_divergence ≈ 0   (no motion)
        SHARP turns: mean_divergence ≈ 0   (rotation, not expansion)

    This is the key feature for separating AHEAD from SHARP turns —
    AHEAD has positive divergence; turning has near-zero divergence.
    Even if both have similar magnitude and similar mean_dx.

Output features (3):
    mean_divergence  Mean divergence across all pixels
    std_divergence   Std of the divergence field
    pos_div_ratio    Fraction of pixels with positive divergence

Implementation:
    Divergence is approximated using finite differences (numpy gradient).
    np.gradient computes central differences, which is accurate to O(h²).

Input:
    flow: np.ndarray (H, W, 2), float32

"""

import numpy as np

DIVERGENCE_FEATURE_NAMES = [
    "mean_divergence",
    "std_divergence",
    "pos_div_ratio",
]


def extract_divergence_features(flow: np.ndarray) -> dict:
    
    dx = flow[..., 0].astype(np.float64)
    dy = flow[..., 1].astype(np.float64)

    # Partial derivatives using central finite differences
    # np.gradient(f, axis) returns ∂f/∂axis using central differences
    # for interior points and one-sided differences at boundaries
    ddx_dx = np.gradient(dx, axis=1)   # ∂dx/∂x
    ddy_dy = np.gradient(dy, axis=0)   # ∂dy/∂y

    divergence = ddx_dx + ddy_dy       # shape: (H, W)

    mean_div    = float(divergence.mean())
    std_div     = float(divergence.std())
    pos_div_ratio = float((divergence > 0).mean())

    return {
        "mean_divergence": mean_div,
        "std_divergence":  std_div,
        "pos_div_ratio":   pos_div_ratio,
    }
