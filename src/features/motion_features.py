"""
motion_features.py
==================
Purpose:
    Extract the 4 basic optical-flow motion features from a flow array.
    These are the V1 features, now wrapped as a standalone importable
    module so build_feature_dataset_v2.py can call all feature groups
    through a uniform interface.

    V1 features:
        mean_dx         Mean horizontal displacement (all pixels)
        mean_dy         Mean vertical displacement (all pixels)
        mean_magnitude  Mean per-pixel flow magnitude
        std_magnitude   Std of per-pixel flow magnitude

Input:
    flow: np.ndarray (H, W, 2), float32

Output:
    dict of feature_name -> float

"""

import numpy as np
from src.optical_flow.farneback import get_flow_components


def extract_motion_features(flow: np.ndarray) -> dict:

    dx, dy, magnitude, _ = get_flow_components(flow)

    return {
        "mean_dx":        float(dx.mean()),
        "mean_dy":        float(dy.mean()),
        "mean_magnitude": float(magnitude.mean()),
        "std_magnitude":  float(magnitude.std()),
    }


MOTION_FEATURE_NAMES = [
    "mean_dx",
    "mean_dy",
    "mean_magnitude",
    "std_magnitude",
]
