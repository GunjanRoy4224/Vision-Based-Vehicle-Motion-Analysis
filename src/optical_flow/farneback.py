"""
farneback.py
============
Purpose:
    Compute dense optical flow between consecutive frames using the
    Farneback algorithm (cv2.calcOpticalFlowFarneback).

    Also provides visualization utilities:
      - Color wheel encoding (hue = direction, value = magnitude)
      - Arrow overlay on frame
      - Side-by-side comparison panels

    This module is imported by:
      - 02_optical_flow_analysis.ipynb  (visualization and annotation aid)
      - motion_features.py              (feature extraction)
      - build_feature_dataset.py        (pipeline)

Inputs:
    Two consecutive grayscale frames as numpy arrays (H, W), uint8

Outputs:
    flow  : np.ndarray of shape (H, W, 2), float32
            flow[..., 0] = dx (horizontal displacement, pixels)
            flow[..., 1] = dy (vertical displacement, pixels)

Resize target:
    All frames are resized to TARGET_SIZE = (640, 370) before flow
    computation to handle the 4 different resolutions in this dataset.
    Width=640, Height=370  →  cv2 uses (width, height) convention.
"""

import cv2
import numpy as np
from pathlib import Path


# ─────────────────────────────────────────────
# RESIZE CONFIGURATION
# ─────────────────────────────────────────────

TARGET_W = 640
TARGET_H = 370
TARGET_SIZE = (TARGET_W, TARGET_H)   


# ─────────────────────────────────────────────
# FARNEBACK PARAMETERS
# These are tuned for dashcam footage at ~25fps.
# ─────────────────────────────────────────────

FARNEBACK_PARAMS = dict(
    pyr_scale  = 0.5,    # Image pyramid scale: 0.5 = each level half the size
    levels     = 3,      # Number of pyramid levels
    winsize    = 15,     # Averaging window size: larger = smoother, slower
    iterations = 3,      # Iterations per pyramid level
    poly_n     = 5,      # Pixel neighborhood size for polynomial expansion (5 or 7)
    poly_sigma = 1.2,    # Gaussian std for polynomial expansion smoothing
    flags      = 0,      # No special flags
)


# ─────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────

def resize_frame(frame: np.ndarray) -> np.ndarray:
    """ Resize a frame to TARGET_SIZE using INTER_AREA interpolation.
    INTER_AREA is preferred for downscaling (avoids aliasing). """

    if frame.shape[:2] == (TARGET_H, TARGET_W):
        return frame   # already correct size, skip resize
    return cv2.resize(frame, TARGET_SIZE, interpolation=cv2.INTER_AREA)


def to_gray(frame: np.ndarray) -> np.ndarray:
    
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def preprocess(frame: np.ndarray) -> np.ndarray:
    """
      1. Resize to TARGET_SIZE
      2. Convert to grayscale

    Args:
        frame: np.ndarray, BGR (H, W, 3), any of the 4 observed sizes

    Returns:
        np.ndarray grayscale (TARGET_H, TARGET_W), uint8
    """
    frame = resize_frame(frame)
    frame = to_gray(frame)
    return frame


# ─────────────────────────────────────────────
# OPTICAL FLOW COMPUTATION
# ─────────────────────────────────────────────

def compute_flow(frame1_gray: np.ndarray,
                 frame2_gray: np.ndarray) -> np.ndarray:
    """
    Compute dense optical flow between two consecutive grayscale frames
    using the Farneback algorithm.

    Both frames MUST already be:
      - Grayscale (2D array)
      - Same size (ideally resized with preprocess() first)

    Args:
        frame1_gray: np.ndarray (H, W), uint8 — earlier frame (t)
        frame2_gray: np.ndarray (H, W), uint8 — later frame  (t+1)

    Returns:
        flow: np.ndarray (H, W, 2), float32
              flow[y, x, 0] = horizontal motion (dx) at pixel (x, y)
              flow[y, x, 1] = vertical motion   (dy) at pixel (x, y)

    Physical interpretation for a forward-facing dashcam:
        dx > 0  →  pixel moved right
        dx < 0  →  pixel moved left
        dy > 0  →  pixel moved down  (vehicle moving forward — scene expands)
        dy < 0  →  pixel moved up    (vehicle reversing — scene contracts)
    """
    flow = cv2.calcOpticalFlowFarneback(
        frame1_gray,
        frame2_gray,
        None,             # flow output (None = allocate new)
        **FARNEBACK_PARAMS
    )
    return flow   # shape: (H, W, 2), dtype: float32


def compute_flow_from_bgr(frame1_bgr: np.ndarray,
                           frame2_bgr: np.ndarray) -> np.ndarray:
    """
    Convenience wrapper: accepts raw BGR frames, handles all preprocessing,
    and returns the optical flow array.

    Use this in pipelines where you load raw frames directly.

    Args:
        frame1_bgr: np.ndarray (H, W, 3), BGR — earlier frame
        frame2_bgr: np.ndarray (H, W, 3), BGR — later frame

    Returns:
        flow: np.ndarray (TARGET_H, TARGET_W, 2), float32
    """
    gray1 = preprocess(frame1_bgr)
    gray2 = preprocess(frame2_bgr)
    return compute_flow(gray1, gray2)


# ─────────────────────────────────────────────
# FLOW COMPONENTS
# ─────────────────────────────────────────────

def get_flow_components(flow: np.ndarray):
   
    dx        = flow[..., 0]
    dy        = flow[..., 1]
    magnitude, angle = cv2.cartToPolar(dx, dy, angleInDegrees=True)
    return dx, dy, magnitude, angle


# ─────────────────────────────────────────────
# VISUALIZATION — COLOR WHEEL ENCODING
# ─────────────────────────────────────────────

def flow_to_color(flow: np.ndarray) -> np.ndarray:
    """
    Convert flow field to a BGR color image using HSV color wheel encoding:
      - Hue   (H) = flow direction  (0–360° → 0–180 in OpenCV)
      - Value (V) = flow magnitude  (normalized to 0–255)
      - Saturation = 255 (fully saturated)

    This is the standard visualization for optical flow.
    Each pixel's color tells you:
      - WHAT DIRECTION it moved (color)
      - HOW FAST it moved (brightness)

    Color key:
      Red/Orange  → rightward motion
      Cyan/Teal   → leftward motion
      Green       → downward (scene expanding, vehicle moving forward)
      Purple/Pink → upward (scene contracting, vehicle reversing)
      Black       → no motion (HALTED or static background)

    Args:
        flow: np.ndarray (H, W, 2), float32

    Returns:
        bgr_vis: np.ndarray (H, W, 3), uint8 — color-coded flow image
    """
    dx, dy, magnitude, angle = get_flow_components(flow)

    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = angle / 2                  # OpenCV hue is 0–180
    hsv[..., 1] = 255                         # Full saturation
    hsv[..., 2] = cv2.normalize(             # Brightness = magnitude
        magnitude, None, 0, 255, cv2.NORM_MINMAX
    )

    bgr_vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bgr_vis


def flow_to_arrow_overlay(frame_bgr: np.ndarray,
                           flow: np.ndarray,
                           step: int = 20,
                           scale: float = 3.0,
                           color: tuple = (0, 255, 0),
                           min_magnitude: float = 1.0) -> np.ndarray:
    """
    Draw motion arrows on top of the original frame at a grid of sample points.

    Arrows show direction and relative magnitude of motion.
    Only arrows with magnitude > min_magnitude are drawn (suppresses noise).

    Args:
        frame_bgr    : (H, W, 3) BGR frame to draw on (will be resized)
        flow         : (H, W, 2) flow array (must match frame size)
        step         : Grid spacing — draw one arrow every `step` pixels
        scale        : Arrow length multiplier (higher = longer arrows)
        color        : Arrow BGR color (default: green)
        min_magnitude: Minimum flow magnitude to draw an arrow

    Returns:
        overlay: (H, W, 3) BGR image with arrows drawn
    """
    # Resize frame to match flow dimensions
    frame_resized = resize_frame(frame_bgr)
    overlay = frame_resized.copy()

    h, w = flow.shape[:2]
    dx, dy, magnitude, _ = get_flow_components(flow)

    for y in range(0, h, step):
        for x in range(0, w, step):
            mag = magnitude[y, x]
            if mag < min_magnitude:
                continue   # skip noise
            ex = int(x + dx[y, x] * scale)
            ey = int(y + dy[y, x] * scale)
            # Clamp to image bounds
            ex = max(0, min(w - 1, ex))
            ey = max(0, min(h - 1, ey))
            cv2.arrowedLine(overlay, (x, y), (ex, ey),
                            color, 1, tipLength=0.3)

    return overlay


# ─────────────────────────────────────────────
# VISUALIZATION — COMPARISON PANELS
# ─────────────────────────────────────────────

def make_comparison_panel(frame1_bgr: np.ndarray,
                           frame2_bgr: np.ndarray,
                           flow: np.ndarray) -> np.ndarray:
    """
    Build a 4-panel side-by-side comparison image:
      [Frame t]  [Frame t+1]  [Color Flow]  [Arrow Overlay]

    Useful for quickly verifying flow quality and understanding
    what the algorithm sees.

    Args:
        frame1_bgr: First frame BGR
        frame2_bgr: Second frame BGR
        flow      : Optical flow (H, W, 2)

    Returns:
        panel: np.ndarray (H, 4*W, 3), uint8 — horizontal concatenation
    """
    f1 = resize_frame(frame1_bgr)
    f2 = resize_frame(frame2_bgr)
    color_flow  = flow_to_color(flow)
    arrow_frame = flow_to_arrow_overlay(frame1_bgr, flow)

    # Add text labels to each panel
    def label(img, text):
        out = img.copy()
        cv2.putText(out, text, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(out, text, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        return out

    f1         = label(f1, "Frame t")
    f2         = label(f2, "Frame t+1")
    color_flow = label(color_flow, "Flow (color)")
    arrow_frame= label(arrow_frame, "Flow (arrows)")

    panel = np.concatenate([f1, f2, color_flow, arrow_frame], axis=1)
    return panel


# ─────────────────────────────────────────────
# BATCH FLOW — for a full video
# ─────────────────────────────────────────────

def compute_flow_sequence(frame_paths: list,
                           verbose: bool = False) -> list[np.ndarray]:
   
    flows = []
    prev_gray = None

    for i, path in enumerate(frame_paths):
        frame_bgr = cv2.imread(str(path))
        if frame_bgr is None:
            raise ValueError(f"Could not read frame: {path}")

        curr_gray = preprocess(frame_bgr)

        if prev_gray is not None:
            flow = compute_flow(prev_gray, curr_gray)
            flows.append(flow)

        prev_gray = curr_gray

        if verbose and i % 50 == 0:
            print(f"  Processed frame {i}/{len(frame_paths)-1}")

    return flows


# ─────────────────────────────────────────────
# QUICK SELF-TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils.dataset_loader import get_video_dirs, get_frame_paths

    print("Farneback self-test")
    print(f"Target size : {TARGET_SIZE}  (W x H)")
    print(f"Parameters  : {FARNEBACK_PARAMS}\n")

    video_dirs = get_video_dirs()
    test_video = video_dirs[0]
    frames     = get_frame_paths(test_video)

    if len(frames) < 2:
        print("ERROR: Test video has fewer than 2 frames.")
        sys.exit(1)

    f1 = cv2.imread(str(frames[0]))
    f2 = cv2.imread(str(frames[1]))

    flow = compute_flow_from_bgr(f1, f2)

    print(f"Input frame size  : {f1.shape}")
    print(f"Flow output shape : {flow.shape}")
    print(f"Flow dtype        : {flow.dtype}")
    print(f"dx range          : [{flow[...,0].min():.3f}, {flow[...,0].max():.3f}]")
    print(f"dy range          : [{flow[...,1].min():.3f}, {flow[...,1].max():.3f}]")

    _, _, mag, _ = get_flow_components(flow)
    print(f"Magnitude mean    : {mag.mean():.4f}")
    print(f"Magnitude max     : {mag.max():.4f}")
    print("\n✓ Self-test passed. Flow computed successfully.")
