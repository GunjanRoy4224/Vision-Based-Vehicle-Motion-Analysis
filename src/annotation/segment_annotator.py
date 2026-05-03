"""
segment_annotator.py
====================
Purpose:
    Interactive OpenCV-based tool for creating segment-level ground-truth
    annotations for the Vehicle State Classification project.

    Saves annotations in the format:
        video_id, start_frame, end_frame, state
    into data/annotations/annotations.csv

Usage:
    # Annotate a specific video:
    python src/annotation/segment_annotator.py --video 0000

    # Resume annotation (already-annotated segments shown in overlay):
    python src/annotation/segment_annotator.py --video 0000

    # Annotate all videos one-by-one:
    python src/annotation/segment_annotator.py --all

Keyboard Controls:
    SPACE       Play / Pause
    D           Next frame (works while paused)
    A           Previous frame (works while paused)
    F           Fast forward 10 frames
    B           Go back 10 frames
    1           Select state: AHEAD
    2           Select state: HALTED
    3           Select state: BACKWARDS
    4           Select state: SHARP_LEFT
    5           Select state: SHARP_RIGHT
    M           Mark segment START (at current frame)
    N           Mark segment END   (at current frame)
    ENTER       Save current segment to memory
    U           Undo last saved segment (this session)
    Q           Write all to CSV and exit


"""

import cv2
import csv
import sys
import argparse
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

# ── Project imports ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.dataset_loader import (
    RAW_DATA_DIR,
    ANNOTATIONS_FILE,
    get_video_dirs,
    get_frame_paths,
)
from src.optical_flow.farneback import TARGET_W, TARGET_H


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

STATES = {
    ord("1"): "AHEAD",
    ord("2"): "HALTED",
    ord("3"): "BACKWARDS",
    ord("4"): "SHARP_LEFT",
    ord("5"): "SHARP_RIGHT",
}

# Display colors per state (BGR)
STATE_COLORS = {
    "AHEAD":       (0,   200,  0),    # green
    "HALTED":      (0,   0,    220),  # red
    "BACKWARDS":   (0,   165,  255),  # orange
    "SHARP_LEFT":  (255, 180,  0),    # blue-ish
    "SHARP_RIGHT": (180, 0,    255),  # purple
    None:          (180, 180,  180),  # grey (no state selected)
}

# Playback
DEFAULT_FPS   = 10    # display fps (slow enough to observe motion)
FRAME_STEP    = 10    # frames skipped by F / B keys

# Display panel dimensions
DISPLAY_W     = 900   # width of the video display area
DISPLAY_H     = int(DISPLAY_W * TARGET_H / TARGET_W)
PANEL_H       = 160   # height of the info panel below the video
WINDOW_H      = DISPLAY_H + PANEL_H
WINDOW_NAME   = "Vehicle State Annotator  |  Press H for help"

CSV_COLUMNS   = ["video_id", "start_frame", "end_frame", "state"]


# ─────────────────────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Segment:
    video_id:    str
    start_frame: int
    end_frame:   int
    state:       str

    def to_row(self) -> list:
        return [self.video_id, self.start_frame, self.end_frame, self.state]

    def __str__(self) -> str:
        return (f"{self.video_id}  "
                f"[{self.start_frame:06d} → {self.end_frame:06d}]  "
                f"{self.state}")


@dataclass
class AnnotationState:
    """Tracks everything about the current annotation session."""
    video_id:       str
    total_frames:   int
    current_frame:  int         = 0
    playing:        bool        = False
    selected_state: Optional[str] = None
    seg_start:      Optional[int] = None
    seg_end:        Optional[int] = None
    session_segments: list      = field(default_factory=list)   # saved this session
    existing_segments: list     = field(default_factory=list)   # loaded from CSV
    status_msg:     str         = ""
    status_color:   tuple       = (255, 255, 255)
    show_help:      bool        = False


# ─────────────────────────────────────────────────────────────────────────────
# CSV MANAGER
# ─────────────────────────────────────────────────────────────────────────────

class CSVManager:
    """
    Handles reading from and writing to annotations.csv.

    Design decisions:
    - Reads existing rows at startup so we never lose prior work.
    - Appends new segments (does not rewrite the whole file).
    - On exit, rewrites cleanly sorted by video_id then start_frame.
    """

    def __init__(self, csv_path: Path):
        self.csv_path = csv_path
        csv_path.parent.mkdir(parents=True, exist_ok=True)

    def load_existing(self, video_id: str) -> list[Segment]:
        """Load all segments already annotated for this video_id."""
        segments = []
        if not self.csv_path.exists():
            return segments
        with open(self.csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["video_id"] == video_id:
                    segments.append(Segment(
                        video_id    = row["video_id"],
                        start_frame = int(row["start_frame"]),
                        end_frame   = int(row["end_frame"]),
                        state       = row["state"],
                    ))
        return sorted(segments, key=lambda s: s.start_frame)

    def load_all(self) -> list[Segment]:
        """Load every segment across all videos."""
        segments = []
        if not self.csv_path.exists():
            return segments
        with open(self.csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                segments.append(Segment(
                    video_id    = row["video_id"],
                    start_frame = int(row["start_frame"]),
                    end_frame   = int(row["end_frame"]),
                    state       = row["state"],
                ))
        return segments

    def write_all(self, segments: list[Segment]) -> None:
        """
        Write all segments (sorted) to CSV.
        Called on exit. Safe — creates file if missing.
        """
        sorted_segs = sorted(segments, key=lambda s: (s.video_id, s.start_frame))
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_COLUMNS)
            for seg in sorted_segs:
                writer.writerow(seg.to_row())
        print(f"\n  Saved {len(sorted_segs)} segments → {self.csv_path}")


# ─────────────────────────────────────────────────────────────────────────────
# DISPLAY RENDERING
# ─────────────────────────────────────────────────────────────────────────────

def render_frame(frame_bgr: np.ndarray,
                 state:     AnnotationState,
                 frame_idx: int) -> np.ndarray:
    """
    Compose the full display:
      [Video frame with segment overlay]
      [Info panel: state, frame number, segment start/end, saved list]

    Args:
        frame_bgr : Raw BGR frame from disk
        state     : Current AnnotationState
        frame_idx : Current frame index

    Returns:
        canvas : (WINDOW_H, DISPLAY_W, 3) BGR image ready for cv2.imshow
    """
    

    # ── Resize video frame to display size ──────────────────────────────────
    video_display = cv2.resize(frame_bgr, (DISPLAY_W, DISPLAY_H),
                               interpolation=cv2.INTER_AREA)

    # ── Highlight annotated segments as colored top bar ──────────────────────
    bar_h   = 12
    bar_img = np.zeros((bar_h, DISPLAY_W, 3), dtype=np.uint8)
    n       = state.total_frames

    all_segs = state.existing_segments + state.session_segments
    for seg in all_segs:
        x1 = int(seg.start_frame / n * DISPLAY_W)
        x2 = int(seg.end_frame   / n * DISPLAY_W)
        color = STATE_COLORS.get(seg.state, (200, 200, 200))
        cv2.rectangle(bar_img, (x1, 0), (x2, bar_h - 1), color, -1)

    # Current frame position — white tick on the bar
    cx = int(frame_idx / n * DISPLAY_W)
    cv2.line(bar_img, (cx, 0), (cx, bar_h - 1), (255, 255, 255), 2)

    # Draw bar on top of video display
    video_display[:bar_h] = cv2.addWeighted(
        video_display[:bar_h], 0.4, bar_img, 0.6, 0
    )

    # ── Mark start / end lines on video ─────────────────────────────────────
    if state.seg_start is not None:
        sx = int(state.seg_start / n * DISPLAY_W)
        cv2.line(video_display, (sx, 0), (sx, DISPLAY_H), (0, 255, 255), 2)
        cv2.putText(video_display, f"M:{state.seg_start}",
                    (sx + 3, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 255), 1)

    if state.seg_end is not None:
        ex = int(state.seg_end / n * DISPLAY_W)
        cv2.line(video_display, (ex, 0), (ex, DISPLAY_H), (255, 100, 0), 2)
        cv2.putText(video_display, f"N:{state.seg_end}",
                    (ex + 3, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 100, 0), 1)

    # ── Show help overlay ────────────────────────────────────────────────────
    if state.show_help:
        overlay = video_display.copy()
        cv2.rectangle(overlay, (10, 10), (420, 260), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.8, video_display, 0.2, 0, video_display)
        help_lines = [
            "KEYBOARD CONTROLS",
            "SPACE  Play / Pause",
            "D / A  Next / Prev frame",
            "F / B  +10 / -10 frames",
            "1      AHEAD",
            "2      HALTED",
            "3      BACKWARDS",
            "4      SHARP_LEFT",
            "5      SHARP_RIGHT",
            "M      Mark segment START",
            "N      Mark segment END",
            "ENTER  Save segment",
            "U      Undo last segment",
            "H      Toggle this help",
            "Q      Save & Exit",
        ]
        for i, line in enumerate(help_lines):
            y = 30 + i * 16
            weight = 2 if i == 0 else 1
            cv2.putText(video_display, line, (18, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), weight)

    # ── Info panel ───────────────────────────────────────────────────────────
    panel = np.zeros((PANEL_H, DISPLAY_W, 3), dtype=np.uint8)
    panel[:] = (30, 30, 30)

    state_color  = STATE_COLORS.get(state.selected_state, (180, 180, 180))
    state_label  = state.selected_state or "--- (press 1–5) ---"
    play_symbol  = "▶ PLAYING" if state.playing else "⏸ PAUSED "

    # Row 1: video id + frame counter + playback
    cv2.putText(panel,
                f"Video: {state.video_id}   "
                f"Frame: {frame_idx:06d} / {state.total_frames - 1:06d}   "
                f"{play_symbol}",
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # Row 2: current selected state (colored)
    cv2.putText(panel, "State: ", (12, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(panel, state_label, (80, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, state_color, 2)

    # Row 3: segment start / end
    start_str = f"M (start): {state.seg_start}" if state.seg_start is not None else "M (start): not set"
    end_str   = f"N (end):   {state.seg_end}"   if state.seg_end   is not None else "N (end):   not set"
    cv2.putText(panel, start_str, (12, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(panel, end_str, (250, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 120, 0), 1)

    # Row 4: status message
    cv2.putText(panel, state.status_msg, (12, 104),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, state.status_color, 1)

    # Row 5: last 3 saved segments (session)
    recent = state.session_segments[-3:]
    label_x = 12
    for i, seg in enumerate(recent):
        color = STATE_COLORS.get(seg.state, (180, 180, 180))
        cv2.putText(panel,
                    f"✓ {seg}",
                    (label_x, 126 + i * 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

    # ── Legend bar ───────────────────────────────────────────────────────────
    legend_items = list(STATE_COLORS.items())[:-1]   # skip None entry
    lx = DISPLAY_W - 320
    cv2.putText(panel, "Legend:", (lx, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    for i, (lstate, lcolor) in enumerate(legend_items):
        key = str(i + 1)
        cv2.putText(panel, f"{key}: {lstate}",
                    (lx, 38 + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, lcolor, 1)

    # ── Combine video + panel ────────────────────────────────────────────────
    canvas = np.vstack([video_display, panel])
    return canvas


# ─────────────────────────────────────────────────────────────────────────────
# CORE ANNOTATION LOOP
# ─────────────────────────────────────────────────────────────────────────────

def run_annotator(video_id: str, csv_manager: CSVManager) -> None:
    """
    Main annotation loop for a single video.

    Flow:
      1. Load all frame paths for the video
      2. Load any existing annotations for this video from CSV
      3. Enter the display/keyboard loop
      4. On Q: merge session segments with existing, write to CSV
    """
    import numpy as np

    # ── Setup ─────────────────────────────────────────────────────────────────
    video_dir   = RAW_DATA_DIR / video_id
    if not video_dir.exists():
        print(f"ERROR: Video folder not found: {video_dir}")
        return

    frame_paths = get_frame_paths(video_dir)
    if len(frame_paths) < 2:
        print(f"ERROR: Video {video_id} has fewer than 2 frames.")
        return

    print(f"\n{'='*60}")
    print(f"  Annotating video: {video_id}  ({len(frame_paths)} frames)")
    print(f"{'='*60}")
    print("  Press H inside the window to see keyboard controls.")
    print("  Press Q to save and exit.\n")

    # Load existing segments for this video
    existing = csv_manager.load_existing(video_id)
    if existing:
        print(f"  Found {len(existing)} existing segments for {video_id}:")
        for seg in existing:
            print(f"    {seg}")

    state = AnnotationState(
        video_id          = video_id,
        total_frames      = len(frame_paths),
        existing_segments = existing,
    )

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, DISPLAY_W, WINDOW_H)

    frame_delay_ms = int(1000 / DEFAULT_FPS)
    last_time      = time.time()

    # ── Main loop ─────────────────────────────────────────────────────────────
    while True:
        # Load current frame
        frame_bgr = cv2.imread(str(frame_paths[state.current_frame]))
        if frame_bgr is None:
            state.status_msg   = f"ERROR: Cannot read frame {state.current_frame}"
            state.status_color = (0, 0, 255)
        else:
            canvas = render_frame(frame_bgr, state, state.current_frame)
            cv2.imshow(WINDOW_NAME, canvas)

        # Advance frame if playing
        now = time.time()
        if state.playing and (now - last_time) >= (1.0 / DEFAULT_FPS):
            if state.current_frame < state.total_frames - 1:
                state.current_frame += 1
            else:
                state.playing = False   # reached end
                state.status_msg   = "Reached end of video."
                state.status_color = (255, 200, 0)
            last_time = now

        # ── Keyboard handling ─────────────────────────────────────────────────
        key = cv2.waitKey(frame_delay_ms if state.playing else 30) & 0xFF

        if key == 255:
            continue   # no key pressed

        # ── Playback controls ────────────────────────────────────────────────
        elif key == ord(" "):
            state.playing = not state.playing
            state.status_msg   = "Playing..." if state.playing else "Paused."
            state.status_color = (200, 200, 200)

        elif key == ord("d"):
            state.playing = False
            state.current_frame = min(state.current_frame + 1,
                                      state.total_frames - 1)
            state.status_msg   = f"→ Frame {state.current_frame}"
            state.status_color = (200, 200, 200)

        elif key == ord("a"):
            state.playing = False
            state.current_frame = max(state.current_frame - 1, 0)
            state.status_msg   = f"← Frame {state.current_frame}"
            state.status_color = (200, 200, 200)

        elif key == ord("f"):
            state.playing = False
            state.current_frame = min(state.current_frame + FRAME_STEP,
                                      state.total_frames - 1)
            state.status_msg   = f"→→ Frame {state.current_frame}"
            state.status_color = (200, 200, 200)

        elif key == ord("b"):
            state.playing = False
            state.current_frame = max(state.current_frame - FRAME_STEP, 0)
            state.status_msg   = f"←← Frame {state.current_frame}"
            state.status_color = (200, 200, 200)

        # ── State selection (1–5) ─────────────────────────────────────────────
        elif key in STATES:
            state.selected_state = STATES[key]
            state.status_msg     = f"Selected: {state.selected_state}"
            state.status_color   = STATE_COLORS[state.selected_state]

        # ── Segment marking ───────────────────────────────────────────────────
        elif key == ord("m"):
            state.seg_start    = state.current_frame
            state.status_msg   = f"Segment START marked: {state.seg_start}"
            state.status_color = (0, 255, 255)

        elif key == ord("n"):
            state.seg_end      = state.current_frame
            state.status_msg   = f"Segment END marked: {state.seg_end}"
            state.status_color = (255, 120, 0)

        # ── Save segment ──────────────────────────────────────────────────────
        elif key == 13:   # ENTER
            err = _validate_segment(state)
            if err:
                state.status_msg   = f"ERROR: {err}"
                state.status_color = (0, 0, 255)
            else:
                seg = Segment(
                    video_id    = state.video_id,
                    start_frame = state.seg_start,
                    end_frame   = state.seg_end,
                    state       = state.selected_state,
                )
                state.session_segments.append(seg)
                state.status_msg   = f"✓ Saved: {seg}"
                state.status_color = (0, 220, 0)
                # Reset segment markers after saving
                state.seg_start = None
                state.seg_end   = None
                print(f"  Saved: {seg}")

        # ── Undo ─────────────────────────────────────────────────────────────
        elif key == ord("u"):
            if state.session_segments:
                removed = state.session_segments.pop()
                state.status_msg   = f"Undone: {removed}"
                state.status_color = (255, 165, 0)
                print(f"  Undone: {removed}")
            else:
                state.status_msg   = "Nothing to undo."
                state.status_color = (180, 180, 180)

        # ── Help toggle ───────────────────────────────────────────────────────
        elif key == ord("h"):
            state.show_help    = not state.show_help
            state.status_msg   = "Help shown." if state.show_help else "Help hidden."
            state.status_color = (200, 200, 200)

        # ── Quit and save ─────────────────────────────────────────────────────
        elif key == ord("q"):
            break

    cv2.destroyAllWindows()

    # ── Write to CSV ──────────────────────────────────────────────────────────
    _save_session(state, csv_manager)


def _validate_segment(state: AnnotationState) -> Optional[str]:
    """
    Validate that a segment is ready to save.
    Returns an error string if invalid, else None.
    """
    if state.selected_state is None:
        return "No state selected. Press 1–5 to choose a state."
    if state.seg_start is None:
        return "No start frame set. Press M to mark start."
    if state.seg_end is None:
        return "No end frame set. Press N to mark end."
    if state.seg_end < state.seg_start:
        return (f"End frame ({state.seg_end}) < Start frame ({state.seg_start}). "
                "N must come after M.")
    if state.seg_end == state.seg_start:
        return "Start and end are the same frame. Segment needs at least 2 frames."
    return None


def _save_session(state: AnnotationState, csv_manager: CSVManager) -> None:
    """
    Merge session segments with all existing segments and write to CSV.
    Called on exit (Q key).
    """
    if not state.session_segments:
        print("\n  No new segments saved this session.")
        return

    # Load ALL existing segments (not just this video)
    all_existing = csv_manager.load_all()

    # Remove old entries for this video (they're in existing_segments already)
    other_videos = [s for s in all_existing
                    if s.video_id != state.video_id]

    final = other_videos + state.existing_segments + state.session_segments
    csv_manager.write_all(final)

    print(f"\n  Session summary for video {state.video_id}:")
    print(f"  New segments this session : {len(state.session_segments)}")
    for seg in state.session_segments:
        print(f"    {seg}")


# ─────────────────────────────────────────────────────────────────────────────
# ANNOTATION PROGRESS REPORT
# ─────────────────────────────────────────────────────────────────────────────

def print_annotation_progress(csv_manager: CSVManager) -> None:
    """
    Print a summary of current annotation progress across all videos.
    Shows which videos are annotated, total frames per class, etc.
    """
    all_segs = csv_manager.load_all()
    if not all_segs:
        print("\n  No annotations yet. Start annotating with --video 0000")
        return

    video_ids    = sorted(set(s.video_id for s in all_segs))
    state_counts = {}

    print(f"\n{'='*60}")
    print("  ANNOTATION PROGRESS")
    print(f"{'='*60}")
    print(f"  {'Video':<10} {'Segments':>9}  States covered")
    print(f"  {'-'*8:<10} {'-'*7:>9}  {'-'*30}")

    for vid in video_ids:
        vid_segs = [s for s in all_segs if s.video_id == vid]
        states   = set(s.state for s in vid_segs)
        frames   = sum(s.end_frame - s.start_frame + 1 for s in vid_segs)
        print(f"  {vid:<10} {len(vid_segs):>4} segs  {', '.join(sorted(states))}")
        for s in vid_segs:
            state_counts[s.state] = (
                state_counts.get(s.state, 0) +
                (s.end_frame - s.start_frame + 1)
            )

    print(f"\n  Class distribution (estimated frames):")
    for cls in ["AHEAD", "HALTED", "BACKWARDS", "SHARP_LEFT", "SHARP_RIGHT"]:
        count = state_counts.get(cls, 0)
        bar   = "█" * min(40, count // 20)
        warn  = "  ⚠ LOW" if count < 200 else ""
        print(f"  {cls:<15} {count:>6} frames  {bar}{warn}")

    total = sum(state_counts.values())
    print(f"\n  Total labeled frames : {total}")
    print(f"  Annotated videos     : {len(video_ids)} / 21")
    print(f"{'='*60}\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import numpy as np  # ensure numpy available in render scope

    parser = argparse.ArgumentParser(
        description="Vehicle State Segment Annotator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/annotation/segment_annotator.py --video 0000
  python src/annotation/segment_annotator.py --all
  python src/annotation/segment_annotator.py --progress
        """
    )
    parser.add_argument("--video",    type=str,
                        help="Video ID to annotate (e.g. 0000)")
    parser.add_argument("--all",      action="store_true",
                        help="Annotate all videos one by one")
    parser.add_argument("--progress", action="store_true",
                        help="Print annotation progress and exit")
    args = parser.parse_args()

    csv_manager = CSVManager(ANNOTATIONS_FILE)

    if args.progress:
        print_annotation_progress(csv_manager)
        return

    if args.all:
        video_dirs = get_video_dirs()
        for video_dir in video_dirs:
            vid_id = video_dir.name
            print(f"\nNext video: {vid_id}")
            ans = input("  Annotate this video? [y/n/q]: ").strip().lower()
            if ans == "q":
                break
            if ans == "y":
                run_annotator(vid_id, csv_manager)
            print_annotation_progress(csv_manager)
        return

    if args.video:
        # Zero-pad to 4 digits if needed
        video_id = args.video.zfill(4)
        run_annotator(video_id, csv_manager)
        print_annotation_progress(csv_manager)
        return

    # No args — print progress and instructions
    print_annotation_progress(csv_manager)
    print("Usage:")
    print("  python src/annotation/segment_annotator.py --video 0000")
    print("  python src/annotation/segment_annotator.py --all")
    print("  python src/annotation/segment_annotator.py --progress")


if __name__ == "__main__":
    import numpy as np
    main()
