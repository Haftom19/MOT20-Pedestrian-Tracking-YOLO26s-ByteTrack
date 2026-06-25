"""
Section 9 — ByteTrack  (fixed for ultralytics v8.4+)
─────────────────────────────────────────────────────
Reads pre-computed detections from Section 8 (detections/*.txt)
and runs ByteTrack to assign stable track IDs across frames.

Fixes vs previous version:
  - BYTETracker.__init__(args)  — frame_rate argument removed in v8.4+
  - BYTETracker.update(results) — expects Boxes object not raw numpy array
  - Boxes(tensor, orig_shape)   — correct wrapper for detection arrays

Input:
    detections/MOT20-02.txt    frame_id,x1,y1,x2,y2,score

Output:
    bytetrack_results/MOT20-02.txt   MOT submission format:
    frame_id, track_id, x, y, w, h, score, -1, -1, -1
"""

# ── stdlib ────────────────────────────────────────────────────────────────────
from pathlib import Path
from collections import defaultdict
import sys
import time

# ── third-party ───────────────────────────────────────────────────────────────
import numpy as np
import torch

try:
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.engine.results import Boxes
    from ultralytics.utils import IterableSimpleNamespace
except ImportError as e:
    print(f"✗ Import error: {e}")
    print("  Run: pip install -U ultralytics")
    sys.exit(1)


# ── 1. PATHS — self-contained ─────────────────────────────────────────────────
PROJECT_ROOT = Path("/content/drive/MyDrive/MOT20_project")
MOT_ROOT     = PROJECT_ROOT / "Data"             / "MOT20"
DET_DIR      = PROJECT_ROOT / "detections"
BT_OUT       = PROJECT_ROOT / "bytetrack_results"
BT_OUT.mkdir(parents=True, exist_ok=True)

SEQUENCES = {
    "train": ["MOT20-02"],
    "test" : ["MOT20-04", "MOT20-06", "MOT20-07", "MOT20-08"],
}


# ── 2. BYTETRACK CONFIG ───────────────────────────────────────────────────────
BT_ARGS = IterableSimpleNamespace(
    track_high_thresh = 0.50,   # score > this  → high pool (primary match)
    track_low_thresh  = 0.10,   # score > this  → low pool  (rescue lost tracks)
    new_track_thresh  = 0.70,   # min score to initialise a new track
    track_buffer      = 50,     # frames a lost track survives before deletion
    match_thresh      = 0.75,   # IoU threshold for high-pool matching
    min_box_area      = 100,     # drop boxes smaller than this (pixels²)
    fuse_score        = True,   # fuse score with IoU for assignment cost
)

# image dimensions per sequence (H, W) — used by Boxes wrapper
SEQ_SHAPES = {
    "MOT20-01": (1080, 1920),
    "MOT20-02": (1080, 1920),
    "MOT20-03": ( 880, 1173),
    "MOT20-04": (1080, 1920),
    "MOT20-05": (1080, 1654),
    "MOT20-06": (1080, 1920),
    "MOT20-07": ( 576,  768),
    "MOT20-08": ( 600,  960),
}


# ── 3. LOAD DETECTIONS ────────────────────────────────────────────────────────
def load_detections(det_file: Path) -> tuple[dict, int]:
    """
    Read detections/*.txt from Section 8.
    Returns (frame_dict, total_count).
    frame_dict maps frame_id → np.array of shape [N, 5] (x1,y1,x2,y2,score)
    """
    if not det_file.exists():
        raise FileNotFoundError(
            f"✗ Detection file not found: {det_file}\n"
            f"  Run Section 8 (inference) first."
        )

    frame_dets = defaultdict(list)
    n = 0
    for line in det_file.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) != 6:
            continue
        frame_id        = int(parts[0])
        x1,y1,x2,y2    = map(float, parts[1:5])
        score           = float(parts[5])
        frame_dets[frame_id].append([x1, y1, x2, y2, score])
        n += 1

    # convert lists to numpy arrays
    return {fid: np.array(v, dtype=np.float32)
            for fid, v in frame_dets.items()}, n


# ── 4. MAKE BOXES OBJECT ──────────────────────────────────────────────────────
def make_boxes(dets: np.ndarray, orig_shape: tuple) -> Boxes:
    """
    Wrap a [N, 5] numpy array (x1,y1,x2,y2,score) into a ultralytics
    Boxes object that BYTETracker.update() expects.

    Boxes.__init__ expects:
        boxes      : tensor of shape [N, 6] — (x1,y1,x2,y2,conf,cls)
        orig_shape : (H, W) of the original image
    """
    if len(dets) == 0:
        # empty — shape [0, 6]
        tensor = torch.zeros((0, 6), dtype=torch.float32)
    else:
        # add class column (all 0 = pedestrian) to make [N, 6]
        cls_col = np.zeros((len(dets), 1), dtype=np.float32)
        arr6    = np.concatenate([dets, cls_col], axis=1)  # [N, 6] x1y1x2y2 score cls
        # Boxes expects column order: x1 y1 x2 y2 conf cls
        # our arr6 is already:        x1 y1 x2 y2 score cls  ✓
        tensor = torch.from_numpy(arr6)

    return Boxes(tensor, orig_shape)


# ── 5. RUN BYTETRACK ON ONE SEQUENCE ─────────────────────────────────────────
def run_bytetrack(
    seq_name : str,
    det_file : Path,
    img_dir  : Path,
    out_file : Path,
    overwrite: bool = False,
) -> int:

    # skip if already done
    if out_file.exists() and not overwrite:
        n = sum(1 for l in out_file.read_text().splitlines() if l)
        print(f"  ↩ {seq_name}: already done ({n} lines) — skipping")
        print(f"    Pass overwrite=True to rerun")
        return n

    # load detections
    frame_dets, n_total = load_detections(det_file)

    # get all frame ids from img1/ directory
    all_frame_ids = sorted(int(p.stem) for p in img_dir.glob("*.jpg"))
    n_frames      = len(all_frame_ids)
    orig_shape    = SEQ_SHAPES.get(seq_name, (1080, 1920))   # (H, W)

    print(f"  {seq_name}: {n_frames} frames  "
          f"{n_total} detections  "
          f"shape={orig_shape}")

    # FIX: BYTETracker(args) — no frame_rate argument in v8.4+
    tracker = BYTETracker(BT_ARGS)

    results  = []
    t_start  = time.time()

    for frame_id in all_frame_ids:

        # get detections for this frame
        dets = frame_dets.get(frame_id, np.empty((0, 5), dtype=np.float32))

        # filter minimum box area
        if len(dets) > 0:
            w = dets[:, 2] - dets[:, 0]
            h = dets[:, 3] - dets[:, 1]
            dets = dets[(w * h) >= BT_ARGS.min_box_area]

        # FIX: wrap detections as Boxes object — update() expects Boxes not ndarray
        boxes = make_boxes(dets, orig_shape)

        # update tracker — returns [N, 7] array: x1,y1,x2,y2,track_id,score,cls
        tracks = tracker.update(boxes)

        if tracks is not None and len(tracks) > 0:
            for t in tracks:
                x1, y1, x2, y2 = t[:4]
                track_id        = int(t[4])
                score           = float(t[5]) if len(t) > 5 else 1.0

                # convert x1y1x2y2 → x y w h  (MOT submission format)
                x = x1
                y = y1
                w = x2 - x1
                h = y2 - y1

                # MOT format: frame,id,x,y,w,h,score,-1,-1,-1
                results.append(
                    f"{frame_id},{track_id},"
                    f"{x:.2f},{y:.2f},{w:.2f},{h:.2f},"
                    f"{score:.4f},-1,-1,-1\n"
                )

        # progress every 200 frames
        if frame_id % 200 == 0 and frame_id > 0:
            elapsed = time.time() - t_start
            fps     = frame_id / elapsed if elapsed > 0 else 0
            print(f"    frame {frame_id:4d}/{n_frames}  "
                  f"track lines={len(results)}  "
                  f"{fps:.1f} fps")

    # write output
    out_file.write_text("".join(results))

    elapsed  = time.time() - t_start
    n_ids    = len({int(l.split(",")[1]) for l in results if l})
    avg      = len(results) / n_frames if n_frames else 0

    print(f"  ✓ {seq_name}: {len(results)} lines  "
          f"{n_ids} unique IDs  "
          f"avg={avg:.1f} tracks/frame  "
          f"({elapsed/60:.1f} min)")
    print(f"    → {out_file}")

    return len(results)


# ── 6. MAIN ───────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("Section 9 — ByteTrack")
    print("=" * 60)
    print(f"\nDetections : {DET_DIR}")
    print(f"Output     : {BT_OUT}")
    print(f"\nByteTrack config:")
    for k, v in vars(BT_ARGS).items():
        print(f"  {k:22s} = {v}")
    print()

    total = 0

    for split, seq_names in SEQUENCES.items():
        print(f"[{split}]")
        for seq_name in seq_names:
            det_file = DET_DIR  / f"{seq_name}.txt"
            out_file = BT_OUT   / f"{seq_name}.txt"
            img_dir  = MOT_ROOT / split / seq_name / "img1"

            if not det_file.exists():
                print(f"  ✗ {seq_name}: {det_file.name} missing — run Section 8 first")
                continue
            if not img_dir.exists():
                print(f"  ✗ {seq_name}: img1/ not found at {img_dir}")
                continue

            total += run_bytetrack(
                seq_name  = seq_name,
                det_file  = det_file,
                img_dir   = img_dir,
                out_file  = out_file,
                overwrite = True,
            )
        print()

    print("=" * 60)
    print(f"ByteTrack complete.  Total result lines: {total:,}")
    print(f"\nOutput files:")
    for f in sorted(BT_OUT.glob("*.txt")):
        lines = [l for l in f.read_text().splitlines() if l]
        n_ids = len({int(l.split(",")[1]) for l in lines})
        print(f"  {f.name:20s}: {len(lines):6d} lines  {n_ids:4d} unique IDs")
    print(f"\nNext: Section 10 — TrackEval")
    print(f"  MOTA  IDF1  HOTA  MOTP  vs  gt.txt")
    print("=" * 60)


if __name__ == "__main__":
    main()