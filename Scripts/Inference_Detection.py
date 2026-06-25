# ── Cell 2 — YOLO26s inference on MOT20 sequences ────────────────────────────
# Runs best.pt on every frame of each sequence and saves detections to disk.
# ByteTrack (Cell 3) reads these files — separating detection from tracking
# means you can rerun ByteTrack with different parameters without re-inferring.
#
# Output format per line:
#   frame_id, x1, y1, x2, y2, score    (pixel coordinates, top-left + bottom-right)

from ultralytics import YOLO
from pathlib import Path
import torch
import time

# define here in case Cell 1 was not run this session
WEIGHTS  = Path("/content/drive/MyDrive/MOT20_project/weights/best.pt")
MOT_ROOT = Path("/content/drive/MyDrive/MOT20_project/Data/MOT20")
DET_OUT  = Path("/content/drive/MyDrive/MOT20_project/detections")
DET_OUT.mkdir(parents=True, exist_ok=True)

SEQUENCES = {
    "train": ["MOT20-02"],
    "test" : ["MOT20-04", "MOT20-06", "MOT20-07", "MOT20-08"],
}

# ── load model once — reused across all sequences ────────────────────────────
model = YOLO(str(WEIGHTS))

# FIX: detect device at runtime — do not hardcode device=0
# Colab may not have GPU available depending on quota
DEVICE = 0 if torch.cuda.is_available() else "cpu"
print(f"Device : {DEVICE}")
print(f"Model  : {WEIGHTS.name}")
print()


def run_inference_on_sequence(
    seq_dir : Path,
    out_dir : Path,
    conf    : float = 0.10,    # FIX: default changed 0.25 → 0.10
                               # 0.10 captures ByteTrack's low-conf rescue pool
                               # 0.25 was cutting off ~50% of real detections
    imgsz   : int   = 1280,    # must match training resolution
    overwrite: bool = False,   # FIX: skip if file already exists unless forced
) -> int:
    """
    Run YOLO26s on every frame of one MOT20 sequence.
    Returns number of detections written.
    """
    seq_name = seq_dir.name
    img_dir  = seq_dir / "img1"
    frames   = sorted(img_dir.glob("*.jpg"))

    if not frames:
        print(f"  ✗ {seq_name}: no frames found in {img_dir}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    det_file = out_dir / f"{seq_name}.txt"

    # FIX: skip if already done — avoids silent overwrite on rerun
    if det_file.exists() and not overwrite:
        existing = sum(1 for _ in det_file.read_text().splitlines() if _)
        print(f"  ↩ {seq_name}: already done ({existing} detections) — skipping")
        print(f"    Pass overwrite=True to rerun")
        return existing

    print(f"  {seq_name}: {len(frames)} frames  conf={conf}  device={DEVICE}")
    t_start = time.time()

    all_detections = []
    empty_frames   = 0

    # FIX: batch inference — pass img_dir as source instead of one frame at a time
    # model.predict(folder) processes all frames in one call with stream=True
    # 10-20x faster than calling predict() per frame on Google Drive
    results = model.predict(
        source  = str(img_dir),    # entire img1/ folder — YOLO sorts internally
        conf    = conf,
        imgsz   = imgsz,
        device  = DEVICE,
        stream  = True,            # generator — memory efficient for long sequences
        verbose = False,           # suppress per-frame output spam
    )

    # FIX: zip frames with results to get correct frame_id per result
    # model.predict(folder) processes in sorted filename order — matches sorted glob
    for frame_path, result in zip(frames, results):
        frame_id = int(frame_path.stem)    # 000001 → 1

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            empty_frames += 1
            continue

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()   # pixel coords top-left + bottom-right
            score           = float(box.conf[0])
            all_detections.append(
                f"{frame_id},{x1:.2f},{y1:.2f},{x2:.2f},{y2:.2f},{score:.4f}\n"
            )

        # FIX: progress every 200 frames — confirms not frozen on Drive
        if frame_id % 200 == 0:
            elapsed = time.time() - t_start
            fps = frame_id / elapsed if elapsed > 0 else 0
            print(f"    frame {frame_id:4d}/{len(frames)}  "
                  f"dets so far={len(all_detections)}  "
                  f"{fps:.1f} fps")

    # write all detections at once — one file per sequence
    det_file.write_text("".join(all_detections))

    elapsed  = time.time() - t_start
    n_frames_with_dets = len(frames) - empty_frames
    avg_dets = len(all_detections) / len(frames) if frames else 0

    print(f"  ✓ {seq_name}: {len(all_detections)} detections  "
          f"{n_frames_with_dets}/{len(frames)} frames  "
          f"avg={avg_dets:.1f}/frame  "
          f"({elapsed/60:.1f} min)")

    return len(all_detections)


# ── run all sequences ─────────────────────────────────────────────────────────
print("=" * 60)
print("Section 8 — YOLO26s inference")
print("=" * 60)

total_dets = 0

for split, seq_names in SEQUENCES.items():
    split_dir = MOT_ROOT / split
    print(f"\n[{split}]")

    for seq_name in seq_names:
        seq_dir = split_dir / seq_name

        if not seq_dir.exists():
            print(f"  ✗ {seq_name}: not found at {seq_dir}")
            continue

        n = run_inference_on_sequence(
            seq_dir   = seq_dir,
            out_dir   = DET_OUT,
            conf      = 0.10,
            imgsz     = 1280,
            overwrite = False,    # change to True to force rerun
        )
        total_dets += n

print(f"\n{'=' * 60}")
print(f"Inference complete.  Total detections: {total_dets:,}")
print(f"Detection files saved to: {DET_OUT}")
print(f"\nNext: Section 9 — ByteTrack inference")
print("=" * 60)