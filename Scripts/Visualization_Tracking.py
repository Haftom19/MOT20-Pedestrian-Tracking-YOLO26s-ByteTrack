"""
Section 11 — Visualisation
───────────────────────────
Produces four visual outputs from the pipeline results:

  1. Metrics bar chart     — HOTA DetA AssA DetRe DetPr LocA
  2. Tracking overlay      — draws track boxes + IDs on frames → MP4 video
  3. Per-frame track count — line plot of tracks/frame vs GT density
  4. Sample frame grid     — 6 frames with tracking boxes overlaid

Run after Section 10 (evaluation).
"""

# ── stdlib ────────────────────────────────────────────────────────────────────
from pathlib import Path
from collections import defaultdict
import sys

# ── third-party ───────────────────────────────────────────────────────────────
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from IPython.display import Image, Video, display

# ── 1. PATHS ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path("/content/drive/MyDrive/MOT20_project")
MOT_ROOT     = PROJECT_ROOT / "Data" / "MOT20"
BT_OUT       = PROJECT_ROOT / "bytetrack_results"
VIS_OUT      = PROJECT_ROOT / "visualisations"
VIS_OUT.mkdir(parents=True, exist_ok=True)

SEQ_NAME = "MOT20-02"
IMG_DIR  = MOT_ROOT / "train" / SEQ_NAME / "img1"
GT_FILE  = MOT_ROOT / "train" / SEQ_NAME / "gt" / "gt.txt"
BT_FILE  = BT_OUT / f"{SEQ_NAME}.txt"


# ── 2. HOTA RESULTS — from Section 10 output ─────────────────────────────────
# Update these values from your Section 10 output
HOTA_RESULTS = {
    "HOTA"  : 50.024,
    "DetA"  : 55.709,
    "AssA"  : 45.087,
    "DetRe" : 58.518,
    "DetPr" : 82.693,
    "AssRe" : 49.739,
    "AssPr" : 72.444,
    "LocA"  : 84.957,
}


# ── 3. LOAD TRACKING RESULTS ──────────────────────────────────────────────────
def load_mot_file(filepath: Path) -> dict[int, list]:
    """
    Load a MOT format file (gt.txt or bytetrack result).
    Returns dict: frame_id → list of [track_id, x, y, w, h, score]
    """
    data = defaultdict(list)
    for line in filepath.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 6:
            continue
        frame_id = int(parts[0])
        track_id = int(parts[1])
        x, y, w, h = map(float, parts[2:6])
        score = float(parts[6]) if len(parts) > 6 else 1.0
        data[frame_id].append([track_id, x, y, w, h, score])
    return dict(data)


# ── 4. COLOUR MAP FOR TRACK IDs ───────────────────────────────────────────────
def get_colour(track_id: int) -> tuple:
    """Deterministic colour per track ID — consistent across frames."""
    np.random.seed(track_id * 7 + 13)
    return tuple(int(c) for c in np.random.randint(50, 255, 3))


# ── 5. VISUALISATION 1 — Metrics bar chart ───────────────────────────────────
def plot_metrics_chart() -> Path:
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("white")

    metrics = list(HOTA_RESULTS.keys())
    values  = list(HOTA_RESULTS.values())

    colours = []
    for v in values:
        if v >= 70:   colours.append("#059669")   # green — excellent
        elif v >= 50: colours.append("#3b82f6")   # blue  — good
        elif v >= 40: colours.append("#d97706")   # amber — acceptable
        else:         colours.append("#ef4444")   # red   — needs work

    bars = ax.bar(metrics, values, color=colours, edgecolor="white",
                  linewidth=0.8, zorder=3)

    # value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                f"{val:.1f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold")

    # reference lines
    ax.axhline(y=40, color="#d97706", linestyle="--",
               linewidth=1, alpha=0.6, label="40% — good threshold")
    ax.axhline(y=55, color="#059669", linestyle="--",
               linewidth=1, alpha=0.6, label="55% — excellent threshold")

    ax.set_ylim(0, 100)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title(
        f"HOTA Evaluation Results — {SEQ_NAME}\n"
        f"YOLO26s + ByteTrack · MOT20 Pedestrian Tracking",
        fontsize=13, fontweight="bold"
    )
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=9)

    # colour legend
    legend_patches = [
        mpatches.Patch(color="#059669", label="≥ 70% excellent"),
        mpatches.Patch(color="#3b82f6", label="50–70% good"),
        mpatches.Patch(color="#d97706", label="40–50% acceptable"),
        mpatches.Patch(color="#ef4444", label="< 40% needs work"),
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=9)

    out = VIS_OUT / "metrics_chart.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  ✓ Metrics chart → {out}")
    return out


# ── 6. VISUALISATION 2 — Per-frame track count ───────────────────────────────
def plot_track_count() -> Path:
    bt_data = load_mot_file(BT_FILE)
    gt_data = load_mot_file(GT_FILE)

    all_frames  = sorted(bt_data.keys() | gt_data.keys())
    bt_counts   = [len(bt_data.get(f, [])) for f in all_frames]
    gt_counts   = [len(gt_data.get(f, [])) for f in all_frames]

    fig, ax = plt.subplots(figsize=(16, 5))
    fig.patch.set_facecolor("white")

    ax.plot(all_frames, gt_counts, color="#0d9488", linewidth=1.2,
            alpha=0.8, label="Ground truth pedestrians")
    ax.plot(all_frames, bt_counts, color="#7c3aed", linewidth=1.2,
            alpha=0.8, label="ByteTrack output")
    ax.fill_between(all_frames, gt_counts, bt_counts,
                    where=[b < g for b, g in zip(bt_counts, gt_counts)],
                    color="#ef4444", alpha=0.15, label="Missed (FN)")
    ax.fill_between(all_frames, gt_counts, bt_counts,
                    where=[b > g for b, g in zip(bt_counts, gt_counts)],
                    color="#f59e0b", alpha=0.15, label="Extra (FP)")

    ax.set_xlabel("Frame", fontsize=11)
    ax.set_ylabel("Track count", fontsize=11)
    ax.set_title(
        f"Tracks per Frame — {SEQ_NAME}\n"
        f"Purple=ByteTrack  Teal=Ground Truth  "
        f"Red=Missed  Yellow=Extra",
        fontsize=12, fontweight="bold"
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = VIS_OUT / "track_count_per_frame.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  ✓ Track count plot → {out}")
    return out


# ── 7. DRAW BOXES ON ONE FRAME ────────────────────────────────────────────────
def draw_boxes_on_frame(
    frame_path : Path,
    tracks     : list,
    gt_tracks  : list = None,
    show_gt    : bool = True,
) -> np.ndarray:
    """
    Draw ByteTrack boxes (coloured by ID) and optionally GT boxes (white).
    Returns annotated image as numpy array.
    """
    img = cv2.imread(str(frame_path))
    if img is None:
        return None

    # draw GT boxes (white, thin)
    if show_gt and gt_tracks:
        for row in gt_tracks:
            _, x, y, w, h = row[:5]
            x1, y1 = int(x), int(y)
            x2, y2 = int(x + w), int(y + h)
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 1)

    # draw ByteTrack boxes (coloured by ID, thick)
    for row in tracks:
        track_id, x, y, w, h = row[:5]
        track_id = int(track_id)
        x1, y1   = int(x), int(y)
        x2, y2   = int(x + w), int(y + h)
        colour   = get_colour(track_id)

        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
        # ID label
        label     = str(track_id)
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - lh - 4), (x1 + lw + 4, y1),
                      colour, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # frame number
    frame_id = int(frame_path.stem)
    cv2.putText(img, f"Frame {frame_id}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

    return img


# ── 8. VISUALISATION 3 — Sample frame grid ───────────────────────────────────
def plot_sample_frames(n_frames: int = 6) -> Path:
    bt_data = load_mot_file(BT_FILE)
    gt_data = load_mot_file(GT_FILE)

    # pick evenly spaced frames
    all_frames = sorted(bt_data.keys())
    step       = max(1, len(all_frames) // n_frames)
    sample_ids = all_frames[::step][:n_frames]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.patch.set_facecolor("black")
    fig.suptitle(
        f"Sample Tracking Frames — {SEQ_NAME}\n"
        f"Coloured boxes = ByteTrack tracks   White boxes = Ground truth",
        fontsize=13, fontweight="bold", color="white"
    )

    for ax, frame_id in zip(axes.flat, sample_ids):
        frame_path = IMG_DIR / f"{int(frame_id):06d}.jpg"
        if not frame_path.exists():
            ax.axis("off")
            continue

        annotated = draw_boxes_on_frame(
            frame_path,
            tracks    = bt_data.get(frame_id, []),
            gt_tracks = gt_data.get(frame_id, []),
            show_gt   = True,
        )
        if annotated is not None:
            img_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)

        n_bt = len(bt_data.get(frame_id, []))
        n_gt = len(gt_data.get(frame_id, []))
        ax.set_title(f"Frame {frame_id}  BT={n_bt}  GT={n_gt}",
                     fontsize=10, color="white")
        ax.axis("off")

    out = VIS_OUT / "sample_frames.png"
    plt.tight_layout()
    plt.savefig(out, dpi=120, bbox_inches="tight", facecolor="black")
    plt.close()
    print(f"  ✓ Sample frames → {out}")
    return out


# ── 9. VISUALISATION 4 — Tracking video ──────────────────────────────────────
def make_tracking_video(
    n_frames   : int = 300,
    fps        : int = 25,
    start_frame: int = 1,
) -> Path:
    """
    Render n_frames of the sequence with tracking boxes into an MP4.
    Uses start_frame to pick an interesting segment.
    300 frames = 12 seconds at 25fps — manageable file size on Drive.
    """
    bt_data = load_mot_file(BT_FILE)
    gt_data = load_mot_file(GT_FILE)

    all_frames  = sorted(
        int(p.stem) for p in IMG_DIR.glob("*.jpg")
    )

    # find start_frame in list
    try:
        idx = all_frames.index(start_frame)
    except ValueError:
        idx = 0
    frames_to_render = all_frames[idx : idx + n_frames]

    # get frame dimensions from first frame
    first = cv2.imread(str(IMG_DIR / f"{all_frames[0]:06d}.jpg"))
    H, W  = first.shape[:2]

    out_path = VIS_OUT / f"{SEQ_NAME}_tracking.mp4"
    fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
    writer   = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))

    print(f"  Rendering {len(frames_to_render)} frames at {fps}fps ...")

    for i, frame_id in enumerate(frames_to_render):
        frame_path = IMG_DIR / f"{frame_id:06d}.jpg"
        if not frame_path.exists():
            continue

        annotated = draw_boxes_on_frame(
            frame_path,
            tracks    = bt_data.get(frame_id, []),
            gt_tracks = gt_data.get(frame_id, []),
            show_gt   = False,    # cleaner for video — GT boxes too cluttered
        )
        if annotated is not None:
            writer.write(annotated)

        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(frames_to_render)} frames")

    writer.release()
    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f"  ✓ Tracking video → {out_path}  ({size_mb:.1f} MB)")
    return out_path


# ── 10. MAIN ──────────────────────────────────────────────────────────────────
def main() -> None:
    print("=" * 60)
    print("Section 11 — Visualisation")
    print("=" * 60)
    print(f"\nSequence : {SEQ_NAME}")
    print(f"Output   : {VIS_OUT}\n")

    # verify inputs
    for f, label in [(BT_FILE, "ByteTrack results"),
                     (GT_FILE, "Ground truth"),
                     (IMG_DIR, "Image directory")]:
        if not f.exists():
            print(f"✗ {label} not found: {f}")
            sys.exit(1)
        print(f"✓ {label} found")
    print()

    # 1. metrics chart
    print("[1/4] Metrics bar chart")
    chart = plot_metrics_chart()

    # 2. track count per frame
    print("[2/4] Track count per frame")
    track_plot = plot_track_count()

    # 3. sample frame grid
    print("[3/4] Sample frames grid")
    frames_grid = plot_sample_frames(n_frames=6)

    # 4. tracking video
    print("[4/4] Tracking video (first 300 frames)")
    video = make_tracking_video(n_frames=300, fps=25, start_frame=1)

    # display inline in Colab
    print("\n[Displaying results]\n")
    display(Image(str(chart),       width=900))
    display(Image(str(track_plot),  width=900))
    display(Image(str(frames_grid), width=900))
    display(Video(str(video),       width=900, embed=True))

    print(f"\n{'=' * 60}")
    print("Visualisation complete.")
    print(f"All outputs saved to: {VIS_OUT}")
    print(f"  metrics_chart.png")
    print(f"  track_count_per_frame.png")
    print(f"  sample_frames.png")
    print(f"  {SEQ_NAME}_tracking.mp4")
    print("=" * 60)


# ── 11. ENTRY POINT ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()