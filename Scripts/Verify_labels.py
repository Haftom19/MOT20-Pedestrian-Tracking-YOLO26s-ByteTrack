"""
verify_labels.py
────────────────
Verifies that the MOT20 → YOLO conversion is correct before training.

Runs 5 checks per sequence:
  1. Every expected frame has a paired label .txt file
  2. Every expected frame has a paired image .jpg file
  3. Box count in each .txt matches the filtered gt.txt row count
  4. All coordinate values are strictly within [0.0, 1.0]
  5. Spot-check: recomputes cx cy nw nh for the middle frame and
     compares against what is written in the label file

Also checks val split:
  - MOT20-01 frames 344+ are in labels/val/ not labels/train/
  - No overlap between train and val label files

Run this before training. If all checks pass you are safe to proceed.
"""

from pathlib import Path
from configparser import ConfigParser
import pandas as pd

# ── config — must match mot20_to_yolo26.py exactly ───────────────────────────
PROJECT_ROOT    = Path("/content/drive/MyDrive/MOT20_project")
MOT_TRAIN       = PROJECT_ROOT / "Data" / "MOT20" / "train"
YOLO_OUT        = PROJECT_ROOT / "Data" / "mot20_yolo"

FRAME_STEP      = 2
MIN_VISIBILITY  = 0.1
PEDESTRIAN_CLS  = 1
ANNOTATED_CONF  = 1
VAL_SPLIT_FRAME = 344   # MOT20-01 frames >= 344 went to val

# sequences and their train frame ranges — mirrors SPLITS in conversion script
TRAIN_SEQS: dict[str, tuple[int, int]] = {
    "MOT20-01": (1, VAL_SPLIT_FRAME - 1),   # frames 1–343
    "MOT20-02": (1, 999_999),
    "MOT20-03": (1, 999_999),
    "MOT20-05": (1, 999_999),
}

VAL_SEQS: dict[str, tuple[int, int]] = {
    "MOT20-01": (VAL_SPLIT_FRAME, 999_999),  # frames 344–429
}


# ── helpers ───────────────────────────────────────────────────────────────────
def read_seq_info(seq_dir: Path) -> tuple[int, int]:
    cfg = ConfigParser()
    cfg.read(seq_dir / "seqinfo.ini")
    seq = cfg["Sequence"]
    return int(seq["imWidth"]), int(seq["imHeight"])


def load_filtered_gt(seq_dir: Path, fr_min: int, fr_max: int) -> pd.DataFrame:
    col_names = ["fr", "id", "x", "y", "w", "h", "conf", "cls", "vis"]
    df = pd.read_csv(
        seq_dir / "gt" / "gt.txt",
        header=None, names=col_names,
        dtype={
            "fr": int,   "id": int,
            "x": float,  "y": float, "w": float, "h": float,
            "conf": int, "cls": int, "vis": float,
        },
    )
    mask = (
        (df["conf"] == ANNOTATED_CONF) &
        (df["cls"]  == PEDESTRIAN_CLS) &
        (df["vis"]  >= MIN_VISIBILITY) &
        (df["fr"]   >= fr_min) &
        (df["fr"]   <= fr_max)
    )
    df = df[mask].copy()
    return df[df["fr"] % FRAME_STEP == 0]


def check_sequence(
    seq_name : str,
    seq_dir  : Path,
    lbl_dir  : Path,
    img_dir  : Path,
    fr_min   : int,
    fr_max   : int,
) -> int:
    """Run all 5 checks for one sequence. Returns number of issues found."""

    img_w, img_h = read_seq_info(seq_dir)
    df = load_filtered_gt(seq_dir, fr_min, fr_max)

    expected_frames = sorted(df["fr"].unique())
    n_frames = len(expected_frames)
    n_boxes  = len(df)

    fr_label = (f"frames {fr_min}–{fr_max}"
                if fr_max < 999_999 else f"frames {fr_min}–end")
    print(f"\n  [{seq_name}  {fr_label}]")
    print(f"  Expected: {n_frames} frames · {n_boxes} boxes")

    issues = 0

    # ── check 1: missing label files ─────────────────────────────────────────
    missing_labels = [
        fr for fr in expected_frames
        if not (lbl_dir / f"{seq_name}_{int(fr):06d}.txt").exists()
    ]
    if missing_labels:
        print(f"  ✗ Missing label files : {len(missing_labels)}"
              f"  (first 5: {missing_labels[:5]})")
        issues += len(missing_labels)
    else:
        print(f"  ✓ Label files         : all {n_frames} present")

    # ── check 2: missing image files ─────────────────────────────────────────
    missing_images = [
        fr for fr in expected_frames
        if not (img_dir / f"{seq_name}_{int(fr):06d}.jpg").exists()
    ]
    if missing_images:
        print(f"  ✗ Missing image files : {len(missing_images)}"
              f"  (first 5: {missing_images[:5]})")
        issues += len(missing_images)
    else:
        print(f"  ✓ Image files         : all {n_frames} present")

    # ── check 3: box count match ──────────────────────────────────────────────
    box_mismatches = []
    for fr, group in df.groupby("fr"):
        lbl_path = lbl_dir / f"{seq_name}_{int(fr):06d}.txt"
        if not lbl_path.exists():
            continue
        lines = [l for l in lbl_path.read_text().strip().splitlines() if l]
        if len(lines) != len(group):
            box_mismatches.append((int(fr), len(group), len(lines)))

    if box_mismatches:
        print(f"  ✗ Box count mismatches: {len(box_mismatches)}"
              f"  (first 3: {box_mismatches[:3]})")
        issues += len(box_mismatches)
    else:
        print(f"  ✓ Box counts          : all match gt")

    # ── check 4: coordinate values in [0, 1] ─────────────────────────────────
    out_of_range = []
    for fr in expected_frames:
        lbl_path = lbl_dir / f"{seq_name}_{int(fr):06d}.txt"
        if not lbl_path.exists():
            continue
        for line in lbl_path.read_text().strip().splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                out_of_range.append((int(fr), line, "wrong column count"))
                continue
            vals = list(map(float, parts[1:]))
            if any(v < 0.0 or v > 1.0 for v in vals):
                out_of_range.append((int(fr), vals, "value outside [0,1]"))

    if out_of_range:
        print(f"  ✗ Out-of-range coords : {len(out_of_range)}"
              f"  (first 3: {out_of_range[:3]})")
        issues += len(out_of_range)
    else:
        print(f"  ✓ Coordinate ranges   : all within [0.0, 1.0]")

    # ── check 5: spot-check coordinate conversion on middle frame ────────────
    mid_fr    = expected_frames[len(expected_frames) // 2]
    mid_row   = df[df["fr"] == mid_fr].iloc[0]
    exp_cx    = round((mid_row["x"] + mid_row["w"] / 2) / img_w, 6)
    exp_cy    = round((mid_row["y"] + mid_row["h"] / 2) / img_h, 6)
    exp_nw    = round(mid_row["w"] / img_w, 6)
    exp_nh    = round(mid_row["h"] / img_h, 6)

    lbl_path  = lbl_dir / f"{seq_name}_{int(mid_fr):06d}.txt"
    coord_ok  = False
    if lbl_path.exists():
        first_line = lbl_path.read_text().strip().splitlines()[0].split()
        if len(first_line) == 5:
            act = list(map(float, first_line[1:]))
            coord_ok = all(abs(act[i] - v) < 1e-4
                           for i, v in enumerate([exp_cx, exp_cy, exp_nw, exp_nh]))

    if coord_ok:
        print(f"  ✓ Coord spot-check    : frame {int(mid_fr)}"
              f"  cx={exp_cx} cy={exp_cy} ✓")
    else:
        print(f"  ✗ Coord spot-check    : frame {int(mid_fr)}"
              f"  expected cx={exp_cx} cy={exp_cy} nw={exp_nw} nh={exp_nh}")
        issues += 1

    return issues


# ── val overlap check ─────────────────────────────────────────────────────────
def check_val_overlap() -> int:
    """
    Confirm no label file appears in both train and val.
    MOT20-01 frames 1–343 should be in train only.
    MOT20-01 frames 344+ should be in val only.
    """
    train_stems = {p.stem for p in (YOLO_OUT / "labels" / "train").glob("MOT20-01_*.txt")}
    val_stems   = {p.stem for p in (YOLO_OUT / "labels" / "val").glob("MOT20-01_*.txt")}
    overlap     = train_stems & val_stems

    print("\n  [Val overlap check — MOT20-01]")
    if overlap:
        print(f"  ✗ Overlap found: {len(overlap)} files in both train and val")
        print(f"    First 5: {sorted(overlap)[:5]}")
        return len(overlap)
    else:
        print(f"  ✓ No overlap: train has {len(train_stems)} frames"
              f", val has {len(val_stems)} frames — no duplicates")
        return 0


# ── data.yaml check ───────────────────────────────────────────────────────────
def check_data_yaml() -> int:
    yaml_path = YOLO_OUT / "data.yaml"
    print("\n  [data.yaml]")
    if not yaml_path.exists():
        print(f"  ✗ data.yaml not found at {yaml_path}")
        return 1
    content = yaml_path.read_text()
    required = ["train:", "val:", "nc: 1", "person"]
    missing  = [k for k in required if k not in content]
    if missing:
        print(f"  ✗ data.yaml missing keys: {missing}")
        return len(missing)
    print(f"  ✓ data.yaml exists and contains required keys")
    return 0


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    print("=" * 60)
    print("verify_labels.py — MOT20 YOLO conversion check")
    print("=" * 60)

    total_issues = 0

    # ── verify train sequences ────────────────────────────────────────────────
    print("\n── TRAIN SPLIT ──────────────────────────────────────────")
    for seq_name, (fr_min, fr_max) in TRAIN_SEQS.items():
        total_issues += check_sequence(
            seq_name = seq_name,
            seq_dir  = MOT_TRAIN / seq_name,
            lbl_dir  = YOLO_OUT / "labels" / "train",
            img_dir  = YOLO_OUT / "images" / "train",
            fr_min   = fr_min,
            fr_max   = fr_max,
        )

    # ── verify val sequences ──────────────────────────────────────────────────
    print("\n── VAL SPLIT ────────────────────────────────────────────")
    for seq_name, (fr_min, fr_max) in VAL_SEQS.items():
        total_issues += check_sequence(
            seq_name = seq_name,
            seq_dir  = MOT_TRAIN / seq_name,
            lbl_dir  = YOLO_OUT / "labels" / "val",
            img_dir  = YOLO_OUT / "images" / "val",
            fr_min   = fr_min,
            fr_max   = fr_max,
        )

    # ── cross-split overlap check ─────────────────────────────────────────────
    print("\n── OVERLAP CHECK ────────────────────────────────────────")
    total_issues += check_val_overlap()

    # ── data.yaml check ───────────────────────────────────────────────────────
    print("\n── DATA.YAML ────────────────────────────────────────────")
    total_issues += check_data_yaml()

    # ── final verdict ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    if total_issues == 0:
        print("ALL CHECKS PASSED ✓")
        print("Conversion is correct — safe to proceed to training.")
        print("\nNext step:")
        print("  yolo detect train model=yolo26s.pt \\")
        print(f"    data={YOLO_OUT}/data.yaml \\")
        print("    epochs=50 imgsz=1280 batch=8")
    else:
        print(f"FOUND {total_issues} ISSUE(S) ✗")
        print("Fix the issues above before training.")
        print("Rerun mot20_to_yolo26.py and then this script again.")
    print("=" * 60)


if __name__ == "__main__":
    main()