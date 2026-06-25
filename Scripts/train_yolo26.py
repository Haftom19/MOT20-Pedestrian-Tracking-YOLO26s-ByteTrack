
"""
Section 7 — Train
MOT20_Pipeline.ipynb

Trains YOLO26s on the converted MOT20 pedestrian dataset.
Auto-resumes from last.pt if the session was interrupted.

Assumed Kaggle project structure:
    /kaggle/working/
    ├── MOT20/                   ← raw sequences
    ├── Data/mot20_yolo/         ← converted YOLO format (Section 5)
    │   ├── images/train  val/
    │   ├── labels/train  val/
    │   └── data.yaml
    ├── scripts/
    │   └── train_yolo26_kaggle.py   ← this file
    ├── runs/detect/             ← training outputs written here
    │   └── yolo26s_mot20/
    │       └── weights/
    │           ├── best.pt      ← saved every time val mAP improves
    │           └── last.pt      ← saved every epoch (resume point)
    └── weights/
        └── best.pt              ← auto-copied here after training
"""

# ── stdlib ────────────────────────────────────────────────────────────────────
from pathlib import Path
import sys
import shutil

# ── third-party ───────────────────────────────────────────────────────────────
try:
    from ultralytics import YOLO
except ImportError:
    print("✗ ultralytics not installed.")
    print("  Run Section 2 (Install) first.")
    sys.exit(1)


# ── 1. PATHS ──────────────────────────────────────────────────────────────────
# All paths defined here — single source of truth for Section 7.
# These mirror the path constants from Section 1 of the notebook.
WORKING     = Path("/kaggle/working")
DATA_YAML   = WORKING / "Data" / "mot20_yolo" / "data.yaml"
RUNS_DIR    = WORKING / "runs" / "detect"        # runs/detect/ per project structure
WEIGHTS_DIR = WORKING / "weights"

# Run name — used by both CFG and copy_best_weights()
# Single constant — change here only, propagates everywhere
RUN_NAME = "yolo26s_mot20"

# Resume point — last.pt written by YOLO after every epoch
# Exists if a previous session was interrupted mid-training
LAST_PT  = RUNS_DIR / RUN_NAME / "weights" / "last.pt"


# ── 2. TRAINING CONFIG ────────────────────────────────────────────────────────
# Used for fresh training only.
# On resume, all config is read from last.pt checkpoint — CFG is not reapplied.
#
# Kaggle T4 x2 notes:
#   device=[0,1] enables DDP (Distributed Data Parallel) — uses both GPUs
#   batch=8 is safe with 32GB total VRAM (2×T4) at imgsz=1280
#   If only T4 x1 is available: device=0, batch=4
CFG = dict(

    # ── core ──────────────────────────────────────────────────────────────────
    data         = str(DATA_YAML),   # absolute path to data.yaml
    epochs       = 100,              # 100 epochs appropriate for MOT20
                                     # ~523k boxes across dense crowd sequences
                                     # patience=20 stops early if converged
    imgsz        = 1280,             # MANDATORY for MOT20
                                     # pedestrians are small — 640 misses them
                                     # at 1920×1080 source, 1280 preserves detail
    batch        = 8,                # safe for T4 x2 (32GB) at imgsz=1280
                                     # reduce to 4 if using single T4 (16GB)
    device       = [0, 1],           # both Kaggle T4 GPUs — DDP training
                                     # change to device=0 if only one GPU
    workers      = 4,                # Kaggle SSD is fast — 4 workers is safe
                                     # (was 2 on Colab Drive FUSE mount)
    patience     = 20,               # early stop if val mAP flat for 20 epochs
                                     # MOT20 val mAP can plateau then recover
                                     # on small pedestrian fine-tuning — 20 gives
                                     # enough room without wasting GPU hours
    amp          = True,             # FP16 mixed precision
                                     # halves VRAM — essential at imgsz=1280
                                     # safe with YOLO26 on T4 and A100

    # ── output ────────────────────────────────────────────────────────────────
    project      = str(RUNS_DIR),    # writes to runs/detect/ per project structure
    name         = RUN_NAME,         # subfolder: runs/detect/yolo26s_mot20/
    save         = True,             # save best.pt and last.pt after every epoch
    exist_ok     = True,             # do not error if run folder already exists
                                     # essential for Kaggle session restarts

    # ── augmentation — tuned for MOT20 dense crowd scenes ────────────────────
    mosaic       = 1.0,              # 4-image mosaic tiles
                                     # essential for small pedestrian detection
                                     # combines 4 frames → more instances per batch
                                     # REQUIRED: copy_paste needs mosaic=1.0

    close_mosaic = 10,               # disable mosaic for last 10 epochs
                                     # model sees clean single images before
                                     # final best.pt evaluation
                                     # prevents mosaic boundary artifacts
                                     # hurting the final mAP score

    copy_paste   = 0.3,              # cuts pedestrian instances from one image
                                     # and pastes onto another — 30% probability
                                     # directly addresses MOT20's core challenge:
                                     # dense overlapping pedestrians
                                     # synthesises occlusion patterns not in data
                                     # range: 0.0–0.5  (>0.5 = unrealistic overlap)

    erasing      = 0.4,              # randomly blacks out rectangular patches
                                     # teaches model to detect from partial visibility
                                     # MOT20 has extreme occlusion — this is critical
                                     # complements copy_paste: that adds instances,
                                     # erasing removes portions of existing ones

    mixup        = 0.0,              # OFF — crowd scenes already visually complex
                                     # mixup blends two images which adds noise
                                     # that confuses dense crowd detection

    degrees      = 0.0,              # no rotation — pedestrians always upright
                                     # rotation creates invalid label geometry

    fliplr       = 0.5,              # horizontal flip 50% probability
                                     # valid for crowd scenes — doubles dataset

    scale        = 0.5,              # random scale ±50%
                                     # critical for MOT20: forces model to detect
                                     # pedestrians at many scales, not just the
                                     # distribution seen in training frames

    hsv_h        = 0.015,            # hue jitter — venue lighting variation
    hsv_s        = 0.7,              # saturation jitter — indoor vs outdoor
    hsv_v        = 0.4,              # brightness jitter — day vs evening frames

    # ── optimizer ─────────────────────────────────────────────────────────────
    # No optimizer block — YOLO26 uses MuSGD by default.
    # MuSGD is specifically designed for YOLO26's architecture.
    # Specifying optimizer="SGD" would bypass MuSGD and use standard SGD.
    # Hardcoded lr/momentum values from YOLOv8 are not tuned for YOLO26.
    # Letting ultralytics use its own defaults is strictly better.
)


# ── 3. PREFLIGHT CHECKS ───────────────────────────────────────────────────────
def preflight_check() -> bool:
    """
    Verify all prerequisites before touching the GPU.

    On RESUME: only checks last.pt is readable — dataset already
    verified in the original run, no need to recheck 4000+ files.

    On FRESH:  checks data.yaml, all four dataset directories,
    and ultralytics version.
    """
    ok       = True
    resuming = LAST_PT.exists()

    if resuming:
        # resume — minimal check only
        size_mb = LAST_PT.stat().st_size / 1024 / 1024
        print(f"  ✓ last.pt found       : {LAST_PT}")
        print(f"    Size                : {size_mb:.1f} MB")
        print(f"    Mode                : RESUME from last completed epoch")
        print(f"    Dataset checks      : skipped (already verified in original run)")
        return True

    # fresh training — full checks
    if not DATA_YAML.exists():
        print(f"  ✗ data.yaml not found : {DATA_YAML}")
        print("    → Run Section 5 (Convert) first")
        ok = False
    else:
        content = DATA_YAML.read_text()
        print(f"  ✓ data.yaml           : {DATA_YAML}")
        # sanity check yaml content
        for key in ["train:", "val:", "nc: 1", "person"]:
            if key not in content:
                print(f"  ✗ data.yaml missing   : '{key}'")
                ok = False

    # check all four required directories
    dirs_to_check = [
        (WORKING / "Data" / "mot20_yolo" / "images" / "train", "images/train"),
        (WORKING / "Data" / "mot20_yolo" / "labels" / "train", "labels/train"),
        (WORKING / "Data" / "mot20_yolo" / "images" / "val",   "images/val"),
        (WORKING / "Data" / "mot20_yolo" / "labels" / "val",   "labels/val"),
    ]
    for d, label in dirs_to_check:
        if not d.exists():
            print(f"  ✗ {label:20s}: directory missing")
            ok = False
        else:
            n = sum(1 for _ in d.iterdir())
            if n == 0:
                print(f"  ✗ {label:20s}: directory is empty")
                ok = False
            else:
                print(f"  ✓ {label:20s}: {n} files")

    # check ultralytics
    try:
        import ultralytics
        ver = ultralytics.__version__
        print(f"  ✓ ultralytics         : v{ver}")
    except Exception:
        print("  ✗ ultralytics not found — run Section 2 (Install)")
        ok = False

    # check GPU
    try:
        import torch
        if torch.cuda.is_available():
            n_gpu = torch.cuda.device_count()
            names = [torch.cuda.get_device_name(i) for i in range(n_gpu)]
            print(f"  ✓ GPU                 : {n_gpu}× {names[0]}")
            if n_gpu < 2:
                print(f"    Note: only 1 GPU detected — change device=[0,1] → device=0")
                print(f"          and batch=8 → batch=4 in CFG before training")
        else:
            print("  ✗ No GPU detected — enable GPU in Kaggle session settings")
            ok = False
    except Exception:
        print("  ✗ torch not available")
        ok = False

    return ok


# ── 4. TRAIN OR RESUME ────────────────────────────────────────────────────────
def run_training():
    """
    Resume from last.pt if it exists, otherwise start fresh.

    RESUME path:
        YOLO(last.pt).train(resume=True)
        Restores from checkpoint:
          • model weights at the stopped epoch
          • optimizer state — momentum buffers preserved, no warmup needed
          • epoch counter — continues from epoch N+1, not from epoch 1
          • original CFG baked in — no need to repeat arguments
          • best mAP seen — best.pt only overwritten if val mAP improves further

    FRESH path:
        YOLO(yolo26s.pt).train(**CFG)
        Downloads pretrained ImageNet weights on first run.
        Starts from epoch 1 with full CFG applied.
    """
    resuming = LAST_PT.exists()

    if resuming:
        print(f"\n[Mode: RESUME]")
        print(f"  Loading             : {LAST_PT}")
        print(f"  Continuing from last completed epoch")
        print(f"  All hyperparameters loaded from checkpoint\n")
        print("-" * 60)
        model   = YOLO(str(LAST_PT))
        results = model.train(resume=True)

    else:
        print(f"\n[Mode: FRESH START]")
        print(f"  No last.pt found — starting from epoch 1")
        print(f"  Loading pretrained weights: yolo26s.pt\n")
        print("-" * 60)
        model   = YOLO("yolo26s.pt")
        results = model.train(**CFG)

    return results


# ── 5. POST-TRAINING SUMMARY ──────────────────────────────────────────────────
def print_summary(results) -> None:
    """
    Print best val metrics with MOT20-calibrated thresholds.

    MOT20-specific context:
    - Extreme crowd density makes detection harder than COCO
    - Generic COCO thresholds (≥0.65 good) are unrealistic for MOT20
    - YOLO26s on MOT20 at 100 epochs: expect mAP@0.5 in 0.55–0.75 range
    - mAP@0.5:0.95 always lower — tight box fit hard in dense crowds
    """
    print("\n[Val metrics at best.pt epoch]")
    try:
        rd = results.results_dict
        metrics = {
            "mAP@0.5"      : rd.get("metrics/mAP50(B)",     None),
            "mAP@0.5:0.95" : rd.get("metrics/mAP50-95(B)",  None),
            "Precision"     : rd.get("metrics/precision(B)", None),
            "Recall"        : rd.get("metrics/recall(B)",    None),
        }
        for name, val in metrics.items():
            tag = f"{val:.4f}" if val is not None else "N/A"
            print(f"  {name:16s}: {tag}")

        map50 = metrics["mAP@0.5"]
        if map50 is not None:
            print()
            # MOT20-calibrated thresholds for YOLO26s
            if map50 >= 0.70:
                print("  ✓ Outstanding (≥ 0.70) — excellent for MOT20 dense crowds.")
                print("    Proceed to Section 8 (Inference) with confidence.")

            elif map50 >= 0.55:
                print("  ✓ Good (≥ 0.55) — solid result for MOT20.")
                print("    Typical range for YOLO26s at 100 epochs on MOT20.")
                print("    Proceed to Section 8 (Inference).")

            elif map50 >= 0.40:
                print("  △ Baseline (≥ 0.40) — model is learning but not fully")
                print("    converged. Options before proceeding to Section 8:")
                print("    • Rerun this cell — script resumes to extend training")
                print("      (change epochs=150 in CFG first)")
                print("    • Try yolo26m.pt for more model capacity")
                print("    • Lower conf threshold to 0.2 in Section 8")

            else:
                print("  ✗ Low (< 0.40) — below expected baseline for MOT20.")
                print("    Do not proceed to Section 8 yet. Check:")
                print("    • Rerun Section 6 (Verify) — confirm labels correct")
                print("    • Confirm imgsz=1280 in CFG — never use 640 for MOT20")
                print("    • Check Section 5 output — val split must have 43 files")

        # mAP@0.5:0.95 context note
        map5095 = metrics["mAP@0.5:0.95"]
        if map5095 is not None:
            print()
            print(f"  Note on mAP@0.5:0.95 = {map5095:.4f}")
            print("  Always lower than mAP@0.5 on MOT20 — tight IoU > 0.75")
            print("  is hard in dense crowd occlusion. Focus on mAP@0.5.")
            print("  MOTP in Section 9 (Evaluate) gives full localisation picture.")

    except Exception as e:
        print(f"  (metrics unavailable: {e})")
        print("  Open runs/detect/yolo26s_mot20/results.csv to check manually.")


# ── 6. COPY BEST WEIGHTS ──────────────────────────────────────────────────────
def copy_best_weights() -> None:
    """
    Copy best.pt → weights/best.pt

    weights/best.pt is the stable path Section 8 (Inference) always
    loads from — regardless of which epoch or run produced it.
    Uses RUN_NAME constant — single source of truth, no hardcoding.
    """
    src = RUNS_DIR / RUN_NAME / "weights" / "best.pt"
    dst = WEIGHTS_DIR / "best.pt"

    if not src.exists():
        print(f"\n  ✗ best.pt not found at {src}")
        print("    Training may have stopped before saving a checkpoint.")
        print("    Rerun this cell — script resumes from last.pt automatically.")
        return

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    size_mb = dst.stat().st_size / 1024 / 1024
    print(f"\n  ✓ best.pt → {dst}  ({size_mb:.1f} MB)")
    print("    Section 8 (Inference) loads from this path.")


# ── 7. MAIN ───────────────────────────────────────────────────────────────────
def main() -> None:
    resuming = LAST_PT.exists()

    print("=" * 60)
    print("Section 7 — Train")
    print("YOLO26s · MOT20 Pedestrian Detection")
    print(f"Mode     : {'RESUME' if resuming else 'FRESH START'}")
    print(f"Run name : {RUN_NAME}")
    print(f"Output   : {RUNS_DIR / RUN_NAME}")
    print("=" * 60)

    # preflight
    print("\n[Preflight checks]")
    if not preflight_check():
        print("\n  ✗ Preflight failed — fix issues above and rerun this cell.")
        sys.exit(1)
    print("  All checks passed.\n")

    # print config on fresh start only
    # on resume config is baked into last.pt — no need to reprint
    if not resuming:
        print("[Training config]")
        for k, v in CFG.items():
            print(f"  {k:16s} = {v}")
        print()

    # train or resume
    results = run_training()

    # post-training
    print("\n" + "=" * 60)
    print("Training complete.")
    print("=" * 60)

    print_summary(results)
    copy_best_weights()

    # output file locations for easy reference
    run_out = RUNS_DIR / RUN_NAME
    print("\n[Output files]")
    print(f"  Training curves  : {run_out}/results.png")
    print(f"  Val predictions  : {run_out}/val_batch0_pred.jpg")
    print(f"  PR curve         : {run_out}/PR_curve.png")
    print(f"  Confusion matrix : {run_out}/confusion_matrix.png")
    print(f"  Epoch metrics    : {run_out}/results.csv")
    print(f"  Best weights     : {WEIGHTS_DIR}/best.pt")
    print(f"  Resume point     : {run_out}/weights/last.pt")

    print("\n[Next]")
    print("  Proceed to Section 8 — Inference (ByteTrack)")
    print("=" * 60)


# ── 8. ENTRY POINT ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
