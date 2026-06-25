"""
Section 10 — TrackEval
──────────────────────
Evaluates ByteTrack results against MOT20 ground truth.
Computes MOTA, IDF1, HOTA, MOTP for MOT20-02 (val sequence).

Prerequisites:
    pip install trackeval

Input:
    bytetrack_results/MOT20-02.txt       Section 9 output
    Data/MOT20/train/MOT20-02/gt/gt.txt  ground truth

Output:
    Printed metrics table
    eval_results/                        detailed CSV outputs
"""

# ── stdlib ────────────────────────────────────────────────────────────────────
from pathlib import Path
import sys
import shutil
import os

# ── third-party ───────────────────────────────────────────────────────────────
try:
    import trackeval
except ImportError:
    print("✗ trackeval not installed.")
    print("  Run: pip install trackeval")
    sys.exit(1)


# ── 1. PATHS — self-contained ─────────────────────────────────────────────────
PROJECT_ROOT = Path("/content/drive/MyDrive/MOT20_project")
MOT_ROOT     = PROJECT_ROOT / "Data" / "MOT20"
BT_OUT       = PROJECT_ROOT / "bytetrack_results"
EVAL_OUT     = PROJECT_ROOT / "eval_results"

# TrackEval requires a specific folder structure:
#
#   GT_FOLDER/
#       MOT20-02/
#           gt/
#               gt.txt
#
#   TRACKERS_FOLDER/
#       bytetrack/
#           data/
#               MOT20-02.txt
#
# We build this structure in a temp folder then run evaluation.
EVAL_STAGING = PROJECT_ROOT / "eval_staging"

# sequences to evaluate — only those with gt.txt
EVAL_SEQS = ["MOT20-02"]   # MOT20-04/06/07/08 have no gt.txt


# ── 2. BUILD TRACKEVAL FOLDER STRUCTURE ──────────────────────────────────────
def build_staging(eval_seqs: list[str]) -> tuple[Path, Path]:
    """
    TrackEval expects a specific directory layout.
    Builds it in eval_staging/ using symlinks to avoid copying large files.

    Returns (gt_folder, trackers_folder)
    """
    gt_root      = EVAL_STAGING / "gt"
    tracker_root = EVAL_STAGING / "trackers" / "bytetrack" / "data"

    # clean and recreate staging
    if EVAL_STAGING.exists():
        shutil.rmtree(EVAL_STAGING)
    gt_root.mkdir(parents=True)
    tracker_root.mkdir(parents=True)

    print("[Building evaluation staging folder]")

    for seq_name in eval_seqs:
        # ── ground truth ──────────────────────────────────────────────────────
        gt_src = MOT_ROOT / "train" / seq_name / "gt" / "gt.txt"
        gt_dst = gt_root / seq_name / "gt"
        gt_dst.mkdir(parents=True)

        if not gt_src.exists():
            print(f"  ✗ gt.txt not found: {gt_src}")
            sys.exit(1)

        # copy gt.txt — symlinks not supported on Google Drive FUSE mount
        shutil.copy2(gt_src, gt_dst / "gt.txt")
        print(f"  ✓ GT    : {seq_name}/gt/gt.txt")

        # copy seqinfo.ini — TrackEval requires this in the sequence folder
        ini_src = MOT_ROOT / "train" / seq_name / "seqinfo.ini"
        ini_dst = gt_root  / seq_name / "seqinfo.ini"
        shutil.copy2(ini_src, ini_dst)
        print(f"  ✓ INI   : {seq_name}/seqinfo.ini")

        # ── tracker results ───────────────────────────────────────────────────
        bt_src = BT_OUT / f"{seq_name}.txt"
        bt_dst = tracker_root / f"{seq_name}.txt"

        if not bt_src.exists():
            print(f"  ✗ tracker file not found: {bt_src}")
            print(f"    Run Section 9 first.")
            sys.exit(1)

        # copy tracker file — symlinks not supported on Google Drive
        shutil.copy2(bt_src, bt_dst)
        print(f"  ✓ Pred  : {seq_name}.txt  "
              f"({sum(1 for l in bt_src.read_text().splitlines() if l)} lines)")

    return gt_root, EVAL_STAGING / "trackers"


# ── 3. RUN TRACKEVAL ──────────────────────────────────────────────────────────
def run_evaluation(
    gt_folder      : Path,
    trackers_folder: Path,
    eval_seqs      : list[str],
) -> dict:
    """
    Run TrackEval with HOTA + CLEAR + Identity metrics.
    Returns the results dict.
    """
    EVAL_OUT.mkdir(parents=True, exist_ok=True)

    # evaluator config
    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update({
        "USE_PARALLEL"        : False,
        "PRINT_RESULTS"       : True,
        "PRINT_ONLY_COMBINED" : False,
        "PRINT_CONFIG"        : False,
        "TIME_PROGRESS"       : False,
        "DISPLAY_LESS_PROGRESS": True,
        "OUTPUT_SUMMARY"      : True,
        "OUTPUT_DETAILED"     : True,
        "PLOT_CURVES"         : False,   # set True if you want PR curve plots
    })

    # dataset config — MOT20 format
    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update({
        "GT_FOLDER"        : str(gt_folder),
        "TRACKERS_FOLDER"  : str(trackers_folder),
        "OUTPUT_FOLDER"    : str(EVAL_OUT),
        "BENCHMARK"        : "MOT20",
        "SPLIT_TO_EVAL"    : "train",
        "CLASSES_TO_EVAL"  : ["pedestrian"],
        "DO_PREPROC"       : True,         # applies MOT20 ignore regions
        "SKIP_SPLIT_FOL"   : True,         # our staging has no split subfolder
        "TRACKER_SUB_FOLDER": "data",
        "SEQMAP_FILE"      : None,
        "SEQ_INFO"         : {             # directly specify sequences
            seq: None for seq in eval_seqs
        },
        "PRINT_CONFIG"     : False,
        "TRACKERS_TO_EVAL" : ["bytetrack"],
    })

    # metrics to compute
    metrics_list = [
        trackeval.metrics.HOTA(),     # HOTA — balanced detection + association
        trackeval.metrics.CLEAR(),    # MOTA MOTP
        trackeval.metrics.Identity(), # IDF1
    ]

    # run
    evaluator = trackeval.Evaluator(eval_config)
    dataset   = trackeval.datasets.MotChallenge2DBox(dataset_config)

    results, _ = evaluator.evaluate([dataset], metrics_list)
    return results


# ── 4. PRINT RESULTS TABLE ────────────────────────────────────────────────────
def print_results(results: dict) -> None:
    """Extract and print key metrics in a clean table."""
    print("\n" + "=" * 60)
    print("Section 10 — Tracking Evaluation Results")
    print("Tracker  : ByteTrack")
    print("Sequence : MOT20-02  (val — fully held out from training)")
    print("=" * 60)

    try:
        # navigate the results dict
        # structure: results[dataset_name][tracker_name][seq_name][class][metric]
        tracker_res = results["MotChallenge2DBox"]["bytetrack"]

        # ── per-sequence metrics ───────────────────────────────────────────────
        for seq_name in EVAL_SEQS:
            if seq_name not in tracker_res:
                print(f"  {seq_name}: no results found")
                continue

            seq_res = tracker_res[seq_name]["pedestrian"]

            # HOTA
            hota    = seq_res.get("HOTA",  {})
            hota50  = float(hota.get("HOTA", [0])[0]) * 100   if isinstance(hota.get("HOTA"), list) else float(hota.get("HOTA", 0)) * 100
            deta50  = float(hota.get("DetA", [0])[0]) * 100   if isinstance(hota.get("DetA"), list) else float(hota.get("DetA", 0)) * 100
            assa50  = float(hota.get("AssA", [0])[0]) * 100   if isinstance(hota.get("AssA"), list) else float(hota.get("AssA", 0)) * 100

            # CLEAR (MOTA MOTP)
            clear   = seq_res.get("CLEAR", {})
            mota    = float(clear.get("MOTA",  0)) * 100
            motp    = float(clear.get("MOTP",  0)) * 100
            fp      = int(clear.get("FP",    0))
            fn      = int(clear.get("FN",    0))
            idsw    = int(clear.get("IDSW",  0))
            gt_cnt  = int(clear.get("GT",    0))

            # Identity (IDF1)
            iden    = seq_res.get("Identity", {})
            idf1    = float(iden.get("IDF1", 0)) * 100
            idp     = float(iden.get("IDP",  0)) * 100
            idr     = float(iden.get("IDR",  0)) * 100

            print(f"\n── {seq_name} ────────────────────────────────────────")
            print(f"\n  Primary metrics:")
            print(f"    MOTA          : {mota:6.2f}%   "
                  f"(1 - (FN+FP+IDSW)/GT)")
            print(f"    IDF1          : {idf1:6.2f}%   "
                  f"(identity F1 score)")
            print(f"    HOTA          : {hota50:6.2f}%   "
                  f"(balanced detection + association)")
            print(f"    MOTP          : {motp:6.2f}%   "
                  f"(box localisation precision)")

            print(f"\n  HOTA breakdown:")
            print(f"    DetA          : {deta50:6.2f}%   "
                  f"(detection accuracy component)")
            print(f"    AssA          : {assa50:6.2f}%   "
                  f"(association accuracy component)")

            print(f"\n  IDF1 breakdown:")
            print(f"    IDP           : {idp:6.2f}%   "
                  f"(ID precision)")
            print(f"    IDR           : {idr:6.2f}%   "
                  f"(ID recall)")

            print(f"\n  Error breakdown (MOTA components):")
            print(f"    GT boxes      : {gt_cnt:8d}")
            print(f"    FP  (false +) : {fp:8d}   "
                  f"ghost detections tracked")
            print(f"    FN  (missed)  : {fn:8d}   "
                  f"real pedestrians missed")
            print(f"    IDSW          : {idsw:8d}   "
                  f"identity switches")

        # ── MOT20-calibrated guidance ─────────────────────────────────────────
        print(f"\n── Guidance ─────────────────────────────────────────────")
        print(f"  MOT20-calibrated thresholds for YOLO26s + ByteTrack:")
        print(f"  MOTA  ≥ 50%  good   ≥ 65%  excellent")
        print(f"  IDF1  ≥ 45%  good   ≥ 60%  excellent")
        print(f"  HOTA  ≥ 40%  good   ≥ 55%  excellent")
        print(f"  MOTP  ≥ 75%  good   ≥ 80%  excellent")

    except Exception as e:
        print(f"\n  Could not parse results dict: {e}")
        print("  Raw results saved to:", EVAL_OUT)
        print("  Check eval_results/ folder for CSV files.")


# ── 5. MAIN ───────────────────────────────────────────────────────────────────
def main() -> None:
    print("=" * 60)
    print("Section 10 — TrackEval Evaluation")
    print("=" * 60)
    print(f"\nGround truth : {MOT_ROOT}/train/MOT20-02/gt/gt.txt")
    print(f"Predictions  : {BT_OUT}/MOT20-02.txt")
    print(f"Output       : {EVAL_OUT}")
    print()

    # verify inputs exist
    for seq in EVAL_SEQS:
        gt  = MOT_ROOT / "train" / seq / "gt" / "gt.txt"
        bt  = BT_OUT / f"{seq}.txt"
        if not gt.exists():
            print(f"✗ gt.txt not found: {gt}")
            sys.exit(1)
        if not bt.exists():
            print(f"✗ tracker file not found: {bt}")
            print("  Run Section 9 first.")
            sys.exit(1)
        print(f"✓ {seq}: gt.txt and tracker file found")

    print()

    # build staging folder
    gt_folder, trackers_folder = build_staging(EVAL_SEQS)
    print()

    # run evaluation
    print("[Running TrackEval]")
    print("  Metrics: HOTA  CLEAR(MOTA/MOTP)  Identity(IDF1)")
    print()
    results = run_evaluation(gt_folder, trackers_folder, EVAL_SEQS)

    # print clean results table
    print_results(results)

    print(f"\n{'=' * 60}")
    print(f"Detailed CSV results saved to: {EVAL_OUT}")
    print("=" * 60)


# ── 6. ENTRY POINT ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()