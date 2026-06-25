# 🚶 MOT20 Pedestrian Detection and Multi-Object Tracking — YOLO26s + ByteTrack

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![YOLO26s](https://img.shields.io/badge/YOLO26s-Detector-red)
![ByteTrack](https://img.shields.io/badge/ByteTrack-Tracker-green)
![MOT20](https://img.shields.io/badge/Dataset-MOT20-orange)
![HuggingFace](https://img.shields.io/badge/🤗-Model%20%2B%20Demo-yellow)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

An end-to-end pedestrian detection and multi-object tracking pipeline built on the **MOT20 benchmark** — one of the most challenging crowd tracking datasets, featuring dense scenes, severe occlusion, and hundreds of simultaneous pedestrians. Trains a **YOLO26s** detector, tracks with **ByteTrack**, evaluates using **TrackEval (HOTA)**, and deploys via **Hugging Face**.

---

## Pipeline

```
MOT20 Dataset → Convert → Verify → Train YOLO26s → Validate → ByteTrack Inference → TrackEval → Visualise → Deploy
```

---

## Dataset

MOT20 contains 8 sequences of dense pedestrian crowds. Annotations are converted from MOT Challenge format (`gt.txt`, absolute pixel coordinates) to YOLO normalised centre format using `mot20_to_yolo26.py`, with `verify_labels.py` validating integrity before training.

```python
FRAME_STEP = 2  ·  MIN_VISIBILITY = 0.1  ·  PEDESTRIAN_CLS = 1  ·  ANNOTATED_CONF = 1
```

```python
# mot20_to_yolo26.py — coordinate conversion
x_centre = (x_left + w / 2) / frame_width
y_centre = (y_top  + h / 2) / frame_height
```

Training sequences: **MOT20-01, 02, 03, 05** · Inference sequences: **MOT20-04, 06, 07, 08** (no public GT)

**Validation split:** MOT20-02 is held out as a full sequence (every 2nd frame = 1,391 frames). Full sequences are always held out — splitting frames within a sequence introduces temporal leakage.

| Platform | Tasks |
|---|---|
| **Kaggle** | Dataset conversion, YOLO26s training |
| **Google Colab** | Verification, ByteTrack inference, TrackEval evaluation, visualisation |

---

## Model Training

YOLO26s is pre-trained on COCO and fine-tuned as a **single-class pedestrian detector** on MOT20. The architecture uses **MuSGD** as its default optimiser (`optimizer="auto"`), which is preserved throughout training for optimal convergence on dense crowd scenes.

```python
model = YOLO("yolo26s.pt")

model.train(
    data         = "configs/data.yaml",
    epochs       = 80,
    imgsz        = 640,
    batch        = 16,
    optimizer    = "auto",
    mosaic       = 1.0,
    close_mosaic = 10,
    copy_paste   = 0.3,
    erasing      = 0.4,
)
```

`best.pt` is saved automatically at peak validation mAP@0.5.

---

## Detection Results

Evaluated on the **MOT20-02 validation split** using `best.pt` at `imgsz=1280, conf=0.25, iou=0.50`.

| Metric | Value |
|---|---|
| Precision | **94.57%** |
| Recall | **91.30%** |
| mAP@0.5 | **92.10%** |
| mAP@0.5:0.95 | **67.49%** |

> 📈 ![Training curves](results/results.png)

> 📊 ![Detection metrics](results/detection_chart.png)

> 🖼️ ![Detection samples](results/detection_samples.png)

---

## Multi-Object Tracking

YOLO26s detections are passed to **ByteTrack** to produce persistent **Person-ID** tracks across frames. ByteTrack's two-stage association first matches high-confidence detections, then recovers partially occluded pedestrians using lower-confidence detections — critical for MOT20's dense crowd scenes.

```
Video Frames → YOLO26s Detection → ByteTrack Association → Person-ID Tracks
```

```python
tracker = BYTETracker(
    track_high_thresh = 0.50,
    track_low_thresh  = 0.10,
    new_track_thresh  = 0.70,
    track_buffer      = 50,
    match_thresh      = 0.75,
    fuse_score        = True,
)
```

---

## Tracking Results

Evaluated using **TrackEval** on MOT20.

| Metric | Value |
|---|---|
| HOTA | **50.0%** |
| DetA | **55.7%** |
| AssA | **45.1%** |
| DetPr | **82.7%** |
| LocA | **85.0%** |

Strong localisation (LocA 85.0%) and detection precision (DetPr 82.7%). Association accuracy (AssA 45.1%) is the primary limitation — identity fragmentation under severe occlusion in dense crowd scenes.

> 📊 ![TrackEval metrics](results/metrics_chart.png)

---

## Visual Results

> 🖼️ ![Tracking samples](results/sample_frames.png)

> 🎞️ ![Tracking demo](results/tracking_demo.gif)

---

## Deployment

### 🤗 Model Hub
[Haftom19/mot20-yolo26s-pedestrian](https://huggingface.co/Haftom19/mot20-yolo26s-pedestrian)

### 🚀 Gradio Space
[Haftom19/MOT20_YOLOv26_ByteTrack](https://huggingface.co/spaces/Haftom19/MOT20_YOLOv26_ByteTrack)

Upload a crowd video → adjust confidence and track buffer → receive a tracked output video with colour-coded persistent pedestrian IDs.

---

## Installation

```bash
git clone https://github.com/Haftom19/mot20-yolo26-bytetrack.git
cd mot20-yolo26-bytetrack
pip install -r requirements.txt
```

---

## Usage

```bash
python scripts/mot20_to_yolo26.py          # Convert MOT20 → YOLO format
python scripts/verify_labels.py            # Verify label integrity
# Open notebooks/Training_YOLO26.ipynb     # Train on Kaggle
python scripts/run_byteTrack.py            # Run ByteTrack inference
python scripts/run_TrackEval.py            # Evaluate with TrackEval
python scripts/visualization_Tracking.py  # Visualise results
```

---

## Repository Structure

```
mot20-yolo26-bytetrack/
├── notebooks/
│   ├── MOT20_Pipeline.ipynb
│   └── Training_YOLO26.ipynb
├── scripts/
│   ├── mot20_to_yolo26.py
│   ├── verify_labels.py
│   ├── run_byteTrack.py
│   ├── run_TrackEval.py
│   └── visualization_Tracking.py
├── configs/
│   └── data.yaml
├── results/
│   ├── results.png
│   ├── detection_chart.png
│   ├── detection_samples.png
│   ├── metrics_chart.png
│   ├── sample_frames.png
│   └── tracking_demo.gif
├── requirements.txt
└── README.md
```

---

## Future Improvements

- Train at 1280×1280 resolution for improved small pedestrian detection
- Integrate BoT-SORT or StrongSORT to reduce identity fragmentation
- Appearance-based Re-ID for improved association in heavy occlusion
- Real-time inference optimisation for deployment

---

## References

- [ByteTrack — Zhang et al., ECCV 2022](https://arxiv.org/abs/2110.06864)
- [MOT20 — Dendorfer et al., 2020](https://arxiv.org/abs/2003.09003)
- [TrackEval — Luiten et al.](https://github.com/JonathonLuiten/TrackEval)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)

---

## License

MIT License

---

**Haftom Solomon** · [GitHub](https://github.com/Haftom19) · [Hugging Face](https://huggingface.co/Haftom19) · [LinkedIn](#)
