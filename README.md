# MOT20 Pedestrian Detection and Multi-Object Tracking — YOLO26s + ByteTrack

[![YOLO26s](https://img.shields.io/badge/YOLO26s-Ultralytics-red)](https://docs.ultralytics.com/models/yolo26/) [![ByteTrack](https://img.shields.io/badge/ByteTrack-ECCV%202022-green)](https://github.com/FoundationVision/ByteTrack) [![MOT20](https://img.shields.io/badge/Dataset-MOT20-orange)](https://motchallenge.net/data/MOT20/) [![🤗 Model Hub](https://img.shields.io/badge/🤗-Model%20Hub-blue)](https://huggingface.co/Halftom/mot20-yolo26s-pedestrian) [![🤗 Gradio Demo](https://img.shields.io/badge/🤗-Gradio%20Demo-yellow)](https://huggingface.co/spaces/Halftom/MOT20_YOLOv26_ByteTrack)

An end-to-end pedestrian detection and multi-object tracking pipeline built on the **MOT20 benchmark**, one of the most challenging datasets for crowded-scene analysis. The project fine-tunes a **YOLO26s** detector for pedestrian detection, performs multi-object tracking with **ByteTrack**, evaluates performance using **TrackEval**, and deploys the trained model through **Hugging Face Model Hub** and an interactive **Gradio Space**.

---

# Pipeline

```text
MOT20 Dataset → Convert → Verify → Train YOLO26s → Validate → ByteTrack Inference → TrackEval → Visualise → Deploy
```
<img width="870" height="167" alt="MOT20_YOLO_BYtTrack pipeline" src="https://github.com/user-attachments/assets/a6772579-af13-4be9-8522-e1dee6c85144" />

---

# Dataset Preparation

The MOT20 dataset provides annotations in the **MOT Challenge** format (`gt.txt`), while YOLO requires **normalised centre-based labels**. The `mot20_to_yolo26.py` script converts the annotations into YOLO format, and `verify_labels.py` validates image-label consistency and annotation integrity before training.

### Dataset Split

| Sequence                | Role                  |
| ----------------------- | --------------------- |
| MOT20-01                | Training              |
| MOT20-02                | Training + Validation |
| MOT20-03                | Training              |
| MOT20-05                | Training              |
| MOT20-04 / 06 / 07 / 08 | Tracking Inference    |

Validation was performed by holding out **every second frame from MOT20-02 (1,391 frames)** to prevent temporal leakage while preserving the original video sequence.

### Development Environment

| Platform         | Tasks                                                                              |
| ---------------- | ---------------------------------------------------------------------------------- |
| **Kaggle**       | Dataset conversion and YOLO26s training                                            |
| **Google Colab** | Dataset verification, ByteTrack inference, TrackEval evaluation, and visualisation |

---

# Model Training

Training was initialised from the pretrained **YOLO26s (`yolo26s.pt`)** weights using transfer learning. The detector was fine-tuned as a **single-class pedestrian detector**, with Copy-Paste and Random Erasing augmentations improving robustness under dense crowds and severe occlusions.

```python
model = YOLO("yolo26s.pt")

model.train(
    epochs=80,
    imgsz=640,
    batch=16,
    optimizer="auto",
    copy_paste=0.3,
    erasing=0.4
)
```

The best-performing checkpoint (`best.pt`) was selected automatically based on validation performance and used for subsequent tracking and deployment.

---

# Detection Results

The trained detector was evaluated on the **MOT20-02 validation split** using the saved `best.pt` checkpoint (`imgsz=1280`, `conf=0.25`, `iou=0.50`).

| Metric       |      Value |
| ------------ | ---------: |
| Precision    | **94.57%** |
| Recall       | **91.30%** |
| mAP@0.5      | **92.10%** |
| mAP@0.5:0.95 | **67.49%** |

The detector achieved high precision and recall while maintaining strong localisation accuracy in densely crowded scenes, making it suitable for downstream multi-object tracking.

### Training Curves

![Training Curves](result/results.png)

*Training and validation curves showing decreasing losses and improving Precision, Recall, and mAP, indicating successful convergence.*

### Detection Metrics

![Detection Metrics](result/detection_chart.png)

*The YOLO26s detector achieved 94.57% Precision, 91.30% Recall, 92.10% mAP@0.5, and 67.49% mAP@0.5:0.95 on the MOT20-02 validation split*

### Detection Samples

<img width="771" height="425" alt="detection_sample" src="https://github.com/user-attachments/assets/45be980b-feb8-431c-95d7-2762b5a81fc0" />

*Detection examples showing pedestrian bounding boxes with confidence scores predicted by YOLO26s.*

---

# Multi-Object Tracking

The pedestrian detections produced by YOLO26s are associated across consecutive frames using **ByteTrack**, producing persistent **Person-ID** tracks. ByteTrack first matches high-confidence detections before using lower-confidence detections to recover temporarily occluded pedestrians, improving tracking continuity in crowded scenes.

```text
Video Frames → YOLO26s Detection → ByteTrack Association → Person-ID Tracks
```

---

# Tracking Results

Tracking performance was evaluated using **TrackEval** on the MOT20 benchmark.

| Metric |     Value |
| ------ | --------: |
| HOTA   | **50.0%** |
| DetA   | **55.7%** |
| AssA   | **45.1%** |
| DetPr  | **82.7%** |
| LocA   | **85.0%** |

The pipeline achieved strong localisation (**LocA = 85.0%**) and detection precision (**DetPr = 82.7%**), while **HOTA = 50.0%** demonstrates a solid baseline for crowded-scene tracking. Identity association (**AssA = 45.1%**) remains the primary challenge due to severe pedestrian occlusions.

### TrackEval Metrics

![TrackEval Metrics](result/metrics_chart.png)

### Sample Tracking Frames

![Tracking Samples](result/sample_frames.png)

*Representative frames from MOT20-02 showing colour-coded ByteTrack identities and ground-truth annotations.*

### Tracking Demonstration


https://github.com/user-attachments/assets/12cdab1c-6d0d-4aa1-b0df-62a5bdbccb2a



*Tracking results showing persistent Person-ID labels and unique colours assigned to each pedestrian.*

---

# Deployment

### 🤗 Model Hub

[https://huggingface.co/Haftom19/mot20-yolo26s-pedestrian](https://huggingface.co/Halftom/mot20-yolo26s-pedestrian)

### 🚀 Gradio Space

[https://huggingface.co/spaces/Haftom19/MOT20_YOLOv26_ByteTrack](https://huggingface.co/spaces/Halftom/MOT20_YOLOv26_ByteTrack)

The interactive Gradio application allows users to upload a pedestrian video, adjust inference parameters, and generate detection, tracking, and performance statistics.

---

# Installation

```bash
git clone https://github.com/Haftom19/mot20-yolo26-bytetrack.git

cd mot20-yolo26-bytetrack

pip install -r requirements.txt
```

---

# Running the Pipeline

```bash
python scripts/mot20_to_yolo26.py
python scripts/verify_labels.py
# Open notebooks/Training_YOLO26.ipynb (Kaggle)
python scripts/run_byteTrack.py
python scripts/run_TrackEval.py
python scripts/visualization_Tracking.py
```

---

# Repository Structure

```text
mot20-yolo26-bytetrack/
│
├── notebooks/
│   ├── MOT20_Pipeline.ipynb
│   └── Training_YOLO26.ipynb (for kaggle)
│
├── scripts/
│   ├── mot20_to_yolo26.py
│   ├── verify_labels.py
│   ├── run_byteTrack.py
│   ├── run_TrackEval.py
│   └── visualization_Tracking.py
│
├── configs/
│   └── data.yaml
│
├── results/
│   ├── results.png
│   ├── detection_chart.png
│   ├── detection_samples.png
│   ├── metrics_chart.png
│   ├── sample_frames.png
│   └── tracking_demo.gif
│
├── requirements.txt
└── README.md
```

---

# Future Improvements

* Evaluate transformer-based detectors such as **RT-DETR** and compare with YOLO26s.
* Integrate **BoT-SORT** or **StrongSORT** for appearance-based Re-ID tracking.


---

## References

- [ByteTrack — Zhang et al., ECCV 2022](https://github.com/FoundationVision/ByteTrack)
- [MOT20 — Dendorfer et al., 2020](https://motchallenge.net/data/MOT20/)
- [TrackEval — Luiten et al.](https://github.com/JonathonLuiten/TrackEval)
- [Ultralytics YOLO26 Documentation](https://docs.ultralytics.com/models/yolo26/)

---

# License

MIT License

---

---

**Haftom Solomon** · [GitHub](https://github.com/Haftom19) · [🤗 Hugging Face Model](https://huggingface.co/Halftom/mot20-yolo26s-pedestrian) · [🚀 Hugging Face Space](https://huggingface.co/spaces/Halftom/MOT20_YOLOv26_ByteTrack) · [LinkedIn](https://www.linkedin.com/in/haftom-solomon-76645419b/)


