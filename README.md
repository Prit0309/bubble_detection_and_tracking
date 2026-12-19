# 🫧 Bubble Detection and Multi-Object Tracking

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/YOLO- YOLO11m-FF6F00?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/Tracking-DeepSORT-purple?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Optical%20Flow-OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/Runtime-Google%20Colab%20%7C%20Tesla%20T4-76B900?style=for-the-badge&logo=nvidia&logoColor=white"/>
</p>

> An end-to-end computer vision workflow for detecting and tracking bubbles in plunging-jet video footage. The primary pipeline trains a YOLO11m detector, associates detections across frames with DeepSORT, and uses optical flow to fill short detection gaps. It also includes a separate classical computer vision tracker based on background subtraction, watershed segmentation, and Hungarian Algorithm assignment.

---

## 📌 Overview

Analysing bubble motion in video footage frame by frame is time-consuming. This project automates bubble detection, multi-object tracking, trajectory logging, and visualisation.

The notebook implements two approaches:

### 1. Deep learning-based detection and tracking

- **Extracts** four temporally continuous frame chunks from the source video.
- **Generates** YOLO-format bubble labels by combining existing binary masks with adaptive-threshold-based detections.
- **Trains** a YOLO11m object detector to identify bubbles.
- **Tracks** detected bubbles using DeepSORT, which combines motion prediction and appearance features.
- **Fills short detection gaps** using Farnebäck optical flow.
- **Exports** bubble trajectories, tracking analytics, and an annotated video.

### 2. Classical computer vision tracking

A separate implementation processes frames using:

- Background subtraction with MOG2.
- Morphological filtering and watershed segmentation.
- Contour-based bubble centroid extraction.
- Hungarian Algorithm assignment to associate centroids between frames.
- Track-disappearance handling and annotated-frame export.

The two approaches are implemented separately in the notebook; the classical tracker is not a stage of the YOLO–DeepSORT pipeline.

---

## 🏗️ Primary Pipeline Architecture

```text
             Original Video
                    │
                    ▼
       ┌──────────────────────────┐
       │  1. FRAME EXTRACTION     │
       │  4 chunks × 300 frames   │
       │  1,200 frames total      │
       │  Consecutive within each │
       │  chunk                   │
       └────────────┬─────────────┘
                    │
                    ▼
       ┌──────────────────────────┐
       │  2. DATASET PREPARATION  │
       │  Chunks 1–3 → Training   │
       │  Chunk 4    → Validation │
       │  900 train / 300 val     │
       └────────────┬─────────────┘
                    │
                    ▼
       ┌──────────────────────────┐
       │  3. LABEL GENERATION     │
       │  Binary mask labels      │
       │          +               │
       │  Adaptive thresholding   │
       │          │               │
       │  IoU-based duplicate     │
       │  removal                 │
       └────────────┬─────────────┘
                    │
                    ▼
       ┌──────────────────────────┐
       │  4. BUBBLE DETECTION     │
       │  YOLO11m                 │
       │  640 image size          │
       │  80 training epochs      │
       └────────────┬─────────────┘
                    │
                    ▼
       ┌──────────────────────────┐
       │  5. MULTI-OBJECT TRACKING│
       │  DeepSORT                │
       │  Kalman filter           │
       │  Appearance Re-ID        │
       │          +               │
       │  Farnebäck Optical Flow  │
       │  for short gaps          │
       └────────────┬─────────────┘
                    │
                    ▼
       ┌──────────────────────────┐
       │  6. ANALYTICS & EXPORT   │
       │  Bubble trajectories CSV │
       │  Motion statistics       │
       │  Annotated tracking video│
       └──────────────────────────┘
```

---

## 📂 Dataset Preparation

### Video sampling

The source video recorded in the notebook contains:

| Property | Value |
|---|---:|
| Total source frames | 9,897 |
| Source frame rate | Approximately 59.9 FPS |
| Source duration | Approximately 165.1 seconds |
| Selected chunks | 4 |
| Frames per chunk | 300 |
| Total extracted frames | 1,200 |

Four chunks are selected at approximately 10%, 35%, 60%, and 85% of the source video's duration. Frames are consecutive within each chunk, allowing the tracker to follow objects across adjacent frames.

### Training and validation split

| Split | Chunks | Frames | Percentage |
|---|---|---:|---:|
| Training | 1, 2, 3 | 900 | 75% |
| Validation | 4 | 300 | 25% |
| **Total** | **4** | **1,200** | **100%** |

A chunk-based split is used instead of randomly distributing adjacent frames. This reduces the risk of near-duplicate frames appearing in both training and validation sets.

### Label generation

Two sources are combined to create YOLO-format bounding-box labels:

| Source | Purpose |
|---|---|
| Existing binary masks | Identify larger, well-defined bubbles |
| Adaptive Gaussian thresholding | Identify smaller and lower-contrast bubbles |

The adaptive-thresholding procedure includes:

1. Grayscale conversion.
2. Gaussian blurring.
3. CLAHE contrast enhancement.
4. Adaptive Gaussian thresholding.
5. Morphological opening and closing.
6. Contour extraction and filtering.

Additional geometric filters reject elongated regions, low-circularity contours, excessively large regions, detections in the upper 20% of the frame, and detections near the right frame boundary.

Labels from the two sources are merged using an IoU threshold of 0.4 to reduce duplicate annotations.

Before training, the notebook visualises sample training and validation images with their generated bounding boxes for manual inspection.

---

## 🧠 Detection Model — YOLO11m

The primary detection model is **YOLO11m (YOLOv11 Medium)** from Ultralytics.

### Training configuration

| Parameter | Value |
|---|---:|
| Model | `yolo11m.pt` |
| Epochs | 80 |
| Image size | 640 × 640 |
| Batch size | 8 |
| Early-stopping patience | 15 |
| Confidence threshold for tracking | 0.15 |
| IoU threshold for prediction | 0.45 |
| Training device | CUDA GPU when available |
| Recorded GPU | NVIDIA Tesla T4 |

The notebook also configures data augmentation, including brightness variation, scaling, translation, mosaic, copy-paste, and horizontal/vertical flipping.

The best checkpoint is saved as `best.pt` in the Ultralytics training run directory.

### Validation results

<badge color="success">Recorded validation results</badge>

Validation was performed on 300 images containing 4,807 annotated instances.

| Metric | Result |
|---|---:|
| **Precision** | **0.9013** |
| Recall | 0.6288 |
| mAP@50 | 0.6918 |
| mAP@50–95 | 0.3734 |

These are the validation metrics recorded by the notebook. They should not be interpreted as tracking metrics.

---

## 🎯 Multi-Object Tracking — DeepSORT + Optical Flow

The primary tracking stage uses DeepSORT to maintain bubble identities across consecutive frames.

### DeepSORT

DeepSORT combines motion-based and appearance-based information:

- **Kalman filter:** Predicts the future position of existing tracks.
- **Appearance Re-identification:** Uses visual features to help associate detections with existing tracks.
- **Hungarian-style assignment:** Matches detections to tracks using the tracker's association procedure.
- **Track confirmation:** Requires repeated detections before a track is considered confirmed.

The notebook configures a MobileNet appearance embedder and uses a minimum track age of three frames before logging a confirmed track.

The tracker is reset at each chunk boundary. This prevents identities from being linked across the temporal gaps between independently sampled chunks.

### Optical flow gap filling

Farnebäck dense optical flow is used to estimate bubble movement between consecutive frames.

The procedure:

1. Calculates dense optical flow between the previous and current grayscale frames.
2. Estimates displacement for previously tracked bubble centres.
3. Rejects movements below the configured motion threshold.
4. Checks whether a nearby YOLO detection already covers the predicted location.
5. Adds a predicted bounding box when a short detection gap is identified.

Optical-flow predictions are limited by the configured maximum lost age of five frames.

### Duplicate detection removal

Before detections are passed to DeepSORT, an additional IoU-based Non-Maximum Suppression step removes overlapping boxes using an IoU threshold of 0.5.

---

## 📊 Tracking Results

The following values are taken from the notebook's recorded execution output.

### Tracking summary

| Metric | Result |
|---|---:|
| Frames processed | 1,200 |
| Total logged detections | 35,406 |
| DeepSORT observations | 34,484 |
| Optical-flow predictions | 922 |
| Optical-flow share | 2.6% |
| Unique track IDs | 1,615 |
| Average bubbles per frame | 29.7 |
| Maximum bubbles per frame | 60 |
| Average rise velocity | 1.85 px/frame |
| Average track length | 22.1 frames |

**Note:** The 35,406 total represents logged tracking observations, including optical-flow predictions; it is not the number of unique detected bubbles.

### Generated analytics

The notebook calculates and visualises:

- Bubble count per frame.
- Distribution of average rise velocity.
- Relationship between average bubble size and rise velocity.
- Optical-flow contribution for individual tracks.
- Average and maximum bubbles per frame.
- Average track length.

---

## 🔬 Alternative Approach — Classical Computer Vision

The notebook also contains an independent classical tracking implementation.

### Processing stages

```text
Input Frames
     │
     ▼
Background Subtraction (MOG2)
     │
     ▼
Morphological Closing
     │
     ▼
Distance Transform
     │
     ▼
Watershed Segmentation
     │
     ▼
Contour Extraction
     │
     ▼
Centroid Calculation
     │
     ▼
Hungarian Algorithm
     │
     ▼
Bubble ID Assignment
     │
     ▼
Annotated Frames + CSV
```

### Algorithms used

| Algorithm | Role |
|---|---|
| MOG2 Background Subtraction | Separates foreground motion from the background |
| Morphological Closing | Cleans the foreground mask |
| Distance Transform | Estimates foreground regions for segmentation |
| Watershed | Separates foreground regions |
| Contour Analysis | Extracts candidate bubble regions |
| Image Moments | Calculates bubble centroids |
| Hungarian Algorithm | Assigns detected centroids to existing tracks |

The `BubbleCentroidTracker` uses Euclidean distance as its assignment cost. Its configured maximum matching distance is 40 pixels, and a track is removed after more than five consecutive missing frames.

This implementation is separate from the YOLO11m + DeepSORT pipeline and does not use the trained YOLO model.

---

## 📁 Outputs

The notebook writes its outputs under the configured Google Drive project directory.

### Primary pipeline

| Output | Description |
|---|---|
| `consecutive_frames/` | Extracted video frames |
| `dataset/` | YOLO training and validation dataset |
| `chunk_starts.json` | Chunk boundaries and source-video metadata |
| `runs/bubble_v3/weights/best.pt` | Best trained YOLO11m checkpoint |
| `final_tracked/bubble_trajectories.csv` | Bubble trajectory observations |
| `final_tracked/bubble_tracked_final.mp4` | Annotated tracking video |

### Classical tracking pipeline

| Output | Description |
|---|---|
| `final_tracked_results/` | Annotated frames |
| `perfect_bubble_trajectories.csv` | Centroid trajectory records |
| `final_tracked/precision_bubble_tracking_output.mp4` | Video compiled from annotated frames |

### Trajectory CSV — primary pipeline

The primary trajectory CSV contains the following columns:

| Column | Description |
|---|---|
| `frame` | Processed frame index |
| `bubble_id` | Assigned bubble track ID |
| `cx` | Bounding-box centre X coordinate |
| `cy` | Bounding-box centre Y coordinate |
| `width` | Bounding-box width |
| `height` | Bounding-box height |
| `chunk` | Chunk index |
| `source` | `deepsort` or `flow` |

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_DIRECTORY>
```

Replace the placeholders with your repository URL and directory name.

### 2. Set up the environment

The notebook was executed using Python 3.12 on Google Colab with a Tesla T4 GPU.

Install the dependencies:

```bash
pip install -r requirements.txt
```

### 3. Prepare the input data

The notebook expects the following inputs in the configured Google Drive project directory:

```text
Bubble_Project2/
├── DSC_2736.MOV
└── mask_images/
    ├── <frame_name>_mask.png
    └── ...
```

- `DSC_2736.MOV` is the source video.
- `mask_images/` contains the existing binary mask annotations.

The notebook uses the path:

```python
BASE = '/content/drive/MyDrive/Bubble_Project2'
```

Update `BASE` and `VIDEO_PATH` in the configuration cell if your files are stored elsewhere.

The notebook also mounts Google Drive, so it is designed for Google Colab unless its storage and mounting code is adapted for another environment.

### 4. Run the notebook

```bash
jupyter notebook Bubble_Tracking_Final(3).ipynb
```

Run the notebook cells in order. The main workflow covers frame extraction, dataset preparation, label generation, training, validation, tracking, analytics, and video export.

### 5. Review the generated outputs

Check the generated CSV files, annotated frames, training results, and output videos in the configured project directory.

<text color="secondary" size="sm">GPU acceleration is recommended for YOLO11m training and inference. CPU execution is supported by the training configuration but will generally be slower.</text>

---

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| Programming Language | Python 3.12 |
| Notebook Environment | Google Colab / Jupyter |
| Object Detection | Ultralytics YOLO11m |
| Multi-Object Tracking | DeepSORT (`deep-sort-realtime`) |
| Motion Estimation | Farnebäck Optical Flow |
| Classical Tracking | Centroid Tracker |
| Assignment Optimisation | SciPy Hungarian Algorithm |
| Segmentation | OpenCV Watershed |
| Background Subtraction | OpenCV MOG2 |
| Image Processing | OpenCV |
| Numerical Computing | NumPy |
| Data Handling | Pandas |
| Visualisation | Matplotlib |
| Progress Monitoring | tqdm |
| Deep Learning Backend | PyTorch |
| GPU | NVIDIA Tesla T4 (recorded runtime) |

---

## ⚠️ Notes and Limitations

- The notebook uses a specific source video and existing mask annotations. These input files are not included in the notebook itself.
- The four sampled chunks are tracked independently; track IDs are not intended to remain continuous across chunk boundaries.
- Optical flow provides short-term position predictions and is not an independent object detector.
- The reported detection metrics are validation-set metrics, while the tracking statistics are execution summaries. They measure different aspects of the system.
- The classical centroid tracker is an additional experimental implementation, not a replacement stage inside the primary pipeline.
- The notebook's paths are configured for Google Drive in Google Colab and may need modification for local execution.

---

## 📄 License

No license information is specified in the supplied notebook. Add a `LICENSE` file and update this section if you intend to distribute the project publicly.
