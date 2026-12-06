# Vision-Based Vehicle State Classification

A classical computer-vision and machine-learning pipeline for classifying vehicle motion states from forward-facing monocular camera sequences. The system uses Farneback dense optical flow, interpretable spatial and temporal feature engineering, a class-weighted Logistic Regression classifier, and per-video temporal post-processing.

**Live Dashboard:** https://vision-based-vehicle-motion-analysis.streamlit.app/

The final inference pipeline predicts four states:

- **AHEAD**
- **HALTED**
- **SHARP_LEFT**
- **SHARP_RIGHT**

It uses visual motion only; no GPS, IMU, steering-angle sensor, or camera calibration is used.

---

## Project at a glance

| Item | Details |
|---|---|
| Task | Four-class vehicle motion-state classification |
| Input | Consecutive frames from a forward-facing monocular camera |
| Optical flow | Farneback dense optical flow |
| Feature representation | 29 engineered spatial, directional, divergence, and temporal features |
| Final inference model | Logistic Regression |
| Class weighting | Custom sample weights: AHEAD = 1, HALTED = 4, SHARP_LEFT = 20, SHARP_RIGHT = 20 |
| Temporal post-processing | Seven-frame majority vote, applied separately within each video |
| Dataset | 21 video sequences; 7,416 manually annotated frames |
| Main language | Python |

## Results

### Final selected inference pipeline

The final inference implementation in **src/pipeline/run_inference.py** uses Logistic Regression, the 29-feature exp4_temporal representation, custom-v4-sym sample weights, and a seven-frame majority-vote smoother.

The recorded held-out test evaluation in **outputs/analysis/error_analysis_report.md** reports:

| Metric | Result |
|---|---:|
| Test accuracy | **94.31%** |
| Test macro F1-score | **87.26%** |
| Test frames evaluated | 2,972 |
| Misclassified frames | 169 (5.7%) |

Per-class recall from the same evaluation:

| Class | Recall |
|---|---:|
| AHEAD | 95.7% |
| HALTED | 93.2% |
| SHARP_LEFT | 83.5% |
| SHARP_RIGHT | 87.2% |

Macro F1 is reported alongside accuracy because the dataset is imbalanced. The turning classes are much less frequent than AHEAD, so accuracy alone does not describe performance across all four classes.

### Earlier model benchmark

The following comparison is the recorded exp4_temporal benchmark using the benchmark configurations and split documented in **outputs/analysis/model_benchmark_exp4_temporal.csv**. These are benchmark-stage results, before the final custom-v4-sym Logistic Regression inference configuration and its seven-frame smoothing.

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| ExtraTrees | 95.29% | 92.08% | 86.00% | 88.75% |
| Logistic Regression | 94.65% | 85.90% | 89.91% | 87.82% |
| Gradient Boosting | 94.82% | 91.67% | 83.52% | 87.19% |
| Random Forest | 92.19% | 92.37% | 72.49% | 79.73% |

Although ExtraTrees had the highest macro F1 in this initial benchmark, the project’s **selected final inference model is Logistic Regression**. The later class-weight optimization and final inference configuration use custom-v4-sym sample weights to emphasize the minority turning classes. The final-pipeline metrics above are reported separately and should not be conflated with the earlier benchmark table.

---

## Method

### 1. Frame preprocessing and dense optical flow

Each pair of consecutive frames is resized to **640 × 370**, converted to grayscale, and processed using OpenCV's Farneback dense optical-flow implementation.

The resulting flow field contains horizontal and vertical displacement components for each pixel. The flow field is used as the basis for all subsequent feature extraction.

### 2. Feature engineering

The final exp4_temporal representation contains **29 features**:

| Feature group | Count | Description |
|---|---:|---|
| Global motion | 4 | Mean horizontal and vertical flow, mean flow magnitude, and magnitude standard deviation |
| Direction histogram | 8 | Normalized distribution of optical-flow directions across eight 45° bins |
| Spatial features | 8 | Left/right and top/bottom flow statistics, plus horizontal and magnitude asymmetry |
| Divergence | 3 | Mean divergence, divergence standard deviation, and positive-divergence ratio |
| Temporal features | 6 | Rolling means over three- and five-frame histories for selected motion features |
| **Total** | **29** | |

Temporal features are calculated independently within each video. The rolling feature implementation groups by video ID and uses the current and preceding frames; it does not carry a rolling window across video boundaries.

### 3. Data splitting

The project uses a class-aware, video-level split named **split_v2**. Entire video sequences are assigned to train, validation, or test partitions so that frames from the same video are not distributed across multiple partitions.

The split design explicitly checks that SHARP_LEFT, SHARP_RIGHT, and HALTED examples are represented in each partition. The split report is available at **outputs/analysis/split_v2_validation_report.csv**.

Video 0020 is explicitly assigned to the training partition by the split-design script. This is a documented dataset-specific decision, not a random assignment.

### 4. Model selection and final inference

Several classifiers were benchmarked on the engineered features. The final inference script selects **Logistic Regression** with:

- C = 1.0
- L2 penalty
- lbfgs solver
- Maximum iterations = 3,000
- Random state = 42
- StandardScaler fitted on the training partition only
- Custom sample weights: AHEAD = 1, HALTED = 4, SHARP_LEFT = 20, SHARP_RIGHT = 20

The model is trained using the training videos from split_v2. The fitted classifier, scaler, and label encoder can be cached locally using joblib.

### 5. Temporal post-processing

Raw frame predictions are smoothed with a **seven-frame majority-vote window**, grouped by video so that smoothing never crosses video boundaries.

**Evaluation/deployment note:** The current inference and error-analysis call sites use a centered window (causal=False). This uses both earlier and later predictions within the supplied video sequence. It is therefore an offline sequence-processing configuration, not a strictly causal frame-by-frame real-time configuration. A real-time deployment would need a backward-looking causal window and a separately measured evaluation.

---

## Repository structure

    .
    ├── data/
    │   ├── annotations/
    │   │   └── annotations.csv
    │   └── final/
    │       ├── feature_dataset.csv
    │       └── feature_dataset_v2.csv
    ├── docs/
    │   ├── documentation.md
    │   ├── final_report.md
    │   └── E5-DS203-2025-S2-Project.docx
    ├── notebooks/
    │   ├── 01_data_understanding.ipynb
    │   ├── 02_optical_flow_analysis.ipynb
    │   ├── 03_feature_analysis.ipynb
    │   └── 04_left_vs_ahead_analysis.ipynb
    ├── outputs/
    │   └── analysis/
    │       ├── error_analysis_report.md
    │       ├── boundary_error_report.md
    │       ├── model_benchmark_exp4_temporal.csv
    │       ├── class_weight_results.csv
    │       ├── smoothing_results.csv
    │       └── split_v2_validation_report.csv
    ├── src/
    │   ├── analysis/
    │   ├── annotation/
    │   ├── features/
    │   ├── models/
    │   ├── optical_flow/
    │   ├── pipeline/
    │   ├── postprocessing/
    │   └── utils/
    ├── requirements.txt
    └── README.md

The repository includes the annotation file, engineered feature datasets, notebooks, analysis outputs, and source code. **The raw frame dataset and generated split file are not included in the tracked repository.** The split file is generated locally as described below.

---

## Installation and setup

### 1. Clone the repository

    git clone https://github.com/GunjanRoy4224/Vision-Based-Vehicle-Motion-Analysis.git
    cd Vision-Based-Vehicle-Motion-Analysis

### 2. Create an environment and install dependencies

    python -m venv .venv

Activate it:

**Windows PowerShell**

    .venv\Scripts\Activate.ps1

**macOS / Linux**

    source .venv/bin/activate

Install the requirements:

    pip install -r requirements.txt

### 3. Configure the raw-data directory

The raw video frames are not committed to this repository. Place each video sequence in its own folder under **data/raw/**, using the video ID as the folder name. The folders should contain sequential PNG frames.

Example:

    data/
    └── raw/
        ├── 0000/
        │   ├── frame_000001.png
        │   ├── frame_000002.png
        │   └── ...
        ├── 0001/
        │   ├── frame_000001.png
        │   └── ...
        └── ...

Before running scripts, update **RAW_DATA_DIR** in **src/utils/dataset_loader.py** to point to the repository's data/raw directory. For example:

    RAW_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

The current source file contains a machine-specific Windows path, so this configuration step is required on another machine.

### 4. Generate and validate the video split

Generate the class-aware split:

    python src/analysis/design_split.py

Run the standalone validation:

    python src/analysis/validate_split_report.py

This creates the local split definition at **data/processed/splits/split_v2.json**, which is required by the training and inference pipeline.

---

## Running inference

The inference script trains the selected Logistic Regression model from the available engineered feature dataset and split, unless a previously cached model is requested.

### Predict one or more video IDs

    python src/pipeline/run_inference.py --video 0005

    python src/pipeline/run_inference.py --video 0005 0010

### Predict using an explicit video-folder path

    python src/pipeline/run_inference.py --video-dir "D:/path/to/video_folder"

### Load a previously cached model

    python src/pipeline/run_inference.py --video 0005 --load-model

The cached model files are stored locally under **models/trained/** and are not committed to the repository. Run inference once without --load-model to train and cache the model.

### Output files

The pipeline writes:

- Per-frame predictions to **outputs/prediction/image_predictions/**
- Run-length encoded state segments to **outputs/prediction/segment_predictions/**

The per-frame output contains the image/frame number and predicted vehicle state. The segment output combines consecutive frames with the same predicted state into intervals.

---

## Analysis and reproducibility

Useful project artifacts include:

| Artifact | Purpose |
|---|---|
| **docs/documentation.md** | Development history and feature/model decisions |
| **docs/final_report.md** | Technical project report |
| **outputs/analysis/model_benchmark_exp4_temporal.csv** | Model benchmark metrics |
| **outputs/analysis/class_weight_results.csv** | Class-weight experiments |
| **outputs/analysis/smoothing_results.csv** | Temporal smoothing comparisons |
| **outputs/analysis/error_analysis_report.md** | Final Logistic Regression error analysis |
| **outputs/analysis/boundary_error_report.md** | Analysis of errors around annotation boundaries |
| **outputs/analysis/feature_selection_report_exp4_temporal.csv** | Feature ranking and correlation analysis |

The recorded metrics in this README are taken from the committed analysis artifacts. Reproducing the full pipeline requires the raw video frames and the local split configuration described above.

---

## Limitations

- The task is limited to four classes. BACKWARDS is not represented in the current annotated dataset and is not a supported prediction class.
- The dataset contains substantial class imbalance, particularly for SHARP_LEFT and SHARP_RIGHT.
- Motion estimates are derived from optical flow and are sensitive to image quality, lighting, weather, camera movement, and scene conditions.
- The current seven-frame centered smoothing configuration is suitable for offline sequence processing; it is not causal real-time inference.
- The raw video frames are not included in the repository.
- The raw-data path in **src/utils/dataset_loader.py** must be configured for each environment.
- The repository does not currently include an automated test suite.

---

## Future work

- Add and annotate reverse-motion examples before extending the classifier to a fifth class.
- Evaluate a causal smoothing configuration for real-time use.
- Expand the dataset across different lighting, weather, road, and camera conditions.
- Review ambiguous labels and state-transition boundaries.
- Add automated tests and make data paths configurable without editing source code.
- Package the inference pipeline for easier use on new video sequences.

---

## Author

**Gunjan Kumar**

GitHub: [@GunjanRoy4224](https://github.com/GunjanRoy4224)

[Repository](https://github.com/GunjanRoy4224/Vision-Based-Vehicle-Motion-Analysis)
