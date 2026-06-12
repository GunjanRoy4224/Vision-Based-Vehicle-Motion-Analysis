# Vehicle State Classification

![Architecture Diagram](docs/architecture.png)

## 📌 Project Overview
This project presents an end-to-end Machine Learning pipeline designed to classify the ego-motion state of a moving vehicle (`AHEAD`, `HALTED`, `SHARP_LEFT`, `SHARP_RIGHT`) using solely uncalibrated forward-facing camera image sequences. 

The core of the system relies on **Dense Optical Flow (Farneback)**, transforming raw pixel intensities into spatial and temporal motion vectors. The engineered motion features are highly interpretable and allow for lightweight classification models to achieve robust state predictions.

## 🎯 Problem Statement
Autonomous systems and advanced driver-assistance systems (ADAS) require an accurate understanding of ego-motion. While standard solutions rely heavily on IMU or GPS data, this project solves the state-estimation problem exclusively using monocular vision, significantly reducing hardware dependencies.

## 📊 Dataset
The dataset comprises 21 unlabeled video sequences captured from a forward-facing camera.
* **Frames:** 7,416 manually annotated frames
* **Classes:** Imbalanced distribution (`AHEAD`: 73.3%, `HALTED`: 16.7%, `SHARP_LEFT`: 4.3%, `SHARP_RIGHT`: 5.7%)
* **Annotations:** Segment-based annotations compiled via a custom interactive tool.

## 🧠 Pipeline Architecture
The project strictly adheres to a modular MLOps architecture:
1. **Optical Flow Extraction:** Consecutive frames compute dense motion vectors (`dx`, `dy`).
2. **Feature Engineering:** Vectors are aggregated spatially and temporally (29 features total).
3. **Data Splitting:** Class-aware, video-level round-robin splitting prevents data leakage while respecting sequence integrity.
4. **Model Training:** Scaled features are evaluated against tree-based and linear classifiers.
5. **Temporal Post-processing:** Model predictions undergo sliding-window majority voting to enforce temporal consistency.

## ⚙️ Feature Engineering
A significant focus was placed on developing features that intuitively map to physical vehicle motion:
* **Global Motion:** Overall speed and direction (differentiates `HALTED` vs moving).
* **Direction Histograms (8 bins):** Differentiates radial expansion (`AHEAD`) from rotational sweeps (turns).
* **Spatial Asymmetry:** Contrasting left vs. right quadrant flow to identify turning pivot strength.
* **Divergence:** Measuring scene expansion vs. contraction.
* **Temporal Smoothing:** Rolling windows (3-5 frames) capturing sustained directional bias over instantaneous noise.

## 🔬 Model Comparison & Results
We benchmarked several models on the engineered feature set using a strict held-out test split:

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 |
|-------|---------------|-----------------|--------------|----------|
| **ExtraTrees (Champion)** | **93.98%** | 91.69% | 81.53% | **85.72%** |
| Logistic Regression | 93.51% | 85.50% | 85.08% | 85.19% |
| Gradient Boosting | 93.61% | 91.47% | 79.48% | 84.52% |
| Random Forest (Baseline) | 90.81% | 91.98% | 69.06% | 76.85% |

The ExtraTrees classifier is chosen as the champion model for maximizing Macro F1 in a highly imbalanced dataset. Logistic Regression provided extremely competitive recall on minority turn classes, proving the dataset became linearly separable post-feature engineering.

## 📁 Repository Structure
```text
Vehicle-State-Classification/
├── data/                    # Raw frames, annotations, and split configs
├── docs/                    # Architecture diagrams and technical reports
├── models/
│   └── trained/             # Pickled Champion models & scalers
├── notebooks/               # EDA and prototype notebooks
├── outputs/
│   ├── figures/             # Evaluation plots and EDA figures
│   ├── predictions/         # Frame-level and Segment-level CSV outputs
│   └── reports/             # Execution logs and summaries
├── src/
│   ├── analysis/            # Error, boundary, and distribution analysis
│   ├── annotation/          # Custom GUI annotation tools
│   ├── features/            # Feature extraction modules
│   ├── models/              # Training and benchmarking scripts
│   ├── optical_flow/        # Farneback algorithm implementations
│   ├── pipeline/            # End-to-end inference logic
│   └── postprocessing/      # Temporal smoothing heuristics
└── tests/                   # Unit and integration tests
```

## 🚀 Installation
```bash
git clone https://github.com/username/Vehicle-State-Classification.git
cd Vehicle-State-Classification
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
pip install -r requirements.txt
```

## 💻 Usage
To run the full end-to-end inference pipeline on unseen videos:
```bash
python src/pipeline/run_inference.py --unseen-only
```
To run predictions on specific video IDs:
```bash
python src/pipeline/run_inference.py --video 0005 0010
```

## 🔮 Future Improvements
1. **Optical Flow Upgrades:** Transition from Farneback to Deep Learning-based flow estimators (e.g., RAFT) for higher resolution motion fields.
2. **Sequential Modeling:** Replace windowed ExtraTrees with an LSTM or 1D-CNN to natively learn the temporal continuity of driving sequences.
3. **Multi-task Extension:** Expand feature set to predict steering angle or brake pressure alongside discrete categorical states.
