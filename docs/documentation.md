# Vehicle State Classification: Development Process

This document outlines the chronological evolution of the Vehicle State Classification project. It details the journey from raw unlabeled video frames to a robust machine learning pipeline capable of classifying ego-motion states using optical flow.

---

## 1. Initial State & Problem Formulation

**Objective:** Classify the ego-motion of a vehicle (`AHEAD`, `HALTED`, `SHARP_LEFT`, `SHARP_RIGHT`, `BACKWARDS`) using only a forward-facing camera.

**Constraints:**
- The dataset consisted of raw sequential image frames (21 videos).
- No labels, annotations, or metadata were provided.
- Only visual data was available (no IMU, GPS, or steering angle sensors).

**Core Decision (Optical Flow):**
Because state estimation fundamentally requires motion tracking, we chose **Farneback Dense Optical Flow**. It computes pixel-level motion vectors ($dx, dy$) between consecutive frames, allowing us to translate visual imagery into physical motion patterns efficiently.

---

## 2. Data Annotation & Initial Findings

Since the dataset lacked labels, a custom interactive annotation utility was developed to map frame segments to vehicle states.

**Dataset Distribution (7,416 labeled frames):**
- **AHEAD:** 73.3%
- **HALTED:** 16.7%
- **SHARP_LEFT:** 4.3%
- **SHARP_RIGHT:** 5.7%
- **BACKWARDS:** 0% (Excluded from early pipelines due to lack of representation).

*Key Challenge:* The dataset was severely imbalanced. Minority turning classes were highly underrepresented compared to forward driving.

---

## 3. Phase 1: Baseline Pipeline (V1 Features)

**Approach:**
We started with basic global statistics extracted directly from the optical flow field: `mean_dx`, `mean_dy`, `mean_magnitude`, and `std_magnitude`. We trained a Random Forest Classifier with balanced class weights.

**Baseline Results:**
- **Accuracy:** 85.6%
- **Macro F1:** 42.4%

**Observations:**
While `mean_magnitude` easily isolated the `HALTED` state, the model completely failed to predict `SHARP_LEFT` and `SHARP_RIGHT`. The high accuracy was an illusion caused by the model constantly predicting the dominant `AHEAD` class. Global features simply could not distinguish between the radial expansion of driving forward and the rotational sweep of turning.

---

## 4. Phase 2: Structural Feature Engineering

To fix the turning failure, we needed features that captured the *structure* of motion.

**New Feature Vectors:**
1. **Direction Histograms (8 bins):** Captured the angular distribution of motion. `AHEAD` produces radial expansion across many bins, whereas a turn produces a highly concentrated unidirectional sweep.
2. **Spatial Asymmetry:** Split the frame into left and right halves. A left turn causes the right side of the screen to move faster horizontally than the left side.
3. **Divergence:** Measured whether the scene was expanding (positive divergence = forward motion) or contracting.

**Phase 2 Results:**
- **Macro F1 Improvement:** Rose from 42.4% to **51.7%**.
- **Observations:** Structural features provided measurable improvement, but turning class performance remained surprisingly low.

---

## 5. Phase 3: The Data Split Crisis

Investigation into the poor turning performance revealed a critical flaw in the original Train/Val/Test evaluation protocol. 

**The Split Problem:**
The original split sorted videos sequentially. We discovered that **55.9% of all `SHARP_LEFT` examples were concentrated in a single video (Video 0007)**. Depending on where Video 0007 landed, the model was either evaluated on a turn it had never seen, or evaluated on turns while having no training examples.

**The Fix (`split_v2`):**
We engineered a class-aware, round-robin video splitting logic. It ensured that `SHARP_LEFT` and `SHARP_RIGHT` bearing videos were evenly distributed across Train, Validation, and Test partitions without breaking continuous video sequences.

**Phase 3 Results:**
- **Macro F1 Improvement:** Jumped massively from 51.7% to **76.4%** simply by using a valid evaluation split.

---

## 6. Phase 4: Temporal Feature Engineering

Vehicle motion is continuous. A single frame during a sharp turn might temporarily look like forward motion due to noise.

**The Fix:**
We introduced 6 **Rolling Window Features** (3 and 5 frames). Instead of only feeding the model instantaneous features, we provided sustained historical averages (e.g., `rolling_mean_dx_5`). 

**Phase 4 Results:**
- **Macro F1 Improvement:** Minor metric bump (76.8%), but created a significantly more stable feature space where classes became approximately linearly separable.

---

## 7. Phase 5: Model Benchmarking

With 29 highly engineered features, the complex non-linear boundaries of a Random Forest were no longer strictly necessary and were prone to overfitting minority classes. We benchmarked multiple models:

1. **ExtraTrees:** **85.72% Macro F1** (Winner)
2. **Logistic Regression:** 85.19% Macro F1
3. **Gradient Boosting:** 84.52% Macro F1
4. **Random Forest:** 76.85% Macro F1

*Key Insight:* Logistic regression nearly tied tree ensembles. The feature engineering successfully disentangled the data, rendering the classification problem almost entirely linearly separable.

---

## 8. Phase 6: Feature Selection Study

To ensure the model was as lightweight as possible, we conducted a feature selection study using both Pearson correlation (threshold >0.85) and Random Forest importance (bottom quartile).

**Conclusion:** 
Although some temporal features mathematically correlated highly with their instantaneous counterparts, removing them resulted in a measurable drop in Macro F1 (-1.23%). Tree-based models benefit from these correlated variations, so all 29 features were retained.

---

## 9. Final Champion Pipeline & Conclusion

**The Final System:**
1. **Input:** Raw video frames.
2. **Extraction:** Farneback Optical Flow generates dense motion vectors.
3. **Features:** 29 engineered spatial and temporal features are extracted.
4. **Inference:** An **ExtraTrees Classifier** (trained on `split_v2` with `class_weight='balanced'`) predicts the per-frame state.
5. **Smoothing:** A 5-frame temporal majority-vote post-processor eliminates transient noise.

**Summary of Achievements:**
Through a structured process of physics-based feature engineering and rigorous evaluation correction, the model evolved from a failing baseline to a robust, deployment-ready architecture.

**Key Metric Trajectory (Macro F1):**
- **42.4%** ➔ Baseline Global Features (Naive Split)
- **51.7%** ➔ Spatial + Histogram Features (Naive Split)
- **76.4%** ➔ Corrected Class-Aware Data Split
- **85.7%** ➔ Temporal Features + ExtraTrees (Final Champion)