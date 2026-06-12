# Technical Final Report: Vehicle State Classification

## 1. Executive Summary
This project successfully developed a machine learning pipeline to classify the state of a vehicle (`AHEAD`, `HALTED`, `SHARP_LEFT`, `SHARP_RIGHT`) using solely optical flow data extracted from an uncalibrated monocular camera. Through systematic, physics-inspired feature engineering, the model's Macro F1 score on a strictly held-out test set improved from a baseline of **42.36%** to **85.72%**. The final solution utilizes an ExtraTrees Classifier deployed alongside temporal smoothing heuristics, offering a robust, interpretable, and computationally lightweight architecture suitable for real-time edge processing.

## 2. Problem Statement
Autonomous vehicle navigation heavily relies on ego-motion estimation. While complex multi-sensor fusion (LiDAR, IMU, GPS) is the industry standard, this project investigates the limits of purely visual odometry. The goal is to accurately classify vehicle maneuvers relying only on a forward-facing camera, minimizing hardware cost and establishing a redundancy fallback for sensor failures.

## 3. Dataset Overview
The dataset consists of 21 uncalibrated video sequences. 
- **Total Labeled Frames**: 7,416
- **Class Imbalance**: Highly skewed towards `AHEAD` (73.3%), with minority turning classes comprising under 10% combined.
- **Constraints**: No `BACKWARDS` motion was found in the data, limiting the model to a 4-class problem. Labeling boundaries between gentle curves and sharp turns inherently contain human subjectivity noise.

## 4. Solution Pipeline
The pipeline operates strictly step-by-step:
1. **Preprocessing**: Grayscale conversion and resolution normalization.
2. **Optical Flow**: Farneback Dense Optical Flow generation.
3. **Feature Engineering**: Vector transformation into 29 spatial and temporal descriptors.
4. **Inference**: ExtraTrees prediction.
5. **Temporal Smoothing**: Rolling majority vote (5-frame window) to eliminate transient noise and enforce continuous segment output.

## 5. Data Preparation
Given the lack of initial labels, a custom annotation utility was engineered to allow quick segment-level labeling of the 21 sequences. The data split originally relied on a simple sorted assignment (Train: 0-13, Val: 14-16, Test: 17-20). This naive approach resulted in near-zero representation of minority turning classes in the test set. 

**Solution:** `split_v2` was implemented—a class-aware, video-level round-robin split guaranteeing representation of all classes in Train, Validation, and Test partitions without sacrificing temporal video integrity.

## 6. Optical Flow Feature Extraction
Farneback Optical Flow was chosen over sparse tracking (e.g., Lucas-Kanade) because dense flow maps the entire scene, capturing subtle background translation and divergence crucial for determining forward motion.

## 7. Feature Engineering
Instead of relying on deep learning black boxes, we engineered interpretable physical features across four progressive experiments:
- **Baseline Stats**: Global averages of flow magnitude and direction. 
- **Direction Histograms**: 8 angular bins capturing rotational motion signatures.
- **Spatial Asymmetry**: Splitting the frame into left/right halves to capture turning pivot mechanics (where one side moves significantly faster than the other).
- **Divergence**: Estimating scene expansion (positive divergence = forward motion).
- **Temporal Windows**: 3-to-5 frame rolling statistics to suppress instantaneous frame noise and identify sustained maneuvers.

## 8. Exploratory Data Analysis
EDA highlighted severe class imbalance. Analysis of `mean_dx` confirmed it is an excellent discriminator for left vs. right turns, while `mean_magnitude` effortlessly separates `HALTED` states. However, basic global statistics failed to distinguish `AHEAD` from `SHARP_LEFT`, as radial expansion and rotational sweeping can mathematically yield similar global averages. This insight directly drove the development of Histogram and Spatial features.

## 9. Experiment Evolution
* **Baseline (V1)**: 4 global features. High accuracy (85.5%), but catastrophic Macro F1 (42.3%) due to 0% recall on turning classes.
* **Spatial + Histogram (V2)**: Boosted Macro F1 to 49.1% by differentiating structural flow.
* **Temporal Features (V3)**: Added short-horizon rolling averages, creating a robust 29-feature vector that raised the ceiling of linear separability.

## 10. Model Benchmarking
Following the final feature integration, four models were benchmarked:
1. **Logistic Regression**: 85.19% Macro F1
2. **Random Forest**: 76.85% Macro F1
3. **Gradient Boosting**: 84.52% Macro F1
4. **ExtraTrees**: 85.72% Macro F1

*Key Insight:* Logistic regression nearly tied tree ensembles. The feature engineering successfully untangled the data, rendering the classes largely linearly separable in the 29-dimensional space.

## 11. Hyperparameter Tuning & Class Weight Optimization
All models utilized `class_weight='balanced'` to penalize majority class misclassifications heavily. The ExtraTrees classifier required minimal tuning beyond fully growing trees with a `min_samples_leaf=2` regularization step to prevent extreme overfitting on minority subsets.

## 12. Error & Boundary Analysis
Error analysis revealed the remaining misclassifications heavily clustered around state boundaries—the subjective transition frames where a vehicle shifts from `AHEAD` to `SHARP_LEFT`. Because humans label these transitions imprecisely, the model inevitably predicts transitions slightly earlier or later than the human annotator, severely punishing frame-by-frame evaluation metrics despite predicting the maneuver correctly in principle.

## 13. Final Champion Model
The **ExtraTrees Classifier** combined with a 5-frame temporal smoothing post-processor represents the champion pipeline. It perfectly balances high predictive capacity with rapid inference times suitable for onboard vehicle deployment.

## 14. Challenges & Key Learnings
1. **Data Leakage Traps**: Calculating rolling features before grouping by video ID artificially leaked temporal context between unrelated sequences. This was caught and remedied early.
2. **The Illusion of Accuracy**: Baseline models scored >85% accuracy while completely failing on minority classes. Macro F1 proved to be the only reliable compass.
3. **Splits Matter**: Moving from a naive split to a class-aware video split single-handedly boosted F1 representation accuracy by ~24 percentage points. 

## 15. Limitations
* **Absence of BACKWARDS Class**: The model has zero exposure to reverse motion.
* **Lighting/Weather Variance**: The optical flow heuristics assume standard daylight contrast. Performance degradation in nighttime or heavy rain is highly likely.

## 16. Future Improvements
* **Advanced Flow Networks**: Migrating from Farneback to RAFT (Recurrent All-Pairs Field Transforms) for higher quality motion vectors.
* **Sequence Models**: Upgrading the classifier from ExtraTrees to a Temporal Convolutional Network (TCN) to natively learn maneuver durations.

## 17. Conclusion
This project successfully demonstrates that physics-driven feature engineering applied to raw optical flow can achieve highly accurate state classification without the need for complex, heavy deep learning architectures. By resolving dataset splits and optimizing class weights, the pipeline is highly capable, interpretable, and production-ready.
