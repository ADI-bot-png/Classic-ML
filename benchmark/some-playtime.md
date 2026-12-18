# Classical ML Experimental Test Suite & Problem Statements


Every model , or any of those working architecture comes with certain claims or cautions , and we the users , engineers or any architect of such models abide by it as if rules ,these give a good time working and understanding models and how they work and on the other hand , also helps in giving a presentable proof of study/work.. This particular file (or group of files) attempt at discussing some of those guardrails into looking at or proving the guidelines that are stated in any model:---

The all of this is tested on Iris dataset:-
The adjoining code and point can be seen/verified from any of the adjoining links 

## Table of Contents

- [1. Preprocessing & Data Leakage Rules](#1-preprocessing--data-leakage-rules)
  - [Scaling Sensitivity vs. Scale Invariance](#scaling-sensitivity-vs-scale-invariance)
  - [Data Leakage Inflation](#data-leakage-inflation)
- [2. Linear & Regularization Mechanics](#2-linear--regularization-mechanics)
  - [Sparsity vs. Shrinkage (Lasso vs. Ridge)](#sparsity-vs-shrinkage-lasso-vs-ridge)
  - [Polynomial Explosion & Overfitting](#polynomial-explosion--overfitting)
- [3. Decision Boundary & Kernel Geometry](#3-decision-boundary--kernel-geometry)
  - [Linear vs. Quadratic vs. Kernel Boundaries](#linear-vs-quadratic-vs-kernel-boundaries)
  - [Curse of Dimensionality in k-NN](#curse-of-dimensionality-in-k-nn)
- [4. Bias-Variance & Ensemble Dynamics](#4-bias-variance--ensemble-dynamics)
  - [Single Tree Overfitting vs. Bagging Variance Reduction](#single-tree-overfitting-vs-bagging-variance-reduction)
  - [AdaBoost Noise Sensitivity vs. Gradient Boosting](#adaboost-noise-sensitivity-vs-gradient-boosting)
  - [LightGBM Leaf-Wise Overfitting on Small Data](#lightgbm-leaf-wise-overfitting-on-small-data)
- [5. Clustering Shape & Density Assumptions](#5-clustering-shape--density-assumptions)
  - [Spherical vs. Arbitrary vs. Varying-Density Clusters](#spherical-vs-arbitrary-vs-varying-density-clusters)
- [6. Dimensionality Reduction Constraints](#6-dimensionality-reduction-constraints)
  - [Sparse Matrix Destruction (PCA vs. TruncatedSVD)](#sparse-matrix-destruction-pca-vs-truncatedsvd)
  - [Linear vs. Non-Linear Manifold Unfolding](#linear-vs-non-linear-manifold-unfolding)
- [7. Anomaly Detection Assumptions](#7-anomaly-detection-assumptions)
  - [Gaussian vs. Non-Gaussian Outlier Detection](#gaussian-vs-non-gaussian-outlier-detection)

---

## 1. Preprocessing & Data Leakage Rules

### Scaling Sensitivity vs. Scale Invariance
* **Case / Claim:** Distance, margin, gradient, and variance models (`k-NN`, `SVC`/`SVR`, `Ridge`/`Lasso`, `PCA`, `k-Means`, `DBSCAN`) fail or skew when features have different units, while tree ensembles (`RandomForest`, `XGBoost`, `LightGBM`) produce identical predictions with or without scaling.
* **Test:** Multiply one feature column by `1000` (e.g., on the California Housing or Breast Cancer dataset) and compare validation scores with and without `StandardScaler` across both model families.

  
* **Result:** On using StandardScaler() , SVM-RBF was the most efficient one , but after removing it , the distance based or margon based models collapse whereas , there are no sign degradation in tree ensembles , For [code reference](https://github.com/ADI-bot-png/Classic-ML/blob/main/benchmark/preprocessnddataleak/sscalerimp.py):
<p align="center">
  <img src="https://github.com/ADI-bot-png/Material-Support-to-Qhubb/blob/main/Screenshot%202026-12-16%20153012.png" width="48%">
  <img src="https://github.com/ADI-bot-png/Material-Support-to-Qhubb/blob/main/Screenshot%202026-12-16%20153101.png" width="48%">

</p>
  

### Data Leakage Inflation
* **Case / Claim:** Fitting `StandardScaler` or `PCA` before `train_test_split` leaks test-set statistics into training and artificially inflates cross-validation scores.
* **Test:** Compare cross-validation accuracy when scaling the full dataset prior to splitting versus wrapping `StandardScaler` inside a `sklearn.pipeline.Pipeline`.

* **Result:** Yes , by proof , Fitting `StandardScaler` or `PCA` before `train_test_split` leaks test-set statistics into training , it inflates the cross-validation and hence the whole accuracy , for [code reference](https://github.com/ADI-bot-png/Classic-ML/blob/main/benchmark/preprocessnddataleak/dataleak.py)
  
<p align="center">
  <img src="https://github.com/ADI-bot-png/Material-Support-to-Qhubb/blob/main/Screenshot%202026-12-16%20193155.png" width="70%">
  

</p>

---

## 2. Linear & Regularization Mechanics

### Sparsity vs. Shrinkage (Lasso vs. Ridge)
* **Case / Claim:** `Lasso` (L1) forces irrelevant feature coefficients to exact `0.0` (built-in feature selection), whereas `Ridge` (L2) shrinks all coefficients smoothly toward zero without eliminating them.
* **Test:** Generate synthetic regression data (`make_regression` with `n_features=50, n_informative=5`) and count how many weights equal `0` in `Lasso.coef_` versus `Ridge.coef_`.

* **Result:** Lasso shrinks coefficients to exact zero because its L1 penalty applies a constant force toward zero regardless of how small a coefficient gets, whereas Ridge's L2 penalty (β²) weakens as coefficients approach zero, causing them to shrink asymptotically without ever reaching it, and this is further proved
  here by having a synthetic data (regression) with 8 informative and rest non informative , and we see that lasso coefficients have only 8 informative non-zero coefs and ridge has all not equal to 0 , for [code reference](https://github.com/ADI-bot-png/Classic-ML/blob/main/benchmark/leakyndregularize/lassondridgecoef.py)
  
<p align="center">
  <img src="https://github.com/ADI-bot-png/Material-Support-to-Qhubb/blob/main/Screenshot%202026-12-17%20150633.png" width="60%">
  

</p>


### Polynomial Explosion & Overfitting
* **Case / Claim:** High-degree `PolynomialRegression` without regularization or scaling causes numerical instability and severe overfitting (near-zero train error, high test error).
* **Test:** Sweep `degree` from `1` to `10` on noisy sinusoidal data and compare train MSE versus validation MSE with and without `Ridge` regularization and `StandardScaler`.

* **Result:** High-degree polynomial terms ($x^{31}$) grow exponentially huge ($3^{31} \approx 6.17 \times 10^{14}$), creating severe numerical ill-conditioning and wild Runge's phenomenon oscillations between training points (`Val MSE = 3405.53`).
Adding `StandardScaler` normalizes every power term to unit variance so large exponents cannot numerically overwhelm the solver.
Pairing it with `Ridge` regularization shrinks high-degree coefficients toward zero, suppressing wild oscillations and keeping validation error low (`Val MSE = 0.0834`). for [code reference](https://github.com/ADI-bot-png/Classic-ML/blob/main/benchmark/leakyndregularize/polyfeatures.py)
  
<p align="center">
  <img src="https://github.com/ADI-bot-png/Material-Support-to-Qhubb/blob/main/Screenshot%202026-12-17%20180140.png" width="60%">
  

</p>


---

## 3. Decision Boundary & Kernel Geometry

### Linear vs. Quadratic vs. Kernel Boundaries
* **Case / Claim:** `LogisticRegression` and `LDA` only draw straight hyperplanes; `QDA` draws curved quadratic boundaries; `SVC(kernel='rbf')` handles non-convex interleaved shapes.
* **Test:** Benchmark `LogisticRegression`, `LDA`, `QDA`, and `SVC(kernel='rbf')` on `make_moons` and `make_circles` datasets and compare decision boundaries and accuracy.

* **Result:**  Linear models (`LogisticRegression` and `LDA`) draw straight hyperplanes, which underfit `make_moons` and fail completely on `make_circles` because one class encloses the other. `QDA` bends into a single quadratic curve that solves `make_circles` by encircling the inner ring, but still cannot bend twice into the S-shape needed for `make_moons`. `SVC(kernel='rbf')` successfully solves both datasets because its radial basis kernel wraps flexibly around non-convex, interleaved shapes, For [code reference](https://github.com/ADI-bot-png/Classic-ML/blob/main/benchmark/decboundnd/decisionboundaries.py):
<p align="center">
  <img src="https://github.com/ADI-bot-png/Material-Factory/blob/main/Screenshot%202026-12-18%20181000.png" width="70%">
  <img src="https://github.com/ADI-bot-png/Material-Factory/blob/main/Screenshot%202026-12-18%20181147.png" width="70%">

</p>
  

### Curse of Dimensionality in k-NN
* **Case / Claim:** `k-NN` accuracy degrades rapidly as noisy/irrelevant dimensions increase because Euclidean distances between neighbors become nearly uniform.
* **Test:** Take a 5-feature classification dataset, append 50 columns of pure Gaussian noise, and compare the accuracy drop of `k-NN` against `RandomForest` and `LogisticRegression(penalty='l1')`.

* **Result:**

* KNN Collapsed (96.25% → 62.5%): Suffers from the **curse of dimensionality**—Euclidean distance weighs all 55 columns equally, so the 50 random noise features drown out the 5 informative ones.
* Logistic Regression Stayed Strong (80.0% → 84.17%): Using `penalty="l1"` (Lasso) acts as automatic feature selection, shrinking the 50 noise weights to zero. (The slight accuracy bump is simply due to different unseeded `make_classification` and `train_test_split` runs).
* Random Forest Dropped Slightly (94.58% → 87.5%): Each tree split samples only $\sqrt{55} \approx 7$ random features, occasionally picking mostly noise columns and making weaker splits.
 For [code reference](https://github.com/ADI-bot-png/Classic-ML/blob/main/benchmark/decboundnd/curseofdimension.py):
<p align="center">
  <img src="https://github.com/ADI-bot-png/Material-Factory/blob/main/Screenshot%202026-12-18%20202632.png" width="70%">

</p>
---

## 4. Bias-Variance & Ensemble Dynamics

### Single Tree Overfitting vs. Bagging Variance Reduction
* **Case / Claim:** An unpruned `DecisionTree` has high variance across different training splits, whereas `RandomForest` and `ExtraTrees` stabilize variance as `n_estimators` increases.
* **Test:** Run 10-fold cross-validation and measure the **standard deviation** of accuracy across folds for an unpruned `DecisionTree` versus `RandomForest`.

### AdaBoost Noise Sensitivity vs. Gradient Boosting
* **Case / Claim:** `AdaBoost` degrades sharply when training labels contain noise or outliers because it keeps increasing sample weights on misclassified points.
* **Test:** Flip 10% of training labels randomly and compare the score drop of `AdaBoost` against `RandomForest` and `HistGradientBoosting` / `XGBoost`.

### LightGBM Leaf-Wise Overfitting on Small Data
* **Case / Claim:** `LightGBM`'s leaf-wise tree growth overfits small datasets unless `num_leaves` and `min_child_samples` are constrained.
* **Test:** Train `LightGBM` on a small dataset (<500 rows) with default `num_leaves=31` versus constrained `num_leaves=7, min_child_samples=20` and compare train vs. validation gap.

---

## 5. Clustering Shape & Density Assumptions

### Spherical vs. Arbitrary vs. Varying-Density Clusters
* **Case / Claim:** `k-Means` fails on non-convex shapes (concentric rings/moons); `DBSCAN` solves arbitrary shapes but struggles when clusters have vastly different densities; `HDBSCAN` handles varying densities.
* **Test:** Run `k-Means`, `DBSCAN`, `HDBSCAN`, and `SpectralClustering` on `make_circles` and a synthetic multi-density blob dataset, scoring cluster recovery with `adjusted_rand_score`.

---

## 6. Dimensionality Reduction Constraints

### Sparse Matrix Destruction (PCA vs. TruncatedSVD)
* **Case / Claim:** Standard `PCA` centers data ($X - \mu$), turning a memory-efficient sparse TF-IDF matrix into a dense matrix, whereas `TruncatedSVD` preserves sparsity.
* **Test:** Apply `PCA` versus `TruncatedSVD` on a `scipy.sparse` TF-IDF text matrix and measure peak RAM usage and execution time.

### Linear vs. Non-Linear Manifold Unfolding
* **Case / Claim:** `PCA` flattens curved 3D manifolds (like a Swiss Roll) by projecting shadows, whereas `UMAP` or `Isomap` unrolls the manifold cleanly.
* **Test:** Project `sklearn.datasets.make_swiss_roll` into 2D using `PCA` versus `Isomap` / `UMAP` and check whether the continuous manifold color gradient stays separated.

---

## 7. Anomaly Detection Assumptions

### Gaussian vs. Non-Gaussian Outlier Detection
* **Case / Claim:** `EllipticEnvelope` works well only when normal data is unimodal Gaussian, whereas `IsolationForest` and `LOF` detect outliers in multimodal or non-Gaussian distributions.
* **Test:** Inject 5% synthetic outliers into a multi-cluster dataset and compare F1-scores across `EllipticEnvelope`, `IsolationForest`, and `LocalOutlierFactor`.
