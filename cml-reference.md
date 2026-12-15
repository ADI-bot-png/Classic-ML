# Classical Machine Learning Models Reference

## Table of Contents

- [1. Linear & Generalized Linear Models](#1-linear--generalized-linear-models)
- [2. Instance-Based & Kernel Methods](#2-instance-based--kernel-methods)
- [3. Tree-Based & Ensemble Models](#3-tree-based--ensemble-models)
- [4. Bayesian & Discriminant Analysis Models](#4-bayesian--discriminant-analysis-models)
- [5. Unsupervised Learning: Clustering](#5-unsupervised-learning-clustering)
- [6. Unsupervised Learning: Dimensionality Reduction & Manifold Learning](#6-unsupervised-learning-dimensionality-reduction--manifold-learning)
- [7. Anomaly & Outlier Detection](#7-anomaly--outlier-detection)
- [8. Association Rules & Classical Time-Series](#8-association-rules--classical-time-series)
- [9. Quick Implementation Rules](#9-quick-implementation-rules)

---

## 1. Linear & Generalized Linear Models

### Linear Regression (OLS)
* **Task:** Regression
* **Core Mechanism:** Predicts continuous values using $\hat{y} = w^T x + b$ by minimizing Mean Squared Error (MSE): $\sum (y_i - \hat{y}_i)^2$.
* **Key Hyperparameters:** `fit_intercept`
* **Preprocessing & Notes:** Feature scaling is optional for exact OLS (required if using gradient descent). Sensitive to outliers and multicollinearity.

### Polynomial Regression
* **Task:** Regression
* **Core Mechanism:** Expands input features to polynomial degrees ($x, x^2, \dots, x^d$) and applies Linear Regression to fit non-linear curves.
* **Key Hyperparameters:** `degree`, `interaction_only`
* **Preprocessing & Notes:** **Mandatory scaling** to prevent higher-degree terms from exploding numerically. High degrees overfit quickly.

### Ridge Regression (L2 Regularization)
* **Task:** Regression
* **Core Mechanism:** Minimizes $\text{MSE} + \alpha \sum w_j^2$, shrinking feature weights smoothly toward zero without eliminating them.
* **Key Hyperparameters:** `alpha` (regularization strength)
* **Preprocessing & Notes:** **Mandatory scaling**. Ideal when features are heavily correlated (multicollinearity).

### Lasso Regression (L1 Regularization)
* **Task:** Regression
* **Core Mechanism:** Minimizes $\text{MSE} + \alpha \sum |w_j|$, forcing irrelevant feature weights to exact zero.
* **Key Hyperparameters:** `alpha`, `max_iter`
* **Preprocessing & Notes:** **Mandatory scaling**. Acts as automatic feature selection for sparse models.

### Elastic Net
* **Task:** Regression
* **Core Mechanism:** Combines L1 and L2 penalties: $\text{MSE} + \alpha \rho \sum |w_j| + \frac{\alpha(1-\rho)}{2} \sum w_j^2$.
* **Key Hyperparameters:** `alpha`, `l1_ratio` ($\rho$)
* **Preprocessing & Notes:** **Mandatory scaling**. Balances Lasso's feature selection with Ridge's stability on correlated features.

### Logistic Regression
* **Task:** Classification
* **Core Mechanism:** Passes a linear combination through a sigmoid (binary) or softmax (multiclass) function to output class probabilities; minimizes Log-Loss (Cross-Entropy).
* **Key Hyperparameters:** `C` (inverse regularization strength), `penalty` (`l1`, `l2`, `elasticnet`), `solver`, `class_weight`
* **Preprocessing & Notes:** **Mandatory scaling**. Strong, fast baseline for linear decision boundaries.

### Generalized Linear Models (GLM)
* **Task:** Regression (Counts, Skewed Data)
* **Core Mechanism:** Connects a linear predictor to exponential family distributions via a link function (e.g., Poisson for counts, Gamma/Tweedie for positive skewed targets).
* **Key Hyperparameters:** `alpha`, `link`, `power` (for Tweedie)
* **Preprocessing & Notes:** **Mandatory scaling**. Use when target residuals are not normally distributed.

### SGD Regressor / Classifier
* **Task:** Classification & Regression
* **Core Mechanism:** Trains linear models (Linear, Logistic, Linear SVM) iteratively using Stochastic Gradient Descent.
* **Key Hyperparameters:** `loss` (`hinge`, `log_loss`, `squared_error`), `penalty`, `alpha`, `learning_rate`
* **Preprocessing & Notes:** **Mandatory scaling**. Built for massive datasets that do not fit easily in memory.

---

## 2. Instance-Based & Kernel Methods

### k-Nearest Neighbors (k-NN)
* **Task:** Classification & Regression
* **Core Mechanism:** Stores training data and predicts based on the majority vote (classification) or average (regression) of the $k$ closest points.
* **Key Hyperparameters:** `n_neighbors` ($k$), `weights` (`uniform`, `distance`), `metric` (`euclidean`, `manhattan`, `minkowski`)
* **Preprocessing & Notes:** **Mandatory scaling**. Slow at inference on large datasets and degrades in high dimensions (curse of dimensionality).

### Support Vector Classifier (SVC)
* **Task:** Classification
* **Core Mechanism:** Finds the hyperplane that maximizes the margin between classes; uses the kernel trick to project non-linear data into higher dimensions.
* **Key Hyperparameters:** `C` (margin hardness), `kernel` (`linear`, `rbf`, `poly`, `sigmoid`), `gamma`
* **Preprocessing & Notes:** **Mandatory scaling**. Effective in high-dimensional spaces, though training slows down significantly above ~50k rows.

### Support Vector Regressor (SVR)
* **Task:** Regression
* **Core Mechanism:** Fits an $\epsilon$-insensitive tube around the data, ignoring errors inside the tube and penalizing points outside it.
* **Key Hyperparameters:** `C`, `epsilon`, `kernel`, `gamma`
* **Preprocessing & Notes:** **Mandatory scaling**. Robust to small errors within the $\epsilon$ margin.

### Kernel Ridge Regression
* **Task:** Regression
* **Core Mechanism:** Combines Ridge Regression (L2) with the kernel trick, solved in closed form rather than via support vectors.
* **Key Hyperparameters:** `alpha`, `kernel`, `gamma`
* **Preprocessing & Notes:** **Mandatory scaling**. Faster than SVR on medium datasets, but produces a dense (non-sparse) model.

### Gaussian Processes (GPR / GPC)
* **Task:** Classification & Regression
* **Core Mechanism:** Non-parametric Bayesian model that defines a distribution over functions using covariance kernels.
* **Key Hyperparameters:** `kernel` (`RBF`, `Matern`, `RationalQuadratic`), `alpha` (noise level)
* **Preprocessing & Notes:** **Mandatory scaling**. Outputs calibrated uncertainty intervals alongside predictions, but scales poorly ($O(n^3)$) on large datasets.

---

## 3. Tree-Based & Ensemble Models

### Decision Tree (CART)
* **Task:** Classification & Regression
* **Core Mechanism:** Recursively partitions feature space using binary axis-aligned splits to minimize Gini impurity/Entropy (classification) or MSE/MAE (regression).
* **Key Hyperparameters:** `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `ccp_alpha` (cost-complexity pruning)
* **Preprocessing & Notes:** **No scaling required**. Easy to interpret, but high variance and prone to overfitting without depth limits or pruning.

### Random Forest
* **Task:** Classification & Regression
* **Core Mechanism:** **Bagging** ensemble that trains independent trees in parallel on bootstrapped sample subsets and random feature subsets, then averages/votes.
* **Key Hyperparameters:** `n_estimators`, `max_depth`, `max_features`, `min_samples_leaf`, `bootstrap`
* **Preprocessing & Notes:** **No scaling required**. Reduces variance dramatically; reliable out-of-the-box tabular model.

### Extra Trees (Extremely Randomized Trees)
* **Task:** Classification & Regression
* **Core Mechanism:** Similar to Random Forest, but selects split thresholds completely at random for each candidate feature rather than searching for the optimal threshold.
* **Key Hyperparameters:** `n_estimators`, `max_depth`, `max_features`, `min_samples_leaf`
* **Preprocessing & Notes:** **No scaling required**. Faster to train than Random Forest and often lowers variance slightly more.

### AdaBoost
* **Task:** Classification & Regression
* **Core Mechanism:** **Boosting** ensemble that trains weak learners (typically 1-level decision stumps) sequentially, increasing sample weights on previously misclassified points.
* **Key Hyperparameters:** `n_estimators`, `learning_rate`, `estimator`
* **Preprocessing & Notes:** **No scaling required**. Sensitive to noisy labels and extreme outliers.

### Gradient Boosting Machine (GBM)
* **Task:** Classification & Regression
* **Core Mechanism:** **Boosting** ensemble that builds trees sequentially, fitting each new tree to the negative gradient (residual errors) of the loss function.
* **Key Hyperparameters:** `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `min_samples_leaf`
* **Preprocessing & Notes:** **No scaling required**. High predictive accuracy, though slower to train than modern histogram-based implementations.

### XGBoost
* **Task:** Classification & Regression
* **Core Mechanism:** Regularized gradient boosting using second-order gradients (gradients + Hessians) with built-in L1/L2 leaf weight penalties and native missing-value handling.
* **Key Hyperparameters:** `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `colsample_bytree`, `reg_alpha` (L1), `reg_lambda` (L2)
* **Preprocessing & Notes:** **No scaling required**. Handles missing values natively; industry standard for structured tabular data.

### LightGBM
* **Task:** Classification & Regression
* **Core Mechanism:** Bins continuous features into histograms and grows trees leaf-wise (best-first) rather than level-wise.
* **Key Hyperparameters:** `num_leaves`, `learning_rate`, `n_estimators`, `min_child_samples`, `feature_fraction`, `bagging_fraction`
* **Preprocessing & Notes:** **No scaling required**. Extremely fast and memory-efficient on large datasets; tune `num_leaves` and `min_child_samples` to prevent overfitting on small data.

### CatBoost
* **Task:** Classification & Regression
* **Core Mechanism:** Builds symmetric (oblivious) trees where every node at the same depth uses the exact same feature and split threshold, paired with ordered target statistics for categories.
* **Key Hyperparameters:** `iterations`, `learning_rate`, `depth`, `l2_leaf_reg`, `cat_features`
* **Preprocessing & Notes:** **No scaling required**. Best out-of-the-box performance on datasets with many categorical variables.

### Voting & Stacking Ensembles
* **Task:** Classification & Regression
* **Core Mechanism:** Combines predictions from diverse model families (e.g., XGBoost + Ridge + MLP) via hard/soft voting (Voting) or by training a meta-learner on out-of-fold predictions (Stacking).
* **Key Hyperparameters:** `estimators`, `final_estimator` (Stacking), `voting` (`hard`, `soft`), `cv`
* **Preprocessing & Notes:** Apply scaling inside pipelines for whichever base models require it.

---

## 4. Bayesian & Discriminant Analysis Models

### Gaussian Naive Bayes
* **Task:** Classification
* **Core Mechanism:** Applies Bayes' theorem assuming features are conditionally independent and follow a Gaussian distribution within each class.
* **Key Hyperparameters:** `var_smoothing`
* **Preprocessing & Notes:** Scaling is optional. Very fast baseline for continuous features.

### Multinomial Naive Bayes
* **Task:** Classification
* **Core Mechanism:** Models discrete feature counts or frequencies across classes.
* **Key Hyperparameters:** `alpha` (Laplace/Lidstone smoothing)
* **Preprocessing & Notes:** Requires non-negative count or TF-IDF features; standard baseline for text classification.

### Bernoulli & Categorical Naive Bayes
* **Task:** Classification
* **Core Mechanism:** Models binary presence/absence (`Bernoulli`) or discrete integer-encoded categories (`Categorical`).
* **Key Hyperparameters:** `alpha`, `binarize` (Bernoulli)
* **Preprocessing & Notes:** Use when features represent binary flags or discrete categories.

### Linear Discriminant Analysis (LDA)
* **Task:** Classification & Supervised Dimensionality Reduction
* **Core Mechanism:** Assumes class data follows Gaussian distributions with a **shared covariance matrix**, producing linear decision boundaries and projecting data to maximize class separation.
* **Key Hyperparameters:** `solver` (`svd`, `lsqr`, `eigen`), `shrinkage`, `n_components`
* **Preprocessing & Notes:** Scaling recommended. Maximum projected dimensions = $\min(\text{n\_features}, \text{n\_classes} - 1)$.

### Quadratic Discriminant Analysis (QDA)
* **Task:** Classification
* **Core Mechanism:** Assumes each class has its own **separate covariance matrix**, producing curved (quadratic) decision boundaries.
* **Key Hyperparameters:** `reg_param`
* **Preprocessing & Notes:** Scaling recommended. Requires enough training samples per class to estimate separate covariance matrices reliably.

---

## 5. Unsupervised Learning: Clustering

### k-Means / MiniBatch k-Means
* **Task:** Clustering
* **Core Mechanism:** Partitions data into $k$ spherical clusters by iteratively assigning points to the nearest centroid and updating centroid positions to minimize inertia (within-cluster sum of squares).
* **Key Hyperparameters:** `n_clusters` ($k$), `init` (`k-means++`), `n_init`, `batch_size` (MiniBatch)
* **Preprocessing & Notes:** **Mandatory scaling**. Assumes spherical, similarly sized clusters; requires specifying $k$ upfront.

### Hierarchical (Agglomerative) Clustering
* **Task:** Clustering
* **Core Mechanism:** Builds a nested hierarchy (dendrogram) bottom-up by repeatedly merging the closest pairs of clusters according to a linkage criterion.
* **Key Hyperparameters:** `n_clusters` or `distance_threshold`, `linkage` (`ward`, `complete`, `average`, `single`), `metric`
* **Preprocessing & Notes:** **Mandatory scaling**. `ward` linkage minimizes variance and works well for compact clusters, while `single` linkage can find elongated shapes.

### DBSCAN
* **Task:** Clustering & Noise Filtering
* **Core Mechanism:** Groups densely packed points that have at least `min_samples` neighbors within radius $\epsilon$, labeling low-density points as noise (`-1`).
* **Key Hyperparameters:** `eps` ($\epsilon$), `min_samples`, `metric`
* **Preprocessing & Notes:** **Mandatory scaling**. Finds arbitrary non-convex shapes and does not require $k$, but struggles when clusters have vastly different densities.

### HDBSCAN
* **Task:** Clustering & Noise Filtering
* **Core Mechanism:** Hierarchical extension of DBSCAN that converts density reachability into a tree and extracts the most persistent clusters across varying density levels.
* **Key Hyperparameters:** `min_cluster_size`, `min_samples`, `cluster_selection_epsilon`
* **Preprocessing & Notes:** **Mandatory scaling**. Handles clusters of varying densities much better than standard DBSCAN.

### Gaussian Mixture Models (GMM)
* **Task:** Soft (Probabilistic) Clustering
* **Core Mechanism:** Models data as a mixture of $k$ overlapping Gaussian distributions trained via Expectation-Maximization (EM), assigning soft membership probabilities to each point.
* **Key Hyperparameters:** `n_components` ($k$), `covariance_type` (`full`, `tied`, `diag`, `spherical`)
* **Preprocessing & Notes:** **Mandatory scaling**. Captures elliptical clusters unlike k-Means.

### Mean Shift
* **Task:** Clustering
* **Core Mechanism:** Slides kernel density windows iteratively toward local peaks (modes) of data density.
* **Key Hyperparameters:** `bandwidth`, `bin_seeding`
* **Preprocessing & Notes:** **Mandatory scaling**. Automatically determines the number of clusters, though slow on large datasets.

### OPTICS
* **Task:** Clustering
* **Core Mechanism:** Orders data points by reachability distance to uncover density-based cluster structures across multiple scales.
* **Key Hyperparameters:** `min_samples`, `max_eps`, `xi`
* **Preprocessing & Notes:** **Mandatory scaling**. Similar to HDBSCAN in overcoming DBSCAN's fixed-density limitation.

### Spectral Clustering
* **Task:** Graph / Non-Convex Clustering
* **Core Mechanism:** Builds a sample similarity matrix, computes the top eigenvectors of the normalized graph Laplacian, and runs k-Means on the low-dimensional embedding.
* **Key Hyperparameters:** `n_clusters`, `affinity` (`rbf`, `nearest_neighbors`), `gamma`
* **Preprocessing & Notes:** **Mandatory scaling**. Excels on non-convex shapes (like concentric circles) and graph data, but scales poorly to very large sample counts.

---

## 6. Unsupervised Learning: Dimensionality Reduction & Manifold Learning

### Principal Component Analysis (PCA)
* **Task:** Linear Dimensionality Reduction
* **Core Mechanism:** Centers data and projects it onto orthogonal axes (eigenvectors / right singular vectors via SVD) that capture maximum variance.
* **Key Hyperparameters:** `n_components` (integer or explained variance threshold like `0.95`)
* **Preprocessing & Notes:** **Mandatory scaling** (`StandardScaler`) so high-magnitude features do not dominate variance.

### Truncated SVD
* **Task:** Linear Dimensionality Reduction
* **Core Mechanism:** Computes $X \approx U_k \Sigma_k V_k^T$ directly without centering the data first.
* **Key Hyperparameters:** `n_components`, `algorithm` (`randomized`, `arpack`)
* **Preprocessing & Notes:** Essential for sparse matrices (such as TF-IDF text matrices, where centering would destroy sparsity; known as LSA in NLP).

### Incremental PCA
* **Task:** Out-of-Core Linear Dimensionality Reduction
* **Core Mechanism:** Computes PCA sequentially in mini-batches rather than loading the entire dataset into RAM at once.
* **Key Hyperparameters:** `n_components`, `batch_size`
* **Preprocessing & Notes:** **Mandatory scaling**. Use for large datasets that exceed memory limits.

### Kernel PCA
* **Task:** Non-Linear Dimensionality Reduction
* **Core Mechanism:** Maps data into a higher-dimensional reproducing kernel Hilbert space before performing linear PCA.
* **Key Hyperparameters:** `n_components`, `kernel` (`rbf`, `poly`, `cosine`), `gamma`
* **Preprocessing & Notes:** **Mandatory scaling**. Unfolds curved non-linear manifolds, though harder to invert back to original feature space.

### Independent Component Analysis (ICA)
* **Task:** Blind Source Separation
* **Core Mechanism:** Decomposes multivariate signals into statistically independent, non-Gaussian additive subcomponents (maximizing non-Gaussianity).
* **Key Hyperparameters:** `n_components`, `algorithm` (`parallel`, `deflation`), `fun`
* **Preprocessing & Notes:** Centering and whitening are handled internally; standard tool for separating mixed audio or EEG signals.

### Non-Negative Matrix Factorization (NMF)
* **Task:** Parts-Based Matrix Factorization
* **Core Mechanism:** Factorizes a non-negative matrix $V \approx W H$ subject to $W \ge 0, H \ge 0$, producing purely additive parts-based representations.
* **Key Hyperparameters:** `n_components`, `init`, `l1_ratio`, `beta_loss`
* **Preprocessing & Notes:** **All input values must be $\ge 0$**. Widely used in topic modeling and recommender systems.

### t-SNE
* **Task:** Non-Linear Visualization (2D / 3D)
* **Core Mechanism:** Converts pairwise Euclidean distances into conditional probabilities and minimizes KL divergence between high-D and low-D embeddings using a Student-t distribution.
* **Key Hyperparameters:** `n_components` (2 or 3), `perplexity` (typically 5–50), `learning_rate`
* **Preprocessing & Notes:** **Mandatory scaling**. Strictly for visualization—does not preserve global distances or support `.transform()` on new test points.

### UMAP
* **Task:** Non-Linear Visualization & Embedding
* **Core Mechanism:** Constructs a fuzzy topological representation (k-neighbor graph) in high dimensions and optimizes a low-dimensional graph to match it via cross-entropy.
* **Key Hyperparameters:** `n_neighbors`, `min_dist`, `n_components`, `metric`
* **Preprocessing & Notes:** **Mandatory scaling**. Faster than t-SNE, preserves more global structure, and can transform unseen test data.

### Isomap & Locally Linear Embedding (LLE)
* **Task:** Manifold Learning
* **Core Mechanism:** Unfolds curved manifolds by preserving shortest-path geodesic distances along a k-NN graph (`Isomap`) or reconstructing each point as a linear combination of its local neighbors (`LLE`).
* **Key Hyperparameters:** `n_neighbors`, `n_components`
* **Preprocessing & Notes:** **Mandatory scaling**. Sensitive to `n_neighbors` and noise/short-circuits in sparse manifolds.

---

## 7. Anomaly & Outlier Detection

### Isolation Forest
* **Task:** Unsupervised Anomaly Detection
* **Core Mechanism:** Builds random decision trees by picking random features and split values; anomalies require significantly fewer splits (shorter average path length) to isolate.
* **Key Hyperparameters:** `n_estimators`, `contamination`, `max_samples`
* **Preprocessing & Notes:** **No scaling required**. Fast and scales well to high-dimensional tabular data.

### One-Class SVM
* **Task:** Novelty / Outlier Detection
* **Core Mechanism:** Learns a tight decision boundary around normal training observations in kernel space, flagging points outside as anomalies.
* **Key Hyperparameters:** `nu` (upper bound on outlier fraction), `kernel` (`rbf`), `gamma`
* **Preprocessing & Notes:** **Mandatory scaling**. Best suited for novelty detection when the training set contains clean normal data.

### Local Outlier Factor (LOF)
* **Task:** Density-Based Anomaly Detection
* **Core Mechanism:** Compares the local reachability density of a point to the local densities of its $k$ nearest neighbors; points in sparser regions get high outlier scores.
* **Key Hyperparameters:** `n_neighbors`, `contamination`, `novelty` (`True` to predict on unseen data)
* **Preprocessing & Notes:** **Mandatory scaling**. Excels when normal clusters have varying densities.

### Elliptic Envelope
* **Task:** Parametric Outlier Detection
* **Core Mechanism:** Fits a robust covariance ellipse (Minimum Covariance Determinant) to the central bulk of the data using Mahalanobis distance.
* **Key Hyperparameters:** `contamination`, `support_fraction`
* **Preprocessing & Notes:** Assumes data follows a unimodal Gaussian distribution; works best in low dimensions.

---

## 8. Association Rules & Classical Time-Series

### Apriori & FP-Growth
* **Task:** Association Rule Mining (Market Basket Analysis)
* **Core Mechanism:** Discovers frequent itemsets and `If -> Then` rules evaluated by **Support**, **Confidence**, and **Lift**. `FP-Growth` compresses transactions into an FP-tree to avoid candidate generation bottlenecks.
* **Key Hyperparameters:** `min_support`, `min_threshold` (for confidence or lift)
* **Preprocessing & Notes:** Requires one-hot encoded boolean transaction matrices. Prefer `FP-Growth` over `Apriori` on large datasets.

### ARIMA / SARIMA
* **Task:** Univariate Time-Series Forecasting
* **Core Mechanism:** Combines Autoregression ($\text{AR}(p)$), differencing for stationarity ($\text{I}(d)$), and Moving Average of past errors ($\text{MA}(q)$), plus seasonal terms in SARIMA.
* **Key Hyperparameters:** `(p, d, q)` and seasonal `(P, D, Q, s)`
* **Preprocessing & Notes:** Series must be made stationary (via differencing $d$) before fitting AR/MA terms.

### Exponential Smoothing (Holt-Winters)
* **Task:** Univariate Time-Series Forecasting
* **Core Mechanism:** Forecasts future values using exponentially decaying weighted averages across three components: level, trend, and seasonality.
* **Key Hyperparameters:** `trend` (`add`, `mul`), `seasonal` (`add`, `mul`), `seasonal_periods`
* **Preprocessing & Notes:** Strong, lightweight baseline for time series with clear trend and seasonal cycles.

---

## 9. Quick Implementation Rules

### Prevent Data Leakage
* Always split data (`train_test_split` or `KFold` / `StratifiedKFold`) **before** fitting scalers, imputers, encoders, or dimensionality reduction (`PCA`). Wrap steps inside a `Pipeline`.

### Scaling Check
* **Must Scale (`StandardScaler` or `RobustScaler`):** Linear/Logistic/Ridge/Lasso/ElasticNet, SGD, SVM, k-NN, Kernel Ridge, Gaussian Processes, PCA/Kernel PCA/UMAP/t-SNE, k-Means, DBSCAN/HDBSCAN, GMM, Spectral, One-Class SVM, LOF.
* **No Scaling Needed:** Decision Trees, Random Forest, Extra Trees, AdaBoost, GBM, XGBoost, LightGBM, CatBoost, Isolation Forest, Naive Bayes.

### Baseline Workflow
1. Start with a fast linear/probabilistic baseline (`LogisticRegression` or `Ridge`).
2. Compare against a tree ensemble (`RandomForest` or `LightGBM` / `XGBoost`).
3. Use cross-validation (`StratifiedKFold` for classification, `KFold` for regression) before tuning hyperparameters.
