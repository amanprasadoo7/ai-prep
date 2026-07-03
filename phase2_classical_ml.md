# Phase 2 — Classical ML

> **Scope:** the core supervised-learning toolkit — linear models, decision trees, bagging/boosting ensembles (Random Forest, XGBoost/LightGBM/CatBoost), plus the theory that makes them work (bias–variance, regularization), the evaluation metrics that actually matter per problem type, cross-validation done right, class imbalance, clustering, and the interview-critical judgment of *when classical ML beats deep learning*.
>
> **Why this phase is the interview center of gravity:** For tabular data — which is most real-world business ML — gradient-boosted trees are still the default winners, and interviewers know it. The signal they're testing here isn't "can you call `.fit()`"; it's whether you can *choose* a model and metric for a problem, *diagnose* over/underfitting, and *justify trade-offs*. That judgment is what this doc drills.
>
> **Prereq:** Phase 1's leakage discipline. Every CV loop and resampling step below assumes preprocessing is fit inside the fold on train only. If that isn't reflexive yet, re-read Phase 1 §6–7 first.
>
> **How to use:** read a section → do its drills → answer its Q&A aloud → move on. The cheatsheet is for revision, not first learning.

---

## Table of Contents
1. [The learning problem & bias–variance](#1-the-learning-problem--biasvariance)
2. [Cross-validation done right](#2-cross-validation-done-right)
3. [Linear models](#3-linear-models)
4. [Evaluation metrics that actually matter](#4-evaluation-metrics-that-actually-matter)
5. [Decision trees](#5-decision-trees)
6. [Ensembles: bagging & boosting](#6-ensembles-bagging--boosting)
7. [Hyperparameter tuning](#7-hyperparameter-tuning)
8. [Class imbalance](#8-class-imbalance)
9. [Clustering (unsupervised)](#9-clustering-unsupervised)
10. ["Why not just deep learning?"](#10-why-not-just-deep-learning)
11. [The Phase 2 project (Kaggle-style)](#11-the-phase-2-project-kaggle-style)
12. [Consolidated interview Q&A](#12-consolidated-interview-qa)
13. [Drills](#13-drills)
14. [One-page cheatsheet](#14-one-page-cheatsheet)

---

## 1. The learning problem & bias–variance

### 1.1 The setup
Supervised learning: given data `(X, y)`, learn a function `f: X → y` that **generalizes** to unseen data. The enemy is never training error — it's the gap between training and *test* performance. Everything in this phase is a lever on that gap.

### 1.2 Bias–variance decomposition (know this cold)
Expected test error of a model decomposes into three parts:

**Total error = Bias² + Variance + Irreducible error**

- **Bias** — error from wrong assumptions; the model is too simple to capture the true pattern. High bias → **underfitting** (bad on train *and* test).
- **Variance** — sensitivity to the specific training sample; the model memorizes noise. High variance → **overfitting** (great on train, poor on test).
- **Irreducible error** — noise inherent in the data; no model can beat it.

The **trade-off:** making a model more flexible lowers bias but raises variance, and vice versa. The sweet spot minimizes their sum.

```
       error
         │   \                         /
         │    \  variance ───►        /
         │     \                     /   ◄─── bias
   test  │      \___             ___/
   error │          \___     ___/
         │              \___/  ◄── optimal complexity
         └──────────────────────────────► model complexity
```

### 1.3 Diagnosing over/underfitting
| Symptom | Train error | Val error | Diagnosis | Fixes |
|---|---|---|---|---|
| Underfit | high | high | high bias | more features, more complex model, less regularization, train longer |
| Overfit | low | high | high variance | more data, regularization, simpler model, feature selection, early stopping, bagging |
| Good fit | low | ~= train | balanced | ship it |

**Learning curves** (train/val error vs training-set size) are the classic diagnostic: a large persistent train–val gap = variance problem (more data helps); both curves plateau high and close together = bias problem (more data won't help; you need a better model).

### 1.4 Regularization (the main variance lever)
Add a penalty on model complexity to the loss so the optimizer prefers simpler solutions:
- **L2 (Ridge):** penalizes the sum of squared weights → shrinks coefficients smoothly toward (but not to) zero. Handles collinearity well.
- **L1 (Lasso):** penalizes sum of absolute weights → drives some coefficients exactly to zero → **built-in feature selection** / sparsity.
- **Elastic Net:** a mix of L1 and L2 — sparsity plus stability under correlated features.
- For trees: `max_depth`, `min_samples_leaf`, `min_child_weight`, subsampling, and (in boosting) learning rate + early stopping all act as regularization.

The strength is a hyperparameter (`alpha`/`lambda`/`C`): too strong → underfit, too weak → overfit. It's tuned via CV.

---

## 2. Cross-validation done right

### 2.1 Why CV
A single train/val split gives a noisy estimate that depends on which rows landed where. **k-fold CV** splits the data into k folds, trains on k−1 and validates on the held-out fold, rotating k times, then averages. You get a more stable estimate *and* a variance estimate (the spread across folds) for free.

Typical `k` = 5 or 10. More folds → lower bias in the estimate, higher compute, more variance per fold (smaller val sets).

### 2.2 The right CV for the data
- **Stratified k-fold** — preserves class proportions in every fold. **Default for classification**, essential under imbalance.
- **Group k-fold** — keeps all rows of an entity (user, patient) in the same fold. Use when rows aren't independent, or the model "memorizes" the entity and validation is optimistic.
- **TimeSeriesSplit** — trains on past, validates on future, expanding the window. **Mandatory for temporal data**; random k-fold leaks the future into training.

### 2.3 The CV leakage trap (Phase 1 callback, now sharper)
**All preprocessing that learns parameters must happen *inside* each CV fold, on that fold's training portion only.** If you scale/impute/target-encode/select-features/SMOTE on the full dataset before CV, every fold's "validation" set has already influenced training → optimistic, dishonest scores. The mechanical fix is the sklearn `Pipeline`: pass the whole pipeline (preprocessing + model) to `cross_val_score`/`GridSearchCV`, and it refits preprocessing per fold automatically.

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(full_pipeline, X, y, cv=cv, scoring='roc_auc')
scores.mean(), scores.std()   # report BOTH — the std tells you stability
```

### 2.4 Nested CV (for honest tuning)
When you tune hyperparameters *and* want an unbiased performance estimate, use **nested CV**: an **outer** loop estimates generalization, an **inner** loop selects hyperparameters within each outer-train fold. Tuning and evaluating on the same CV inflates your score (you're implicitly fitting to the val folds). Nested CV is the correct, if expensive, answer — mention it when an interviewer probes "how do you know your tuned score is honest?"

---

## 3. Linear models

### 3.1 Linear regression (OLS)
Predicts `ŷ = w·x + b`, fitting weights to minimize squared error. Fast, interpretable (each weight = effect per unit feature), a strong baseline. Classic assumptions (matter most for statistical inference, less for pure prediction): linearity, independent errors, homoscedasticity (constant error variance), roughly normal residuals, and low multicollinearity. Sensitive to outliers (squared loss) and to feature scale when regularized.

### 3.2 Regularized linear regression
- **Ridge (L2):** stabilizes under collinearity, shrinks coefficients. Good default when you have many correlated features.
- **Lasso (L1):** zeros out weak features → automatic selection and a sparse, interpretable model. Struggles when features are highly correlated (arbitrarily picks one).
- **Elastic Net:** best of both — use when you have many correlated features and want some sparsity.
- Always scale features before regularized linear models (the penalty is scale-sensitive).

### 3.3 Logistic regression (classification)
Despite the name, it's a **classifier**. It models the **log-odds** of the positive class as a linear function of features and squashes through the **sigmoid** to output a probability in [0, 1]. The decision boundary is linear. Trained by minimizing **log-loss** (cross-entropy). Properties: outputs calibrated-ish probabilities, highly interpretable (coefficients = change in log-odds), a superb baseline, and it scales to huge sparse feature spaces (text). Regularized by the `C` parameter (inverse strength — smaller `C` = stronger regularization).

### 3.4 When linear models shine
High-dimensional sparse data (text/NLP bag-of-words), when interpretability/coefficients are required, when you need calibrated probabilities cheaply, as the mandatory baseline before anything fancier, and when the true relationship really is ~linear. They *lose* to trees when relationships are nonlinear with complex interactions on tabular data.

---

## 4. Evaluation metrics that actually matter

> **The most-tested judgment in the whole phase.** The wrong metric makes a bad model look good. Always tie the metric to the *cost of being wrong* in the specific problem.

### 4.1 Regression metrics
| Metric | Formula idea | Use when | Watch out |
|---|---|---|---|
| **MAE** | mean of |error| | you want robustness + interpretable units | ignores error magnitude structure |
| **MSE / RMSE** | mean of error² (RMSE = √) | large errors are disproportionately costly | outlier-sensitive |
| **R²** | 1 − SS_res/SS_tot | variance explained, unit-free comparison | can be negative; misleading with nonlinearity |
| **MAPE** | mean of |error|/|y| | need a percentage / scale-free | explodes near y≈0, asymmetric |

Intuition: **MAE** treats a 10-unit error as 10× a 1-unit error; **RMSE** treats it as 100×. Pick based on whether big misses hurt disproportionately. R² is great for *comparing* models on the same target but is not an error in real units.

### 4.2 Classification metrics — start with the confusion matrix
```
                 Predicted +      Predicted −
Actual +           TP               FN
Actual −           FP               TN
```
- **Accuracy** = (TP+TN)/all. **Misleading under imbalance** — 99% "accuracy" is trivial if 99% of rows are negative.
- **Precision** = TP/(TP+FP) — "of what I flagged positive, how much was right?" Optimize when **false positives are costly** (spam filter marking real mail as spam).
- **Recall (sensitivity)** = TP/(TP+FN) — "of all actual positives, how many did I catch?" Optimize when **false negatives are costly** (cancer screening, fraud).
- **F1** = harmonic mean of precision & recall — single number when you need to balance both; harmonic mean punishes imbalance between them.
- **Precision–recall trade-off:** moving the decision threshold trades one for the other. There's no free lunch; the *business cost* decides where you sit.

### 4.3 Threshold-free ranking metrics
- **ROC-AUC** — area under the TPR-vs-FPR curve; equals the probability a random positive is ranked above a random negative. Threshold-independent, measures *ranking* quality. **But it can look deceptively good under heavy imbalance** because true negatives dominate the FPR.
- **PR-AUC (average precision)** — area under the precision–recall curve. **Preferred for rare positives** because it ignores the abundant true negatives and focuses on positive-class performance.
- **Log-loss (cross-entropy)** — penalizes confident wrong probabilities harshly; use when you need well-*calibrated* probabilities, not just correct labels.

### 4.4 The metric-selection playbook (say this in interviews)
1. Regression or classification? Balanced or imbalanced?
2. What's the *cost* of a false positive vs a false negative in this domain?
3. Do you need a hard label or a probability/ranking?
4. Choose accordingly: imbalanced + rare-positive focus → **PR-AUC + recall at a fixed precision**; balanced ranking → **ROC-AUC**; probability calibration → **log-loss**; regression with costly big misses → **RMSE**, else **MAE**.

---

## 5. Decision trees

### 5.1 How they work
A tree recursively splits the feature space to make regions as **pure** as possible. At each node it picks the feature+threshold that best reduces impurity.
- **Classification impurity:** **Gini** (`1 − Σpᵢ²`) or **entropy** (`−Σpᵢ log pᵢ`). Both measure class mixing; Gini is slightly cheaper and usually gives near-identical trees.
- **Regression criterion:** variance / MSE reduction.

### 5.2 Strengths & weaknesses
**Strengths:** capture nonlinearity and interactions automatically, need no scaling, handle mixed feature types, robust to outliers and monotonic transforms, interpretable (you can read the rules). **Weaknesses:** a single deep tree **overfits badly** (high variance) and is unstable (small data change → very different tree). Splits are axis-aligned, so diagonal boundaries are approximated in steps.

### 5.3 Controlling a tree
`max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, and cost-complexity pruning (`ccp_alpha`) all constrain complexity → trade variance for bias. A single tree's instability is exactly *why ensembles exist* — you average many trees to kill the variance.

### 5.4 Feature importance (with a caveat)
Trees give importances via total impurity reduction per feature. **Caveat:** impurity-based importance is biased toward high-cardinality/continuous features and can mislead with correlated features. Prefer **permutation importance** (shuffle a feature, measure performance drop) or **SHAP** values for trustworthy attribution.

---

## 6. Ensembles: bagging & boosting

The two great ideas for turning weak/unstable trees into state-of-the-art tabular models.

### 6.1 Bagging & Random Forests (variance reducers)
**Bagging** = train many models on bootstrap samples (sample-with-replacement) of the data and average their predictions. Averaging decorrelated models **reduces variance** without raising bias much.

**Random Forest** = bagging of deep trees **plus** a second randomization: at each split, only a random subset of features is considered. This **decorrelates** the trees (otherwise one strong feature dominates every tree), which reduces variance further. Key knobs: `n_estimators` (more is safe, just slower), `max_features` (the decorrelation lever), `max_depth`/`min_samples_leaf`. Bonus: **OOB (out-of-bag) score** — each tree's bootstrap leaves ~37% of rows out, usable as a free validation estimate.

RF mental model: **parallel, independent trees, averaged → attacks variance.** Hard to overfit by adding trees; robust default with little tuning.

### 6.2 Boosting (bias reducers)
**Boosting** = train models **sequentially**, each one focusing on the errors of the ensemble so far, then combine. This primarily **reduces bias** (and, with regularization, variance too).
- **AdaBoost** (intuition): reweight misclassified examples higher each round so later learners focus on hard cases.
- **Gradient Boosting** (the important one): each new tree is fit to the **negative gradient of the loss** with respect to the current predictions (for squared loss, that's just the residuals). Predictions are updated by a small **learning rate** (shrinkage) times each new tree. Sequential, so it *can* overfit — controlled by learning rate, number of trees, tree depth, subsampling, and early stopping.

Boosting mental model: **sequential, error-correcting trees → attacks bias.** Usually the top performer on tabular data, but more tuning-sensitive than RF.

### 6.3 The modern boosting libraries
| Library | Distinctive idea | Notes |
|---|---|---|
| **XGBoost** | Regularized gradient boosting with 2nd-order (Newton) optimization, built-in L1/L2, sparsity-aware missing-value handling | The robust workhorse; extensive tuning surface |
| **LightGBM** | **Leaf-wise** growth (vs level-wise) + histogram binning + GOSS/EFB | Much faster on large data; leaf-wise can overfit small data — cap `num_leaves`/`max_depth` |
| **CatBoost** | **Ordered boosting** (reduces target leakage) + native categorical handling | Best out-of-the-box on categorical-heavy data; less manual encoding |

**Key XGBoost/LightGBM hyperparameters (and what they do):**
- `n_estimators` — number of boosting rounds (pair with **early stopping** on a validation set).
- `learning_rate` — shrinkage; lower = better generalization but needs more trees.
- `max_depth` / `num_leaves` — tree complexity (main capacity lever).
- `subsample`, `colsample_bytree` — row/column sampling → regularization + speed.
- `min_child_weight` / `min_data_in_leaf` — minimum data per leaf → regularization.
- `reg_alpha` (L1), `reg_lambda` (L2), `gamma`/`min_split_gain` — explicit regularization.

Practical recipe: fix a **low learning rate** (e.g. 0.03–0.1), set a large `n_estimators`, and let **early stopping** pick the round; then tune depth, subsampling, and min-child-weight.

### 6.4 Bagging vs boosting — the crisp contrast
| | Bagging / RF | Boosting |
|---|---|---|
| Training | parallel, independent | sequential, dependent |
| Primary target | **variance** | **bias** |
| Overfit risk from more trees | low | higher (needs early stopping) |
| Tuning effort | low | higher |
| Typical winner on tabular | strong baseline | usually best if tuned |

### 6.5 Stacking / blending
Train several diverse base models, then a **meta-model** learns to combine their **out-of-fold** predictions. Squeezes out extra performance (common in Kaggle) but adds complexity and inference cost. Must use out-of-fold base predictions to avoid leakage.

---

## 7. Hyperparameter tuning

### 7.1 Search strategies
- **Grid search** — exhaustive over a grid. Simple but scales terribly with dimensions (combinatorial).
- **Random search** — sample configurations randomly. Usually **beats grid** for the same budget because only a few hyperparameters matter and random search explores those dimensions more thoroughly.
- **Bayesian / TPE (Optuna, Hyperopt)** — build a surrogate model of the objective to propose promising configs. Best sample-efficiency for expensive models; the modern default for serious tuning.

### 7.2 Practical guidance
- Tune inside CV (with a `Pipeline`, so preprocessing refits per fold — no leakage).
- Use **early stopping** for boosting so you tune everything *except* `n_estimators`, then let the data pick the round count.
- Tune the high-impact knobs first (learning rate, depth/num_leaves, subsampling) before fiddling with the rest.
- Report the **CV mean ± std**, not a single number — a config that wins by less than the fold-to-fold noise isn't really winning.

---

## 8. Class imbalance

When positives are rare (fraud, disease, churn), accuracy is useless and naive training predicts the majority class.

**Levers (roughly in order of preference):**
1. **Right metric first** — PR-AUC, recall-at-fixed-precision, F1; never accuracy. Half of "imbalance problems" are really *metric* problems.
2. **Class weights** — tell the model to penalize minority errors more (`class_weight='balanced'`, `scale_pos_weight` in XGBoost). Cheap, no data distortion. Usually try this first.
3. **Threshold moving** — the model may rank fine; just lower the decision threshold to trade precision for recall based on business cost. Often the highest-ROI fix.
4. **Resampling** — **oversample** minority (**SMOTE** synthesizes new minority points by interpolating between neighbors) or **undersample** majority. **Critical: apply resampling *inside* the CV fold on training data only** — resampling before splitting leaks and produces fantasy scores (a direct Phase 1 leakage callback). Use `imblearn.pipeline.Pipeline` so SMOTE lives inside the fold.
5. **Collect more minority data / anomaly-detection framing** when positives are extremely rare.

---

## 9. Clustering (unsupervised)

No labels — the goal is to discover structure. Common in EDA, segmentation, and feature creation.

### 9.1 K-means
Partitions data into `k` clusters minimizing within-cluster squared distance to centroids. **Assumptions/limits:** favors spherical, similarly-sized clusters; **sensitive to feature scale** (always scale first) and to initialization (use **k-means++**); you must pick `k`. **Choosing k:** the **elbow method** (plot inertia vs k, look for the bend) and the **silhouette score** (how well-separated clusters are, higher is better).

### 9.2 Alternatives
- **Hierarchical (agglomerative)** — builds a dendrogram; no need to pre-specify `k`, and the dendrogram is interpretable. O(n²) memory-ish → doesn't scale to huge data.
- **DBSCAN** — density-based; finds **arbitrary shapes**, labels outliers as noise, and infers cluster count from `eps`/`min_samples`. Great when clusters are non-spherical or noise is present; struggles with varying densities.
- **Gaussian Mixture Models** — soft, probabilistic cluster assignment; handles elliptical clusters.

### 9.3 When to reach for clustering
Customer segmentation, anomaly detection, exploratory structure discovery, and creating a "cluster ID" feature for a downstream supervised model. It's descriptive, not predictive — evaluation is inherently fuzzier (no ground truth), so lean on silhouette, domain sense-checking, and downstream utility.

---

## 10. "Why not just deep learning?"

A near-guaranteed interview question. The strong answer isn't "DL is bad" — it's **matching the tool to the problem**:

- **On tabular data, gradient-boosted trees usually match or beat deep nets** while training in a fraction of the time, needing far less tuning, and handling mixed types and missing values gracefully. DL's big wins are in *perceptual, high-dimensional, unstructured* data — images, audio, text — where it learns hierarchical representations that hand-features can't.
- **Data size:** DL is data-hungry; with a few thousand tabular rows, trees win and DL overfits.
- **Interpretability:** trees + SHAP give defensible explanations (often a regulatory requirement in finance/healthcare); deep nets are opaque.
- **Cost & latency:** trees train on a CPU in seconds/minutes and serve cheaply; DL often needs GPUs and heavier infra.
- **Iteration speed:** faster experiments = more ideas tested = better product.

Crisp version: *"For structured/tabular problems I default to gradient-boosted trees — comparable or better accuracy, far cheaper, more interpretable, and less data-hungry. I reach for deep learning when the data is unstructured (vision, text, audio) or large enough that representation learning pays off."*

---

## 11. The Phase 2 project (Kaggle-style)

**Goal (from your roadmap):** a competition-style entry with a **written trade-off analysis of model choices** — the write-up is the real deliverable, because it proves judgment, not just leaderboard luck.

### 11.1 Workflow
1. **Frame + metric.** State the problem type and the *competition/business metric* up front; it governs every later choice.
2. **Reuse Phase 1's pipeline discipline.** Split first, preprocessing inside the pipeline/CV — no leakage.
3. **Baselines, in order of complexity:** majority/mean → logistic/linear regression → single tree → Random Forest → XGBoost/LightGBM. **Each must beat the previous, or it isn't earning its complexity.** This ladder *is* your trade-off narrative.
4. **Proper CV** (stratified/group/time as appropriate) reported as **mean ± std**, aligned to the competition metric.
5. **Tune** the best family with random/Bayesian search + early stopping.
6. **Diagnose** with learning curves (bias vs variance), a confusion matrix / residual plot, and **permutation or SHAP importance** for interpretability.
7. **Optional:** a small stacking ensemble — but only report it if the CV gain exceeds the fold-to-fold noise.

### 11.2 The trade-off write-up (the differentiator)
A short doc covering: which models you tried and *why you stopped where you did*; the accuracy-vs-cost-vs-interpretability trade-off of your final choice; how you tuned and how you know the score is honest (CV design, nested CV if used); the leakage risks you guarded against; and what you'd try with more time. This is exactly the material that becomes a **STAR story** in Phase 9 — "translate the trade-off analysis into impact."

### 11.3 What "done well" looks like
Clear baseline ladder with measured deltas; metric justified by problem cost; leakage-safe CV reported with variance; interpretability via SHAP/permutation (not raw impurity importance); and a written justification a senior engineer would nod at. Leaderboard rank matters far less than defensible reasoning.

---

## 12. Consolidated interview Q&A

**Q1. Explain the bias–variance trade-off.**
Test error ≈ bias² + variance + irreducible noise. Bias is error from oversimplification (underfitting: bad on train and test); variance is sensitivity to the training sample (overfitting: great on train, poor on test). More flexibility lowers bias but raises variance; you tune complexity to minimize the sum.

**Q2. How do you tell overfitting from underfitting, and fix each?**
Compare train vs validation error. Both high → underfit (high bias): add features/complexity, reduce regularization. Low train / high val → overfit (high variance): more data, regularization, simpler model, early stopping, bagging. Learning curves confirm which.

**Q3. Ridge vs Lasso?**
Both regularize linear models. Ridge (L2) shrinks coefficients smoothly, handles collinearity, keeps all features. Lasso (L1) drives some coefficients to exactly zero → feature selection/sparsity, but picks arbitrarily among correlated features. Elastic Net blends them.

**Q4. Why does a Random Forest reduce overfitting relative to a single tree?**
A single deep tree is high-variance and unstable. RF averages many trees trained on bootstrap samples, and randomizing the feature subset at each split decorrelates them. Averaging decorrelated high-variance models reduces variance without much bias cost.

**Q5. Bagging vs boosting?**
Bagging trains models in parallel on bootstrap samples and averages — attacks **variance** (RF). Boosting trains sequentially, each learner correcting prior errors — attacks **bias** (XGBoost). Boosting usually wins on tabular data but is more tuning-sensitive and can overfit without early stopping.

**Q6. How does gradient boosting actually work?**
It builds trees sequentially, each fit to the negative gradient of the loss w.r.t. current predictions (residuals for squared loss), adding each scaled by a small learning rate. It reduces bias step by step; regularized via learning rate, depth, subsampling, and early stopping.

**Q7. LightGBM vs XGBoost?**
LightGBM grows leaf-wise with histogram binning (and GOSS/EFB) → much faster on large data but more prone to overfit small data (cap num_leaves/depth). XGBoost grows level-wise with 2nd-order optimization and is a robust workhorse. CatBoost adds ordered boosting and native categorical handling.

**Q8. Accuracy is 95% but the model is useless — how?**
Class imbalance: if 95% of rows are negative, predicting "always negative" scores 95% while catching zero positives. Use precision/recall/F1, PR-AUC, and the confusion matrix instead.

**Q9. Precision vs recall — when do you optimize which?**
Precision when false positives are costly (spam filtering real mail). Recall when false negatives are costly (cancer/fraud detection). F1 balances both. The business cost of each error type decides the threshold.

**Q10. ROC-AUC vs PR-AUC?**
ROC-AUC = probability a random positive outranks a random negative; threshold-free ranking quality. Under heavy imbalance it looks deceptively high because true negatives dominate. PR-AUC focuses on the positive class and is the better choice when positives are rare.

**Q11. How do you handle class imbalance?**
Fix the metric first (PR-AUC, recall). Then class weights / `scale_pos_weight`, threshold moving, and resampling (SMOTE/undersampling) — with resampling done **inside** the CV fold on train only to avoid leakage.

**Q12. What is nested cross-validation and why use it?**
An outer loop estimates generalization while an inner loop tunes hyperparameters within each outer-train fold. It prevents the optimistic bias you get from tuning and evaluating on the same folds — an honest estimate of a tuned model's performance.

**Q13. Are tree feature importances trustworthy?**
Impurity-based importances are biased toward high-cardinality/continuous features and mislead under correlation. Prefer permutation importance or SHAP for reliable attribution.

**Q14. How do you pick k in k-means, and what are its limitations?**
Elbow method (inertia vs k) and silhouette score. Limits: assumes spherical, similar-sized clusters, is scale-sensitive (scale first) and init-sensitive (k-means++), and requires k up front. Use DBSCAN for arbitrary shapes/noise, hierarchical for a dendrogram.

**Q15. Why not just use deep learning for this tabular problem?**
On tabular data, gradient-boosted trees usually match/beat deep nets while being faster, cheaper, more interpretable, and far less data-hungry. Deep learning earns its keep on unstructured, high-dimensional data (images, text, audio) or very large datasets where representation learning pays off.

---

## 13. Drills

**Theory & CV**
1. Plot learning curves for a model and classify the result as bias- vs variance-limited; state the fix.
2. Build a `Pipeline` (preprocessing + estimator) and run `StratifiedKFold` CV; report mean ± std. Then deliberately fit a scaler *outside* CV and show the (inflated) difference.
3. Implement nested CV for tuning one hyperparameter and compare its estimate to naive tune-and-evaluate-on-the-same-CV.

**Linear & metrics**
4. Fit Ridge and Lasso across a range of `alpha`; plot how coefficients shrink and how many Lasso zeros out.
5. From a confusion matrix, compute precision, recall, F1 by hand; then sweep the threshold and plot the precision–recall curve.
6. On an imbalanced dataset, compare ROC-AUC vs PR-AUC and explain why they diverge.

**Trees & ensembles**
7. Overfit a single deep decision tree (train≈1.0, val poor), then fix it with (a) depth limits and (b) a Random Forest; compare val scores.
8. Train XGBoost/LightGBM with early stopping on a validation set; report the chosen number of rounds and tune learning_rate vs depth.
9. Compute permutation importance and SHAP for your best model; contrast with impurity importance and explain any disagreement.

**Imbalance & clustering**
10. Handle an imbalanced target three ways — class weights, threshold moving, and SMOTE-inside-CV — and compare PR-AUC/recall. Then show that SMOTE-before-splitting gives a fantasy score.
11. Run k-means with the elbow + silhouette to choose k; then run DBSCAN on a non-spherical dataset (e.g. two moons) and explain why k-means fails there.

---

## 14. One-page cheatsheet

**Theory**
- Error = bias² + variance + irreducible. Underfit = high bias (bad train+test); overfit = high variance (good train, bad val).
- Diagnose with train-vs-val gap + learning curves. Fix overfit: data, regularization, simpler model, early stopping, bagging.
- Regularization: L2 (Ridge) shrinks; L1 (Lasso) zeros → selection; Elastic Net blends.

**Cross-validation**
- k-fold for stability; **stratified** (classification), **group** (non-independent rows), **TimeSeriesSplit** (temporal).
- All fitting inside the fold via a `Pipeline`. Report mean ± std. Nested CV for honest tuning.

**Linear models**
- Linear/Ridge/Lasso regression; **logistic** = classifier modeling log-odds via sigmoid, trained on log-loss. Scale features when regularizing. Shine on sparse/high-dim/text + interpretability.

**Metrics**
- Regression: MAE (robust), RMSE (penalizes big misses), R² (variance explained), MAPE (scale-free, breaks near 0).
- Classification: confusion matrix first. Precision (FP costly), recall (FN costly), F1 (balance). ROC-AUC (ranking; inflated under imbalance), **PR-AUC (rare positives)**, log-loss (calibration). Tie metric to error cost.

**Trees & ensembles**
- Tree: splits on Gini/entropy (class) or variance (reg); no scaling; overfits alone.
- **RF** = bagging + feature subsampling → parallel, **variance** reducer, hard to overfit, OOB score free.
- **Boosting** = sequential error-correcting trees → **bias** reducer; usually best on tabular; needs early stopping. XGBoost (robust), LightGBM (fast, leaf-wise), CatBoost (categoricals + ordered boosting).
- Key boosting knobs: learning_rate ↓ + n_estimators ↑ + early stopping; then depth/num_leaves, subsample/colsample, min_child_weight, reg_alpha/lambda.
- Trustworthy importance: permutation / SHAP, not impurity.

**Tuning & imbalance**
- Random/Bayesian (Optuna) > grid. Tune inside CV. 
- Imbalance: metric first → class weights → threshold moving → SMOTE **inside** the fold.

**Clustering**
- k-means: scale first, k-means++, pick k via elbow + silhouette; assumes spherical/equal. DBSCAN for arbitrary shapes + noise; hierarchical for a dendrogram.

**Judgment**
- Tabular → gradient-boosted trees by default (accuracy, speed, interpretability, low data need). Deep learning for unstructured/large data.

---

*End of Phase 2. Next up (Phase 3 — Deep Learning Foundations): building a neural net from scratch in NumPy (forward/backward pass) before any framework, then PyTorch training loops, CNNs, and the RNN → "why they were replaced" thread that leads into your transformer strengths.*
