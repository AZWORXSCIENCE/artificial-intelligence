# Model Evaluation

## 1. Concept Identity

- **Concept ID:** `artificial-intelligence.fundamentals.model-evaluation`
- **Title:** Model Evaluation
- **Domain:** `artificial-intelligence`
- **Level:** `intermediate`
- **Version:** `0.1.0`
- **Prerequisites:** `artificial-intelligence.fundamentals.supervised-learning`, `artificial-intelligence.fundamentals.loss-functions`, `statistics.probability.distributions`
- **Validation Level:** `L0`

## 2. Introduction and Motivation

Matching training data proves only that a model can fit historical examples; scientific validity requires quantifying how reliably it generalizes to unseen observations [`hastie2009esl`; `mitchell1997ml`]. **Model evaluation** combines leak-free data-splitting protocols, task-appropriate classification, regression, and probabilistic calibration metrics, uncertainty quantification, and baseline comparisons so claims never exceed available evidence [`kaufman2012leakage`; `pineau2021reproducibility`].

## 3. Scientific Definitions

### Data Partitioning and Leakage
A rigorous workflow separates a **training set** (fitting parameters $\boldsymbol{\theta}$), a **validation set** (selecting hyperparameters and architectures), and an isolated **test set** (final out-of-sample estimation) [`goodfellow2016dl`, Sec. 5.3; `bishop2006prml`, Sec. 1.3]. **Holdout evaluation** reserves one fixed split, whereas **$K$-fold cross-validation** partitions $n$ observations into $K$ disjoint folds, fitting $K$ times on $K-1$ folds and averaging validation scores [`stone1974cv`; `kohavi1995cv`]; Kohavi's empirical study found stratified 10-fold cross-validation achieved a favorable bias–variance trade-off on tested benchmarks [`kohavi1995cv`]. **Data leakage** introduces information unavailable at prediction time into training or preprocessing—for example, computing z-score statistics or feature selection across combined train+test data before splitting, or tuning iteratively on the test set [`kaufman2012leakage`; `hastie2009esl`, Sec. 7.10.2].

### Binary Confusion Matrix and Derived Metrics
For true binary labels $y \in \{0, 1\}$ and hard predictions $\hat{y} \in \{0, 1\}$, counts partition into True Positives ($TP$), False Positives ($FP$), True Negatives ($TN$), and False Negatives ($FN$) [`fawcett2006roc`; `sokolova2009measures`]:

| Metric | Formula | Undefined Condition |
| --- | --- | --- |
| **Accuracy** | $(TP + TN) / N$ | $N = 0$ |
| **Precision (PPV)** | $TP / (TP + FP)$ | $TP + FP = 0$ (no positive predictions) |
| **Recall (Sensitivity / TPR)** | $TP / (TP + FN)$ | $TP + FN = 0$ (no actual positives) |
| **Specificity (TNR)** | $TN / (TN + FP)$ | $TN + FP = 0$ (no actual negatives) |
| **$F_1$ Score** | $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2TP}{2TP + FP + FN}$ | Precision undefined, Recall undefined, or $\text{Precision} + \text{Recall} = 0$ |

## 4. Mathematical Foundations

### Threshold-Free Ranking: ROC Curves and AUC
Given continuous ranking scores $s_i \in \mathbb{R}$, sweeping threshold $\tau$ traces the **Receiver Operating Characteristic (ROC)** curve of $\text{TPR}(\tau) = TP/(TP+FN)$ against $\text{FPR}(\tau) = FP/(FP+TN)$ [`fawcett2006roc`]. Identical tied scores must be aggregated at a single threshold step, creating a diagonal segment whose trapezoidal area equals the exact tie-aware concordance probability (giving 1/2 credit to ties) [`fawcett2006roc`]. ROC/AUC is strictly **undefined** when $y_{\text{true}}$ contains only one class.

### Regression Evaluation Metrics
For $n$ continuous observations [`chai2014rmse`; `kvalseth1985r2`], MAE averages absolute errors, MSE averages squared errors, and RMSE = $\sqrt{\text{MSE}}$ shares the target's physical units while satisfying $\text{MAE} \le \text{RMSE} \le \sqrt{n}\,\text{MAE}$. As Kvålseth emphasized [`kvalseth1985r2`], $R^2 = 1 - \text{SSE}/\text{SST}$ is **not** bounded below by 0 on out-of-sample test data or models without an intercept ($R^2 < 0$ whenever predictions perform worse than predicting $\bar{y}$), and $R^2$ is **undefined** when targets are constant ($\text{SST} = 0$).

### Probabilistic Calibration and Finite-Sample Uncertainty
A probabilistic classifier outputting $\hat{p}_i \in [0, 1]$ is **calibrated** when predictions of confidence $p$ occur with empirical frequency $p$ [`guo2017calibration`]. The **Brier score** $\frac{1}{n}\sum_{i=1}^{n}(\hat{p}_i - y_i)^2$ is a proper quadratic scoring rule combining calibration and refinement [`brier1950probability`], while **Expected Calibration Error (ECE)** averages $|\operatorname{acc}(B_m) - \operatorname{conf}(B_m)|$ weighted by bin occupancy across $M$ equal-width bins [`guo2017calibration`]. Modeling $n_{\text{test}}$ test predictions as independent Bernoulli trials yields binomial standard error $\widehat{\text{SE}} = \sqrt{\hat{p}(1-\hat{p})/n_{\text{test}}}$ [`mitchell1997ml`, Ch. 5; `kohavi1995cv`].

## 5. Fundamental Principles

### Class Imbalance and Baseline Comparisons
Metrics are meaningless without **baseline comparisons** (majority-class baseline for classification; sample-mean baseline for regression). Under 90%–10% class imbalance, an all-zero baseline reaches 90% accuracy and 100% specificity while attaining 0% recall and undefined precision/$F_1$. Even ROC-AUC can mask high absolute false-positive counts when negatives vastly outnumber positives, making Precision–Recall curves more informative on severely imbalanced tasks [`saito2015prc`; `murphy2022pml`, Sec. 5.1.4].

### Responsible Interpretation and Reproducibility
Point estimates on small test sets carry wide sampling uncertainty (e.g., 8/10 = 80% has $\text{SE} \approx 12.6\%$). Responsible reporting pairs multiple complementary metrics, subgroup breakdowns, uncertainty intervals, baseline deltas, and leak-free documentation [`mitchell2019modelcards`; `pineau2021reproducibility`].

## 6. Relevant Algorithms

1. **Confusion Matrix and Safe Classification Metrics:** Returns `None` rather than arbitrary numeric placeholders whenever a denominator is zero.
2. **Tie-Aware ROC Curve and Trapezoidal AUC (Fawcett Algorithm):** Groups tied scores per threshold and integrates trapezoids exactly.
3. **Regression Metrics, Brier/ECE, Deterministic $K$-Fold Splitter, and Binomial SE:** Enforces probability bounds $[0, 1]$, constant-target `None` for $R^2$, and disjoint fold coverage.

## 7. Detailed Equations

1. **Classification Ratios:**
   $$\text{Accuracy} = \frac{TP + TN}{TP + FP + TN + FN}, \quad \text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN},$$
   $$\text{Specificity} = \frac{TN}{TN + FP}, \quad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}.$$
2. **Tie-Aware ROC-AUC:**
   $$\text{AUC} = \frac{1}{P \cdot N_{\text{neg}}} \sum_{i: y_i = 1}\sum_{j: y_j = 0}\left(\mathbb{I}(s_i > s_j) + \frac{1}{2}\mathbb{I}(s_i = s_j)\right).$$
3. **Regression Evaluation:**
   $$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|, \quad \text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}, \quad R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}.$$
4. **Probabilistic Calibration and Binomial Standard Error:**
   $$\text{Brier} = \frac{1}{n}\sum_{i=1}^{n}(\hat{p}_i - y_i)^2, \quad \text{ECE} = \sum_{m=1}^{M}\frac{|B_m|}{n}\big|\operatorname{acc}(B_m) - \operatorname{conf}(B_m)\big|, \quad \widehat{\text{SE}} = \sqrt{\frac{\hat{p}(1 - \hat{p})}{n_{\text{test}}}}.$$

## 8. Worked Examples

### Example 1: Binary Confusion Matrix and Imbalance Trap
In a balanced sample ($N = 10$) with $TP = 3, FP = 1, TN = 4, FN = 2$: Accuracy = 0.7, Precision = 3/4 = 0.75, Recall = 3/5 = 0.6, Specificity = 4/5 = 0.8, and $F_1 = 6/9 = 2/3 \approx 0.6667$. In an imbalanced sample (9 negatives, 1 positive) with all-zero predictions ($TP = 0, FP = 0, TN = 9, FN = 1$): Accuracy = 0.9, Specificity = 1.0, Recall = 0.0, while Precision ($0/0$) and $F_1$ are undefined (`None`).

### Example 2: Tie-Aware ROC and AUC
Labels $y = [1, 1, 0, 0]$, scores $s = [0.9, 0.5, 0.5, 0.1]$. Grouped thresholds produce $(\text{FPR}, \text{TPR})$ points $(0,0) \to (0, 0.5) \to (0.5, 1.0) \to (1.0, 1.0)$. Trapezoidal area equals $0 + \frac{1}{2}(0.5 + 1.0)(0.5) + \frac{1}{2}(1.0 + 1.0)(0.5) = 0.375 + 0.5 = 0.875$, matching pairwise concordance $(3 + 0.5)/4 = 0.875$.

### Example 3: Regression ($R^2 > 0$ vs. $R^2 < 0$) and Calibration
On $y = [2, 4, 6, 8], \hat{y} = [3, 3, 6, 10]$: MAE = 1.0, MSE = 1.5, RMSE = $\sqrt{1.5} \approx 1.2247$, SST = 20, $R^2 = 1 - 6/20 = 0.7$. On $y = [1, 2, 3], \hat{y} = [5, 5, 5]$: SSE = 29, SST = 2, $R^2 = -13.5 < 0$. On 5 samples at $\hat{p} = 0.8$ (4 positives) and 5 samples at $\hat{p} = 0.2$ (1 positive): exact ECE = 0.0 and Brier score = 0.16.

## 9. Assumptions

Unbiased holdout evaluation assumes independent test draws strictly isolated from fitting, preprocessing, and hyperparameter selection. Binomial SE assumes independent test trials with constant error rate, and undefined ratios are never coerced to zero.

## 10. Common Misconceptions

1. **"90% accuracy proves a strong classifier."** Incorrect without examining class prevalence and majority baseline accuracy.
2. **"$R^2$ always lies in $[0, 1]$."** Incorrect: on test sets or models without an intercept, $R^2$ can be strictly negative [`kvalseth1985r2`].
3. **"High ROC-AUC implies calibrated probabilities."** Incorrect: ROC-AUC measures ranking order only and is invariant to any strictly increasing rescaling, whereas calibration requires predicted probabilities to match empirical event rates [`fawcett2006roc`; `guo2017calibration`].

## 11. Limitations and Failure Modes

Asymptotic Wald normal intervals $\hat{p} \pm 1.96\,\widehat{\text{SE}}$ collapse to zero width when $\hat{p} \in \{0, 1\}$ and have poor coverage on small $n$. Equal-width ECE depends on bin count $M$ and becomes noisy on small datasets [`guo2017calibration`]. Overlapping training folds in $K$-fold cross-validation violate strict independence across fold accuracies [`kohavi1995cv`].

## 12. Connections to Other Concepts

Integrates `supervised-learning`, `loss-functions`, and `statistics.probability.distributions` (Bernoulli/binomial sampling variance), completing the foundational Mission 08 AI curriculum.

## 13. In-Text Citation Keys

`bishop2006prml`, `hastie2009esl`, `goodfellow2016dl`, `murphy2022pml`, `mitchell1997ml`, `mitchell2019modelcards`, `pineau2021reproducibility`, `stone1974cv`, `kohavi1995cv`, `kaufman2012leakage`, `fawcett2006roc`, `sokolova2009measures`, `saito2015prc`, `kvalseth1985r2`, `chai2014rmse`, `brier1950probability`, `guo2017calibration`.

## 14. Summary

Rigorous model evaluation prevents data leakage, pairs metrics with class balance and calibration goals, handles undefined edge cases and ties transparently, compares against simple baselines, and reports finite-sample uncertainty honestly.
