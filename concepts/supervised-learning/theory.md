# Supervised Learning

## 1. Concept Identity

- **Concept ID:** `artificial-intelligence.fundamentals.supervised-learning`
- **Title:** Supervised Learning
- **Domain:** `artificial-intelligence`
- **Level:** `beginner`
- **Version:** `0.1.0`
- **Prerequisites:** `artificial-intelligence.fundamentals.machine-learning`, `statistics.modeling.correlation-regression`
- **Validation Level:** `L0`

## 2. Introduction and Motivation

Supervised learning addresses predictive modeling when historical inputs are paired with known ground-truth outputs [`hastie2009esl`; `bishop2006prml`]. Given a labeled sample $D = \{(\mathbf{x}_i, y_i)\}_{i=1}^{n}$, the objective is to infer a function $\hat{f}: \mathcal{X} \to \mathcal{Y}$ that generalizes to previously unseen observations. Two canonical families span the introductory design space: **parametric linear models** (linear regression and logistic regression), which summarize training data into a fixed-length coefficient vector, and **nonparametric instance-based models** ($k$-nearest neighbors), which retain training points and predict locally from geometric proximity [`hastie2009esl`; `cover1967nn`].

## 3. Scientific Definitions

A **labeled dataset** is a finite sequence $D = \{(\mathbf{x}_i, y_i)\}_{i=1}^{n}$ pairing feature vectors $\mathbf{x}_i \in \mathbb{R}^d$ with outputs $y_i \in \mathcal{Y}$. **Regression** predicts continuous targets $\mathcal{Y} \subseteq \mathbb{R}$, whereas **classification** predicts discrete labels $\mathcal{Y} = \{0, 1, \dots, C-1\}$ (binary when $C = 2$). For linear models, the **design matrix** $\mathbf{X} \in \mathbb{R}^{n \times p}$ stacks observation rows (with a leading column of ones when an intercept is included, giving $p = d + 1$). In binary probabilistic classification, a **decision boundary** is the hypersurface $\{\mathbf{x} \in \mathcal{X} : P(y = 1 \mid \mathbf{x}) = \tau\}$ separating regions assigned to class 0 versus class 1 at threshold $\tau \in (0, 1)$.

## 4. Mathematical Foundations

*(Local supporting background on matrices: for an $n \times p$ matrix $\mathbf{X}$, its transpose $\mathbf{X}^{\top}$ has dimensions $p \times n$, and $\mathbf{X}^{\top}\mathbf{X}$ is a $p \times p$ symmetric matrix. A square matrix $\mathbf{A}$ has an inverse $\mathbf{A}^{-1}$ satisfying $\mathbf{A}^{-1}\mathbf{A} = \mathbf{I}$ if and only if its columns are linearly independent, i.e., full rank.)*

### Linear Regression and Ordinary Least Squares (OLS)
Linear regression models $\hat{y}_i = \beta_0 + \sum_{j=1}^{d}\beta_j x_{ij} = \tilde{\mathbf{x}}_i^{\top}\boldsymbol{\beta}$ and minimizes the sum of squared residuals [`hastie2009esl`; `murphy2022pml`]:
$$\operatorname{SSE}(\boldsymbol{\beta}) = \sum_{i=1}^{n}(y_i - \tilde{\mathbf{x}}_i^{\top}\boldsymbol{\beta})^2 = \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2.$$
Setting the gradient to zero yields the **normal equations** $\mathbf{X}^{\top}\mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{X}^{\top}\mathbf{y}$, with unique closed-form solution $\hat{\boldsymbol{\beta}} = (\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}\mathbf{y}$ whenever $\operatorname{rank}(\mathbf{X}) = p$ [`ma2026cs229`].

### Binary Logistic Regression and the Sigmoid Function
Unbounded linear predictions cannot represent valid probabilities in $[0, 1]$. Binary logistic regression [`cox1958binary`; `bishop2006prml`] maps a linear log-odds score $z = w_0 + \mathbf{w}^{\top}\mathbf{x}$ through the **logistic sigmoid**:
$$\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1), \qquad \ln\frac{P(y = 1 \mid \mathbf{x})}{1 - P(y = 1 \mid \mathbf{x})} = w_0 + \mathbf{w}^{\top}\mathbf{x}.$$
Parameters $(w_0, \mathbf{w})$ are estimated by maximizing conditional Bernoulli log-likelihood—equivalently minimizing mean binary cross-entropy [`murphy2022pml`; `shalevshwartz2014uml`]. Because the first-order conditions are nonlinear in $(w_0, \mathbf{w})$, estimation uses iterative methods such as batch gradient descent or Newton–Raphson/IRLS [`bishop2006prml`].

### $k$-Nearest-Neighbor ($k$-NN) Classification
Given a query $\mathbf{x}$, $k$-NN locates the $k$ training observations closest in Euclidean distance $d_2(\mathbf{x}, \mathbf{x}_i) = \|\mathbf{x} - \mathbf{x}_i\|_2$ and assigns the majority label [`cover1967nn`; `hastie2009esl`]. Cover and Hart proved that in the asymptotic large-sample limit ($n \to \infty$) under mild continuity conditions, the error probability of 1-NN is bounded above by twice the Bayes optimal error rate [`cover1967nn`].

## 5. Fundamental Principles

### Statistical Estimation vs. Predictive Performance
Scientific modeling must distinguish **explanatory statistical estimation** from **predictive modeling** [`shmueli2010explain`]. Statistical estimation prioritizes unbiased, consistent coefficient estimates $\hat{\boldsymbol{\beta}}$ and valid sampling uncertainty to test structural or causal hypotheses under explicit generative assumptions (such as Gauss–Markov assumptions for OLS). Predictive modeling prioritizes minimizing expected out-of-sample risk $\mathbb{E}[\ell(\hat{f}(\mathbf{x}_{\text{new}}), y_{\text{new}})]$. By the bias–variance trade-off [`geman1992biasvariance`; `shmueli2010explain`], a biased estimator (such as shrinkage or a parsimonious reduced model) can achieve strictly lower out-of-sample MSE than unbiased OLS when collinearity inflates estimation variance.

## 6. Relevant Algorithms

1. **Closed-Form Simple and Multivariate OLS:** Evaluates $w_1 = S_{xy}/S_{xx}$, $w_0 = \bar{y} - w_1\bar{x}$ in 1D, or solves $(\mathbf{X}^{\top}\mathbf{X})\boldsymbol{\beta} = \mathbf{X}^{\top}\mathbf{y}$ via Gaussian elimination with partial pivoting and explicit singularity detection.
2. **Batch Gradient Descent for Logistic Regression:** Updates $w_j \leftarrow w_j - \frac{\eta}{n}\sum_{i=1}^{n}(\sigma(z_i) - y_i)x_{ij}$ and $w_0 \leftarrow w_0 - \frac{\eta}{n}\sum_{i=1}^{n}(\sigma(z_i) - y_i)$ using overflow-safe sigmoid evaluation.
3. **Deterministic Euclidean $k$-NN:** Ranks neighbors by squared Euclidean distance, breaking distance ties by smaller training index and class vote ties by smaller integer class label.

## 7. Detailed Equations

1. **Simple 1D OLS Estimator:**
   $$\hat{w}_1 = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n}(x_i - \bar{x})^2}, \qquad \hat{w}_0 = \bar{y} - \hat{w}_1\bar{x} \quad (S_{xx} > 0).$$
2. **Multivariate OLS Normal Equations:**
   $$\hat{\boldsymbol{\beta}} = (\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}\mathbf{y}.$$
3. **1D Logistic Decision Boundary at Threshold $\tau \in (0, 1)$:**
   $$x^* = \frac{\ln\!\big(\frac{\tau}{1 - \tau}\big) - w_0}{w_1} \quad (w_1 \ne 0).$$
4. **Logistic Regression Batch Gradient (mean BCE):**
   $$\frac{\partial \mathcal{L}}{\partial \mathbf{w}} = \frac{1}{n}\sum_{i=1}^{n}\big(\sigma(w_0 + \mathbf{w}^{\top}\mathbf{x}_i) - y_i\big)\mathbf{x}_i.$$

## 8. Worked Examples

### Example 1: Simple OLS
Dataset: $(1, 3), (2, 5), (3, 6), (4, 10)$. Sample means are $\bar{x} = 2.5$ and $\bar{y} = 6.0$; centered sums are $S_{xx} = 5.0$ and $S_{xy} = 11.0$. Thus $\hat{w}_1 = 11/5 = 2.2$ and $\hat{w}_0 = 6.0 - 2.2(2.5) = 0.5$. Predictions $(2.7, 4.9, 7.1, 9.3)$ produce $\operatorname{SSE} = 1.8$, $\operatorname{MSE} = 0.45$, $\operatorname{SST} = 26$, and $R^2 = 121/130 \approx 0.9308$.

### Example 2: Multivariate OLS
With intercept column and features $\mathbf{X}_{\text{feat}} = [(1,0), (0,1), (2,1), (1,2)]$, $\mathbf{y} = (4, -2, 2, -2)^{\top}$, solving $(\mathbf{X}^{\top}\mathbf{X})\hat{\boldsymbol{\beta}} = \mathbf{X}^{\top}\mathbf{y}$ yields exact rational parameters $\hat{\boldsymbol{\beta}} = (1.5, 2.0, -3.0)^{\top}$.

### Example 3: Logistic Decision Boundary and Single GD Step
For $w_0 = -3, w_1 = 2$, threshold $\tau = 0.5$ gives $x^* = 1.5$, while $\tau = 0.8$ gives $x^* = (\ln 4 + 3)/2 \approx 2.1931$. On $X = [[-1], [1]]$, $y = [0, 1]$ from $w = 0, b = 0$, initial probabilities are $[0.5, 0.5]$, $\partial \mathcal{L}/\partial b = 0$, and $\partial \mathcal{L}/\partial w = -0.5$. One step with $\eta = 1.0$ yields $w = 0.5, b = 0.0$ and mean BCE $\ln(1 + e^{-0.5}) \approx 0.4741$.

## 9. Assumptions

OLS requires a linear-in-parameters mean model, full column rank $\operatorname{rank}(\mathbf{X}) = p$, and—for Gauss–Markov minimum-variance unbiasedness—homoscedastic, uncorrelated, zero-mean errors [`hastie2009esl`]. Binary logistic regression assumes conditional Bernoulli outcomes with linear log-odds; finite unregularized MLE requires overlapping classes [`bishop2006prml`]. Euclidean $k$-NN assumes local label smoothness and comparable feature scales.

## 10. Common Misconceptions

1. **"Logistic regression predicts continuous regression targets."** Incorrect: despite its historical name, it models class probabilities for discrete classification [`cox1958binary`].
2. **"High explanatory significance guarantees strong predictive accuracy."** Incorrect: explanatory fit and out-of-sample prediction are distinct scientific objectives [`shmueli2010explain`].
3. **"Smaller $k$ is always better in $k$-NN."** Incorrect: $k = 1$ yields zero training error on distinct points but creates high-variance boundaries vulnerable to noise [`hastie2009esl`].

## 11. Limitations and Failure Modes

Perfect multicollinearity renders $\mathbf{X}^{\top}\mathbf{X}$ singular so no unique OLS inverse exists, while near-collinearity inflates coefficient variance. When binary training classes are strictly linearly separable, unregularized logistic MLE drives $\|\mathbf{w}\| \to \infty$ [`bishop2006prml`]. In high feature dimensions, distance concentration degrades $k$-NN locality (curse of dimensionality [`hastie2009esl`, Sec. 2.5]).

## 12. Connections to Other Concepts

Extends `machine-learning` and `statistics.modeling.correlation-regression`; prepares `loss-functions` (generalizing squared and cross-entropy objectives with regularization) and `model-evaluation` (evaluating regression and classification generalization).

## 13. In-Text Citation Keys

`bishop2006prml`, `hastie2009esl`, `murphy2022pml`, `shalevshwartz2014uml`, `ma2026cs229`, `cox1958binary`, `cover1967nn`, `shmueli2010explain`, `geman1992biasvariance`.

## 14. Summary

Supervised learning maps labeled examples to predictive models for regression and classification. Closed-form OLS, logistic regression, and $k$-nearest neighbors illustrate parametric versus nonparametric trade-offs, require explicit rank, separability, and scaling conditions, and underscore why statistical parameter estimation differs from out-of-sample predictive performance.
