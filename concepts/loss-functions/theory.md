# Loss Functions

## 1. Concept Identity

- **Concept ID:** `artificial-intelligence.fundamentals.loss-functions`
- **Title:** Loss Functions
- **Domain:** `artificial-intelligence`
- **Level:** `intermediate`
- **Version:** `0.1.0`
- **Prerequisites:** `artificial-intelligence.fundamentals.supervised-learning`, `math.calculus.derivative-intro`
- **Validation Level:** `L0`

## 2. Introduction and Motivation

Training a parameterized model converts a qualitative predictive goal into a quantitative **objective function** that an optimization procedure can minimize [`goodfellow2016dl`; `murphy2022pml`]. The choice of loss function reflects statistical assumptions about output noise, controls sensitivity to extreme outliers, determines differentiability and convexity, and governs floating-point numerical stability [`bishop2006prml`; `boyd2004convex`].

## 3. Scientific Definitions

Throughout this package, the **residual** is defined by the signed convention $r_i = \hat{y}_i - y_i$, so $\partial(r_i^2)/\partial \hat{y}_i = 2 r_i$. Scientific usage distinguishes three nested quantities [`vapnik1999slt`; `goodfellow2016dl`]: a **pointwise loss** $\ell(\hat{y}_i, y_i)$ scores one observation; an **empirical cost (objective)** $J(\boldsymbol{\theta}) = \frac{1}{n}\sum_{i=1}^{n}\ell(f_{\boldsymbol{\theta}}(\mathbf{x}_i), y_i) + \Omega(\boldsymbol{\theta})$ averages losses across a finite dataset plus an optional complexity penalty $\Omega(\boldsymbol{\theta})$; and the **expected (population) risk** $R(\boldsymbol{\theta}) = \mathbb{E}_{(\mathbf{x}, y) \sim P}[\ell(f_{\boldsymbol{\theta}}(\mathbf{x}), y)]$ represents the unobserved generalization target.

For a convex function $g$ that is non-differentiable at $u_0$ (such as $|r|$ at $r = 0$), any slope $s$ satisfying $g(u) \ge g(u_0) + s(u - u_0)$ for all $u$ is a **subgradient**; at $r = 0$, the subdifferential of $|r|$ is the closed interval $[-1, 1]$ [`boyd2004convex`]. An objective $J$ is **convex** if $J(\alpha\boldsymbol{\theta}_1 + (1-\alpha)\boldsymbol{\theta}_2) \le \alpha J(\boldsymbol{\theta}_1) + (1-\alpha)J(\boldsymbol{\theta}_2)$ for all $\alpha \in [0, 1]$, guaranteeing that every local minimum is global, whereas **non-convex** objectives (such as multilayer neural networks) may exhibit suboptimal local minima and saddle points [`boyd2004convex`; `goodfellow2016dl`].

## 4. Mathematical Foundations

*(Local supporting background: for a multivariate objective $J(\theta_1, \dots, \theta_p)$, the gradient $\nabla J(\boldsymbol{\theta}) = (\frac{\partial J}{\partial \theta_1}, \dots, \frac{\partial J}{\partial \theta_p})^{\top}$ points in the steepest local ascent direction. All cross-entropy logarithms use base $e$, denoted $\ln$, measuring information in nats [`shannon1948communication`].)*

### Regression Losses and Outlier Sensitivity
**Mean Squared Error (MSE)**, $\mathcal{L}_{\text{MSE}} = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2$, is smooth everywhere, strongly convex in $\hat{y}$, corresponds to maximum likelihood under Gaussian errors, and penalizes large residuals quadratically [`bishop2006prml`; `chai2014rmse`]. **Mean Absolute Error (MAE)**, $\mathcal{L}_{\text{MAE}} = \frac{1}{n}\sum_{i=1}^{n}|\hat{y}_i - y_i|$, is convex, corresponds to Laplace noise, requires subgradients at $r_i = 0$, and scales linearly with error magnitude—making it markedly more resistant to outliers [`murphy2022pml`; `chai2014rmse`].

### Cross-Entropy and Information Theory
Grounded in Shannon entropy and Kullback–Leibler (KL) divergence $D_{\text{KL}}(p \| q) = \sum_c p_c \ln(p_c / q_c)$ [`shannon1948communication`; `kullback1951information`], minimizing KL divergence between a one-hot target and predicted probabilities is equivalent to minimizing **cross-entropy** [`goodfellow2016dl`; `bishop2006prml`]. **Binary Cross-Entropy (BCE)** is $\mathcal{L}_{\text{BCE}} = -\frac{1}{n}\sum_{i=1}^{n}[y_i \ln \hat{p}_i + (1 - y_i)\ln(1 - \hat{p}_i)]$, strictly requiring $\hat{p}_i \in (0, 1)$. For $C \ge 2$ classes with logit vector $\mathbf{z}_i \in \mathbb{R}^C$ and target index $c_i \in \{0, \dots, C-1\}$, **Categorical Cross-Entropy (CCE)** is:
$$\mathcal{L}_{\text{CCE}} = \frac{1}{n}\sum_{i=1}^{n}\left[\ln\!\left(\sum_{j=0}^{C-1} e^{z_{i,j}}\right) - z_{i, c_i}\right].$$

### Regularization Penalties ($L_2$ and $L_1$)
Regularization adds a norm penalty to empirical loss while conventionally leaving bias terms unpenalized [`hastie2009esl`]. **$L_2$ (Ridge / weight decay)** adds $\lambda_2 \|\mathbf{w}\|_2^2$, shrinking weights smoothly toward zero and stabilizing collinear systems [`hoerl1970ridge`; `hastie2009esl`]. **$L_1$ (Lasso)** adds $\lambda_1 \|\mathbf{w}\|_1$, whose diamond constraint geometry promotes exact zeros and feature sparsity [`tibshirani1996lasso`; `murphy2022pml`].

## 5. Fundamental Principles

### Numerical Stability and Logarithm Domain Restrictions
Because $\ln(0) = -\infty$, evaluating naive BCE at $\hat{p} \in \{0, 1\}$ violates the logarithm domain, while computing $e^{z}$ for large logits (such as $z = 1000$) overflows IEEE-754 double precision (`> 1.8e308`). Numerically stable computation operates directly on unconstrained logits [`goodfellow2016dl`, Sec. 4.1] via $\max(z, 0) - z y + \ln(1 + e^{-|z|})$ for binary targets and the log-sum-exp shift $m + \ln\sum_j e^{z_j - m}$ ($m = \max_j z_j$) for multiclass logits.

### Gradient Descent, Learning Rates, and Optimization Limits
Constant-step **gradient descent** updates $\boldsymbol{\theta}^{(t+1)} = \boldsymbol{\theta}^{(t)} - \eta \nabla J(\boldsymbol{\theta}^{(t)})$ [`boyd2004convex`; `goodfellow2016dl`]. On a 1D convex quadratic with curvature $a > 0$, convergence holds if and only if $0 < \eta < 2/a$; larger step sizes oscillate or diverge exponentially. Crucially, **minimizing training loss does not guarantee generalization**: optimization acts solely on empirical training cost, whereas predictive utility depends on expected risk over unseen data [`goodfellow2016dl`, Sec. 8.1].

## 6. Relevant Algorithms

1. **Exact MSE, MAE, and MAE Subgradient Evaluators:** Implements explicit subgradient selection $g_0 \in [-1, 1]$ (default 0.0) at $r_i = 0$.
2. **Strict-Domain vs. Clipped BCE and Logit-Stable BCE/CCE:** Enforces $(0, 1)$ strictly when `eps=None` and provides overflow-safe logit identities.
3. **Regularized 1D MSE and 1D Quadratic Gradient Descent:** Tracks exact contraction factor $1 - \eta a$, parameter trajectory, and overflow detection.

## 7. Detailed Equations

1. **MSE and MAE:** $\mathcal{L}_{\text{MSE}} = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2$, $\mathcal{L}_{\text{MAE}} = \frac{1}{n}\sum_{i=1}^{n}|\hat{y}_i - y_i|$.
2. **Logit-Stable BCE:** $\ell_{\text{BCE}}(y, z) = \max(z, 0) - z y + \ln(1 + e^{-|z|})$.
3. **Log-Sum-Exp CCE:** $\ell_{\text{CCE}}(c, \mathbf{z}) = m + \ln\!\big(\sum_j e^{z_j - m}\big) - z_c$ where $m = \max_j z_j$.
4. **1D Quadratic GD Recurrence ($f(x) = \frac{1}{2}a(x - x^*)^2$, $a > 0$):** $x_t = x^* + (1 - \eta a)^t (x_0 - x^*)$.

## 8. Worked Examples

### Example 1: Outlier Sensitivity (MSE vs. MAE)
With targets $y = (0, 0, 0, 0)$ and predictions $\hat{y} = (0, 0, 0, 10)$, MAE equals $(0+0+0+10)/4 = 2.5$, whereas MSE equals $(0+0+0+100)/4 = 25.0$ (10 times larger due to quadratic scaling).

### Example 2: Cross-Entropy and Shift Invariance
For $y = (1, 0)$ and $\hat{p} = (0.8, 0.2)$, $\mathcal{L}_{\text{BCE}} = -\ln(0.8) \approx 0.2231$ nats. Uniform logits $(1,1,1)$ across 3 classes give $\hat{p}_c = 1/3$ and $\mathcal{L}_{\text{CCE}} = \ln 3 \approx 1.0986$ nats. Shifting binary logits $[2, 0]$ to $[1002, 1000]$ yields identical loss $\ln(1 + e^{-2}) \approx 0.1269$ without overflow.

### Example 3: Convex Quadratic Gradient Descent Regimes
For $f(x) = \frac{1}{2}(2)(x - 3)^2 = (x - 3)^2$ ($a = 2, x^* = 3$): setting $\eta = 0.25$ from $x_0 = 7$ gives contraction factor 0.5 and trajectory $7 \to 5 \to 4 \to 3.5$ with final loss 0.25; setting $\eta = 2/a = 1.0$ from $x_0 = 5$ gives contraction factor $-1.0$ and non-convergent oscillation $5 \to 1 \to 5$.

## 9. Assumptions

All cross-entropy formulas use natural logarithms (nats), bias parameters are excluded from $L_1$/$L_2$ norm penalties by convention, and the exact stability threshold $0 < \eta < 2/a$ applies to constant-step gradient descent on a 1D strongly convex quadratic.

## 10. Common Misconceptions

1. **"Zero training loss guarantees strong generalization."** Incorrect: empirical loss minimization on finite noisy data can memorize noise and worsen test risk [`goodfellow2016dl`].
2. **"MAE cannot be optimized with first-order methods because $|r|$ has a kink at 0."** Incorrect: convex subgradient methods handle isolated non-differentiable points cleanly [`boyd2004convex`].
3. **"Probability clipping equals logit-stable BCE."** Incorrect: clipping distorts gradients at the boundary, whereas log-sum-exp preserves exact mathematical gradients without overflow.

## 11. Limitations and Failure Modes

Evaluating naive BCE at $\hat{p} \in \{0, 1\}$ triggers logarithm domain failure. Step sizes exceeding $2/a$ cause exponential divergence $|x_t - x^*| \to \infty$. On non-convex objectives, $\nabla J(\boldsymbol{\theta}) = \mathbf{0}$ holds at saddle points and suboptimal local minima as well as global optima.

## 12. Connections to Other Concepts

Extends `supervised-learning` and `math.calculus.derivative-intro`; directly underpins `neural-networks` (backpropagating loss gradients) and `model-evaluation` (separating optimization surrogates from evaluation metrics).

## 13. In-Text Citation Keys

`bishop2006prml`, `hastie2009esl`, `goodfellow2016dl`, `murphy2022pml`, `ma2026cs229`, `vapnik1999slt`, `boyd2004convex`, `hoerl1970ridge`, `tibshirani1996lasso`, `shannon1948communication`, `kullback1951information`, `chai2014rmse`.

## 14. Summary

Loss functions formalize prediction error and guide iterative optimization via gradients and subgradients. Sound objective design coordinates outlier robustness, convexity, $L_1$/$L_2$ regularization, and overflow-safe log-sum-exp arithmetic while recognizing that minimizing training loss never guarantees generalization.
