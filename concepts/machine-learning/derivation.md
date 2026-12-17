# Derivations and Rigorous Reasoning: Machine Learning

- **Concept ID:** `artificial-intelligence.fundamentals.machine-learning`
- **Version:** `0.1.0`

This document presents (1) a formal derivation of the squared-error bias–variance–noise decomposition and (2) structured conceptual reasoning for Empirical Risk Minimization (ERM) and inductive bias, where foundational learning frameworks are analyzed structurally rather than derived from a single algebraic identity.

---

## Derivation 1: Bias–Variance–Noise Decomposition of Expected Squared Error

### Starting Equation
Consider a fixed query input $\mathbf{x}_0 \in \mathcal{X}$ with noisy target realization $y = f(\mathbf{x}_0) + \varepsilon$ and a random prediction $\hat{f}_D(\mathbf{x}_0)$ produced by a learning algorithm trained on a random dataset $D \sim P^n$. We decompose the expected squared prediction error:
$$\operatorname{MSE}(\mathbf{x}_0) = \mathbb{E}_{D, \varepsilon}\Big[\big(y - \hat{f}_D(\mathbf{x}_0)\big)^2\Big].$$

### Symbol Definitions
- $f(\mathbf{x}_0) \in \mathbb{R}$: deterministic true conditional mean $\mathbb{E}[y \mid \mathbf{x}_0]$.
- $\varepsilon$: zero-mean random observation noise at $\mathbf{x}_0$.
- $\sigma^2 = \operatorname{Var}(\varepsilon) = \mathbb{E}[\varepsilon^2] \ge 0$: irreducible noise variance.
- $\hat{f}_D(\mathbf{x}_0)$: predictor evaluated at $\mathbf{x}_0$ after fitting on random training sample $D$.
- $\bar{f}(\mathbf{x}_0) = \mathbb{E}_D[\hat{f}_D(\mathbf{x}_0)]$: mean prediction across all training-set draws $D$.

### Assumptions
1. Additive noise model $y = f(\mathbf{x}_0) + \varepsilon$ with $\mathbb{E}[\varepsilon] = 0$ and $\operatorname{Var}(\varepsilon) = \sigma^2 < \infty$.
2. Independence of test noise $\varepsilon$ and training sample $D$, ensuring $\mathbb{E}_{D,\varepsilon}[\varepsilon \cdot g(D)] = \mathbb{E}[\varepsilon]\,\mathbb{E}_D[g(D)] = 0$ for any integrable $g(D)$.
3. Finite second moment $\mathbb{E}_D[\hat{f}_D(\mathbf{x}_0)^2] < \infty$.

### Step-by-Step Derivation
Substitute $y = f(\mathbf{x}_0) + \varepsilon$ and omit the fixed argument $\mathbf{x}_0$ for clarity:

1. **Separate irreducible noise from estimation error:** Expanding the square gives
   $$\mathbb{E}_{D,\varepsilon}\big[(f + \varepsilon - \hat{f}_D)^2\big] = \mathbb{E}_{D,\varepsilon}\big[(f - \hat{f}_D)^2 + 2\varepsilon(f - \hat{f}_D) + \varepsilon^2\big].$$
   By linearity of expectation and independence of $\varepsilon$ and $D$, the cross term vanishes: $\mathbb{E}_{D,\varepsilon}[2\varepsilon(f - \hat{f}_D)] = 2\,\mathbb{E}[\varepsilon]\,\mathbb{E}_D[f - \hat{f}_D] = 0$, while $\mathbb{E}[\varepsilon^2] = \sigma^2$, leaving $\operatorname{MSE}(\mathbf{x}_0) = \mathbb{E}_D[(f - \hat{f}_D)^2] + \sigma^2$.
2. **Add and subtract the mean predictor $\bar{f} = \mathbb{E}_D[\hat{f}_D]$:**
   $$(f - \hat{f}_D)^2 = \big((f - \bar{f}) + (\bar{f} - \hat{f}_D)\big)^2 = (f - \bar{f})^2 + 2(f - \bar{f})(\bar{f} - \hat{f}_D) + (\bar{f} - \hat{f}_D)^2.$$
3. **Take expectation over $D$:** Because $(f - \bar{f})$ is constant with respect to $D$, it factors out of the cross term:
   $$\mathbb{E}_D\big[2(f - \bar{f})(\bar{f} - \hat{f}_D)\big] = 2(f - \bar{f})\big(\bar{f} - \mathbb{E}_D[\hat{f}_D]\big) = 0.$$
4. **Identify bias and variance:** Observing $(f - \bar{f})^2 = (\bar{f} - f)^2$ and $\mathbb{E}_D[(\hat{f}_D - \bar{f})^2] = \operatorname{Var}_D(\hat{f}_D)$ yields the final identity.

### Domain Restrictions
Valid for real-valued square-integrable predictors under squared-error loss with independent additive noise. This additive form does **not** hold unchanged for 0–1 classification loss or MAE.

### Final Result
$$\mathbb{E}_{D,\varepsilon}\Big[\big(y - \hat{f}_D(\mathbf{x}_0)\big)^2\Big] = \big(\mathbb{E}_D[\hat{f}_D(\mathbf{x}_0)] - f(\mathbf{x}_0)\big)^2 + \operatorname{Var}_D\big(\hat{f}_D(\mathbf{x}_0)\big) + \sigma^2.$$

### Scientific Interpretation
No learning algorithm can reduce expected squared error below the irreducible noise floor $\sigma^2$. Restricting $\mathcal{H}$ generally lowers $\operatorname{Var}_D$ at the cost of higher $\text{Bias}^2$, whereas expanding $\mathcal{H}$ reduces $\text{Bias}^2$ while elevating $\operatorname{Var}_D$.

### Special Cases and Limitations
A constant predictor $\hat{f}_D \equiv c$ has $\operatorname{Var}_D = 0$ and error $(c - f)^2 + \sigma^2$; an unbiased estimator ($\bar{f} = f$) has $\text{Bias}^2 = 0$ and error $\operatorname{Var}_D + \sigma^2$. In modern overparameterized models, test risk need not follow a single U-shaped curve in raw parameter count (`ma2026cs229`).

### References
`geman1992biasvariance`, `hastie2009esl` (Sec. 7.3), `bishop2006prml` (Sec. 3.2), `ma2026cs229` (Sec. 8.1).

---

## Conceptual Reasoning 2: Why ERM Requires Inductive Bias

Rather than a calculus derivation, the necessity of inductive bias follows from decomposing excess risk relative to the Bayes optimal risk $R^* = \inf_{h} R(h)$ [`shalevshwartz2014uml`, Ch. 5]:
$$R(\hat{h}_{\text{ERM}}) - R^* = \underbrace{\Big(\inf_{h \in \mathcal{H}} R(h) - R^*\Big)}_{\text{Approximation error}} + \underbrace{\Big(R(\hat{h}_{\text{ERM}}) - \inf_{h \in \mathcal{H}} R(h)\Big)}_{\text{Estimation error}}.$$

If $\mathcal{H}$ contains all measurable functions over a large domain $\mathcal{X}$, approximation error vanishes, yet for any finite training set $S$ with $|S| < |\mathcal{X}|$, infinitely many zero-empirical-risk hypotheses disagree arbitrarily on $\mathcal{X} \setminus S$. Wolpert (`wolpert1996nfl`) established mathematically that under uniform averaging over all target functions, every algorithm achieves identical off-training-set risk. Imposing a restricted hypothesis space or regularization preference trades potential approximation error for bounded estimation error so empirical risk concentrates around true risk uniformly over $\mathcal{H}$ [`vapnik1999slt`; `shalevshwartz2014uml`].
