# Mathematical Derivations: Loss Functions

- **Concept ID:** `artificial-intelligence.fundamentals.loss-functions`
- **Version:** `0.1.0`

## Derivation 1: Overflow-Safe Logit Binary Cross-Entropy Identity

### Starting Equation
Given binary label $y \in \{0, 1\}$ and real logit $z \in \mathbb{R}$ with predicted probability $\hat{p} = \sigma(z) = (1 + e^{-z})^{-1}$:
$$\ell_{\text{BCE}}(y, z) = -y \ln\sigma(z) - (1 - y)\ln\big(1 - \sigma(z)\big).$$

### Symbol Definitions and Assumptions
$y \in \{0, 1\}$ is an integer binary target; $z \in \mathbb{R}$ is any finite real logit; logarithms use base $e$.

### Intermediate Steps
1. Observe $1 - \sigma(z) = \frac{e^{-z}}{1 + e^{-z}}$, so $-\ln\sigma(z) = \ln(1 + e^{-z})$ and $-\ln(1 - \sigma(z)) = z + \ln(1 + e^{-z})$.
2. Substitute into $\ell_{\text{BCE}}(y, z)$:
   $$\ell_{\text{BCE}}(y, z) = y\ln(1 + e^{-z}) + (1 - y)\big(z + \ln(1 + e^{-z})\big) = z - z y + \ln(1 + e^{-z}).$$
3. For $z < 0$, factor out $e^{-z}$: $z + \ln(1 + e^{-z}) = z - z + \ln(1 + e^z) = \ln(1 + e^{-|z|})$. For $z \ge 0$, $z + \ln(1 + e^{-z}) = \max(z, 0) + \ln(1 + e^{-|z|})$.

### Domain Restrictions, Final Result, and Interpretation
Valid for all finite $z \in \mathbb{R}$ (eliminating the open $(0, 1)$ probability restriction):
$$\ell_{\text{BCE}}(y, z) = \max(z, 0) - z y + \ln\big(1 + e^{-|z|}\big).$$
Because $-|z| \le 0$, $e^{-|z|} \in (0, 1]$ never overflows, and `math.log1p` preserves full floating-point precision when $|z|$ is large [`goodfellow2016dl`, Sec. 4.1].

---

## Derivation 2: Gradient Descent Stability Condition on a 1D Convex Quadratic

### Starting Equation
Consider $f(x) = \frac{1}{2}a(x - x^*)^2$ with curvature $a > 0$, minimizer $x^* \in \mathbb{R}$, derivative $f'(x) = a(x - x^*)$, and constant-step update $x_{t+1} = x_t - \eta f'(x_t)$ ($\eta > 0$).

### Symbol Definitions and Assumptions
$a > 0$ is scalar second derivative (curvature); $x_0 \in \mathbb{R}$ is finite initial iterate; $\eta > 0$ is fixed learning rate.

### Intermediate Steps
1. Subtract $x^*$ from both sides: $x_{t+1} - x^* = (1 - \eta a)(x_t - x^*)$.
2. By induction over $t \ge 0$:
   $$x_t - x^* = (1 - \eta a)^t (x_0 - x^*), \qquad f(x_t) = (1 - \eta a)^{2t} f(x_0).$$
3. Let contraction factor $\rho = 1 - \eta a$. Then $|\rho| < 1 \iff -1 < 1 - \eta a < 1 \iff 0 < \eta < 2/a$.

### Domain Restrictions, Final Result, and Special Cases
Convergence from arbitrary $x_0$ holds if and only if $0 < \eta < 2/a$. Special regimes: $0 < \eta < 1/a$ (monotonic geometric convergence), $\eta = 1/a$ (exact 1-step convergence), $1/a < \eta < 2/a$ (damped oscillation), $\eta = 2/a$ (sustained periodic oscillation $\rho = -1$), and $\eta > 2/a$ (exponential divergence). In $d$ dimensions, ill-conditioned Hessians ($\lambda_{\max} \gg \lambda_{\min}$) limit $\eta < 2/\lambda_{\max}$ and slow descent along flat directions [`boyd2004convex`, Sec. 9.3; `goodfellow2016dl`, Sec. 4.2–4.3].

---

## Derivation 3: Subdifferential of Mean Absolute Error

### Starting Equation and Assumptions
For $\mathcal{L}_{\text{MAE}}(\hat{\mathbf{y}}) = \frac{1}{n}\sum_{i=1}^{n}|\hat{y}_i - y_i|$ with residual $r_i = \hat{y}_i - y_i$ and finite real vectors of length $n \ge 1$, classical derivatives exist for $r_i \ne 0$: $\partial |r_i|/\partial \hat{y}_i = \operatorname{sign}(r_i)$.

### Subgradient Condition at $r_i = 0$ and Final Result
At $r_i = 0$, the convex subgradient inequality $|u| \ge 0 + s(u - 0) = su$ holds for every $u \in \mathbb{R}$ if and only if $s \in [-1, 1]$. Hence:
$$\partial_{\hat{y}_i}\mathcal{L}_{\text{MAE}} = \begin{cases} \{+1/n\} & r_i > 0, \\ [-1/n, +1/n] & r_i = 0, \\ \{-1/n\} & r_i < 0, \end{cases}$$
justifying deterministic choice `zero_subgrad / n` for any fixed `zero_subgrad` $\in [-1, 1]$ [`boyd2004convex`].

### References
`boyd2004convex` (Sec. 3.1, 9.3), `goodfellow2016dl` (Sec. 4.1–4.3, 8.1), `hoerl1970ridge`, `tibshirani1996lasso`, `shannon1948communication`, `kullback1951information`.
