# Mathematical Derivations: Supervised Learning

- **Concept ID:** `artificial-intelligence.fundamentals.supervised-learning`
- **Version:** `0.1.0`

## Derivation 1: Closed-Form Ordinary Least Squares (Normal Equations)

### Starting Equation
Given design matrix $\mathbf{X} \in \mathbb{R}^{n \times p}$ and target vector $\mathbf{y} \in \mathbb{R}^n$, minimize the residual sum of squares:
$$S(\boldsymbol{\beta}) = \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 = (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^{\top}(\mathbf{y} - \mathbf{X}\boldsymbol{\beta}).$$

### Symbol Definitions
- $\mathbf{X} \in \mathbb{R}^{n \times p}$: design matrix ($n$ observations, $p$ parameters including optional intercept column).
- $\mathbf{y} \in \mathbb{R}^n$: continuous target vector.
- $\boldsymbol{\beta} \in \mathbb{R}^p$: unknown parameter vector.

### Assumptions
1. $n \ge p$ and $\operatorname{rank}(\mathbf{X}) = p$ (columns of $\mathbf{X}$ are linearly independent).
2. All entries of $\mathbf{X}$ and $\mathbf{y}$ are finite real numbers.

### Intermediate Steps
1. **Expand the quadratic form:**
   $$S(\boldsymbol{\beta}) = \mathbf{y}^{\top}\mathbf{y} - \mathbf{y}^{\top}\mathbf{X}\boldsymbol{\beta} - \boldsymbol{\beta}^{\top}\mathbf{X}^{\top}\mathbf{y} + \boldsymbol{\beta}^{\top}\mathbf{X}^{\top}\mathbf{X}\boldsymbol{\beta} = \mathbf{y}^{\top}\mathbf{y} - 2\boldsymbol{\beta}^{\top}\mathbf{X}^{\top}\mathbf{y} + \boldsymbol{\beta}^{\top}\mathbf{X}^{\top}\mathbf{X}\boldsymbol{\beta},$$
   because the scalar $\mathbf{y}^{\top}\mathbf{X}\boldsymbol{\beta}$ equals its transpose $\boldsymbol{\beta}^{\top}\mathbf{X}^{\top}\mathbf{y}$.
2. **Differentiate with respect to $\boldsymbol{\beta}$** using $\nabla_{\boldsymbol{\beta}}(\boldsymbol{\beta}^{\top}\mathbf{a}) = \mathbf{a}$ and $\nabla_{\boldsymbol{\beta}}(\boldsymbol{\beta}^{\top}\mathbf{A}\boldsymbol{\beta}) = 2\mathbf{A}\boldsymbol{\beta}$ for symmetric $\mathbf{A} = \mathbf{X}^{\top}\mathbf{X}$:
   $$\nabla_{\boldsymbol{\beta}} S(\boldsymbol{\beta}) = -2\mathbf{X}^{\top}\mathbf{y} + 2\mathbf{X}^{\top}\mathbf{X}\boldsymbol{\beta}.$$
3. **First-order optimality condition ($\nabla_{\boldsymbol{\beta}} S(\hat{\boldsymbol{\beta}}) = \mathbf{0}$):** $\mathbf{X}^{\top}\mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{X}^{\top}\mathbf{y}$.
4. **Second-order convexity check:** The Hessian is $2\mathbf{X}^{\top}\mathbf{X}$. For any non-zero $\mathbf{v} \in \mathbb{R}^p$, $\mathbf{v}^{\top}\mathbf{X}^{\top}\mathbf{X}\mathbf{v} = \|\mathbf{X}\mathbf{v}\|_2^2 > 0$ because $\operatorname{rank}(\mathbf{X}) = p$. Thus $\mathbf{X}^{\top}\mathbf{X}$ is strictly positive definite, invertible, and $\hat{\boldsymbol{\beta}}$ is the unique global minimizer.

### Domain Restrictions and Final Result
Valid if and only if $\operatorname{rank}(\mathbf{X}) = p$ (in 1D simple regression, $S_{xx} = \sum(x_i - \bar{x})^2 > 0$):
$$\hat{\boldsymbol{\beta}} = (\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}\mathbf{y}.$$

### Scientific Interpretation, Special Cases, and Limitations
Geometrically, $\hat{\mathbf{y}} = \mathbf{X}\hat{\boldsymbol{\beta}}$ is the orthogonal projection of $\mathbf{y}$ onto the column space of $\mathbf{X}$ ($\mathbf{X}^{\top}(\mathbf{y} - \hat{\mathbf{y}}) = \mathbf{0}$). When $y$ is constant, $\hat{w}_1 = 0$ and $\hat{w}_0 = \bar{y}$ remain defined while $R^2$ is undefined ($\operatorname{SST} = 0$). Under near-collinearity, forming $\mathbf{X}^{\top}\mathbf{X}$ squares the condition number and inflates estimation variance [`hastie2009esl`; `bishop2006prml`].

---

## Derivation 2: Sigmoid Derivative and Logistic Regression Log-Likelihood Gradient

### Starting Equations
Let $\sigma(z) = (1 + e^{-z})^{-1}$ with linear score $z_i = w_0 + \mathbf{w}^{\top}\mathbf{x}_i$ and probability $p_i = \sigma(z_i)$. Under conditional Bernoulli observations $y_i \in \{0, 1\}$, minimize the mean negative log-likelihood:
$$\mathcal{L}(w_0, \mathbf{w}) = -\frac{1}{n}\sum_{i=1}^{n}\big[y_i \ln p_i + (1 - y_i)\ln(1 - p_i)\big].$$

### Symbol Definitions
- $\mathbf{x}_i \in \mathbb{R}^d$: feature vector for observation $i$.
- $y_i \in \{0, 1\}$: binary class label.
- $w_0 \in \mathbb{R}$, $\mathbf{w} \in \mathbb{R}^d$: bias and weight parameters.
- $p_i = \sigma(z_i) \in (0, 1)$: predicted positive-class probability.

### Assumptions
All $\mathbf{x}_i$ are finite, $y_i \in \{0, 1\}$, and outcomes are conditionally independent Bernoulli draws given $\mathbf{x}_i$.

### Intermediate Steps
1. **Derivative of the logistic sigmoid:**
   $$\sigma'(z) = \frac{d}{dz}(1 + e^{-z})^{-1} = \frac{e^{-z}}{(1 + e^{-z})^2} = \frac{1}{1 + e^{-z}}\cdot\frac{e^{-z}}{1 + e^{-z}} = \sigma(z)\big(1 - \sigma(z)\big).$$
2. **Gradient of single-example loss $\ell_i$ with respect to $z_i$:** By the chain rule,
   $$\frac{\partial \ell_i}{\partial z_i} = \left(-\frac{y_i}{p_i} + \frac{1 - y_i}{1 - p_i}\right)\frac{dp_i}{dz_i} = \frac{p_i - y_i}{p_i(1 - p_i)} \cdot p_i(1 - p_i) = p_i - y_i.$$
3. **Parameter gradients:** Using $\partial z_i / \partial w_0 = 1$ and $\nabla_{\mathbf{w}} z_i = \mathbf{x}_i$, averaging over $n$ observations yields the final gradient expressions.
4. **Decision boundary inversion:** Setting $\sigma(w_0 + \mathbf{w}^{\top}\mathbf{x}) = \tau \in (0, 1)$ and solving for the linear score yields $w_0 + \mathbf{w}^{\top}\mathbf{x} = \ln(\tau/(1 - \tau))$.

### Domain Restrictions and Final Result
Valid for all finite $(w_0, \mathbf{w})$ and decision thresholds $0 < \tau < 1$:
$$\frac{\partial \mathcal{L}}{\partial w_0} = \frac{1}{n}\sum_{i=1}^{n}(p_i - y_i), \qquad \nabla_{\mathbf{w}}\mathcal{L} = \frac{1}{n}\sum_{i=1}^{n}(p_i - y_i)\mathbf{x}_i.$$

### Scientific Interpretation, Special Cases, and Limitations
The gradient mirrors the OLS residual-times-feature form $(p_i - y_i)\mathbf{x}_i$ because the logit is the canonical link of the Bernoulli exponential family [`ma2026cs229`]. Although $\mathcal{L}$ is convex in $(w_0, \mathbf{w})$, if training classes are strictly linearly separable, the infimum is approached only as $\|\mathbf{w}\| \to \infty$ unless regularized [`bishop2006prml`, Sec. 4.3.2; `murphy2022pml`, Sec. 10.2.3].

### References
`cox1958binary`, `bishop2006prml` (Sec. 3.1, 4.3.2), `hastie2009esl` (Sec. 3.2, 4.4), `ma2026cs229` (Sec. 1.2, 2.1, 3.2).
