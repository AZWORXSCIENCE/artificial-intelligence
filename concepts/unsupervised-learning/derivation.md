# Mathematical Derivations: Unsupervised Learning

- **Concept ID:** `artificial-intelligence.fundamentals.unsupervised-learning`
- **Version:** `0.1.0`

## Derivation 1: Optimal Centroid Update and Monotonic Descent in Lloyd's K-Means

### Starting Equation
For a fixed non-empty cluster $C_k \subseteq \{\mathbf{x}_1, \dots, \mathbf{x}_n\} \subset \mathbb{R}^d$, find the center $\mathbf{m} \in \mathbb{R}^d$ minimizing the cluster distortion:
$$J_k(\mathbf{m}) = \sum_{\mathbf{x}_i \in C_k} \|\mathbf{x}_i - \mathbf{m}\|_2^2 = \sum_{\mathbf{x}_i \in C_k} (\mathbf{x}_i - \mathbf{m})^{\top}(\mathbf{x}_i - \mathbf{m}).$$

### Symbol Definitions
- $C_k$: set of observations assigned to cluster $k$ with size $|C_k| \ge 1$.
- $\mathbf{x}_i \in \mathbb{R}^d$: observation feature vector.
- $\mathbf{m} \in \mathbb{R}^d$: candidate cluster center; $\boldsymbol{\mu}_k = \frac{1}{|C_k|}\sum_{\mathbf{x}_i \in C_k}\mathbf{x}_i$: cluster arithmetic mean.

### Assumptions
$|C_k| \ge 1$ (non-empty cluster) and all $\mathbf{x}_i \in \mathbb{R}^d$ are finite.

### Intermediate Steps
1. **Expand around the cluster mean $\boldsymbol{\mu}_k$:** Write $\mathbf{x}_i - \mathbf{m} = (\mathbf{x}_i - \boldsymbol{\mu}_k) + (\boldsymbol{\mu}_k - \mathbf{m})$:
   $$J_k(\mathbf{m}) = \sum_{\mathbf{x}_i \in C_k}\|\mathbf{x}_i - \boldsymbol{\mu}_k\|_2^2 + 2(\boldsymbol{\mu}_k - \mathbf{m})^{\top}\underbrace{\sum_{\mathbf{x}_i \in C_k}(\mathbf{x}_i - \boldsymbol{\mu}_k)}_{\mathbf{0}} + |C_k|\,\|\boldsymbol{\mu}_k - \mathbf{m}\|_2^2.$$
2. **Eliminate cross term:** By definition of the mean, $\sum_{\mathbf{x}_i \in C_k}(\mathbf{x}_i - \boldsymbol{\mu}_k) = \mathbf{0}$.
3. **Verify unique minimum:** Because $|C_k|\|\boldsymbol{\mu}_k - \mathbf{m}\|_2^2 \ge 0$ with equality if and only if $\mathbf{m} = \boldsymbol{\mu}_k$, the cluster mean uniquely minimizes $J_k(\mathbf{m})$.
4. **Monotonicity:** Assignment to nearest fixed centers cannot increase $J$, and updating centers to cluster means cannot increase $J$. Since $J \ge 0$ and at most $K^n$ partitions exist, deterministic Lloyd's algorithm terminates finitely [`lloyd1982pcm`; `arthur2007kmeanspp`].

### Domain Restrictions, Final Result, and Limitations
Valid for $|C_k| \ge 1$: $\arg\min_{\mathbf{m}} J_k(\mathbf{m}) = \boldsymbol{\mu}_k$. If $|C_k| = 0$ (empty cluster), $\boldsymbol{\mu}_k$ is undefined and requires an explicit policy (`error` or `keep`). Monotonicity guarantees convergence only to a *local* stationary partition, not the global optimum of $J$.

---

## Derivation 2: Maximum Variance and Minimum Reconstruction Error in 2D PCA

### Starting Equation
Let $\tilde{\mathbf{x}}_i = \mathbf{x}_i - \bar{\mathbf{x}} \in \mathbb{R}^2$ ($i = 1, \dots, n$) be mean-centered observations with covariance matrix $\mathbf{S} = \frac{1}{n - \text{ddof}}\sum_{i=1}^{n}\tilde{\mathbf{x}}_i\tilde{\mathbf{x}}_i^{\top}$ ($\text{ddof} \in \{0, 1\}$, $n > \text{ddof}$). Maximize projected variance over unit vectors $\mathbf{u} \in \mathbb{R}^2$ ($\mathbf{u}^{\top}\mathbf{u} = 1$):
$$V(\mathbf{u}) = \frac{1}{n - \text{ddof}}\sum_{i=1}^{n}(\tilde{\mathbf{x}}_i^{\top}\mathbf{u})^2 = \mathbf{u}^{\top}\mathbf{S}\mathbf{u}.$$

### Symbol Definitions
- $\tilde{\mathbf{x}}_i \in \mathbb{R}^2$: mean-centered 2D observation vector.
- $\mathbf{S} = \begin{pmatrix} a & b \\ b & c \end{pmatrix}$: symmetric positive semidefinite $2 \times 2$ covariance matrix.
- $\mathbf{u}_1, \mathbf{u}_2 \in \mathbb{R}^2$: orthonormal principal component eigenvectors with eigenvalues $\lambda_1 \ge \lambda_2 \ge 0$.

### Assumptions
$n > \text{ddof}$ and all entries of $\mathbf{X}$ are finite real numbers.

### Intermediate Steps
1. **Lagrangian formulation:** Introduce multiplier $\lambda \in \mathbb{R}$ for $\mathcal{L}(\mathbf{u}, \lambda) = \mathbf{u}^{\top}\mathbf{S}\mathbf{u} - \lambda(\mathbf{u}^{\top}\mathbf{u} - 1)$.
2. **Stationarity ($\nabla_{\mathbf{u}}\mathcal{L} = \mathbf{0}$):** Since $\mathbf{S} = \mathbf{S}^{\top}$, $2\mathbf{S}\mathbf{u} - 2\lambda\mathbf{u} = \mathbf{0} \implies \mathbf{S}\mathbf{u} = \lambda\mathbf{u}$, and $V(\mathbf{u}) = \mathbf{u}^{\top}\mathbf{S}\mathbf{u} = \lambda$. Thus maximum projected variance is achieved by $\mathbf{u}_1$ with largest eigenvalue $\lambda_1$ [`hotelling1933pca`; `bishop2006prml`].
3. **Closed-form $2 \times 2$ eigenvalues:** Solving $\det(\mathbf{S} - \lambda\mathbf{I}) = (a-\lambda)(c-\lambda) - b^2 = 0$ yields:
   $$\lambda_{1,2} = \frac{(a + c) \pm \sqrt{(a - c)^2 + 4b^2}}{2}, \qquad \lambda_1 \ge \lambda_2 \ge 0.$$
4. **Equivalence to minimum orthogonal reconstruction error:** Expanding $\tilde{\mathbf{x}}_i = (\tilde{\mathbf{x}}_i^{\top}\mathbf{u}_1)\mathbf{u}_1 + (\tilde{\mathbf{x}}_i^{\top}\mathbf{u}_2)\mathbf{u}_2$, keeping only $\mathbf{u}_1$ leaves residual $(\tilde{\mathbf{x}}_i^{\top}\mathbf{u}_2)\mathbf{u}_2$, whose mean squared error is:
   $$\operatorname{MSE}_{\text{1D}} = \frac{1}{n}\sum_{i=1}^{n}(\tilde{\mathbf{x}}_i^{\top}\mathbf{u}_2)^2 = \frac{n - \text{ddof}}{n}\,\mathbf{u}_2^{\top}\mathbf{S}\mathbf{u}_2 = \frac{n - \text{ddof}}{n}\,\lambda_2.$$
   Since $\lambda_1 + \lambda_2 = \operatorname{tr}(\mathbf{S})$ is invariant, maximizing $\lambda_1$ identically minimizes $\lambda_2$ and hence minimizes rank-1 reconstruction MSE [`pearson1901pca`; `jolliffe2016pca`].

### Domain Restrictions, Final Result, and Special Cases
Final result: $\mathbf{S}\mathbf{u}_k = \lambda_k\mathbf{u}_k$ with $\operatorname{MSE}_{\text{1D}} = \frac{n - \text{ddof}}{n}\lambda_2$. Special cases: sign ambiguity ($\pm\mathbf{u}_k$ are equivalent), isotropic tie ($\lambda_1 = \lambda_2 \iff a = c, b = 0$, rotationally non-unique axes), and zero total variance ($\lambda_1 = \lambda_2 = 0$, explained variance ratios undefined $0/0$).

### Scientific Interpretation
Pearson's geometric minimum-error line and Hotelling's statistical maximum-variance axis coincide identically in Euclidean space, providing an optimal linear rank-1 summary of sample covariance.

### References
`lloyd1982pcm`, `arthur2007kmeanspp`, `pearson1901pca`, `hotelling1933pca`, `jolliffe2016pca`, `bishop2006prml` (Sec. 9.1, 12.1), `hastie2009esl` (Sec. 14.3.6, 14.5.1).
