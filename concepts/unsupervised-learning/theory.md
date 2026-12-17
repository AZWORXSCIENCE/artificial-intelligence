# Unsupervised Learning

## 1. Concept Identity

- **Concept ID:** `artificial-intelligence.fundamentals.unsupervised-learning`
- **Title:** Unsupervised Learning
- **Domain:** `artificial-intelligence`
- **Level:** `intermediate`
- **Version:** `0.1.0`
- **Prerequisites:** `artificial-intelligence.fundamentals.machine-learning`, `math.geometry.vectors-2d`, `statistics.descriptive.summary`
- **Validation Level:** `L0`

## 2. Introduction and Motivation

In exploratory science, observations frequently arrive without ground-truth labels: only a data matrix $\mathbf{X} = [\mathbf{x}_1, \dots, \mathbf{x}_n]^{\top} \in \mathbb{R}^{n \times d}$ is available. **Unsupervised learning** constructs geometric or statistical summaries directly from input coordinates—most canonically by grouping nearby observations (**clustering**) or projecting vectors onto informative low-dimensional linear subspaces (**dimensionality reduction**) [`hastie2009esl`; `bishop2006prml`]. Because no external target defines correctness, unsupervised outputs must be interpreted strictly relative to the chosen metric, feature scaling, and downstream scientific purpose [`vonluxburg2012clustering`].

## 3. Scientific Definitions

An **unlabeled dataset** is a finite collection $\{\mathbf{x}_i\}_{i=1}^{n} \subset \mathbb{R}^d$ without target labels. Pairwise separation is quantified by a **dissimilarity** measure; the **Euclidean ($L_2$) distance** $d_2(\mathbf{x}, \mathbf{z}) = \sqrt{\sum_{j=1}^{d}(x_j - z_j)^2}$ is a proper metric satisfying non-negativity, identity of indiscernibles, symmetry, and the triangle inequality. **Feature scaling (z-score standardization)** transforms each feature column via $z_{ij} = (x_{ij} - \mu_j)/\sigma_j$ ($\sigma_j > 0$) so arbitrary unit differences do not dominate Euclidean distances or sample covariances [`jolliffe2016pca`].

In partitioning clustering, a **cluster centroid** is the arithmetic mean $\boldsymbol{\mu}_k = \frac{1}{|C_k|}\sum_{\mathbf{x}_i \in C_k}\mathbf{x}_i$, and the **Within-Cluster Sum of Squares (WCSS / inertia)** sums squared Euclidean distances from observations to their assigned centroids [`lloyd1982pcm`; `macqueen1967kmeans`]. **Principal Component Analysis (PCA)** finds orthogonal unit directions for mean-centered data that sequentially maximize projected sample variance—equivalently minimizing mean squared orthogonal reconstruction error [`pearson1901pca`; `hotelling1933pca`; `jolliffe2016pca`].

## 4. Mathematical Foundations

*(Local supporting background: for a $2 \times 2$ symmetric matrix $\mathbf{S} = \begin{pmatrix} a & b \\ b & c \end{pmatrix}$, an eigenvector $\mathbf{u} \ne \mathbf{0}$ with eigenvalue $\lambda$ satisfies $\mathbf{S}\mathbf{u} = \lambda\mathbf{u}$. Its real eigenvalues solve $(\lambda - a)(\lambda - c) - b^2 = 0$, giving $\lambda_{1,2} = \frac{1}{2}\big((a+c) \pm \sqrt{(a-c)^2 + 4b^2}\big)$, with orthogonal eigenvectors whenever $\lambda_1 \ne \lambda_2$.)*

### K-Means Objective and Alternating Minimization
Given $K \ge 1$, K-means seeks a partition $\{C_1, \dots, C_K\}$ and centroids $\{\boldsymbol{\mu}_1, \dots, \boldsymbol{\mu}_K\}$ minimizing:
$$J(\{C_k\}, \{\boldsymbol{\mu}_k\}) = \sum_{k=1}^{K}\sum_{\mathbf{x}_i \in C_k}\|\mathbf{x}_i - \boldsymbol{\mu}_k\|_2^2.$$
Lloyd's algorithm alternates two steps [`lloyd1982pcm`; `bishop2006prml`]:
1. **Assignment step:** Assign each $\mathbf{x}_i$ to $c(i) = \arg\min_k \|\mathbf{x}_i - \boldsymbol{\mu}_k\|_2^2$ (breaking exact ties deterministically by smallest index).
2. **Update step:** Recompute each non-empty cluster centroid as the sample mean $\boldsymbol{\mu}_k = \frac{1}{|C_k|}\sum_{\mathbf{x}_i \in C_k}\mathbf{x}_i$.

### Introductory 2D Principal Component Analysis
Given mean-centered points $\tilde{\mathbf{x}}_i = \mathbf{x}_i - \bar{\mathbf{x}}$, define covariance $\mathbf{S} = \frac{1}{n - \text{ddof}}\sum_{i=1}^{n}\tilde{\mathbf{x}}_i\tilde{\mathbf{x}}_i^{\top}$ ($\text{ddof} \in \{0, 1\}$). Maximizing projected variance $\mathbf{u}^{\top}\mathbf{S}\mathbf{u}$ subject to $\|\mathbf{u}\|_2 = 1$ yields $\mathbf{S}\mathbf{u}_1 = \lambda_1\mathbf{u}_1$ for the largest eigenvalue $\lambda_1 \ge \lambda_2 \ge 0$ [`bishop2006prml`; `ma2026cs229`]. The 1D score of $\mathbf{x}_i$ is $s_{i1} = \tilde{\mathbf{x}}_i^{\top}\mathbf{u}_1$, its rank-1 reconstruction is $\hat{\mathbf{x}}_i = \bar{\mathbf{x}} + s_{i1}\mathbf{u}_1$, and the mean squared reconstruction error equals $\frac{n - \text{ddof}}{n}\lambda_2$.

## 5. Fundamental Principles

### Initialization Sensitivity and Convergence Limitations
Each step of Lloyd's algorithm cannot increase WCSS, guaranteeing finite termination because finitely many partitions exist [`arthur2007kmeanspp`]. However, $J$ is non-convex: poor initial centers can trap Lloyd's algorithm at arbitrarily bad local minima. Arthur and Vassilvitskii's **k-means++** seeding (sampling each subsequent center with probability proportional to squared distance $D(\mathbf{x})^2$ to the closest already-chosen center) achieves an $O(\log K)$ expected approximation guarantee relative to the global optimum [`arthur2007kmeanspp`].

### Cluster Validity and Why Patterns Are Not Necessarily Real Categories
Unsupervised algorithms output partitions or axes even on structureless random clouds. As von Luxburg, Williamson, and Guyon argue [`vonluxburg2012clustering`], no single domain-independent "true" clustering is definable purely from unlabeled coordinates: altering scaling, distance metrics, or $K$ yields distinct mathematically valid partitions. Unsupervised patterns therefore represent exploratory hypotheses rather than confirmed real-world categories until validated against domain theory or external tasks.

## 6. Relevant Algorithms

1. **Z-Score Standardization:** Centers each column by its mean and divides by population standard deviation, raising `ValueError` on constant zero-variance columns.
2. **Deterministic Lloyd's K-Means:** Executes from explicit initial centroids with explicit empty-cluster policies (`error` or `keep`) and deterministic smallest-index tie-breaking.
3. **Closed-Form 2D PCA:** Computes the exact $2 \times 2$ covariance matrix, closed-form eigenvalues, sign-canonicalized unit eigenvectors, explained variance ratios, scores, and rank-1 reconstruction MSE while explicitly flagging isotropic ties ($\lambda_1 = \lambda_2$) and zero-variance clouds ($\operatorname{tr}(\mathbf{S}) = 0$).

## 7. Detailed Equations

1. **Euclidean Distance:** $d_2(\mathbf{x}, \mathbf{z}) = \sqrt{\sum_{j=1}^{d}(x_j - z_j)^2}$.
2. **Within-Cluster Sum of Squares:** $J = \sum_{k=1}^{K}\sum_{\mathbf{x}_i \in C_k}\|\mathbf{x}_i - \boldsymbol{\mu}_k\|_2^2$.
3. **2D Covariance Eigenvalues:** $\lambda_{1,2} = \frac{1}{2}\Big((S_{11} + S_{22}) \pm \sqrt{(S_{11} - S_{22})^2 + 4 S_{12}^2}\Big)$.
4. **Explained Variance Ratio:** $\text{EVR}_k = \lambda_k / (\lambda_1 + \lambda_2)$ when $\lambda_1 + \lambda_2 > 0$.

## 8. Worked Examples

### Example 1: K-Means Initialization Sensitivity on a 4-Point Rectangle
Dataset: $(0, 0), (0, 2), (6, 0), (6, 2)$ with $K = 2$. From good initial centers $(0, 0)$ and $(6, 0)$, Lloyd's algorithm pairs $\{(0,0),(0,2)\}$ with centroid $(0,1)$ and $\{(6,0),(6,2)\}$ with centroid $(6,1)$, converging on iteration 2 with $\text{WCSS} = 4.0$. From poor horizontal centers $(3, 0)$ and $(3, 2)$, it assigns $\{(0,0),(6,0)\}$ and $\{(0,2),(6,2)\}$ so centroids do not move, terminating immediately at a suboptimal local minimum with $\text{WCSS} = 36.0$ (9 times worse).

### Example 2: Exact 2D PCA
Dataset: $(-2, -1), (-1, -2), (1, 2), (2, 1)$ (already zero-mean). With $\text{ddof} = 1$, $\mathbf{S} = \frac{1}{3}\begin{pmatrix} 10 & 8 \\ 8 & 10 \end{pmatrix}$, yielding eigenvalues $\lambda_1 = 6$, $\lambda_2 = 2/3$, eigenvectors $\mathbf{u}_1 = \frac{1}{\sqrt{2}}(1, 1)^{\top}$, $\mathbf{u}_2 = \frac{1}{\sqrt{2}}(1, -1)^{\top}$, $\text{EVR}_1 = 0.9$, $\text{EVR}_2 = 0.1$, and rank-1 reconstruction $\text{MSE} = \frac{3}{4}\lambda_2 = 0.5$.

## 9. Assumptions

K-means assumes numeric feature coordinates where squared Euclidean distance reflects meaningful dissimilarity and clusters are approximately convex and similarly scaled. PCA assumes linear orthogonal variance directions capture relevant structure rather than high-variance noise [`jolliffe2016pca`].

## 10. Common Misconceptions

1. **"K-means always finds the global minimum of WCSS."** Incorrect: Lloyd's algorithm reaches only a local stationary partition sensitive to initialization [`arthur2007kmeanspp`].
2. **"K-means clusters prove natural groups exist."** Incorrect: K-means partitions uniform random distributions into $K$ Voronoi regions [`vonluxburg2012clustering`].
3. **"PCA picks a subset of original features."** Incorrect: principal components are linear combinations of all features, and each eigenvector is defined only up to a sign flip ($\pm\mathbf{u}_k$).

## 11. Limitations and Failure Modes

Explicit degenerate cases include distance ties (equidistant points), empty clusters (undefined mean when $|C_k| = 0$), duplicate identical observations (zero dispersion), isotropic covariance ($\lambda_1 = \lambda_2$, rotationally non-unique axes), and constant features ($\sigma_j = 0$, undefined standardization and $\text{EVR}$). Furthermore, K-means fails on non-convex shapes (such as concentric rings), and squared Euclidean norms make both K-means and PCA sensitive to outliers [`hastie2009esl`].

## 12. Connections to Other Concepts

Builds on `machine-learning`, `math.geometry.vectors-2d` (norms, dot products, orthogonal projections), and `statistics.descriptive.summary` (means, variances, covariances). Connects to `loss-functions` via WCSS optimization and informs exploratory preprocessing prior to `supervised-learning`.

## 13. In-Text Citation Keys

`bishop2006prml`, `hastie2009esl`, `ma2026cs229`, `lloyd1982pcm`, `macqueen1967kmeans`, `arthur2007kmeanspp`, `pearson1901pca`, `hotelling1933pca`, `jolliffe2016pca`, `vonluxburg2012clustering`.

## 14. Summary

Unsupervised learning summarizes unlabeled feature geometry through distance-based partitioning (K-means) and orthogonal variance projection (PCA). Both methods depend strongly on feature scaling, initialization or covariance spectrum, and transparent handling of degenerate cases, and neither proves real-world categories without domain validation.
