# Machine Learning

## 1. Concept Identity

- **Concept ID:** `artificial-intelligence.fundamentals.machine-learning`
- **Title:** Machine Learning
- **Domain:** `artificial-intelligence`
- **Level:** `beginner`
- **Version:** `0.1.0`
- **Prerequisites:** `statistics.modeling.correlation-regression`, `computer-science.algorithms.algorithm-design`
- **Validation Level:** `L0` (pending independent human scientific review)

## 2. Introduction and Motivation

Classical algorithm design solves problems by encoding explicit, human-crafted rules that map inputs to outputs. That paradigm breaks down when the relationship between raw observations and desired outputs is too variable, noisy, or high-dimensional to specify manually—such as classifying handwritten digits from 28×28 pixel intensities or predicting continuous physical responses from correlated measurements [`bishop2006prml`]. **Machine learning (ML)** replaces hand-engineered rule tables with computational procedures that infer functional regularities from observed data [`samuel1959checkers`; `mitchell1997ml`]. Rather than executing static branching logic, a learning algorithm searches a structured family of candidate functions to produce a model whose performance on unseen inputs improves with experience [`mitchell1997ml`; `goodfellow2016dl`].

## 3. Scientific Definitions

### Artificial Intelligence, Machine Learning, and Deep Learning

These three terms describe nested scientific scopes rather than synonyms [`russell2020aima`; `goodfellow2016dl`]:

| Field | Core Scope | Typical Representation / Mechanism |
| --- | --- | --- |
| **Artificial Intelligence (AI)** | Study and construction of rational agents that perceive environments and act to achieve goals [`russell2020aima`]. | Symbolic logic, search, planning, probabilistic inference, constraint satisfaction, and learning. |
| **Machine Learning (ML)** | Subfield of AI studying algorithms whose performance on a task $T$, measured by metric $P$, improves with data experience $E$ [`mitchell1997ml`]. | Linear models, nearest neighbors, decision trees, clustering, kernel methods, and neural networks. |
| **Deep Learning (DL)** | Subfield of ML using multi-layered compositions of nonlinear parameterized functions to learn hierarchical representations directly from data [`goodfellow2016dl`]. | Multilayer perceptrons, convolutional networks, recurrent networks, and attention architectures. |

### Core Data and Model Vocabulary

In standard mathematical formulation [`hastie2009esl`; `goodfellow2016dl`], an **observation** (instance or example) is a single record represented by a feature vector $\mathbf{x}_i = (x_{i1}, \dots, x_{id})^{\top} \in \mathcal{X} \subseteq \mathbb{R}^d$, where each scalar component $x_{ij}$ is a **feature** (input variable or attribute). In supervised tasks, each observation is paired with an output $y_i \in \mathcal{Y}$; by convention, **label** denotes a discrete category in classification, while **target** denotes a continuous quantity in regression.

Model configuration separates internal **parameters** ($\boldsymbol{\theta}$), which are estimated automatically from training data (such as regression weights or a learned threshold), from **hyperparameters**, which are fixed before fitting to govern model family, capacity, or optimization (such as polynomial degree, neighbor count $k$, or regularization strength). Correspondingly, **training** maps a dataset $D$ to a fitted hypothesis $\hat{h} \in \mathcal{H}$, whereas **inference** evaluates the fixed model $\hat{h}$ on unseen inputs $\mathbf{x}_{\text{new}}$ without modifying $\boldsymbol{\theta}$.

### Learning Paradigms

Three high-level paradigms organize introductory ML [`bishop2006prml`; `murphy2022pml`; `sutton2018rl`]. **Supervised learning** uses labeled pairs $D = \{(\mathbf{x}_i, y_i)\}_{i=1}^{n}$ to infer a predictive mapping $h: \mathcal{X} \to \mathcal{Y}$. **Unsupervised learning** operates on unlabeled vectors $\{\mathbf{x}_i\}_{i=1}^{n}$ to identify clusters, low-dimensional subspaces, or density structure. **Reinforcement learning** studies an agent interacting sequentially with an environment—observing states, selecting actions, and receiving scalar rewards—to learn a policy maximizing cumulative expected return [`sutton2018rl`].

## 4. Mathematical Foundations

*(Local supporting background: $\mathbb{E}[\cdot]$ denotes mathematical expectation, $\operatorname{Var}(\cdot)$ denotes variance, and $\mathbb{I}(A)$ denotes the indicator function equal to 1 when event $A$ holds and 0 otherwise. Bold lowercase symbols such as $\mathbf{x}$ denote column vectors in $\mathbb{R}^d$.)*

In statistical learning theory [`vapnik1999slt`; `shalevshwartz2014uml`], a supervised problem specifies an input space $\mathcal{X}$, an output space $\mathcal{Y}$, an unknown joint probability distribution $P(\mathbf{x}, y)$ over $\mathcal{X} \times \mathcal{Y}$, a **hypothesis space** $\mathcal{H} \subseteq \{h: \mathcal{X} \to \mathcal{Y}\}$, and a non-negative **loss function** $\ell: \mathcal{Y} \times \mathcal{Y} \to [0, \infty)$.

The **true (expected) risk** of hypothesis $h \in \mathcal{H}$ is the expected loss on a fresh draw $(\mathbf{x}, y) \sim P$:

$$R(h) = \mathbb{E}_{(\mathbf{x}, y) \sim P}\big[\ell(h(\mathbf{x}), y)\big].$$

Because $P$ is unknown, the learner evaluates **empirical risk** on a finite training sample $D = \{(\mathbf{x}_i, y_i)\}_{i=1}^{n}$ modeled as i.i.d. draws from $P$:

$$\hat{R}_n(h) = \frac{1}{n}\sum_{i=1}^{n}\ell\big(h(\mathbf{x}_i), y_i\big).$$

**Empirical Risk Minimization (ERM)** selects $\hat{h}_{\text{ERM}} \in \arg\min_{h \in \mathcal{H}} \hat{R}_n(h)$ [`vapnik1999slt`; `shalevshwartz2014uml`].

## 5. Fundamental Principles

### Inductive Bias and the No Free Lunch Theorem

A learner that makes no prior assumptions—allowing $\mathcal{H}$ to contain every function from $\mathcal{X}$ to $\mathcal{Y}$—can memorize any training sample with zero empirical risk while remaining completely unconstrained on unseen points. **Inductive bias** comprises the restrictions on $\mathcal{H}$ (restriction bias) or ordering preferences over $\mathcal{H}$ (preference bias) that enable extrapolation beyond observed examples [`mitchell1997ml`; `shalevshwartz2014uml`]. Wolpert's **No Free Lunch (NFL) theorem** proves mathematically that under uniform averaging over all possible target functions, every learning algorithm attains the same expected off-training-set error, including random guessing [`wolpert1996nfl`]. Effective machine learning therefore depends on aligning inductive bias with problem structure [`shalevshwartz2014uml`].

### Generalization, Underfitting, Overfitting, and Bias–Variance Trade-off

**Generalization** is the capacity of a fitted model $\hat{h}$ to achieve low true risk $R(\hat{h})$ on unseen draws from $P$, monitored empirically through the **generalization gap** $G = \hat{R}_{\text{test}}(\hat{h}) - \hat{R}_{\text{train}}(\hat{h})$ [`goodfellow2016dl`]. **Underfitting (high bias)** occurs when $\mathcal{H}$ is too restricted to capture the underlying relationship, leaving both training and test risk elevated. **Overfitting (high variance)** occurs when $\mathcal{H}$ is overly flexible relative to sample size $n$, fitting random sample fluctuations so training risk becomes low while test risk degrades [`bishop2006prml`; `hastie2009esl`].

Under squared-error loss and an additive noise model $y = f(\mathbf{x}_0) + \varepsilon$ with $\mathbb{E}[\varepsilon]=0$, $\operatorname{Var}(\varepsilon)=\sigma^2$, and $\varepsilon$ independent of $D$, expected prediction error at a fixed query $\mathbf{x}_0$ decomposes exactly into squared bias, estimation variance, and irreducible noise [`geman1992biasvariance`; `hastie2009esl`; `ma2026cs229`]:

$$\mathbb{E}_{D,\varepsilon}\big[(y - \hat{f}_D(\mathbf{x}_0))^2\big] = \underbrace{\big(\mathbb{E}_D[\hat{f}_D(\mathbf{x}_0)] - f(\mathbf{x}_0)\big)^2}_{\text{Bias}^2} + \underbrace{\operatorname{Var}_D\big(\hat{f}_D(\mathbf{x}_0)\big)}_{\text{Variance}} + \underbrace{\sigma^2}_{\text{Irreducible Error}}.$$

### Data Quality, Reproducibility, and Responsible AI

Model validity is bounded by data provenance: sampling bias (training distribution differs from deployment population), label noise, missing values, and measurement artifacts systematically distort learned parameters regardless of algorithm complexity [`gebru2021datasheets`]. Scientific **reproducibility** requires explicit random seeds, transparent split and preprocessing documentation, exact metric definitions, and uncertainty reporting rather than selective reporting [`pineau2021reproducibility`]. **Responsible AI** engineering pairs modeling with dataset documentation (*Datasheets for Datasets* [`gebru2021datasheets`]) and model reporting (*Model Cards* [`mitchell2019modelcards`; `mitocw2020ml`]) specifying intended scope, subgroup performance disparities, and failure modes.

## 6. Relevant Algorithms

1. **1D Threshold Classifier (Decision Stump):** Searches $\mathcal{H}_{\text{stump}} = \{x \mapsto \mathbb{I}(s(x - t) \ge 0) : s \in \{-1, +1\}, t \in \mathbb{R}\}$ over exact midpoints between consecutive unique sorted training values to find an exact ERM under 0–1 loss.
2. **Linear Models and Nearest Neighbors:** Parametric linear predictors (strong restriction bias, lower variance) versus nonparametric $k$-nearest neighbors (flexible boundaries, higher variance at small $k$), developed formally in `supervised-learning` [`hastie2009esl`].
3. **Gradient Optimization and Unsupervised Geometry:** Differentiable risk minimization (`loss-functions`), reverse-mode backpropagation (`neural-networks`), and K-means/PCA (`unsupervised-learning`).

## 7. Detailed Equations

1. **Squared-Error Empirical Risk (MSE):**
   $$\hat{R}_n^{\text{sq}}(h) = \frac{1}{n}\sum_{i=1}^{n}\big(h(\mathbf{x}_i) - y_i\big)^2.$$
2. **0–1 Classification Empirical Risk:**
   $$\hat{R}_n^{0\text{-}1}(h) = \frac{1}{n}\sum_{i=1}^{n}\mathbb{I}\big(h(\mathbf{x}_i) \ne y_i\big).$$
3. **Empirical Generalization Gap:**
   $$G = \hat{R}_{\text{test}}(\hat{h}) - \hat{R}_{\text{train}}(\hat{h}).$$
4. **Bias–Variance–Noise Decomposition:**
   $$\mathbb{E}_{D,\varepsilon}\big[(y - \hat{f}_D(\mathbf{x}_0))^2\big] = \big(\mathbb{E}_D[\hat{f}_D(\mathbf{x}_0)] - f(\mathbf{x}_0)\big)^2 + \operatorname{Var}_D\big(\hat{f}_D(\mathbf{x}_0)\big) + \sigma^2.$$

## 8. Worked Examples

### Example 1: Empirical Risk under Squared Error
Let synthetic targets be $y = (2, 4, 6, 8)$ and predictions be $\hat{y} = (2.5, 3.5, 6.5, 7.5)$. Each residual $r_i = \hat{y}_i - y_i$ equals $\pm 0.5$, so every squared residual equals 0.25 and:
$$\hat{R}_4^{\text{sq}} = \frac{0.25 + 0.25 + 0.25 + 0.25}{4} = 0.25.$$

### Example 2: 1D Threshold ERM and Inductive Bias Failure
On the separable dataset $x = (1, 2, 5, 6)$ with $y = (0, 0, 1, 1)$, the midpoint candidate $t = (2+5)/2 = 3.5$ with direction $s = +1$ predicts $(0, 0, 1, 1)$ and achieves $\hat{R}_4^{0\text{-}1} = 0.0$. By contrast, on the non-separable pattern $x = (1, 2, 3)$ with $y = (0, 1, 0)$, no single threshold can isolate the middle observation $x = 2$; every hypothesis in $\mathcal{H}_{\text{stump}}$ misclassifies at least one example, giving a minimum achievable empirical risk of 1/3 (approximately 0.3333) and demonstrating approximation error induced by restriction bias.

### Example 3: Exact Bias–Variance–Noise Verification
At fixed $\mathbf{x}_0$, suppose true deterministic value $f(\mathbf{x}_0) = 10$ and irreducible noise variance $\sigma^2 = 0.25$. Across $M = 4$ equally likely training-set draws, an estimator outputs $\hat{f} \in \{9, 10, 11, 12\}$. The mean prediction is $\mu = (9 + 10 + 11 + 12)/4 = 10.5$, yielding $\text{Bias} = 0.5$, $\text{Bias}^2 = 0.25$, and population variance $\big((-1.5)^2 + (-0.5)^2 + 0.5^2 + 1.5^2\big)/4 = 5/4 = 1.25$. Summing components gives $0.25 + 1.25 + 0.25 = 1.75$, which matches direct MSE calculation $\frac{1}{4}\big[(9-10)^2 + (10-10)^2 + (11-10)^2 + (12-10)^2\big] + 0.25 = 6/4 + 0.25 = 1.75$.

## 9. Assumptions

Classical ERM generalization bounds assume training and evaluation observations are i.i.d. draws from a stationary distribution $P(\mathbf{x}, y)$. The additive bias–variance–noise decomposition requires squared-error loss, additive zero-mean noise independent of the training sample, and finite second moments [`geman1992biasvariance`]. Finite-sample empirical risk approximates population risk with sampling variance that grows as sample size decreases.

## 10. Common Misconceptions

1. **"Machine learning eliminates the need for assumptions."** Incorrect: by the No Free Lunch theorem, generalization beyond observed inputs requires inductive bias [`wolpert1996nfl`].
2. **"Zero training error implies a reliable model."** Incorrect: an overly flexible interpolator can achieve zero empirical risk while generalizing poorly to unseen data (overfitting).
3. **"Larger sample sizes automatically fix sampling bias."** Incorrect: drawing more observations from a skewed sampling mechanism lowers variance while preserving systematic bias.
4. **"AI and deep learning are interchangeable terms."** Incorrect: deep learning is one representation-learning family within ML, which is itself one subfield of AI [`goodfellow2016dl`; `russell2020aima`].

## 11. Limitations and Failure Modes

When the deployment distribution shifts away from training data (covariate shift in $P(\mathbf{x})$ or concept drift in $P(y \mid \mathbf{x})$), classical i.i.d. generalization guarantees break down. Furthermore, pure ERM exploits any training correlation—including spurious non-causal artifacts that fail under intervention. Finally, in certain overparameterized regimes, empirical test error can exhibit a "double descent" curve beyond the classical U-shaped bias–variance trade-off [`ma2026cs229`], indicating that raw parameter count alone does not capture effective capacity.

## 12. Connections to Other Concepts

This concept builds on linear association and residuals from `statistics.modeling.correlation-regression` and algorithmic search analysis from `computer-science.algorithms.algorithm-design`. It serves as the direct foundation for `artificial-intelligence.fundamentals.supervised-learning` and `artificial-intelligence.fundamentals.unsupervised-learning`, and underpins `loss-functions`, `neural-networks`, and `model-evaluation`.

## 13. In-Text Citation Keys

`russell2020aima`, `samuel1959checkers`, `mitchell1997ml`, `bishop2006prml`, `hastie2009esl`, `goodfellow2016dl`, `murphy2022pml`, `shalevshwartz2014uml`, `sutton2018rl`, `vapnik1999slt`, `wolpert1996nfl`, `geman1992biasvariance`, `gebru2021datasheets`, `mitchell2019modelcards`, `pineau2021reproducibility`, `ma2026cs229`, `mitocw2020ml`.

## 14. Summary

Machine learning formalizes data-driven modeling as selecting a hypothesis from a biased hypothesis space to minimize empirical risk while balancing approximation bias against estimation variance. Rigorous scientific practice combines explicit mathematical assumptions, deterministic reproducibility, dataset/model documentation, and disciplined awareness of distribution shift and sampling limits.
