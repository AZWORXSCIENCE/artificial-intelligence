# Neural Networks

## 1. Concept Identity

- **Concept ID:** `artificial-intelligence.fundamentals.neural-networks`
- **Title:** Neural Networks
- **Domain:** `artificial-intelligence`
- **Level:** `intermediate`
- **Version:** `0.1.0`
- **Prerequisites:** `artificial-intelligence.fundamentals.loss-functions`, `math.geometry.vectors-2d`, `math.calculus.derivative-intro`
- **Validation Level:** `L0`

## 2. Introduction and Motivation

Linear models apply a single weighted sum to fixed input coordinates and therefore partition space with a single hyperplane. As Minsky and Papert demonstrated mathematically, single-layer linear threshold perceptrons cannot represent nonlinearly separable predicates such as 2-input parity (XOR) [`minsky1969perceptrons`]. **Feedforward neural networks (multilayer perceptrons, MLPs)** overcome this boundary by composing affine layers with nonlinear **activation functions** across intermediate hidden layers and learning internal representations through **backpropagation** [`rumelhart1986backprop`; `goodfellow2016dl`; `bishop2006prml`].

## 3. Scientific Definitions

An **artificial neuron (unit)** evaluates an affine weighted sum $z = \mathbf{w}^{\top}\mathbf{x} + b$ (with weight vector $\mathbf{w}$ and bias $b$) followed by a scalar activation $a = \phi(z)$ [`mcculloch1943logical`; `bishop2006prml`]. A **perceptron** is a binary threshold classifier outputting $\hat{y} = \mathbb{I}(\mathbf{w}^{\top}\mathbf{x} + b \ge 0)$, introduced by Rosenblatt [`rosenblatt1958perceptron`]. A **multilayer perceptron (MLP)** connects an **input layer**, one or more **hidden layers**, and an **output layer** in a directed acyclic graph; without nonlinear hidden activations, any stack of linear layers collapses algebraically to a single affine transformation [`bishop2006prml`, Sec. 5.1]. A **computational graph** represents this network as elementary nodes carrying values forward and local chain-rule partial derivatives backward [`goodfellow2016dl`, Sec. 6.5; `murphy2022pml`, Sec. 13.3].

## 4. Mathematical Foundations

*(Local supporting background: for a $2 \times 2$ weight matrix $\mathbf{W}^{(1)}$ and input $\mathbf{x} \in \mathbb{R}^2$, the $j$-th entry of $\mathbf{W}^{(1)}\mathbf{x}$ is $W^{(1)}_{j1}x_1 + W^{(1)}_{j2}x_2$. If scalar $L$ depends on $u$ through intermediates $v_1, \dots, v_m$, the multivariable chain rule gives $\frac{\partial L}{\partial u} = \sum_{k=1}^{m}\frac{\partial L}{\partial v_k}\frac{\partial v_k}{\partial u}$.)*

### Standard Activation Functions

| Activation | Formula $\phi(z)$ | Derivative $\phi'(z)$ | Range | Key Property |
| --- | --- | --- | --- | --- |
| **Identity** | $z$ | $1$ | $(-\infty, \infty)$ | Regression outputs; provides no nonlinearity in hidden layers. |
| **Logistic Sigmoid** | $\frac{1}{1 + e^{-z}}$ | $\sigma(z)(1 - \sigma(z)) \in (0, 0.25]$ | $(0, 1)$ | Smooth probabilities, but saturates at both tails ($\phi' \to 0$) and is non-zero-centered. |
| **Hyperbolic Tangent ($\tanh$)** | $\frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $1 - \tanh^2(z) \in (0, 1]$ | $(-1, 1)$ | Zero-centered, yet still saturates for large $|z|$. |
| **ReLU** | $\max(0, z)$ | $1$ ($z>0$), $0$ ($z<0$); subgrad $0$ at $z=0$ | $[0, \infty)$ | Non-saturating for $z > 0$ and yields exact zero sparsity [`glorot2011relu`], but units stuck at $z < 0$ halt gradient flow ("dying ReLU"). |

### Forward Propagation and Backpropagation
For a 2–2–1 MLP with input $\mathbf{x} \in \mathbb{R}^2$, hidden parameters $(\mathbf{W}^{(1)} \in \mathbb{R}^{2 \times 2}, \mathbf{b}^{(1)} \in \mathbb{R}^2)$, output parameters $(\mathbf{w}^{(2)} \in \mathbb{R}^2, b^{(2)} \in \mathbb{R})$, and $L_2$-regularized half-squared loss $J = \frac{1}{2}(\hat{y} - y)^2 + \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_F^2 + \|\mathbf{w}^{(2)}\|_2^2)$, **forward propagation** computes $\mathbf{z}^{(1)}, \mathbf{a}^{(1)}, z^{(2)}, \hat{y}$, and **backpropagation** applies reverse-mode chain-rule differentiation from $J$ back to every weight and bias in a single backward pass [`rumelhart1986backprop`; `ma2026cs229`].

## 5. Fundamental Principles

### Vanishing and Exploding Gradients
Backpropagating through $L$ layers multiplies layer Jacobians repeatedly. In a 1D chain of depth $L$ with weight scale $w$ and activation slope $\phi'(z)$, gradient magnitude scales as $|\phi'(z)\cdot w|^{L-1}$ [`bengio1994longterm`; `goodfellow2016dl`]. Because $\sigma'(z) \le 0.25$, even unit weights contract gradients exponentially ($0.25^5 = 1/1024 \approx 9.77 \times 10^{-4}$ across 6 layers), starving early layers (**vanishing gradients**); conversely, $|\phi'(z)w| > 1$ causes exponential growth (**exploding gradients**). ReLU (`glorot2011relu`), careful initialization, and residual skip connections mitigate this instability [`murphy2022pml`, Sec. 13.4].

### Universal Approximation vs. Learnability
Cybenko (`cybenko1989approximation`) and Hornik, Stinchcombe, and White (`hornik1989universal`) proved that single-hidden-layer feedforward networks with continuous sigmoidal (or squashing) activations are dense in continuous functions on compact domains $[0, 1]^d$. Crucially, these are **existential approximation results**: they do not guarantee polynomial hidden width, tractable gradient-descent optimization, or finite-sample generalization [`goodfellow2016dl`, Sec. 6.4].

### Overfitting, Regularization, and Biological Limitations
Flexible MLPs easily memorize finite datasets; $L_2$ weight decay, early stopping, and parsimony help restrain variance [`hastie2009esl`; `murphy2022pml`, Sec. 13.5]. Crucially, despite historical inspiration [`mcculloch1943logical`; `rosenblatt1958perceptron`], **artificial neurons are not biological neurons**: cortical neurons operate in continuous time with spiking signals, nonlinear multi-compartment dendritic integration, and local synaptic plasticity rather than separate synchronous forward/backward passes with exact symmetric weight transport [`rumelhart1986backprop`; `lillicrap2020brain`; `murphy2022pml`, Sec. 13.2.7].

## 6. Relevant Algorithms

1. **Linear Threshold Perceptron:** Evaluates linearly separable binary rules such as logical AND and OR.
2. **2–2–1 MLP Forward, Backpropagation, and Single GD Step:** Deterministic CPU execution supporting `identity`, `sigmoid`, `tanh`, and `relu` with optional $L_2$ penalty.
3. **Central Finite-Difference Gradient Checker:** Compares analytic backpropagation derivatives against $\frac{J(\theta + h) - J(\theta - h)}{2h}$ as an independent verification invariant.

## 7. Detailed Equations

1. **2–2–1 MLP Forward Equations:**
   $$\mathbf{z}^{(1)} = \mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}, \qquad \mathbf{a}^{(1)} = \phi(\mathbf{z}^{(1)}), \qquad z^{(2)} = \mathbf{w}^{(2)\top}\mathbf{a}^{(1)} + b^{(2)}, \qquad \hat{y} = \psi(z^{(2)}).$$
2. **Regularized Half-Squared Loss:**
   $$J = \frac{1}{2}(\hat{y} - y)^2 + \frac{\lambda}{2}\big(\|\mathbf{W}^{(1)}\|_F^2 + \|\mathbf{w}^{(2)}\|_2^2\big) \quad (\lambda \ge 0).$$
3. **Reverse-Mode Backpropagation Gradients:**
   $$\delta^{(2)} = (\hat{y} - y)\psi'(z^{(2)}), \qquad \nabla_{\mathbf{w}^{(2)}} J = \delta^{(2)}\mathbf{a}^{(1)} + \lambda \mathbf{w}^{(2)}, \qquad \frac{\partial J}{\partial b^{(2)}} = \delta^{(2)},$$
   $$\boldsymbol{\delta}^{(1)} = (\delta^{(2)}\mathbf{w}^{(2)}) \odot \phi'(\mathbf{z}^{(1)}), \qquad \nabla_{\mathbf{W}^{(1)}} J = \boldsymbol{\delta}^{(1)}\mathbf{x}^{\top} + \lambda \mathbf{W}^{(1)}, \qquad \nabla_{\mathbf{b}^{(1)}} J = \boldsymbol{\delta}^{(1)}.$$
4. **Gradient Descent Update and 1D Depth Scaling:**
   $$\theta_{\text{new}} = \theta - \eta \nabla_{\theta} J, \qquad \left|\frac{\partial z^{(L)}}{\partial z^{(1)}}\right| = \big|\phi'(z)\cdot w\big|^{L-1}.$$

## 8. Worked Examples

### Example 1: Solving XOR with a 2–2–1 ReLU MLP (`goodfellow2016dl`, Sec. 6.1)
With $\mathbf{W}^{(1)} = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}$, $\mathbf{b}^{(1)} = (0, -1)^{\top}$, $\mathbf{w}^{(2)} = (1, -2)^{\top}$, $b^{(2)} = 0$, hidden ReLU, and identity output: $(0,0) \mapsto \mathbf{a}^{(1)} = (0,0) \mapsto \hat{y} = 0$; $(1,0)$ or $(0,1) \mapsto \mathbf{a}^{(1)} = (1,0) \mapsto \hat{y} = 1$; and $(1,1) \mapsto \mathbf{a}^{(1)} = (2,1) \mapsto \hat{y} = 2 - 2(1) = 0$.

### Example 2: Exact Rational Backpropagation and One Parameter Update
Input $\mathbf{x} = (1, 2)^{\top}$, target $y = 5$, hidden ReLU, output identity, $\lambda = 0$, $\eta = 0.025$, $\mathbf{W}^{(1)} = \begin{pmatrix} 1 & 0 \\ -1 & 1 \end{pmatrix}$, $\mathbf{b}^{(1)} = (0, 0)^{\top}$, $\mathbf{w}^{(2)} = (2, 1)^{\top}$, $b^{(2)} = 0$.
1. **Forward:** $\mathbf{z}^{(1)} = (1, 1)^{\top} > \mathbf{0} \implies \mathbf{a}^{(1)} = (1, 1)^{\top}$, $\hat{y} = 3$, $\ell = \frac{1}{2}(3 - 5)^2 = 2.0$.
2. **Backward:** $\delta^{(2)} = -2$, $\nabla_{\mathbf{w}^{(2)}}\ell = (-2, -2)^{\top}$, $\partial\ell/\partial b^{(2)} = -2$, $\boldsymbol{\delta}^{(1)} = (-4, -2)^{\top}$, $\nabla_{\mathbf{W}^{(1)}}\ell = \begin{pmatrix} -4 & -8 \\ -2 & -4 \end{pmatrix}$, $\nabla_{\mathbf{b}^{(1)}}\ell = (-4, -2)^{\top}$.
3. **Update ($\eta = 1/40 = 0.025$):** $\mathbf{W}^{(1)}_{\text{new}} = \begin{pmatrix} 1.1 & 0.2 \\ -0.95 & 1.1 \end{pmatrix}$, $\mathbf{b}^{(1)}_{\text{new}} = (0.1, 0.05)^{\top}$, $\mathbf{w}^{(2)}_{\text{new}} = (2.05, 1.05)^{\top}$, $b^{(2)}_{\text{new}} = 0.05$.
4. **Post-update check:** $\mathbf{z}^{(1)}_{\text{new}} = (1.6, 1.3)^{\top}$, $\hat{y}_{\text{new}} = 4.695$, and $\ell_{\text{new}} = 0.0465125$ (reduced from 2.0).

## 9. Assumptions

Feedforward architectures form acyclic graphs with finite real parameters, ReLU uses fixed subgradient $\phi'(0) = 0$, and single-step loss reduction holds for sufficiently small $\eta$ whenever gradients are non-zero.

## 10. Common Misconceptions

1. **"Artificial neural networks work just like biological brains."** Incorrect: artificial MLPs are differentiable numerical compositions lacking biological spiking dynamics and local synaptic plasticity [`lillicrap2020brain`].
2. **"Universal approximation guarantees easy learning."** Incorrect: existence of approximating weights ignores optimization intractability, required width, and finite-sample generalization.
3. **"Stacking linear layers adds representational capacity."** Incorrect: composing linear maps yields only another linear map.

## 11. Limitations and Failure Modes

When hidden pre-activations stay strictly negative for all inputs, ReLU outputs and derivatives vanish identically (**dying ReLU**). Initializing hidden units identically causes identical gradients so units fail to specialize (**symmetry trap** [`rumelhart1986backprop`]). Oversized step sizes overshoot sharply: setting $\eta = 0.1$ on Example 2 jumps $\hat{y}_{\text{new}}$ to 10.32 and raises loss from 2.0 to 14.1512.

## 12. Connections to Other Concepts

Synthesizes `loss-functions` (differentiable objectives and $L_2$ weight decay), `math.geometry.vectors-2d` (dot products), and `math.calculus.derivative-intro` (chain rule); evaluated downstream using `model-evaluation`.

## 13. In-Text Citation Keys

`bishop2006prml`, `hastie2009esl`, `goodfellow2016dl`, `murphy2022pml`, `mitchell1997ml`, `ma2026cs229`, `mcculloch1943logical`, `rosenblatt1958perceptron`, `minsky1969perceptrons`, `rumelhart1986backprop`, `cybenko1989approximation`, `hornik1989universal`, `glorot2011relu`, `bengio1994longterm`, `lillicrap2020brain`.

## 14. Summary

Feedforward neural networks compose affine transformations with nonlinear activations to represent nonlinear mappings such as XOR. Backpropagation applies the chain rule efficiently to compute exact gradients, which must be combined with step-size control, regularization, and scientifically grounded separation from biological neuroscience.
