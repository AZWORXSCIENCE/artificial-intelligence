# Mathematical Derivations: Neural Networks

- **Concept ID:** `artificial-intelligence.fundamentals.neural-networks`
- **Version:** `0.1.0`

## Derivation 1: Collapse of Linear-Only Multilayer Networks

### Starting Equation, Symbols, and Assumptions
Consider a two-layer network with input $\mathbf{x} \in \mathbb{R}^d$, hidden weights $\mathbf{W}^{(1)} \in \mathbb{R}^{m \times d}$, biases $\mathbf{b}^{(1)} \in \mathbb{R}^m$, output weights $\mathbf{w}^{(2)} \in \mathbb{R}^m$, output bias $b^{(2)} \in \mathbb{R}$, and identity hidden activation $\phi(\mathbf{z}) = \mathbf{z}$:
$$\mathbf{a}^{(1)} = \mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}, \qquad \hat{y} = \mathbf{w}^{(2)\top}\mathbf{a}^{(1)} + b^{(2)}.$$

### Algebraic Substitution and Final Result
$$\hat{y} = \mathbf{w}^{(2)\top}(\mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}) + b^{(2)} = \underbrace{\big(\mathbf{W}^{(1)\top}\mathbf{w}^{(2)}\big)^{\top}}_{\mathbf{w}_{\text{eq}}^{\top}}\mathbf{x} + \underbrace{\big(\mathbf{w}^{(2)\top}\mathbf{b}^{(1)} + b^{(2)}\big)}_{b_{\text{eq}}}.$$
Any finite stack of linear layers collapses to a single affine map $\mathbf{w}_{\text{eq}}^{\top}\mathbf{x} + b_{\text{eq}}$, establishing why nonlinear activations are mandatory to compute nonlinearly separable functions like XOR [`bishop2006prml`, Sec. 5.1; `goodfellow2016dl`, Sec. 6.1].

---

## Derivation 2: Reverse-Mode Backpropagation for a 2–2–1 Regularized MLP

### Starting Equations
Given $\mathbf{x} \in \mathbb{R}^2$, target $y \in \mathbb{R}$, $\mathbf{W}^{(1)} \in \mathbb{R}^{2\times 2}$, $\mathbf{b}^{(1)} \in \mathbb{R}^2$, $\mathbf{w}^{(2)} \in \mathbb{R}^2$, $b^{(2)} \in \mathbb{R}$, and $L_2$ weight-decay coefficient $\lambda \ge 0$:
$$z_j^{(1)} = \sum_{k=1}^{2} W^{(1)}_{jk} x_k + b_j^{(1)}, \qquad a_j^{(1)} = \phi(z_j^{(1)}), \quad j \in \{1, 2\},$$
$$z^{(2)} = \sum_{j=1}^{2} w_j^{(2)} a_j^{(1)} + b^{(2)}, \qquad \hat{y} = \psi(z^{(2)}),$$
$$J = \underbrace{\frac{1}{2}(\hat{y} - y)^2}_{\ell} + \frac{\lambda}{2}\left(\sum_{j=1}^{2}\sum_{k=1}^{2} (W^{(1)}_{jk})^2 + \sum_{j=1}^{2} (w_j^{(2)})^2\right).$$

### Symbol Definitions and Assumptions
$\phi, \psi$ are scalar activations differentiable at $z_j^{(1)}, z^{(2)}$ (or evaluated with fixed subgradient $\operatorname{ReLU}'(0) = 0$); all inputs and parameters are finite real numbers.

### Step-by-Step Chain Rule Derivation
1. **Output error signal $\delta^{(2)} = \partial \ell / \partial z^{(2)}$:** $\frac{\partial \ell}{\partial \hat{y}} = \hat{y} - y \implies \delta^{(2)} = (\hat{y} - y)\psi'(z^{(2)})$.
2. **Output-layer parameter gradients:** Using $\partial z^{(2)} / \partial w_j^{(2)} = a_j^{(1)}$ and $\partial z^{(2)} / \partial b^{(2)} = 1$:
   $$\frac{\partial J}{\partial w_j^{(2)}} = \delta^{(2)} a_j^{(1)} + \lambda w_j^{(2)}, \qquad \frac{\partial J}{\partial b^{(2)}} = \delta^{(2)}.$$
3. **Hidden-layer error signal $\delta_j^{(1)} = \partial \ell / \partial z_j^{(1)}$:**
   $$\frac{\partial \ell}{\partial a_j^{(1)}} = \delta^{(2)} w_j^{(2)} \implies \delta_j^{(1)} = \delta^{(2)} w_j^{(2)} \phi'(z_j^{(1)}).$$
4. **Hidden-layer parameter gradients:** Using $\partial z_j^{(1)} / \partial W^{(1)}_{jk} = x_k$ and $\partial z_j^{(1)} / \partial b_j^{(1)} = 1$:
   $$\frac{\partial J}{\partial W^{(1)}_{jk}} = \delta_j^{(1)} x_k + \lambda W^{(1)}_{jk}, \qquad \frac{\partial J}{\partial b_j^{(1)}} = \delta_j^{(1)}.$$
5. **Activation derivatives:** $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \le 1/4$ (attained at $z = 0$), and $\tanh'(z) = \frac{\cosh^2 z - \sinh^2 z}{\cosh^2 z} = 1 - \tanh^2(z) \le 1$ (attained at $z = 0$).

### Domain Restrictions, Final Result, and Limitations
Valid for all finite weights on smooth regions (and as valid subgradient at ReLU $z = 0$). Reverse-mode backpropagation computes all parameter gradients in one backward sweep proportional to forward-pass cost [`rumelhart1986backprop`; `goodfellow2016dl`]. Central finite differences $\frac{J(\theta + h) - J(\theta - h)}{2h}$ incur $O(h^2)$ truncation error (pre-export sandbox check achieved max error `2.460e-11` at $h = 10^{-6}$ on smooth sigmoid activations) but cannot cross a non-differentiable ReLU kink $z = 0$.

### References
`rumelhart1986backprop`, `bishop2006prml` (Sec. 5.1, 5.3), `goodfellow2016dl` (Sec. 6.1–6.5), `ma2026cs229` (Sec. 7.4), `glorot2011relu`, `bengio1994longterm`.
