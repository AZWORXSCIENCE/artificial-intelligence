"""Educational Python examples for Neural Networks.

Concept ID: artificial-intelligence.fundamentals.neural-networks
Version: 0.1.0
License: NOASSERTION
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple, Union


_VALID_ACTIVATIONS = ("identity", "sigmoid", "tanh", "relu")


def _validate_finite_scalar(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite real number.")
    return float(val)


def _validate_finite_vec(vec: Sequence[float], expected_len: int, name: str) -> List[float]:
    if not isinstance(vec, (list, tuple)) or len(vec) != expected_len:
        raise ValueError(f"{name} must be a sequence of length {expected_len}.")
    return [_validate_finite_scalar(v, f"{name}[{i}]") for i, v in enumerate(vec)]


def activation(z: float, name: str) -> float:
    """Evaluate a scalar activation function (identity, sigmoid, tanh, or relu)."""
    zf = _validate_finite_scalar(z, "z")
    if name not in _VALID_ACTIVATIONS:
        raise ValueError(f"Unsupported activation '{name}'. Choose from {_VALID_ACTIVATIONS}.")
    if name == "identity":
        return zf
    if name == "sigmoid":
        if zf >= 0.0:
            return 1.0 / (1.0 + math.exp(-zf))
        ez = math.exp(zf)
        return ez / (1.0 + ez)
    if name == "tanh":
        return math.tanh(zf)
    return zf if zf > 0.0 else 0.0


def activation_derivative(z: float, name: str) -> float:
    """Evaluate derivative (or subgradient at z=0 for ReLU, using convention 0.0)."""
    zf = _validate_finite_scalar(z, "z")
    if name not in _VALID_ACTIVATIONS:
        raise ValueError(f"Unsupported activation '{name}'. Choose from {_VALID_ACTIVATIONS}.")
    if name == "identity":
        return 1.0
    if name == "sigmoid":
        s = activation(zf, "sigmoid")
        return s * (1.0 - s)
    if name == "tanh":
        t = math.tanh(zf)
        return 1.0 - t * t
    return 1.0 if zf > 0.0 else 0.0


def perceptron_predict(x: Sequence[float], weights: Sequence[float], bias: float) -> int:
    """Compute binary threshold perceptron output I(w^T x + b >= 0)."""
    if not isinstance(x, (list, tuple)) or len(x) == 0:
        raise ValueError("x must be a non-empty sequence of finite numbers.")
    if not isinstance(weights, (list, tuple)) or len(weights) != len(x):
        raise ValueError("weights must have the same length as x.")
    xs = [_validate_finite_scalar(v, f"x[{i}]") for i, v in enumerate(x)]
    ws = [_validate_finite_scalar(v, f"weights[{i}]") for i, v in enumerate(weights)]
    b = _validate_finite_scalar(bias, "bias")
    return 1 if sum(wi * xi for wi, xi in zip(ws, xs)) + b >= 0.0 else 0


def _validate_2_2_1_params(
    x: Sequence[float],
    W1: Sequence[Sequence[float]],
    b1: Sequence[float],
    w2: Sequence[float],
    b2: float,
) -> Tuple[List[float], List[List[float]], List[float], List[float], float]:
    xv = _validate_finite_vec(x, 2, "x")
    if not isinstance(W1, (list, tuple)) or len(W1) != 2:
        raise ValueError("W1 must be a 2x2 sequence.")
    w1_mat = [_validate_finite_vec(W1[0], 2, "W1[0]"), _validate_finite_vec(W1[1], 2, "W1[1]")]
    b1_vec = _validate_finite_vec(b1, 2, "b1")
    w2_vec = _validate_finite_vec(w2, 2, "w2")
    b2_val = _validate_finite_scalar(b2, "b2")
    return xv, w1_mat, b1_vec, w2_vec, b2_val


def mlp_2_2_1_forward(
    x: Sequence[float],
    W1: Sequence[Sequence[float]],
    b1: Sequence[float],
    w2: Sequence[float],
    b2: float,
    hidden_activation: str = "relu",
    output_activation: str = "identity",
) -> Dict[str, Union[List[float], float]]:
    """Forward pass for a tiny 2-input, 2-hidden, 1-output multilayer perceptron."""
    xv, w1_mat, b1_vec, w2_vec, b2_val = _validate_2_2_1_params(x, W1, b1, w2, b2)
    z1 = [
        w1_mat[0][0] * xv[0] + w1_mat[0][1] * xv[1] + b1_vec[0],
        w1_mat[1][0] * xv[0] + w1_mat[1][1] * xv[1] + b1_vec[1],
    ]
    a1 = [activation(z1[0], hidden_activation), activation(z1[1], hidden_activation)]
    z2 = w2_vec[0] * a1[0] + w2_vec[1] * a1[1] + b2_val
    y_hat = activation(z2, output_activation)
    return {"z1": z1, "a1": a1, "z2": z2, "y_hat": y_hat}


def mlp_2_2_1_backward_and_step(
    x: Sequence[float],
    y_true: float,
    W1: Sequence[Sequence[float]],
    b1: Sequence[float],
    w2: Sequence[float],
    b2: float,
    learning_rate: float = 0.025,
    hidden_activation: str = "relu",
    output_activation: str = "identity",
    l2_lambda: float = 0.0,
) -> Dict[str, object]:
    """Compute forward pass, exact backpropagation gradients, and one GD step."""
    xv, w1_mat, b1_vec, w2_vec, b2_val = _validate_2_2_1_params(x, W1, b1, w2, b2)
    yt = _validate_finite_scalar(y_true, "y_true")
    lr = _validate_finite_scalar(learning_rate, "learning_rate")
    lam = _validate_finite_scalar(l2_lambda, "l2_lambda")
    if lr <= 0.0:
        raise ValueError("learning_rate must be strictly positive.")
    if lam < 0.0:
        raise ValueError("l2_lambda must be non-negative.")

    fwd = mlp_2_2_1_forward(xv, w1_mat, b1_vec, w2_vec, b2_val, hidden_activation, output_activation)
    z1 = fwd["z1"]
    a1 = fwd["a1"]
    z2 = fwd["z2"]
    y_hat = fwd["y_hat"]

    reg_term = 0.5 * lam * (
        w1_mat[0][0] ** 2 + w1_mat[0][1] ** 2 + w1_mat[1][0] ** 2 + w1_mat[1][1] ** 2
        + w2_vec[0] ** 2 + w2_vec[1] ** 2
    )
    loss = 0.5 * ((y_hat - yt) ** 2) + reg_term

    delta2 = (y_hat - yt) * activation_derivative(z2, output_activation)
    dw2 = [delta2 * a1[0] + lam * w2_vec[0], delta2 * a1[1] + lam * w2_vec[1]]
    db2 = delta2

    delta1 = [
        delta2 * w2_vec[0] * activation_derivative(z1[0], hidden_activation),
        delta2 * w2_vec[1] * activation_derivative(z1[1], hidden_activation),
    ]
    dW1 = [
        [delta1[0] * xv[0] + lam * w1_mat[0][0], delta1[0] * xv[1] + lam * w1_mat[0][1]],
        [delta1[1] * xv[0] + lam * w1_mat[1][0], delta1[1] * xv[1] + lam * w1_mat[1][1]],
    ]
    db1 = [delta1[0], delta1[1]]

    W1_new = [
        [w1_mat[0][0] - lr * dW1[0][0], w1_mat[0][1] - lr * dW1[0][1]],
        [w1_mat[1][0] - lr * dW1[1][0], w1_mat[1][1] - lr * dW1[1][1]],
    ]
    b1_new = [b1_vec[0] - lr * db1[0], b1_vec[1] - lr * db1[1]]
    w2_new = [w2_vec[0] - lr * dw2[0], w2_vec[1] - lr * dw2[1]]
    b2_new = b2_val - lr * db2

    fwd_new = mlp_2_2_1_forward(xv, W1_new, b1_new, w2_new, b2_new, hidden_activation, output_activation)
    reg_new = 0.5 * lam * (
        W1_new[0][0] ** 2 + W1_new[0][1] ** 2 + W1_new[1][0] ** 2 + W1_new[1][1] ** 2
        + w2_new[0] ** 2 + w2_new[1] ** 2
    )
    loss_new = 0.5 * ((fwd_new["y_hat"] - yt) ** 2) + reg_new

    return {
        "y_hat": y_hat,
        "loss": loss,
        "dW1": dW1,
        "db1": db1,
        "dw2": dw2,
        "db2": db2,
        "W1_new": W1_new,
        "b1_new": b1_new,
        "w2_new": w2_new,
        "b2_new": b2_new,
        "y_hat_new": fwd_new["y_hat"],
        "loss_new": loss_new,
    }


def finite_difference_grad_check_2_2_1(
    x: Sequence[float],
    y_true: float,
    W1: Sequence[Sequence[float]],
    b1: Sequence[float],
    w2: Sequence[float],
    b2: float,
    hidden_activation: str = "sigmoid",
    output_activation: str = "sigmoid",
    l2_lambda: float = 0.0,
    eps: float = 1e-6,
) -> float:
    """Return max absolute error between backprop and central finite-difference gradients."""
    xv, w1_mat, b1_vec, w2_vec, b2_val = _validate_2_2_1_params(x, W1, b1, w2, b2)
    yt = _validate_finite_scalar(y_true, "y_true")
    lam = _validate_finite_scalar(l2_lambda, "l2_lambda")
    h = _validate_finite_scalar(eps, "eps")
    if h <= 0.0:
        raise ValueError("eps must be strictly positive.")

    analytic = mlp_2_2_1_backward_and_step(
        xv, yt, w1_mat, b1_vec, w2_vec, b2_val,
        learning_rate=0.01,
        hidden_activation=hidden_activation,
        output_activation=output_activation,
        l2_lambda=lam,
    )

    def eval_loss(W1_c: List[List[float]], b1_c: List[float], w2_c: List[float], b2_c: float) -> float:
        yh = mlp_2_2_1_forward(xv, W1_c, b1_c, w2_c, b2_c, hidden_activation, output_activation)["y_hat"]
        reg = 0.5 * lam * (
            W1_c[0][0] ** 2 + W1_c[0][1] ** 2 + W1_c[1][0] ** 2 + W1_c[1][1] ** 2
            + w2_c[0] ** 2 + w2_c[1] ** 2
        )
        return 0.5 * ((yh - yt) ** 2) + reg

    max_err = 0.0
    for r in range(2):
        for c in range(2):
            W1_p = [row[:] for row in w1_mat]
            W1_m = [row[:] for row in w1_mat]
            W1_p[r][c] += h
            W1_m[r][c] -= h
            num = (eval_loss(W1_p, b1_vec, w2_vec, b2_val) - eval_loss(W1_m, b1_vec, w2_vec, b2_val)) / (2.0 * h)
            max_err = max(max_err, abs(num - analytic["dW1"][r][c]))

    for i in range(2):
        b1_p, b1_m = b1_vec[:], b1_vec[:]
        b1_p[i] += h
        b1_m[i] -= h
        num = (eval_loss(w1_mat, b1_p, w2_vec, b2_val) - eval_loss(w1_mat, b1_m, w2_vec, b2_val)) / (2.0 * h)
        max_err = max(max_err, abs(num - analytic["db1"][i]))

        w2_p, w2_m = w2_vec[:], w2_vec[:]
        w2_p[i] += h
        w2_m[i] -= h
        num = (eval_loss(w1_mat, b1_vec, w2_p, b2_val) - eval_loss(w1_mat, b1_vec, w2_m, b2_val)) / (2.0 * h)
        max_err = max(max_err, abs(num - analytic["dw2"][i]))

    num_b2 = (eval_loss(w1_mat, b1_vec, w2_vec, b2_val + h) - eval_loss(w1_mat, b1_vec, w2_vec, b2_val - h)) / (2.0 * h)
    max_err = max(max_err, abs(num_b2 - analytic["db2"]))
    return max_err


def chain_gradient_magnitude(
    depth: int,
    weight_scale: float,
    activation_name: str,
    z_eval: float = 0.0,
) -> float:
    """Compute scalar chain-rule product |phi'(z_eval) * weight_scale|^(depth - 1)."""
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1 or depth > 200:
        raise ValueError("depth must be an integer in [1, 200].")
    w = _validate_finite_scalar(weight_scale, "weight_scale")
    deriv = activation_derivative(z_eval, activation_name)
    return abs(deriv * w) ** (depth - 1)
