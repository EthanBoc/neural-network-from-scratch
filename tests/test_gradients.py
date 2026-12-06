"""Numerical gradient check of the hand-written backpropagation.

For each architecture we compare the analytical gradient returned by
``passe_arriere`` with a centred finite-difference estimate of the gradient of
the *summed* cost (the library returns a sum over the examples, not a mean).
"""
import numpy as np
import pytest

from nn_scratch.core import (calcule_cout, calcule_cout_mse, lineaire, passe_arriere,
                             passe_avant, relu, sigmoide, softmax, tanh)


def _network(sizes, seed):
    rng = np.random.default_rng(seed)
    W = [rng.normal(0, 0.5, (sizes[i + 1], sizes[i])) for i in range(len(sizes) - 1)]
    b = [rng.normal(0, 0.1, (sizes[i + 1], 1)) for i in range(len(sizes) - 1)]
    return W, b


def _summed_cost(kind, x, d, W, b, activation):
    y = passe_avant(x, W, b, activation)[1][-1]
    N = d.shape[1]
    # the costs in core.py are means over examples -> multiply by N to get the sum
    return N * (calcule_cout(y, d) if kind == "ce" else calcule_cout_mse(y, d) / 2)


def _numerical_grad(f, params, eps=1e-6):
    grads = []
    for p in params:
        g = np.zeros_like(p)
        for idx in np.ndindex(p.shape):
            old = p[idx]
            p[idx] = old + eps
            plus = f()
            p[idx] = old - eps
            minus = f()
            p[idx] = old
            g[idx] = (plus - minus) / (2 * eps)
        grads.append(g)
    return grads


CASES = [
    # (cost, layer sizes, activations)
    ("mse", [3, 5, 1], [tanh, lineaire]),
    ("mse", [2, 4, 4, 1], [sigmoide, tanh, lineaire]),
    ("ce", [4, 6, 3], [tanh, softmax]),
    ("ce", [2, 5, 4, 2], [sigmoide, tanh, softmax]),
    ("ce", [3, 6, 3], [relu, softmax]),
]


@pytest.mark.parametrize("kind,sizes,activation", CASES)
def test_backprop_matches_finite_differences(kind, sizes, activation):
    rng = np.random.default_rng(0)
    N = 7
    x = rng.normal(size=(sizes[0], N))
    if kind == "ce":
        d = np.eye(sizes[-1])[:, rng.integers(0, sizes[-1], N)]  # one-hot columns
    else:
        d = rng.normal(size=(sizes[-1], N))
    W, b = _network(sizes, seed=1)

    # Analytical gradient (output error is y - d for both MSE/linear and CE/softmax)
    a, h = passe_avant(x, W, b, activation)
    delta_W, delta_b = passe_arriere(h[-1] - d, a, h, W, activation)

    f = lambda: _summed_cost(kind, x, d, W, b, activation)
    num_W = _numerical_grad(f, W)
    num_b = _numerical_grad(f, b)

    for analytic, numeric in zip(delta_W + delta_b, num_W + num_b):
        np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-6)
