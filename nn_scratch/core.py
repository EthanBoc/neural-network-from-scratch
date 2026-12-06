"""Core building blocks of the multilayer perceptron (NumPy only).

Conventions
-----------
* Examples are the *columns* of the input matrix: ``x`` has shape ``[n_var, N]``.
* ``W[k]`` has shape ``[n_out, n_in]`` and ``b[k]`` has shape ``[n_out, 1]``.
* ``activation[k]`` is a function ``f(z, deriv=False)`` (see below).
* The gradient returned by :func:`passe_arriere` is a *sum* over the examples
  (the 1/N factor is absorbed in the learning rate).

(Function names are in French, as in the original coursework.)
"""
import numpy as np


# ----------------------------------------------------------------- costs
def calcule_cout(y, d):
    """Cross-entropy cost (classification), averaged over the examples."""
    N = d.shape[1]
    eps = 1e-15
    y_clipped = np.clip(y, eps, 1 - eps)
    return -(1 / N) * np.sum(d * np.log(y_clipped))


def calcule_cout_mse(y, d):
    """Mean squared error (regression)."""
    N = d.shape[1]
    return (1 / N) * np.sum((y - d) ** 2)


# ------------------------------------------------------- forward / backward
def passe_avant(x, W, b, activation):
    """Forward pass. Returns the pre-activations ``a`` and activations ``h``."""
    h = [x]
    a = []
    L = len(b)

    for k in range(L):
        a.append(W[k] @ h[k] + b[k])
        h.append(activation[k](a[k]))

    return a, h


def passe_arriere(delta_h, a, h, W, activation):
    """Backpropagation. ``delta_h`` is the gradient on the network output."""
    delta_W = []
    delta_b = []
    L = len(W)

    for k in range(L - 1, -1, -1):
        delta_k = delta_h * activation[k](a[k], True)
        delta_b.insert(0, np.sum(delta_k, axis=1, keepdims=True))
        delta_W.insert(0, delta_k @ h[k].T)
        delta_h = W[k].T @ delta_k

    return delta_W, delta_b


# ------------------------------------------------------------ activations
def sigmoide(z, deriv=False):
    if not deriv:
        s = 1 / (1 + np.exp(-z))
    else:
        s = sigmoide(z) * (1 - sigmoide(z))
    return s


def softmax(z, deriv=False):
    # NB: with deriv=True this returns ones on purpose. Combined with the
    # cross-entropy, the gradient on the output pre-activation is simply (y - d).
    if not deriv:
        # Subtract the column max to avoid overflow
        exp_z = np.exp(z - np.max(z, axis=0, keepdims=True))
        s = exp_z / np.sum(exp_z, axis=0, keepdims=True)
    else:
        s = np.ones(z.shape)
    return s


def lineaire(z, deriv=False):
    if not deriv:
        s = z
    else:
        s = np.ones(z.shape)
    return s


def relu(z, deriv=False):
    if not deriv:
        s = np.where(z > 0, z, 0)
    else:
        s = np.where(z > 0, 1, 0)
    return s


def tanh(z, deriv=False):
    if not deriv:
        s = np.tanh(z)
    else:
        s = 1 - np.tanh(z) ** 2
    return s
