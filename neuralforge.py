"""
NeuralForge
===========
A deep learning framework, built completely from scratch. No PyTorch. No
TensorFlow. No autograd. No `.backward()` magic. Every gradient in this file
is a hand-derived partial derivative, chained together manually exactly the
way backpropagation actually works under the hood:

  - Dense (fully-connected) layers with manually coded forward AND backward
    passes (dL/dW, dL/db, dL/dx all derived and implemented by hand)
  - ReLU activation + derivative
  - Softmax + categorical cross-entropy, combined with the clean
    dL/dz = (probs - one_hot) gradient you get from deriving it analytically
  - The Adam optimizer, implemented from its original paper's update rule
    (biased moment estimates, bias correction, the works) — not
    `torch.optim.Adam`
  - Mini-batch gradient descent training loop

Two demonstrations included:
  1. A 2D spiral classification problem — the network's decision boundary
     is rendered every few epochs into an animated GIF, so you can literally
     watch a neural network learn a nonlinear decision boundary from
     scratch, live.
  2. Real handwritten digit recognition (scikit-learn's 8x8 digits dataset,
     1797 real handwritten digit images) — trained with the exact same
     from-scratch engine, no dataset-specific code path.

Usage:
    python neuralforge.py spiral --epochs 400 --out spiral_learning
    python neuralforge.py digits --epochs 300 --out digits_run
"""

import argparse
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

rng = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# Layers — every forward/backward pass is hand-derived, not autodiff
# ---------------------------------------------------------------------------
class Dense:
    def __init__(self, n_in, n_out):
        # He initialization — good default for ReLU networks
        self.W = rng.normal(0, math.sqrt(2.0 / n_in), (n_in, n_out))
        self.b = np.zeros(n_out)
        self.x = None
        # Adam moment buffers
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout):
        # dL/dW = x^T . dout ; dL/db = sum(dout) ; dL/dx = dout . W^T
        self.dW = self.x.T @ dout
        self.db = dout.sum(axis=0)
        return dout @ self.W.T

    def step(self, lr, t, beta1=0.9, beta2=0.999, eps=1e-8):
        for param, grad, m_attr, v_attr in (
            ("W", self.dW, "mW", "vW"), ("b", self.db, "mb", "vb")
        ):
            m = getattr(self, m_attr)
            v = getattr(self, v_attr)
            m[:] = beta1 * m + (1 - beta1) * grad
            v[:] = beta2 * v + (1 - beta2) * (grad ** 2)
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            update = lr * m_hat / (np.sqrt(v_hat) + eps)
            setattr(self, param, getattr(self, param) - update)


class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask

    def step(self, *a, **k):
        pass


class Network:
    """A stack of layers with a softmax + cross-entropy head."""

    def __init__(self, layer_sizes):
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            self.layers.append(Dense(layer_sizes[i], layer_sizes[i + 1]))
            if i < len(layer_sizes) - 2:
                self.layers.append(ReLU())
        self.t = 0

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    @staticmethod
    def softmax(logits):
        z = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(z)
        return exp / exp.sum(axis=1, keepdims=True)

    def loss_and_grad(self, logits, y_onehot):
        probs = self.softmax(logits)
        n = logits.shape[0]
        # cross-entropy loss, clipped for numerical stability
        loss = -np.sum(y_onehot * np.log(np.clip(probs, 1e-9, 1))) / n
        # analytically derived gradient of softmax+cross-entropy combined
        grad = (probs - y_onehot) / n
        return loss, grad, probs

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def update(self, lr):
        self.t += 1
        for layer in self.layers:
            layer.step(lr, self.t)

    def predict(self, x):
        return self.softmax(self.forward(x))


def one_hot(y, n_classes):
    oh = np.zeros((len(y), n_classes))
    oh[np.arange(len(y)), y] = 1
    return oh


def train_batch(net, X, y_onehot, lr):
    logits = net.forward(X)
    loss, grad, probs = net.loss_and_grad(logits, y_onehot)
    net.backward(grad)
    net.update(lr)
    acc = (probs.argmax(axis=1) == y_onehot.argmax(axis=1)).mean()
    return loss, acc


# ---------------------------------------------------------------------------
# Demo 1: 2D spiral — animated decision boundary learning
# ---------------------------------------------------------------------------
def make_spiral(n_per_class=120, n_classes=3, noise=0.22):
    X = np.zeros((n_per_class * n_classes, 2))
    y = np.zeros(n_per_class * n_classes, dtype=int)
    for c in range(n_classes):
        ix = range(n_per_class * c, n_per_class * (c + 1))
        r = np.linspace(0.05, 1, n_per_class)
        t = np.linspace(c * 4.2, (c + 1) * 4.2, n_per_class) + rng.normal(0, noise, n_per_class)
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[ix] = c
    return X, y


PALETTE = np.array([
    [244, 63, 94], [34, 211, 238], [250, 204, 21], [168, 85, 247],
])
