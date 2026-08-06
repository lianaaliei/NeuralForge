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
