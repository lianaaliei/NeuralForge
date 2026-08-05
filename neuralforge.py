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
