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


def render_boundary(net, X, y, epoch, loss, grid_res=140, extent=1.35):
    xs = np.linspace(-extent, extent, grid_res)
    ys = np.linspace(-extent, extent, grid_res)
    gx, gy = np.meshgrid(xs, ys)
    grid = np.stack([gx.ravel(), gy.ravel()], axis=1)
    probs = net.predict(grid)
    cls = probs.argmax(axis=1).reshape(grid_res, grid_res)
    conf = probs.max(axis=1).reshape(grid_res, grid_res)

    bg = PALETTE[cls] * (0.35 + 0.5 * conf[..., None] / conf.max())
    bg = np.clip(bg, 0, 255).astype(np.uint8)
    img = Image.fromarray(bg).resize((480, 480), Image.NEAREST).convert("RGB")

    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)
    for (px, py), label in zip(X, y):
        sx = (px + extent) / (2 * extent) * 480
        sy = (1 - (py + extent) / (2 * extent)) * 480
        color = tuple((PALETTE[label] * 0.6).astype(int))
        draw.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=tuple(PALETTE[label]), outline=color)

    draw.text((10, 10), f"epoch {epoch}   loss {loss:.3f}", fill=(20, 20, 30))
    return img


def run_spiral(epochs, out_prefix, lr=0.02):
    X, y = make_spiral()
    y_oh = one_hot(y, 3)
    net = Network([2, 64, 64, 3])

    frames = []
    snap_every = max(1, epochs // 60)

    for epoch in range(1, epochs + 1):
        loss, acc = train_batch(net, X, y_oh, lr)
        if epoch % snap_every == 0 or epoch == 1:
            frames.append(render_boundary(net, X, y, epoch, loss))
            print(f"  epoch {epoch}/{epochs}  loss {loss:.4f}  acc {acc:.3f}", end="\r")
    print()

    gif_path = f"{out_prefix}.gif"
    png_path = f"{out_prefix}.png"
    frames[-1].save(png_path)
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=70, loop=0)
    return gif_path, png_path


# ---------------------------------------------------------------------------
# Demo 2: real handwritten digit classification
# ---------------------------------------------------------------------------
def run_digits(epochs, out_prefix, lr=0.01, batch_size=32):
    from sklearn.datasets import load_digits
    data = load_digits()
    X = data.data / 16.0  # pixel values 0-16 -> normalize to 0-1
    y = data.target
    n = len(X)

    idx = rng.permutation(n)
    split = int(n * 0.85)
    train_idx, test_idx = idx[:split], idx[split:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    y_train_oh = one_hot(y_train, 10)

    net = Network([64, 48, 10])

    history_loss, history_test_acc = [], []
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(len(X_train))
        epoch_losses = []
        for i in range(0, len(perm), batch_size):
            bidx = perm[i:i + batch_size]
            loss, _ = train_batch(net, X_train[bidx], y_train_oh[bidx], lr)
            epoch_losses.append(loss)
        test_probs = net.predict(X_test)
        test_acc = (test_probs.argmax(axis=1) == y_test).mean()
        history_loss.append(np.mean(epoch_losses))
        history_test_acc.append(test_acc)
        if epoch % 10 == 0 or epoch == 1:
            print(f"  epoch {epoch}/{epochs}  loss {history_loss[-1]:.4f}  test_acc {test_acc:.3f}")

    # ---- figures ----
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    fig.patch.set_facecolor("#0B0F19")
    for ax in axes.flat:
        ax.set_facecolor("#131a2b")
        ax.tick_params(colors="white")
        for s in ax.spines.values():
            s.set_color("#333a4d")

    ax = axes[0, 0]
    ax.plot(history_loss, color="#22D3EE")
    ax.set_title("Training Loss", color="white")
    ax.set_xlabel("Epoch", color="white")

    ax = axes[0, 1]
    ax.plot(history_test_acc, color="#FACC15")
    ax.set_title(f"Test Accuracy (final: {history_test_acc[-1]*100:.1f}%)", color="white")
    ax.set_xlabel("Epoch", color="white")
    ax.set_ylim(0, 1.02)

    # confusion matrix
    preds = net.predict(X_test).argmax(axis=1)
    conf_mat = np.zeros((10, 10), dtype=int)
    for t, p in zip(y_test, preds):
        conf_mat[t, p] += 1
    ax = axes[1, 0]
    im = ax.imshow(conf_mat, cmap="mako" if False else "viridis")
    ax.set_title("Confusion Matrix", color="white")
    ax.set_xlabel("Predicted", color="white")
    ax.set_ylabel("Actual", color="white")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))

    # sample predictions grid
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("Sample Predictions (green=correct, red=wrong)", color="white", fontsize=10)
    n_show = 25
    show_idx = rng.choice(len(X_test), n_show, replace=False)
    grid_img = np.ones((5 * 10, 5 * 10)) * 1.0
    for gi, i in enumerate(show_idx):
        r, c = gi // 5, gi % 5
        digit_img = X_test[i].reshape(8, 8)
        grid_img[r * 10:r * 10 + 8, c * 10:c * 10 + 8] = digit_img
    ax.imshow(grid_img, cmap="gray")
    for gi, i in enumerate(show_idx):
        r, c = gi // 5, gi % 5
        pred = preds[i]
        correct = pred == y_test[i]
        color = "#4ADE80" if correct else "#F87171"
        ax.text(c * 10 + 4, r * 10 - 0.5, str(pred), color=color, fontsize=9,
                ha="center", va="bottom", fontweight="bold")

    fig.suptitle("NeuralForge — Handwritten Digit Recognition (from scratch)", color="white", fontsize=14)
    fig.tight_layout()
    out_path = f"{out_prefix}.png"
    fig.savefig(out_path, dpi=130, facecolor="#0B0F19")
    plt.close(fig)
    return out_path, history_test_acc[-1]


def main():
    parser = argparse.ArgumentParser(description="NeuralForge — a from-scratch deep learning framework")
    sub = parser.add_subparsers(dest="mode", required=True)

    p1 = sub.add_parser("spiral", help="2D spiral classification with animated decision boundary")
    p1.add_argument("--epochs", type=int, default=400)
    p1.add_argument("--out", default="spiral_learning")

    p2 = sub.add_parser("digits", help="Real handwritten digit classification")
    p2.add_argument("--epochs", type=int, default=300)
    p2.add_argument("--out", default="digits_run")

    args = parser.parse_args()

    if args.mode == "spiral":
        print("Training on 2D spiral data, rendering decision-boundary evolution...")
        gif, png = run_spiral(args.epochs, args.out)
        print(f"Saved {gif} and {png}")
    elif args.mode == "digits":
        print("Training on real handwritten digits (sklearn 8x8 dataset)...")
        png, acc = run_digits(args.epochs, args.out)
        print(f"Saved {png} — final test accuracy {acc*100:.1f}%")


if __name__ == "__main__":
    main()
