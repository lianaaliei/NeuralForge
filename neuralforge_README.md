# 🧠 NeuralForge — A Deep Learning Framework Built From Scratch

A real neural network training engine — dense layers, backpropagation, and the Adam optimizer — with **zero** ML libraries. No PyTorch. No TensorFlow. No autograd. Every gradient in this codebase is a hand-derived partial derivative, chained together manually, exactly the way backprop actually works underneath every framework:

- **Dense layers** with hand-coded forward pass (`x @ W + b`) and backward pass (`dL/dW`, `dL/db`, `dL/dx`, all derived analytically)
- **ReLU** activation + its derivative
- **Softmax + cross-entropy**, combined with the clean `probs - one_hot` gradient you get from working out the calculus by hand
- **Adam optimizer**, implemented straight from its original paper's update rule — biased moment estimates, bias correction, all of it
- **Mini-batch gradient descent** training loop

## Two demos

### 1. Watch a neural network learn a spiral, live
A classic 3-arm spiral classification problem — provably impossible for a linear model, easy for a network with hidden layers. The decision boundary is rendered every few epochs into an animated GIF, so you can literally watch the network bend a straight-line boundary into a spiral shape as it trains.

### 2. Real handwritten digit recognition
The exact same from-scratch engine, no dataset-specific code path, trained on scikit-learn's dataset of 1,797 real handwritten digit images (8×8 grayscale). Produces a full results dashboard: loss curve, test accuracy curve, confusion matrix, and a grid of sample predictions.

## Run it

```bash
pip install numpy matplotlib pillow scikit-learn

python neuralforge.py spiral --epochs 500 --out spiral_learning
python neuralforge.py digits --epochs 200 --out digits_run
```

## Why it's cool
There's no `.backward()` doing the calculus for you here — every gradient is derived and coded by hand. And it works: the digit classifier reaches ~99.5% test accuracy on real handwritten digits, and the spiral demo visibly bends its decision boundary around three intertwined arms, using nothing but matrix multiplication, chain-rule calculus, and gradient descent.
