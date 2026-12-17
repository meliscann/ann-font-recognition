"""
models.py
Perceptron and MLP with Backpropagation
"""

import numpy as np
from typing import List, Tuple, Optional

# Shared utilities
def one_hot(labels: np.ndarray, n_classes: int = 26) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    ohe = np.zeros((len(labels), n_classes), dtype=np.float32)
    ohe[np.arange(len(labels)), labels] = 1.0
    return ohe

def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

def sigmoid_deriv(a: np.ndarray) -> np.ndarray:
    return a * (1.0 - a)

def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)

def relu_deriv(a: np.ndarray) -> np.ndarray:
    return (a > 0).astype(np.float32)

def step(z: np.ndarray) -> np.ndarray:
    return (z >= 0.0).astype(np.float32)

def accuracy(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    return float(np.mean(y_pred == y_true))


# Single-Layer Perceptron
class Perceptron:
    """
    Single-layer Perceptron with 26 output neurons
    """

    def __init__(self, n_inputs: int = 400, n_classes: int = 26, lr: float = 0.1, epochs: int = 1000, seed: int = 42):
        self.n_inputs = n_inputs
        self.n_classes = n_classes
        self.lr = lr
        self.epochs = epochs
        self.seed = seed

        rng = np.random.default_rng(seed)
        self.W = rng.uniform(-0.5, 0.5, (n_inputs, n_classes)).astype(np.float32)
        self.b = np.zeros(n_classes, dtype=np.float32)

        # for tracking training progress
        self.loss_history: List[float] = []
        self.acc_history:  List[float] = []

    def forward_raw(self, X: np.ndarray) -> np.ndarray:
        return step(X @ self.W + self.b)
    
    def forward(self, X: np.ndarray) -> np.ndarray:
        net = X @ self.W + self.b
        out = step(net)
        return np.argmax(out, axis=1)

    # train the Perceptron
    def fit(self, X: np.ndarray, y: np.ndarray, callback=None) -> 'Perceptron':
        T = one_hot(y, self.n_classes)
        n = len(X)

        for epoch in range(1, self.epochs + 1):
            out = self.forward_raw(X)
            err = T - out

            # weight update (batch)
            self.W += self.lr * (X.T @ err) / n
            self.b += self.lr * err.mean(axis=0)

            preds = np.argmax(out, axis=1)
            epoch_acc = accuracy(preds, y)

            # MSE loss
            epoch_loss = float(np.mean(err ** 2))

            self.loss_history.append(epoch_loss)
            self.acc_history.append(epoch_acc)

            if callback:
                callback(epoch, epoch_loss, epoch_acc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return X @ self.W + self.b

# Multi-Layer Perceptron with Backpropagation
class MLP:
    """
    MLP with variable hidden layers: 400 -> [hidden x n_hidden] -> 26
    Hidden activation: ReLU
    Output activation: Sigmoid
    Training: Mini-batch Backpropagation + gradient descent
    """

    def __init__(self, n_inputs: int = 400, hidden_size: int = 128, n_hidden: int = 1, 
                 n_classes: int = 26,lr: float = 0.1, epochs: int = 500,
                 seed: int = 42, batch_size: int = 32):
        self.n_inputs = n_inputs
        self.hidden_size = hidden_size
        self.n_hidden = n_hidden
        self.n_classes = n_classes
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.batch_size = batch_size

        rng = np.random.default_rng(seed)
        self.weights: List[np.ndarray] = []
        self.biases:  List[np.ndarray] = []

        dims = [n_inputs] + [hidden_size] * n_hidden + [n_classes]
        for i in range(len(dims) - 1):
            self.weights.append(rng.uniform(-0.1, 0.1, (dims[i], dims[i + 1])).astype(np.float32))
            self.biases.append(np.zeros(dims[i + 1], dtype=np.float32))

        self.loss_history: List[float] = []
        self.acc_history:  List[float] = []

    # Forward pass — returns all activations [X, h1, h2, ..., a_out]
    def _forward(self, X: np.ndarray) -> List[np.ndarray]:
        acts = [X]
        a = X
        for i in range(self.n_hidden):
            a = relu(a @ self.weights[i] + self.biases[i])
            acts.append(a)
        a = sigmoid(a @ self.weights[-1] + self.biases[-1])
        acts.append(a)
        return acts

    # Backpropagation
    def _backward(self, acts: List[np.ndarray], T: np.ndarray) -> None:
        n = len(acts[0])

        delta = (T - acts[-1]) * sigmoid_deriv(acts[-1])
        self.weights[-1] += self.lr * (acts[-2].T @ delta) / n
        self.biases[-1]  += self.lr * delta.mean(axis=0)

        for i in range(self.n_hidden - 1, -1, -1):
            delta = (delta @ self.weights[i + 1].T) * relu_deriv(acts[i + 1])
            self.weights[i] += self.lr * (acts[i].T @ delta) / n
            self.biases[i]  += self.lr * delta.mean(axis=0)

    # Training
    def fit(self, X: np.ndarray, y: np.ndarray,
            callback=None) -> 'MLP':
        T = one_hot(y, self.n_classes)
        n = len(X)
        rng = np.random.default_rng(self.seed)

        for epoch in range(1, self.epochs + 1):
            idx = rng.permutation(n)
            X_shuf = X[idx]
            T_shuf = T[idx]

            for start in range(0, n, self.batch_size):
                Xb = X_shuf[start:start + self.batch_size]
                Tb = T_shuf[start:start + self.batch_size]
                self._backward(self._forward(Xb), Tb)

            acts_full = self._forward(X)
            a_out = acts_full[-1]
            preds = np.argmax(a_out, axis=1)
            epoch_acc = accuracy(preds, y)
            epoch_loss = float(np.mean((T - a_out) ** 2))

            self.loss_history.append(epoch_loss)
            self.acc_history.append(epoch_acc)

            if callback:
                callback(epoch, epoch_loss, epoch_acc)
        return self

    # Inference
    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self._forward(X)[-1], axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._forward(X)[-1]
