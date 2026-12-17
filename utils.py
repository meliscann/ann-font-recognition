import numpy as np
import matplotlib.pyplot as plt
from dataset_gen import LETTERS, WIDTH, HEIGHT
from models import Perceptron

LABEL2IDX = {l: i for i, l in enumerate(LETTERS)}
IDX2LABEL = {i: l for i, l in enumerate(LETTERS)}

def load_data(df):
    X = df.iloc[:, :400].values.astype(np.float32)
    y = np.array([LABEL2IDX[l] for l in df['label']], dtype=int)
    return X, y

def split_by_fonts(df, test_fonts):
    test_mask = df['font'].isin(test_fonts)
    X_train, y_train = load_data(df[~test_mask])
    X_test,  y_test = load_data(df[test_mask])
    return X_train, y_train, X_test, y_test

def plot_weight_heatmap(model):
    if hasattr(model, 'weights'):  # MLP
        W = model.weights[0]  # (400, hidden_size) — first hidden layer
        n_show = min(16, W.shape[1])
        ncols = 8
        nrows = (n_show + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.5, nrows * 1.5))
        vmax = np.abs(W).max()
        for i, ax in enumerate(axes.flat):
            if i < n_show:
                ax.imshow(W[:, i].reshape(HEIGHT, WIDTH), cmap='RdBu_r', vmin=-vmax, vmax=vmax)
                ax.set_title(f"H{i}", fontsize=7)
            ax.axis('off')
        fig.suptitle(f"MLP — 1. Gizli Katman Ağırlıkları ({model.n_hidden} katman)", fontsize=11)
    else:  # Perceptron
        W = model.W  # (400, 26)
        vmax = np.abs(W).max()
        fig, axes = plt.subplots(3, 9, figsize=(13, 5))
        for i, ax in enumerate(axes.flat):
            if i < 26:
                ax.imshow(W[:, i].reshape(HEIGHT, WIDTH), cmap='RdBu_r', vmin=-vmax, vmax=vmax)
                ax.set_title(LETTERS[i], fontsize=9)
            ax.axis('off')
        fig.suptitle("Perceptron — Weight maps (one per letter)", fontsize=11)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(model, X, y):
    preds = model.predict(X)
    n = len(LETTERS)
    cm = np.zeros((n, n), dtype=int)
    for true, pred in zip(y, preds):
        cm[true, pred] += 1

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(n)); ax.set_xticklabels(LETTERS, fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(LETTERS, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


def plot_loss_acc(loss_hist, acc_hist):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3))
    ax1.plot(loss_hist, color='#e05c5c')
    ax1.set_title("MSE Loss"); ax1.set_xlabel("Epoch"); ax1.grid(alpha=0.3)
    ax2.plot(acc_hist, color='#5c8fe0')
    ax2.set_title("Accuracy"); ax2.set_xlabel("Epoch")
    ax2.set_ylim(0, 1.05); ax2.grid(alpha=0.3)
    fig.tight_layout()
    return fig
