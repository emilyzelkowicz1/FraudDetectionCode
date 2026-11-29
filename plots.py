#shared plot functions so both figures look the same.

import matplotlib.pyplot as plt

from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve)


def plot_confusion_matrix(y_true, y_pred, title, path):
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=["Legit", "Fraud"], values_format=",", cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_roc(y_true, probs_by_name, title, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, p in probs_by_name.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_true, p):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Random")
    ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)", title=title)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_pr(y_true, probs_by_name, title, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, p in probs_by_name.items():
        precision, recall, _ = precision_recall_curve(y_true, p)
        ax.plot(recall, precision, label=f"{name} (AP={average_precision_score(y_true, p):.3f})")
    ax.axhline(y_true.mean(), ls="--", color="grey", label="No skill (fraud rate)")
    ax.set(xlabel="Recall", ylabel="Precision", title=title)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
