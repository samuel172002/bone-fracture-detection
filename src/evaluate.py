import os
import json

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from dataset import get_dataloaders
from model import get_model

ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(ROOT, "data", "FracAtlas")
CKPT_PATH    = os.path.join(ROOT, "saved_models", "best_model.pth")
OUTPUT_DIR   = os.path.join(ROOT, "outputs")
HISTORY_PATH = os.path.join(OUTPUT_DIR, "training_history.json")


def load_model(device):
    model = get_model(freeze_backbone=False)
    ckpt  = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    print(f"Loaded model from epoch {ckpt['epoch']} (val_loss={ckpt['best_val_loss']:.4f})")
    return model


def collect_predictions(model, loader, device):
    all_probs, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            logits = model(imgs.to(device))
            probs  = torch.sigmoid(logits).squeeze(1).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.numpy().tolist())
    return np.array(all_probs), np.array(all_labels)


def plot_confusion_matrix(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Non-Fractured", "Fractured"],
                yticklabels=["Non-Fractured", "Fractured"])
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def plot_roc_curve(y_true, y_probs, auc_score, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc_score:.4f}", linewidth=2)
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Sensitivity)")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"ROC curve saved to {save_path}")


def plot_training_history(history_path, save_path):
    if not os.path.exists(history_path):
        return
    with open(history_path) as f:
        h = json.load(f)
    epochs = range(1, len(h["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, h["train_loss"], label="Train")
    axes[0].plot(epochs, h["val_loss"],   label="Val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, h["train_acc"], label="Train")
    axes[1].plot(epochs, h["val_acc"],   label="Val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training history plot saved to {save_path}")


def evaluate():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_loader, _, _, _ = get_dataloaders(DATA_DIR, batch_size=32, num_workers=4)
    model = load_model(device)

    probs, labels = collect_predictions(model, test_loader, device)
    preds = (probs >= 0.5).astype(int)

    print("\n--- Classification Report ---")
    print(classification_report(labels, preds, target_names=["Non-Fractured", "Fractured"]))

    auc = roc_auc_score(labels, probs)
    sensitivity = (preds[labels == 1] == 1).mean()
    specificity = (preds[labels == 0] == 0).mean()
    print(f"AUC-ROC:     {auc:.4f}")
    print(f"Sensitivity: {sensitivity:.4f}  (recall on Fractured class)")
    print(f"Specificity: {specificity:.4f}  (recall on Non-Fractured class)")

    plot_confusion_matrix(labels, preds,  os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    plot_roc_curve(labels, probs, auc,    os.path.join(OUTPUT_DIR, "roc_curve.png"))
    plot_training_history(HISTORY_PATH,   os.path.join(OUTPUT_DIR, "training_history.png"))


if __name__ == "__main__":
    evaluate()
