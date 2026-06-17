import os
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from dataset import get_dataloaders
from model import get_model, unfreeze_last_blocks

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(ROOT, "data", "FracAtlas")
SAVE_DIR     = os.path.join(ROOT, "saved_models")
OUTPUT_DIR   = os.path.join(ROOT, "outputs")
CKPT_PATH    = os.path.join(SAVE_DIR, "best_model.pth")
HISTORY_PATH = os.path.join(OUTPUT_DIR, "training_history.json")

# ── Hyperparameters ───────────────────────────────────────────────────────────
SEED           = 42
BATCH_SIZE     = 32
NUM_WORKERS    = 0   # 0 required on Windows with default spawn start method
EPOCHS         = 30
UNFREEZE_EPOCH = 8   # freeze backbone for longer before fine-tuning
HEAD_LR        = 1e-3
HEAD_LR_FINE   = 1e-4
BACKBONE_LR    = 1e-5
EARLY_STOP_PAT = 8
SCHED_PATIENCE = 3
SCHED_FACTOR   = 0.5


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer, device, is_train: bool, epoch: int, total_epochs: int):
    model.train() if is_train else model.eval()
    total_loss, correct, n = 0.0, 0, 0

    phase = "Train" if is_train else "Val  "
    bar = tqdm(loader, desc=f"Epoch {epoch:02d}/{total_epochs} [{phase}]", leave=False, unit="batch")

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for imgs, labels in bar:
            imgs   = imgs.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            logits = model(imgs)
            loss   = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            preds   = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == labels).sum().item()
            total_loss += loss.item() * imgs.size(0)
            n += imgs.size(0)

            bar.set_postfix(loss=f"{total_loss/n:.4f}", acc=f"{correct/n:.4f}")

    return total_loss / n, correct / n


def build_optimizer(model, phase: int):
    if phase == 1:
        return Adam(model.classifier.parameters(), lr=HEAD_LR)
    backbone_params = [p for name, p in model.named_parameters()
                       if "classifier" not in name and p.requires_grad]
    return Adam([
        {"params": backbone_params,                  "lr": BACKBONE_LR},
        {"params": model.classifier.parameters(),    "lr": HEAD_LR_FINE},
    ])


def train():
    set_seeds(SEED)
    os.makedirs(SAVE_DIR,   exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, _, train_df, _, _ = get_dataloaders(
        DATA_DIR, BATCH_SIZE, NUM_WORKERS
    )

    model     = get_model(freeze_backbone=True).to(device)
    # Use plain BCE — WeightedRandomSampler already handles class imbalance.
    # Adding pos_weight on top would double-penalise the minority class.
    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_optimizer(model, phase=1)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=SCHED_FACTOR, patience=SCHED_PATIENCE)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss    = float("inf")
    patience_counter = 0
    phase            = 1

    for epoch in range(1, EPOCHS + 1):
        if epoch == UNFREEZE_EPOCH + 1 and phase == 1:
            print(f"\n--- Unfreezing last 2 backbone blocks at epoch {epoch} ---")
            unfreeze_last_blocks(model, n=2)
            optimizer = build_optimizer(model, phase=2)
            scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=SCHED_FACTOR, patience=SCHED_PATIENCE)
            phase = 2

        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, True,  epoch, EPOCHS)
        val_loss,   val_acc   = run_epoch(model, val_loader,   criterion, optimizer, device, False, epoch, EPOCHS)

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            torch.save({
                "epoch":           epoch,
                "model_state":     model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_val_loss":   best_val_loss,
            }, CKPT_PATH)
            marker = "  <- best"

        else:
            patience_counter += 1

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f}{marker}"
        )

        if patience_counter >= EARLY_STOP_PAT:
            print(f"\nEarly stopping at epoch {epoch} (no improvement for {EARLY_STOP_PAT} epochs).")
            break

    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining history saved to {HISTORY_PATH}")
    print(f"Best model checkpoint: {CKPT_PATH}")


if __name__ == "__main__":
    train()
