"""Training pipeline for FaceMaskCNN.

Extracted from Notebook 04 (configuration, training/validation loops, checkpointing, early
stopping, history). Hyperparameters are unchanged. Importing this module does not start training;
run it as a script:

    python -m src.train
"""

import argparse
import os
import time

import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.architecture import (BLOCK_CHANNELS, DROPOUT_RATE, EXPECTED_PARAMETERS, IN_CHANNELS,
                              FaceMaskCNN)
from src.preprocessing import (BATCH_SIZE, BEST_MODEL_PATH, CLASS_TO_IDX, DATASET_ROOT, IDX_TO_CLASS,
                               IMAGE_SIZE, MODEL_DIR, NORM_MEAN, NORM_STD, NUM_CLASSES, SEED,
                               SPLITS_DIR, FaceMaskDataset, build_transforms, load_split,
                               make_loader, set_seed, split_paths, verify_images_exist)

# --------------------------------------------------------------------------------------
# Configuration (Notebook 04, section 1.3)
# --------------------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 50
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

# ReduceLROnPlateau (monitors validation loss)
SCHEDULER_MODE = "min"
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 3
MIN_LR = 0.000001

# Early stopping (monitors validation loss)
EARLY_STOPPING_MONITOR = "val_loss"
EARLY_STOPPING_PATIENCE = 8
EARLY_STOPPING_MIN_DELTA = 0.0

# Stored inside the checkpoint so the model can be rebuilt later for inference and evaluation
MODEL_CONFIG = {
    "architecture": "FaceMaskCNN",
    "in_channels": IN_CHANNELS,
    "block_channels": list(BLOCK_CHANNELS),
    "num_classes": NUM_CLASSES,
    "dropout_rate": DROPOUT_RATE,
}
TRAINING_CONFIG = {
    "batch_size": BATCH_SIZE,
    "max_epochs": EPOCHS,
    "loss": "CrossEntropyLoss (no class weights)",
    "optimizer": "AdamW",
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "scheduler": "ReduceLROnPlateau",
    "scheduler_mode": SCHEDULER_MODE,
    "scheduler_factor": SCHEDULER_FACTOR,
    "scheduler_patience": SCHEDULER_PATIENCE,
    "min_lr": MIN_LR,
    "early_stopping_monitor": EARLY_STOPPING_MONITOR,
    "early_stopping_patience": EARLY_STOPPING_PATIENCE,
    "early_stopping_min_delta": EARLY_STOPPING_MIN_DELTA,
    "augmentation": "train only: horizontal flip p=0.5, rotation 10 degrees, brightness/contrast 0.2",
}


# --------------------------------------------------------------------------------------
# Components
# --------------------------------------------------------------------------------------
def build_loaders(train_dataset, val_dataset):
    """Returns (train_loader, val_loader), each with a freshly seeded generator."""
    return make_loader(train_dataset, shuffle=True), make_loader(val_dataset, shuffle=False)


def build_training_components():
    """Creates a freshly initialized model, loss, optimizer and scheduler (seeded for reproducibility)."""
    set_seed(deterministic=True)
    model = FaceMaskCNN(num_classes=NUM_CLASSES, dropout_rate=DROPOUT_RATE).to(DEVICE)
    criterion = nn.CrossEntropyLoss()                                   # no class weights, expects raw logits
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode=SCHEDULER_MODE, factor=SCHEDULER_FACTOR,
                                  patience=SCHEDULER_PATIENCE, min_lr=MIN_LR)
    return model, criterion, optimizer, scheduler


def verify_components(model, criterion, optimizer, scheduler):
    """Asserts that all components match the approved configuration. Does not train anything."""
    # Model: output shape, parameter count, device
    dummy = torch.randn(BATCH_SIZE, 3, *IMAGE_SIZE, generator=torch.Generator().manual_seed(SEED)).to(DEVICE)
    model.eval()
    with torch.no_grad():
        logits = model(dummy)
    assert logits.shape == (BATCH_SIZE, NUM_CLASSES), f"Unexpected output shape {tuple(logits.shape)}"
    assert torch.isfinite(logits).all(), "Logits contain NaN or Inf."
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == EXPECTED_PARAMETERS == 1_173_987, f"Unexpected parameter count: {trainable:,}"
    assert all(p.device.type == DEVICE.type for p in model.parameters()), f"Model is not on {DEVICE}."

    # Loss
    assert isinstance(criterion, nn.CrossEntropyLoss) and criterion.weight is None

    # Optimizer
    assert type(optimizer) is AdamW and len(optimizer.param_groups) == 1
    group = optimizer.param_groups[0]
    assert {id(p) for p in group["params"]} == {id(p) for p in model.parameters()}, \
        "Optimizer is not connected to this model's parameters."
    assert group["lr"] == 0.001 and group["weight_decay"] == 0.0001

    # Scheduler
    assert isinstance(scheduler, ReduceLROnPlateau) and scheduler.optimizer is optimizer
    assert scheduler.mode == "min" and scheduler.factor == 0.5 and scheduler.patience == 3
    assert scheduler.min_lrs == [1e-6]

    # Early stopping configuration
    assert EARLY_STOPPING_MONITOR == "val_loss" and EARLY_STOPPING_PATIENCE == 8
    assert EARLY_STOPPING_MIN_DELTA == 0.0

    # Nothing has been trained
    assert len(optimizer.state) == 0 and scheduler.num_bad_epochs == 0
    assert all(p.grad is None for p in model.parameters())
    return trainable


# --------------------------------------------------------------------------------------
# Training and validation loops (Notebook 04, section 4)
# --------------------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, expected_samples=None):
    """One pass over `loader` with weight updates. Returns (average loss, accuracy)."""
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss: {loss.item()}")
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)                       # the last batch may be smaller than BATCH_SIZE
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    assert total_samples > 0, "The loader returned no samples."
    if expected_samples is not None:
        assert total_samples == expected_samples, f"Processed {total_samples} of {expected_samples} samples."
    return total_loss / total_samples, total_correct / total_samples


def validate(model, loader, criterion, expected_samples=None):
    """One pass over `loader` without gradients or weight updates. Returns (average loss, accuracy).

    This is the ``evaluate`` function of Notebook 04, renamed to avoid confusion with ``src.evaluate``.
    """
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite validation loss: {loss.item()}")

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size

    assert total_samples > 0, "The loader returned no samples."
    if expected_samples is not None:
        assert total_samples == expected_samples, f"Processed {total_samples} of {expected_samples} samples."
    return total_loss / total_samples, total_correct / total_samples


# --------------------------------------------------------------------------------------
# Checkpointing and the full training run (Notebook 04, section 5)
# --------------------------------------------------------------------------------------
def save_checkpoint(model, optimizer, epoch, best_val_loss, best_val_accuracy, path=BEST_MODEL_PATH):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,                                   # 1-based epoch number
        "best_val_loss": best_val_loss,
        "best_val_accuracy": best_val_accuracy,           # validation accuracy at this epoch
        "class_to_idx": CLASS_TO_IDX,
        "idx_to_class": IDX_TO_CLASS,
        "norm_mean": NORM_MEAN,
        "norm_std": NORM_STD,
        "image_size": IMAGE_SIZE,
        "dropout_rate": DROPOUT_RATE,
        "model_config": MODEL_CONFIG,
        "training_config": TRAINING_CONFIG,
        "seed": SEED,
    }
    temp_path = path + ".tmp"
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, path)                           # atomic replace


def load_best_checkpoint(model, path=BEST_MODEL_PATH):
    """Loads the best weights into `model` and leaves it in evaluation mode. Returns the checkpoint."""
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return checkpoint


def fit(model, train_loader, val_loader, criterion, optimizer, scheduler,
        checkpoint_path=BEST_MODEL_PATH, history_csv=None):
    """Full training run. Returns (history DataFrame, summary dict)."""
    history = []
    best_val_loss, best_val_accuracy, best_epoch = float("inf"), None, 0
    epochs_without_improvement = 0
    early_stopping_triggered, interrupted = False, False

    try:
        for epoch in range(1, EPOCHS + 1):
            start = time.time()
            learning_rate = optimizer.param_groups[0]["lr"]          # rate used during this epoch

            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer,
                                                    expected_samples=len(train_loader.dataset))
            val_loss, val_acc = validate(model, val_loader, criterion,
                                         expected_samples=len(val_loader.dataset))

            scheduler.step(val_loss)                                 # scheduler monitors validation loss

            if val_loss < best_val_loss - EARLY_STOPPING_MIN_DELTA:  # same rule for checkpoint and early stopping
                best_val_loss, best_val_accuracy, best_epoch = val_loss, val_acc, epoch
                epochs_without_improvement = 0
                save_checkpoint(model, optimizer, epoch, best_val_loss, best_val_accuracy, checkpoint_path)
                status = "best, checkpoint saved"
            else:
                epochs_without_improvement += 1
                status = f"no improvement {epochs_without_improvement}/{EARLY_STOPPING_PATIENCE}"

            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                            "train_accuracy": train_acc, "val_accuracy": val_acc,
                            "learning_rate": learning_rate})
            if history_csv:
                pd.DataFrame(history).to_csv(history_csv, index=False)   # completed epochs only

            print(f"Epoch {epoch:02d}/{EPOCHS} | train loss {train_loss:.4f} acc {train_acc:.2%} | "
                  f"val loss {val_loss:.4f} acc {val_acc:.2%} | lr {learning_rate:.1e} | "
                  f"{time.time() - start:.0f}s | {status}")

            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                early_stopping_triggered = True
                print(f"\nEarly stopping: no improvement for {EARLY_STOPPING_PATIENCE} consecutive epochs.")
                break
    except KeyboardInterrupt:
        interrupted = True
        print("\nTraining interrupted by the user. Keeping the best checkpoint saved so far.")

    summary = {
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_accuracy": best_val_accuracy,
        "final_learning_rate": optimizer.param_groups[0]["lr"],      # after the last scheduler step
        "early_stopping_triggered": early_stopping_triggered,
        "interrupted": interrupted,
    }
    return pd.DataFrame(history), summary


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train FaceMaskCNN (train and validation splits only).")
    parser.add_argument("--dataset-root", default=DATASET_ROOT,
                        help="Folder containing with_mask/, without_mask/, mask_weared_incorrect/")
    parser.add_argument("--splits-dir", default=SPLITS_DIR, help="Folder with train/validation/test CSV files")
    parser.add_argument("--model-dir", default=MODEL_DIR,
                        help="Output folder for best_model.pth and training_history.csv")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing an existing best_model.pth")
    args = parser.parse_args()

    checkpoint_path = os.path.join(args.model_dir, "best_model.pth")
    history_csv = os.path.join(args.model_dir, "training_history.csv")

    # Safety switch: never overwrite an existing checkpoint unless asked to
    if os.path.exists(checkpoint_path) and not args.overwrite:
        raise FileExistsError(f"{checkpoint_path} already exists. Move it, or pass --overwrite "
                              "to replace it.")
    if DEVICE.type != "cuda":
        print("WARNING: no GPU detected. Training on CPU will be very slow.")

    # Data: the test CSV is loaded for metadata checks only. No test dataset or loader is created.
    paths = split_paths(args.splits_dir)
    for csv_path in paths.values():
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"Required split file not found: {csv_path}. "
                                    "Run `python -m src.preprocessing` first.")
    splits = {name: load_split(name, path, args.dataset_root) for name, path in paths.items()}
    all_paths = pd.concat([df["image_path"] for df in splits.values()])
    assert not all_paths.duplicated().any(), "An image path appears more than once across the splits."
    verify_images_exist(splits, os.path.abspath(args.dataset_root))

    train_transform, eval_transform = build_transforms()
    train_dataset = FaceMaskDataset(splits["train"], train_transform)
    val_dataset = FaceMaskDataset(splits["validation"], eval_transform)

    os.makedirs(args.model_dir, exist_ok=True)

    # Fresh, freshly seeded objects
    model, criterion, optimizer, scheduler = build_training_components()
    train_loader, val_loader = build_loaders(train_dataset, val_dataset)
    verify_components(model, criterion, optimizer, scheduler)
    print(f"Starting training on {DEVICE}: up to {EPOCHS} epochs, batch size {BATCH_SIZE}\n")

    history_df, summary = fit(model, train_loader, val_loader, criterion, optimizer, scheduler,
                              checkpoint_path=checkpoint_path, history_csv=history_csv)

    # Reload the best weights (lowest validation loss) and re-evaluate on the validation set
    if summary["best_epoch"] == 0:
        raise RuntimeError("No epoch completed, so there is no checkpoint to load.")
    checkpoint = load_best_checkpoint(model, checkpoint_path)
    assert checkpoint["epoch"] == summary["best_epoch"], "Checkpoint epoch differs from the best epoch."
    reloaded_loss, reloaded_acc = validate(model, val_loader, criterion,
                                           expected_samples=len(val_dataset))
    print(f"\nBest checkpoint reloaded (epoch {checkpoint['epoch']}). "
          f"Validation loss {reloaded_loss:.4f} | accuracy {reloaded_acc:.2%}")
    if abs(reloaded_loss - checkpoint["best_val_loss"]) > 1e-4:
        print(f"WARNING: reloaded loss differs from the saved best ({checkpoint['best_val_loss']:.4f}).")

    # Summary (Notebook 04, section 6.1)
    assert len(history_df) == summary["epochs_completed"], "History does not match completed epochs."
    history_df.to_csv(history_csv, index=False)
    print(f"Total epochs completed:              {summary['epochs_completed']}")
    print(f"Best epoch:                          {summary['best_epoch']}")
    print(f"Best validation loss:                {summary['best_val_loss']:.4f}")
    print(f"Validation accuracy at best epoch:   {summary['best_val_accuracy']:.2%}")
    print(f"Final learning rate:                 {summary['final_learning_rate']:.1e}")
    print(f"Early stopping triggered:            {'Yes' if summary['early_stopping_triggered'] else 'No'}")
    if summary["interrupted"]:
        print("Note: training was interrupted manually.")
    print(f"\nCheckpoint: {checkpoint_path}\nHistory:    {history_csv}")


if __name__ == "__main__":
    main()
