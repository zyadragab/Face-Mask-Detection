"""Test-set evaluation of a trained FaceMaskCNN checkpoint.

Extracted from Notebook 05. Reads the checkpoint (never modifies it), runs one pass over the test
set and writes metrics to a results folder. Run it independently of training:

    python -m src.evaluate

Run it once on the final model. The test set must not be used for model selection or tuning.
"""

import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.architecture import EXPECTED_PARAMETERS, FaceMaskCNN
from src.preprocessing import (BATCH_SIZE, BEST_MODEL_PATH, CLASS_TO_IDX, DATASET_ROOT, IDX_TO_CLASS,
                               MODEL_DIR, NORM_MEAN, NORM_STD, NUM_CLASSES, SPLITS_DIR,
                               FaceMaskDataset, build_transforms, load_split, make_loader, set_seed,
                               split_paths)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

REQUIRED_CHECKPOINT_KEYS = ["model_state_dict", "epoch", "best_val_loss", "class_to_idx", "idx_to_class",
                            "norm_mean", "norm_std", "image_size", "dropout_rate", "model_config",
                            "training_config", "seed"]


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint_model(checkpoint_path, device=DEVICE):
    """Loads the checkpoint (weights_only=True) and rebuilds the model from its stored configuration.

    Returns (model in eval mode, checkpoint dict). Weights are loaded with strict key matching.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    absent = [k for k in REQUIRED_CHECKPOINT_KEYS if k not in checkpoint]
    assert not absent, f"Checkpoint is missing field(s): {absent}"

    # Class mapping, image size and normalization stored in the checkpoint
    assert checkpoint["class_to_idx"] == CLASS_TO_IDX, f"Class mapping differs: {checkpoint['class_to_idx']}"
    assert checkpoint["idx_to_class"] == IDX_TO_CLASS, "Index-to-class mapping differs."
    assert tuple(checkpoint["image_size"]) == (128, 128)
    assert list(checkpoint["norm_mean"]) == NORM_MEAN and list(checkpoint["norm_std"]) == NORM_STD

    # Rebuild the model from the checkpoint's own configuration and load the weights strictly
    config = checkpoint["model_config"]
    assert config["architecture"] == "FaceMaskCNN" and config["num_classes"] == NUM_CLASSES
    model = FaceMaskCNN(num_classes=config["num_classes"],
                        dropout_rate=config["dropout_rate"],
                        in_channels=config["in_channels"],
                        block_channels=tuple(config["block_channels"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    parameters = sum(p.numel() for p in model.parameters())
    assert parameters == EXPECTED_PARAMETERS, f"Unexpected parameter count: {parameters:,}"
    assert not model.training and next(model.parameters()).device.type == device.type
    return model, checkpoint


def predict_test(model, loader, device=DEVICE):
    """Returns (average loss, true labels, predicted labels, class probabilities) for every image in `loader`."""
    criterion = nn.CrossEntropyLoss()                   # no class weights, as in training
    model.eval()
    total_loss, total_samples = 0.0, 0
    all_labels, all_predictions, all_probabilities = [], [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite test loss: {loss.item()}")

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            all_labels.append(labels.cpu())
            all_predictions.append(logits.argmax(dim=1).cpu())
            all_probabilities.append(torch.softmax(logits, dim=1).cpu())     # for reporting only

    assert total_samples == len(loader.dataset), "Not every test image was evaluated."
    return (total_loss / total_samples,
            torch.cat(all_labels).numpy(),
            torch.cat(all_predictions).numpy(),
            torch.cat(all_probabilities).numpy())


def save_confusion_matrix_plot(cm, accuracy, n_images, path):
    import matplotlib
    matplotlib.use("Agg")                               # no display needed
    import matplotlib.pyplot as plt

    class_names = [IDX_TO_CLASS[i] for i in sorted(IDX_TO_CLASS)]
    cm_percent = cm / cm.sum(axis=1, keepdims=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, matrix, title, fmt in [(axes[0], cm, "Confusion Matrix (counts)", "d"),
                                   (axes[1], cm_percent, "Confusion Matrix (% of true class)", ".1f")]:
        image = ax.imshow(matrix, cmap="Blues", vmin=0)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_yticks(range(NUM_CLASSES))
        ax.set_xticklabels(class_names, rotation=20, ha="right")
        ax.set_yticklabels(class_names)
        threshold = matrix.max() / 2
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                ax.text(j, i, format(matrix[i, j], fmt), ha="center", va="center", fontsize=12,
                        color="white" if matrix[i, j] > threshold else "black")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"Test set: {n_images} images, accuracy {accuracy:.2%}", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def compute_and_save_metrics(test_df, test_loss, y_true, y_pred, y_prob, checkpoint, checkpoint_path,
                             checkpoint_sha256, results_dir):
    """Accuracy, per-class and averaged precision/recall/F1, confusion matrix, report, predictions."""
    from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                                 precision_recall_fscore_support)

    os.makedirs(results_dir, exist_ok=True)
    confusion_png = os.path.join(results_dir, "confusion_matrix.png")
    confusion_csv = os.path.join(results_dir, "confusion_matrix.csv")
    report_txt = os.path.join(results_dir, "classification_report.txt")
    per_class_csv = os.path.join(results_dir, "per_class_metrics.csv")
    predictions_csv = os.path.join(results_dir, "test_predictions.csv")
    metrics_json = os.path.join(results_dir, "test_metrics.json")

    labels = sorted(IDX_TO_CLASS)                           # [0, 1, 2]
    class_names = [IDX_TO_CLASS[i] for i in labels]

    cm = confusion_matrix(y_true, y_pred, labels=labels)    # rows: true class, columns: predicted class
    assert cm.sum() == len(y_true) and (cm.sum(axis=1) > 0).all(), "A class is missing from the test labels."

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                                     zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro",
                                            zero_division=0)[:3]
    weighted = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted",
                                               zero_division=0)[:3]

    # Cross-check against hand calculation from the confusion matrix
    diagonal = np.diag(cm)
    assert np.isclose(accuracy, diagonal.sum() / cm.sum())
    assert np.allclose(recall, diagonal / cm.sum(axis=1))
    assert np.allclose(precision, diagonal / np.maximum(cm.sum(axis=0), 1))
    assert np.array_equal(support, cm.sum(axis=1))

    per_class_df = pd.DataFrame({"class": class_names, "precision": precision, "recall": recall,
                                 "f1_score": f1, "support": support})
    per_class_df.loc[len(per_class_df)] = ["macro avg", *macro, int(support.sum())]
    per_class_df.loc[len(per_class_df)] = ["weighted avg", *weighted, int(support.sum())]

    print(f"Test loss:      {test_loss:.4f}")
    print(f"Test accuracy:  {accuracy:.4f} ({accuracy:.2%}) | {diagonal.sum()} of {cm.sum()} correct\n")
    print(per_class_df.round(4).to_string())

    # Confusion matrix
    save_confusion_matrix_plot(cm, accuracy, len(y_true), confusion_png)
    pd.DataFrame(cm, index=[f"true_{n}" for n in class_names],
                 columns=[f"pred_{n}" for n in class_names]).to_csv(confusion_csv)

    # Classification report, per-class metrics, predictions
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names, digits=4,
                                   zero_division=0)
    print("\n" + report)
    with open(report_txt, "w") as f:
        f.write(report)
    per_class_df.to_csv(per_class_csv, index=False)

    predictions_df = test_df[["image_path", "class_name", "label"]].copy()
    predictions_df["predicted_label"] = y_pred
    predictions_df["predicted_class"] = [IDX_TO_CLASS[i] for i in y_pred]
    predictions_df["confidence"] = y_prob.max(axis=1)
    predictions_df["correct"] = predictions_df["label"] == predictions_df["predicted_label"]
    for idx, name in IDX_TO_CLASS.items():
        predictions_df[f"prob_{name}"] = y_prob[:, idx]
    predictions_df.to_csv(predictions_csv, index=False)

    errors = predictions_df[~predictions_df["correct"]]
    print(f"Misclassified test images: {len(errors)} of {len(predictions_df)}")
    if len(errors):
        print(errors[["image_path", "class_name", "predicted_class", "confidence"]].round(4)
              .reset_index(drop=True).to_string())

    # Summary JSON
    summary = {
        "checkpoint": checkpoint_path,
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "validation_loss_at_checkpoint": float(checkpoint["best_val_loss"]),
        "validation_accuracy_at_checkpoint": (float(checkpoint["best_val_accuracy"])
                                              if "best_val_accuracy" in checkpoint else None),
        "test_images": int(len(y_true)),
        "correct_predictions": int(diagonal.sum()),
        "test_loss": float(test_loss),
        "test_accuracy": float(accuracy),
        "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]), "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                             "f1_score": float(f1[i]), "support": int(support[i])}
                      for i, name in enumerate(class_names)},
        "confusion_matrix": {"labels": class_names, "rows": "true class", "columns": "predicted class",
                             "values": cm.tolist()},
    }
    with open(metrics_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved in: {results_dir}")
    for path in [confusion_png, confusion_csv, report_txt, per_class_csv, predictions_csv, metrics_json]:
        print("  -", os.path.basename(path))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained FaceMaskCNN checkpoint on the test set.")
    parser.add_argument("--checkpoint", default=BEST_MODEL_PATH, help="Path to best_model.pth")
    parser.add_argument("--dataset-root", default=DATASET_ROOT,
                        help="Folder containing with_mask/, without_mask/, mask_weared_incorrect/")
    parser.add_argument("--splits-dir", default=SPLITS_DIR, help="Folder with test.csv")
    parser.add_argument("--results-dir", default=os.path.join(MODEL_DIR, "results"),
                        help="Output folder for metrics, plots and predictions")
    args = parser.parse_args()

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    test_csv = split_paths(args.splits_dir)["test"]
    if not os.path.isfile(test_csv):
        raise FileNotFoundError(f"Test split file not found: {test_csv}")

    set_seed()
    print("Device:", DEVICE)

    # Fingerprint of the checkpoint, checked again at the end (read-only guarantee)
    checkpoint_sha256 = sha256_of(args.checkpoint)
    model, checkpoint = load_checkpoint_model(args.checkpoint)
    print(f"Checkpoint loaded: epoch {checkpoint['epoch']} | validation loss {checkpoint['best_val_loss']:.4f}")

    # Test split: same checks as training, paths re-pointed at the local dataset folder
    test_df = load_split("test", test_csv, args.dataset_root)
    assert test_df["image_path"].map(os.path.isfile).all(), "Some test images are missing."
    assert not test_df["image_path"].duplicated().any(), "Duplicate paths in test.csv"

    # Evaluation transform: normalization values stored in the checkpoint, no augmentation
    _, eval_transform = build_transforms(checkpoint["norm_mean"], checkpoint["norm_std"])
    test_dataset = FaceMaskDataset(test_df, eval_transform)
    test_loader = make_loader(test_dataset, shuffle=False, batch_size=BATCH_SIZE)   # no shuffling: keeps CSV order

    test_loss, y_true, y_pred, y_prob = predict_test(model, test_loader)

    # The prediction order must match the rows of test.csv
    assert np.array_equal(y_true, test_df["label"].to_numpy()), "Prediction order differs from test.csv."
    assert np.allclose(y_prob.sum(axis=1), 1.0, atol=1e-4)
    print(f"Evaluated {len(y_true)} test images | test loss {test_loss:.4f}\n")

    compute_and_save_metrics(test_df, test_loss, y_true, y_pred, y_prob, checkpoint, args.checkpoint,
                             checkpoint_sha256, args.results_dir)

    assert sha256_of(args.checkpoint) == checkpoint_sha256, "The checkpoint file changed during evaluation."
    print("Checkpoint file unchanged: yes")


if __name__ == "__main__":
    main()
