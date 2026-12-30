"""Loads the trained FaceMaskCNN checkpoint (read-only) and classifies face crops.

Inference preprocessing is the exact `eval_transform` from Notebook 05:
    v2.ToImage() -> v2.ToDtype(float32, scale=True) -> v2.Normalize(mean, std)
applied to a 128x128 RGB PIL image. The checkpoint file is never written to.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import v2

from src.architecture import EXPECTED_PARAMETERS, FaceMaskCNN   # canonical CNN (project-level src/)
from .types import Prediction

logger = logging.getLogger(__name__)

# Approved configuration (Notebooks 03-05). The checkpoint is verified against these.
CLASS_TO_IDX = {"with_mask": 0, "without_mask": 1, "mask_weared_incorrect": 2}
IDX_TO_CLASS = {idx: name for name, idx in CLASS_TO_IDX.items()}
IMAGE_SIZE = (128, 128)
NORM_MEAN = [0.485696, 0.411746, 0.378135]
NORM_STD = [0.271880, 0.246902, 0.245319]
MAX_BATCH = 64


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FaceMaskClassifier:
    def __init__(self, checkpoint_path: Path, device_preference: str = "auto"):
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}\n"
                "Put best_model.pth in the project's 'model_weights' folder or set CHECKPOINT_PATH in .env."
            )

        if device_preference == "cuda" and not torch.cuda.is_available():
            logger.warning("DEVICE=cuda requested but CUDA is not available; using CPU.")
        use_cuda = device_preference != "cpu" and torch.cuda.is_available()
        self.device = torch.device("cuda" if use_cuda else "cpu")

        self.checkpoint_sha256 = _sha256(checkpoint_path)

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)

        required = ["model_state_dict", "epoch", "class_to_idx", "idx_to_class", "norm_mean",
                    "norm_std", "image_size", "model_config"]
        absent = [k for k in required if k not in checkpoint]
        if absent:
            raise ValueError(f"Checkpoint is missing field(s): {absent}")

        # Everything stored in the checkpoint must agree with the approved configuration.
        if checkpoint["class_to_idx"] != CLASS_TO_IDX or checkpoint["idx_to_class"] != IDX_TO_CLASS:
            raise ValueError(f"Class mapping in the checkpoint differs: {checkpoint['class_to_idx']}")
        if tuple(checkpoint["image_size"]) != IMAGE_SIZE:
            raise ValueError(f"Unexpected image size in the checkpoint: {checkpoint['image_size']}")
        if list(checkpoint["norm_mean"]) != NORM_MEAN or list(checkpoint["norm_std"]) != NORM_STD:
            raise ValueError("Normalization values in the checkpoint differ from the approved ones.")

        config = checkpoint["model_config"]
        if config["architecture"] != "FaceMaskCNN" or config["num_classes"] != len(CLASS_TO_IDX):
            raise ValueError(f"Unexpected model configuration: {config}")

        model = FaceMaskCNN(
            num_classes=config["num_classes"],
            dropout_rate=config["dropout_rate"],
            in_channels=config["in_channels"],
            block_channels=tuple(config["block_channels"]),
        )
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        parameters = sum(p.numel() for p in model.parameters())
        if parameters != EXPECTED_PARAMETERS:
            raise ValueError(f"Unexpected parameter count: {parameters:,}")

        self.model = model.to(self.device).eval()
        self.epoch = int(checkpoint["epoch"])
        self.best_val_accuracy = checkpoint.get("best_val_accuracy")
        self.class_names = dict(IDX_TO_CLASS)
        self.image_size = IMAGE_SIZE            # (width, height)
        del checkpoint                          # free the optimizer state that is stored alongside

        # Exact eval_transform from Notebook 05 (input: 128x128 RGB PIL image).
        self.transform = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),   # [0, 255] -> [0, 1]
            v2.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ])

        logger.info("FaceMaskCNN loaded: epoch %d, %s parameters, device %s, sha256 %s...",
                    self.epoch, f"{parameters:,}", self.device, self.checkpoint_sha256[:16])

    @torch.inference_mode()
    def predict(self, faces: list[Image.Image]) -> list[Prediction]:
        """Classify 128x128 RGB PIL images. Returns one Prediction per image, in order."""
        results: list[Prediction] = []
        for start in range(0, len(faces), MAX_BATCH):
            chunk = faces[start:start + MAX_BATCH]
            batch = torch.stack([self.transform(img) for img in chunk]).to(self.device)
            probabilities = torch.softmax(self.model(batch), dim=1).cpu()
            for row in probabilities:
                results.append(Prediction(class_index=int(row.argmax()),
                                          probabilities=tuple(float(p) for p in row)))
        return results
