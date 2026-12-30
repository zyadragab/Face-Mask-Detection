"""Tests with the REAL checkpoint and REAL PyTorch. Skipped when torch or the checkpoint is missing.
The checkpoint is only read; the tests verify it is unchanged afterwards."""
import hashlib

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
from .conftest import StubDetector, real_checkpoint_path   # noqa: E402

CKPT = real_checkpoint_path()
pytestmark = pytest.mark.skipif(not CKPT.is_file(), reason=f"checkpoint not found: {CKPT}")

APPROVED_SHA256 = "18fb2984b7a3fbc211db0d48c72691cfbdee6f7b62f95f6081e4be5a13dca704"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def checkpoint_hash_before():
    return sha(CKPT)


@pytest.fixture(scope="module")
def real(checkpoint_hash_before):
    from app.core.classifier import FaceMaskClassifier
    return FaceMaskClassifier(CKPT, "cpu")


def noise(n, seed=0):
    rng = np.random.default_rng(seed)
    return [Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)) for _ in range(n)]


def test_checkpoint_is_the_approved_file(checkpoint_hash_before):
    assert checkpoint_hash_before == APPROVED_SHA256


def test_strict_loading_and_configuration(real):
    from app.core.classifier import CLASS_TO_IDX, EXPECTED_PARAMETERS, IMAGE_SIZE, NORM_MEAN, NORM_STD
    assert CLASS_TO_IDX == {"with_mask": 0, "without_mask": 1, "mask_weared_incorrect": 2}
    assert real.class_names == {0: "with_mask", 1: "without_mask", 2: "mask_weared_incorrect"}
    assert IMAGE_SIZE == (128, 128) and real.image_size == (128, 128)
    assert NORM_MEAN == [0.485696, 0.411746, 0.378135] and NORM_STD == [0.271880, 0.246902, 0.245319]
    assert sum(p.numel() for p in real.model.parameters()) == EXPECTED_PARAMETERS == 1_173_987
    assert real.epoch == 35 and abs(real.best_val_accuracy - 0.9900) < 5e-4
    assert not real.model.training


def test_load_state_dict_really_is_strict():
    """Prove strict=True matters: a model with a different layout must be rejected."""
    from src.architecture import FaceMaskCNN
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
    wrong = FaceMaskCNN(num_classes=3, dropout_rate=0.4, block_channels=(32, 64, 128, 512))
    with pytest.raises(RuntimeError):
        wrong.load_state_dict(ckpt["model_state_dict"], strict=True)


def test_preprocessing_equals_manual_normalisation(real):
    img = noise(1)[0]
    x = real.transform(img)
    a = np.asarray(img).astype(np.float32) / 255
    m = np.array([0.485696, 0.411746, 0.378135], np.float32)
    s = np.array([0.271880, 0.246902, 0.245319], np.float32)
    ref = torch.from_numpy(((a - m) / s).transpose(2, 0, 1))
    assert x.shape == (3, 128, 128) and x.dtype == torch.float32
    assert float((x - ref).abs().max()) < 1e-5


def test_softmax_output_is_valid_and_deterministic(real):
    imgs = noise(3)
    first, second = real.predict(imgs), real.predict(imgs)
    for a, b in zip(first, second):
        assert abs(sum(a.probabilities) - 1) < 1e-5 and all(0 <= p <= 1 for p in a.probabilities)
        assert a.class_index == b.class_index and np.allclose(a.probabilities, b.probabilities, atol=1e-6)
        assert a.class_index == int(np.argmax(a.probabilities))


def test_batch_result_equals_single_image_results(real):
    imgs = noise(4)
    batch = real.predict(imgs)
    for img, b in zip(imgs, batch):
        assert np.allclose(real.predict([img])[0].probabilities, b.probabilities, atol=1e-4)


def test_pipeline_with_real_classifier_and_stand_in_detector(real, settings):
    """REAL classifier, STAND-IN detector: checks the real forward pass inside the pipeline."""
    from app.core.pipeline import FaceMaskPipeline
    result = FaceMaskPipeline(StubDetector(), real, settings).process(np.full((480, 640, 3), 140, np.uint8))
    assert len(result.faces) == 3
    for f in result.faces:
        assert f.class_name in real.class_names.values() and abs(sum(f.probabilities.values()) - 100) < 0.1
    assert sum(result.statistics[k] for k in ("with_mask", "without_mask", "incorrect_mask")) == 3


def test_checkpoint_file_is_unchanged_after_everything(real, checkpoint_hash_before):
    real.predict(noise(2))
    assert sha(CKPT) == checkpoint_hash_before == APPROVED_SHA256
