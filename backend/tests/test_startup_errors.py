"""Clear errors for missing or broken model files (no real models needed)."""
import pytest

from app.core.detector import YuNetDetector


def test_corrupt_yunet_file_gives_a_readable_error(tmp_path):
    fake = tmp_path / "fake.onnx"
    fake.write_bytes(b"\0" * 150_000)
    with pytest.raises(RuntimeError, match="probably corrupt"):
        YuNetDetector(fake, 0.6, 0.3, 5000, 1280)


def test_missing_checkpoint_gives_a_readable_error(tmp_path):
    pytest.importorskip("torch")
    from app.core.classifier import FaceMaskClassifier
    with pytest.raises(FileNotFoundError, match="best_model.pth"):
        FaceMaskClassifier(tmp_path / "nope.pth", "cpu")


def test_wrong_checkpoint_contents_are_rejected(tmp_path):
    torch = pytest.importorskip("torch")
    from app.core.classifier import FaceMaskClassifier
    bad = tmp_path / "bad.pth"
    torch.save({"model_state_dict": {}}, bad)
    with pytest.raises(ValueError, match="missing field"):
        FaceMaskClassifier(bad, "cpu")
