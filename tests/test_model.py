import pytest
import torch

from config import settings
from models.cnn_model import FaceAntiSpoofCNN, build_model, count_parameters, load_model, predict_real_probability, save_checkpoint


def test_output_shape_and_probabilities():
    model = build_model("cpu")
    batch = torch.randn(3, 3, settings.IMAGE_SIZE, settings.IMAGE_SIZE)
    assert model(batch).shape == (3, settings.NUM_CLASSES)
    probabilities = predict_real_probability(model, batch)
    assert probabilities.shape == (3,) and bool(((probabilities >= 0) & (probabilities <= 1)).all())
    assert count_parameters(model) > 1_000_000


def test_wrong_input_channels_rejected():
    with pytest.raises(ValueError):
        FaceAntiSpoofCNN()(torch.randn(2, 1, 64, 64))


def test_save_load_round_trip(tmp_path):
    model = build_model("cpu").eval()
    path = save_checkpoint(model, tmp_path / "m.pth", {"epoch": 3, "acc": 0.5})
    loaded, metadata = load_model(path, "cpu")
    sample = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        assert torch.allclose(model(sample), loaded(sample), atol=1e-6)
    assert metadata["extra"]["epoch"] == 3
    assert not list(tmp_path.glob("*.tmp"))


def test_missing_and_corrupt_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.pth", "cpu")
    bad = tmp_path / "bad.pth"
    bad.write_bytes(b"not a model")
    with pytest.raises(RuntimeError):
        load_model(bad, "cpu")
