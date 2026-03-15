"""Tests for model architectures."""

import torch

from src.model import BiLSTMClassifier, TransformerClassifier, create_model


class TestBiLSTM:
    def test_output_shape(self):
        """BiLSTM should output (batch_size, num_classes)."""
        model = BiLSTMClassifier(input_dim=512, num_classes=16)
        x = torch.randn(4, 30, 512)  # batch=4, seq=30, features=512
        out = model(x)
        assert out.shape == (4, 16)

    def test_different_input_dims(self):
        """BiLSTM should work with different feature dimensions."""
        for dim in [512, 1280]:
            model = BiLSTMClassifier(input_dim=dim, num_classes=10)
            x = torch.randn(2, 30, dim)
            out = model(x)
            assert out.shape == (2, 10)

    def test_single_sample(self):
        """BiLSTM should handle batch_size=1."""
        model = BiLSTMClassifier(input_dim=512, num_classes=16)
        x = torch.randn(1, 30, 512)
        out = model(x)
        assert out.shape == (1, 16)


class TestTransformer:
    def test_output_shape(self):
        """Transformer should output (batch_size, num_classes)."""
        model = TransformerClassifier(input_dim=512, num_classes=16)
        x = torch.randn(4, 30, 512)
        out = model(x)
        assert out.shape == (4, 16)

    def test_different_input_dims(self):
        """Transformer should work with different feature dimensions."""
        for dim in [512, 1280]:
            model = TransformerClassifier(input_dim=dim, num_classes=10)
            x = torch.randn(2, 30, dim)
            out = model(x)
            assert out.shape == (2, 10)

    def test_input_projection(self):
        """Transformer should project input if dim not divisible by nhead."""
        model = TransformerClassifier(input_dim=513, num_classes=10, nhead=4)
        assert model.input_proj is not None
        x = torch.randn(2, 30, 513)
        out = model(x)
        assert out.shape == (2, 10)


class TestModelFactory:
    def test_create_bilstm(self):
        """Factory should create BiLSTM model."""
        model = create_model("bilstm", input_dim=512, num_classes=16)
        assert isinstance(model, BiLSTMClassifier)

    def test_create_transformer(self):
        """Factory should create Transformer model."""
        model = create_model("transformer", input_dim=512, num_classes=16)
        assert isinstance(model, TransformerClassifier)

    def test_invalid_type(self):
        """Factory should raise error for unknown model type."""
        try:
            create_model("unknown", input_dim=512, num_classes=16)
            assert False, "Should have raised ValueError"
        except ValueError:
            pass
