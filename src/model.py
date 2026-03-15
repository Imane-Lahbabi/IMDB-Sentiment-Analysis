"""Model definitions for Arabic Sign Language recognition.

Contains BiLSTM and Transformer-based classifiers that process
sequences of CNN features extracted from video frames.
"""

import math

import torch
import torch.nn as nn


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM classifier for sign language sequences.

    Architecture (from PRD):
        Input (batch, 30, feature_dim)
        -> LayerNorm
        -> BiLSTM (hidden_size=128, num_layers=2, dropout=0.3)
        -> Final hidden state concatenation -> 256-dim
        -> Dropout(0.3)
        -> Linear(256, 128) + ReLU + Dropout(0.2)
        -> Linear(128, num_classes)
    """

    def __init__(self, input_dim, num_classes, hidden_dim=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.layer_norm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, 128)
        self.relu = nn.ReLU()
        self.dropout2 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        """Forward pass.

        Args:
            x: Tensor of shape (batch_size, seq_len, input_dim)

        Returns:
            Logits of shape (batch_size, num_classes)
        """
        x = self.layer_norm(x)
        _, (h_n, _) = self.lstm(x)

        # h_n shape: (num_layers * 2, batch, hidden_dim)
        # Concatenate final forward and backward hidden states
        forward_h = h_n[-2]  # Last layer forward
        backward_h = h_n[-1]  # Last layer backward
        hidden = torch.cat([forward_h, backward_h], dim=1)  # (batch, hidden_dim * 2)

        out = self.dropout(hidden)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout2(out)
        out = self.fc2(out)
        return out


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for Transformer input."""

    def __init__(self, d_model, max_len=100, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        """Add positional encoding to input.

        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)
        """
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerClassifier(nn.Module):
    """Transformer Encoder classifier for sign language sequences.

    Architecture (from PRD):
        Input (batch, 30, feature_dim)
        -> Positional Encoding
        -> TransformerEncoder (num_layers=2, nhead=4, dropout=0.3)
        -> Global Average Pooling -> feature_dim vector
        -> Dropout(0.3)
        -> Linear(feature_dim, 128) + ReLU + Dropout(0.2)
        -> Linear(128, num_classes)
    """

    def __init__(self, input_dim, num_classes, nhead=4, num_layers=2, dropout=0.3):
        super().__init__()

        # Ensure input_dim is divisible by nhead
        self.input_proj = None
        d_model = input_dim
        if input_dim % nhead != 0:
            d_model = (input_dim // nhead + 1) * nhead
            self.input_proj = nn.Linear(input_dim, d_model)

        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, 128)
        self.relu = nn.ReLU()
        self.dropout2 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        """Forward pass.

        Args:
            x: Tensor of shape (batch_size, seq_len, input_dim)

        Returns:
            Logits of shape (batch_size, num_classes)
        """
        if self.input_proj is not None:
            x = self.input_proj(x)

        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)

        # Global average pooling over sequence dimension
        x = x.mean(dim=1)  # (batch, d_model)

        out = self.dropout(x)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout2(out)
        out = self.fc2(out)
        return out


def create_model(model_type, input_dim, num_classes, **kwargs):
    """Factory function to create a model by type.

    Args:
        model_type: 'bilstm' or 'transformer'
        input_dim: Feature dimension from CNN backbone.
        num_classes: Number of sign classes.
        **kwargs: Additional model arguments.

    Returns:
        Model instance.
    """
    if model_type == "bilstm":
        return BiLSTMClassifier(input_dim, num_classes, **kwargs)
    elif model_type == "transformer":
        return TransformerClassifier(input_dim, num_classes, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Use 'bilstm' or 'transformer'.")
