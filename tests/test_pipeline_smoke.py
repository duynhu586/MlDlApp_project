"""Smoke tests for the PyTorch BiLSTM model and vocabulary encoder."""

from __future__ import annotations

import torch

from src.models.lstm_net import BiLSTMClassifier, build_vocabulary, encode_texts


def test_lstm_forward_shape() -> None:
    texts = ["football match goal", "stock market profit", "election parliament vote"]
    vocab = build_vocabulary(texts, max_vocab_size=50)
    encoded = encode_texts(texts, vocab, max_len=10)
    assert encoded.shape == (3, 10)

    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        emb_dim=16,
        hidden_dim=12,
        num_classes=5,
        num_layers=1,
        bidirectional=True,
        dropout=0.2,
        fc_dim=8,
    )
    logits = model(torch.from_numpy(encoded))
    assert logits.shape == (3, 5)
