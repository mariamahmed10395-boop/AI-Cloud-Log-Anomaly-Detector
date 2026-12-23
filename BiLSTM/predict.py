#!/usr/bin/env python3
"""Predict Normal/Anomaly labels for pre-tokenized log-event windows.

Input JSON:
{
  "sequences": [
    [12, 45, 18, 77, 9, 3, 21, 6, 11, 4]
  ]
}

The sequences must already use the SAME event-ID vocabulary as training.
This script does not parse raw log text.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class BiLSTMModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, hidden_dim=64,
                 num_classes=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=0
        )
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        _, (hidden, _) = self.lstm(embedded)
        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]
        combined = torch.cat((forward_hidden, backward_hidden), dim=1)
        combined = self.dropout(combined)
        return self.fc(combined)


def load_sequences(input_path: Path, sequence_length: int, vocab_size: int):
    with input_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    sequences = payload.get("sequences") if isinstance(payload, dict) else payload
    if not isinstance(sequences, list) or not sequences:
        raise ValueError(
            "Input must be a non-empty JSON list or an object with a 'sequences' list."
        )

    arr = np.asarray(sequences)
    if arr.ndim != 2:
        raise ValueError("Expected a 2D array: one row per sequence.")

    if arr.shape[1] != sequence_length:
        raise ValueError(
            f"Every sequence must have length {sequence_length}; got {arr.shape[1]}."
        )

    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("Event IDs must be integers.")

    if arr.min() < 0 or arr.max() >= vocab_size:
        raise ValueError(
            f"Event IDs must be in [0, {vocab_size - 1}]. "
            "Use the original training vocabulary; do not create new IDs."
        )

    return torch.tensor(arr, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser(description="BiLSTM log anomaly prediction")
    parser.add_argument("--input", required=True, help="JSON file containing tokenized sequences")
    parser.add_argument("--output", default="predictions.json", help="Output JSON path")
    parser.add_argument("--checkpoint", default="best_bilstm_model.pth")
    parser.add_argument("--dataset", default="prepared_dataset.npz",
                        help="NPZ file used to read the training vocabulary size")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    dataset_path = Path(args.dataset)
    input_path = Path(args.input)

    for path in (checkpoint_path, dataset_path, input_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    data = np.load(dataset_path)
    vocab_size = int(data["vocab_size"])
    sequence_length = int(data["X_train"].shape[1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BiLSTMModel(vocab_size=vocab_size).to(device)

    # The training notebook saves model.state_dict().
    try:
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:  # Compatibility with older PyTorch releases
        state = torch.load(checkpoint_path, map_location=device)

    # Also accept a common wrapped-checkpoint convention.
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    model.load_state_dict(state)
    model.eval()

    inputs = load_sequences(input_path, sequence_length, vocab_size)
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():
        for start in range(0, len(inputs), args.batch_size):
            batch = inputs[start:start + args.batch_size].to(device)
            logits = model(batch)
            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_probabilities.extend(probabilities[:, 1].cpu().tolist())

    output = {
        "label_mapping": {"0": "Normal", "1": "Anomaly"},
        "predictions": [
            {
                "sequence_index": i,
                "predicted_label": int(label),
                "predicted_class": "Anomaly" if int(label) == 1 else "Normal",
                "anomaly_probability": round(float(prob), 6),
            }
            for i, (label, prob) in enumerate(zip(all_predictions, all_probabilities))
        ],
    }

    output_path = Path(args.output)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"Predictions saved to: {output_path.resolve()}")
    print(f"Device: {device}")
    print(f"Sequences predicted: {len(inputs)}")


if __name__ == "__main__":
    main()
