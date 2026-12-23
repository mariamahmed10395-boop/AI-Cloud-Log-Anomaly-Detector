"""Inference for the trained LSTM, BiLSTM, and LSTM autoencoder checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


MODEL_NAMES = ("LSTM", "BiLSTM", "LSTM Autoencoder")
_MODEL_FILES = {
    "LSTM": ("best_lstm_model.pth", "lstm_config.json"),
    "BiLSTM": ("best_bilstm_model.pth", "bilstm_config.json"),
    "LSTM Autoencoder": ("best_lstm_ae_model.pth", "lstm_ae_config.json"),
}


class ModelArtifactError(RuntimeError):
    """Raised when a required model checkpoint or its configuration is unavailable."""


class LogLSTMClassifier(nn.Module):
    """Unidirectional sequence classifier from the standalone LSTM notebook."""

    def __init__(
        self,
        vocab_size: int,
        embedding_size: int = 32,
        hidden_size: int = 64,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        self.recurrent = nn.LSTM(
            embedding_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: Tensor) -> Tensor:
        embedded = self.embedding(x)
        output, _ = self.recurrent(embedded)
        return self.head(output[:, -1]).squeeze(1)


class BiLSTMModel(nn.Module):
    """Bidirectional sequence classifier used to produce the supplied checkpoint."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        num_classes: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        embedded = self.embedding(x)
        _, (hidden, _) = self.lstm(embedded)
        combined = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.fc(self.dropout(combined))


class LSTMAutoencoder(nn.Module):
    """Token reconstruction model from the LSTM autoencoder notebook."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        latent_dim: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.encoder_lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.decoder_lstm = nn.LSTM(
            latent_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.output_fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: Tensor) -> Tensor:
        seq_len = x.size(1)
        embedded = self.embedding(x)
        _, (hidden, _) = self.encoder_lstm(embedded)
        latent = torch.tanh(self.to_latent(hidden[-1]))
        repeated = self.dropout(latent.unsqueeze(1).repeat(1, seq_len, 1))
        decoded, _ = self.decoder_lstm(repeated)
        return self.output_fc(decoded)


def compute_sequence_errors(
    logits: Tensor,
    targets: Tensor,
    ignore_zero: bool = False,
) -> Tensor:
    """Return mean token cross-entropy for each reconstructed input sequence."""
    batch_size, seq_len, vocab_size = logits.shape
    token_losses = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        targets.reshape(-1),
        reduction="none",
    ).reshape(batch_size, seq_len)

    if not ignore_zero:
        return token_losses.mean(dim=1)

    mask = (targets != 0).to(token_losses.dtype)
    return (token_losses * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


class LogAnomalyEnsemble:
    """Load and run any or all trained models on integer event-ID windows."""

    def __init__(
        self,
        artifacts_dir: Optional[Path] = None,
        device: Optional[str | torch.device] = None,
        batch_size: int = 256,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        self.artifacts_dir = Path(artifacts_dir or Path(__file__).resolve().parent)
        self.device = torch.device(device or "cpu")
        self.batch_size = batch_size
        self.models: Dict[str, nn.Module] = {}
        self.configs: Dict[str, Dict[str, Any]] = {}

    def _config_path(self, model_name: str) -> Path:
        _, default_name = _MODEL_FILES[model_name]
        if model_name == "LSTM Autoencoder":
            for name in ("lstm_ae_config.json", "lstm_ae_config_2.json"):
                candidate = self.artifacts_dir / name
                if candidate.is_file():
                    return candidate
        return self.artifacts_dir / default_name

    def _read_config(self, model_name: str) -> Dict[str, Any]:
        config_path = self._config_path(model_name)
        if not config_path.is_file():
            raise ModelArtifactError(
                f"Cannot load {model_name}: missing configuration artifact '{config_path.name}' "
                f"in '{self.artifacts_dir}'."
            )
        try:
            with config_path.open("r", encoding="utf-8") as file:
                config = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelArtifactError(
                f"Cannot read {model_name} configuration '{config_path}': {exc}"
            ) from exc
        if not isinstance(config, dict):
            raise ModelArtifactError(f"Configuration '{config_path}' must contain a JSON object.")
        return config

    @staticmethod
    def _state_dict(checkpoint: Any, model_name: str, checkpoint_path: Path) -> Dict[str, Tensor]:
        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model_state_dict"):
                wrapped = checkpoint.get(key)
                if isinstance(wrapped, dict):
                    checkpoint = wrapped
                    break
        if not isinstance(checkpoint, dict) or not all(
            isinstance(value, Tensor) for value in checkpoint.values()
        ):
            raise ModelArtifactError(
                f"Checkpoint '{checkpoint_path}' for {model_name} is not a PyTorch state_dict."
            )
        return checkpoint

    def load_model(self, model_name: str) -> nn.Module:
        """Load and strictly validate one model checkpoint against its config."""
        if model_name not in _MODEL_FILES:
            raise ValueError(f"Unknown model '{model_name}'. Choose from {', '.join(MODEL_NAMES)}.")
        if model_name in self.models:
            return self.models[model_name]

        model_file, _ = _MODEL_FILES[model_name]
        checkpoint_path = self.artifacts_dir / model_file
        if not checkpoint_path.is_file():
            raise ModelArtifactError(
                f"Cannot load {model_name}: missing checkpoint artifact '{checkpoint_path.name}' "
                f"in '{self.artifacts_dir}'."
            )
        config = self._read_config(model_name)

        try:
            vocab_size = int(config["vocab_size"])
            seq_len = int(config.get("sequence_length", config.get("seq_len", 10)))
            if model_name == "LSTM":
                model = LogLSTMClassifier(
                    vocab_size=vocab_size,
                    embedding_size=int(config["embedding_size"]),
                    hidden_size=int(config["hidden_size"]),
                    num_layers=int(config["num_layers"]),
                )
            elif model_name == "BiLSTM":
                model = BiLSTMModel(
                    vocab_size=vocab_size,
                    embedding_dim=int(config.get("embedding_dim", 64)),
                    hidden_dim=int(config.get("hidden_dim", 64)),
                    num_classes=int(config.get("num_classes", 2)),
                    dropout=float(config.get("dropout", 0.3)),
                )
            else:
                model = LSTMAutoencoder(
                    vocab_size=vocab_size,
                    embedding_dim=int(config["embedding_dim"]),
                    hidden_dim=int(config["hidden_dim"]),
                    latent_dim=int(config["latent_dim"]),
                    dropout=float(config["dropout"]),
                )
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelArtifactError(
                f"Invalid architecture configuration for {model_name} in "
                f"'{self._config_path(model_name)}': {exc}"
            ) from exc
        if vocab_size < 2 or seq_len < 1:
            raise ModelArtifactError(
                f"Invalid vocab_size={vocab_size} or sequence length={seq_len} for {model_name}."
            )

        try:
            try:
                checkpoint = torch.load(
                    checkpoint_path,
                    map_location="cpu",
                    weights_only=True,
                )
            except TypeError:
                checkpoint = torch.load(checkpoint_path, map_location="cpu")
            model.load_state_dict(
                self._state_dict(checkpoint, model_name, checkpoint_path),
                strict=True,
            )
        except ModelArtifactError:
            raise
        except (OSError, RuntimeError, ValueError) as exc:
            raise ModelArtifactError(
                f"Checkpoint '{checkpoint_path}' does not match the configured {model_name} "
                f"architecture: {exc}"
            ) from exc

        model.to(self.device)
        model.eval()
        self.models[model_name] = model
        self.configs[model_name] = config
        return model

    def load_models(self, model_names: Optional[Iterable[str]] = None) -> Dict[str, nn.Module]:
        """Load requested models; by default, load the complete ensemble."""
        names = tuple(model_names) if model_names is not None else MODEL_NAMES
        return {name: self.load_model(name) for name in names}

    def predict(
        self,
        sequences: Sequence[Sequence[int]] | np.ndarray | Tensor,
        model_names: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Predict labels and anomaly scores for a batch of fixed-length ID sequences."""
        names = tuple(model_names) if model_names is not None else MODEL_NAMES
        unknown = [name for name in names if name not in _MODEL_FILES]
        if unknown:
            raise ValueError(f"Unknown model(s): {', '.join(unknown)}.")
        if not names:
            raise ValueError("At least one model must be selected.")

        values = sequences.detach().cpu().numpy() if isinstance(sequences, Tensor) else np.asarray(sequences)
        if values.ndim != 2:
            raise ValueError("Expected a 2D integer array with one fixed-length sequence per row.")
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError("Event IDs must be integers.")
        inputs = torch.as_tensor(np.ascontiguousarray(values, dtype=np.int64), device=self.device)

        results: Dict[str, Any] = {}
        for name in names:
            model = self.load_model(name)
            config = self.configs[name]
            seq_len = int(config.get("sequence_length", config.get("seq_len", 10)))
            vocab_size = int(config["vocab_size"])
            if inputs.shape[1] != seq_len:
                raise ValueError(
                    f"{name} expects sequences of length {seq_len}; received {inputs.shape[1]}."
                )
            if inputs.numel() and (int(inputs.min()) < 0 or int(inputs.max()) >= vocab_size):
                raise ValueError(f"{name} event IDs must be in [0, {vocab_size - 1}].")

            labels = list(config.get("labels", ["Normal", "Anomaly"]))
            prediction_ids: List[int] = []
            scores: List[float] = []
            anomaly_probabilities: List[float] = []
            class_probabilities: List[List[float]] = []
            token_errors: List[List[float]] = []
            threshold = float(config.get("threshold", 0.5))

            with torch.inference_mode():
                for start in range(0, inputs.shape[0], self.batch_size):
                    batch = inputs[start : start + self.batch_size]
                    if name == "LSTM":
                        logits = model(batch).reshape(-1)
                        probabilities = torch.sigmoid(logits)
                        predictions = probabilities >= threshold
                        scores.extend(probabilities.cpu().tolist())
                        anomaly_probabilities.extend(probabilities.cpu().tolist())
                        prediction_ids.extend(predictions.to(torch.int64).cpu().tolist())
                    elif name == "BiLSTM":
                        logits = model(batch)
                        probabilities = torch.softmax(logits, dim=1)
                        predictions = torch.argmax(logits, dim=1)
                        scores.extend(probabilities[:, 1].cpu().tolist())
                        anomaly_probabilities.extend(probabilities[:, 1].cpu().tolist())
                        prediction_ids.extend(predictions.cpu().tolist())
                        class_probabilities.extend(probabilities.cpu().tolist())
                    else:
                        logits = model(batch)
                        errors = compute_sequence_errors(
                            logits,
                            batch,
                            ignore_zero=bool(config.get("ignore_zero_in_loss", False)),
                        )
                        scale = max(float(config.get("sigmoid_scale", 1.0)), 1e-6)
                        probabilities = torch.sigmoid(torch.clamp((errors - threshold) / scale, -30.0, 30.0))
                        predictions = errors >= threshold
                        per_token = F.cross_entropy(
                            logits.reshape(-1, vocab_size),
                            batch.reshape(-1),
                            reduction="none",
                        ).reshape(batch.shape[0], seq_len)
                        scores.extend(errors.cpu().tolist())
                        anomaly_probabilities.extend(probabilities.cpu().tolist())
                        prediction_ids.extend(predictions.to(torch.int64).cpu().tolist())
                        token_errors.extend(per_token.cpu().tolist())

            results[name] = {
                "scores": scores,
                "anomaly_probabilities": anomaly_probabilities,
                "prediction_ids": prediction_ids,
                "predictions": [labels[index] for index in prediction_ids],
                "labels": labels,
                "threshold": threshold,
                "class_probabilities": class_probabilities if name == "BiLSTM" else None,
                "per_token_errors": token_errors if name == "LSTM Autoencoder" else None,
                "p95_threshold": config.get("p95_threshold"),
                "val_normal_median": config.get("val_normal_median"),
                "sigmoid_scale": config.get("sigmoid_scale"),
                "ignore_zero_in_loss": config.get("ignore_zero_in_loss"),
            }

        return {"sequence_count": int(inputs.shape[0]), "models": results}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run trained log anomaly models on event-ID windows.")
    parser.add_argument("--input", required=True, help="JSON file containing sequences or {\"sequences\": [...]} ")
    parser.add_argument("--output", default="predictions.json", help="Path for JSON predictions.")
    parser.add_argument("--model", choices=MODEL_NAMES, action="append", help="Model to run; repeat to select multiple.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")

    input_path = Path(args.input)
    if not input_path.is_file():
        parser.error(f"Input file not found: {input_path}")
    try:
        with input_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        parser.error(f"Could not read JSON input '{input_path}': {exc}")

    sequences = payload.get("sequences") if isinstance(payload, dict) else payload
    if not isinstance(sequences, list) or not sequences:
        parser.error("Input must be a non-empty JSON list or an object with a 'sequences' list.")
    try:
        output = LogAnomalyEnsemble(
            artifacts_dir=args.artifacts_dir,
            batch_size=args.batch_size,
        ).predict(sequences, model_names=args.model)
    except (ModelArtifactError, ValueError) as exc:
        parser.error(str(exc))

    output_path = Path(args.output)
    try:
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(output, file, indent=2)
    except OSError as exc:
        parser.error(f"Could not write predictions to '{output_path}': {exc}")
    print(f"Predictions saved to: {output_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
