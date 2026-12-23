# LSTM Autoencoder Log Anomaly Detection

This folder contains an LSTM autoencoder for unsupervised log-sequence anomaly detection. The model learns to reconstruct sequences of normal log event IDs, then uses reconstruction error as an anomaly score.

## Contents

- `train_code.ipynb`: training, threshold selection, evaluation, and artifact-generation notebook.
- `prepared_dataset.npz`: prepared train, validation, and test datasets.
- `best_lstm_ae_model.pth`: saved state dictionary for the best validation-loss epoch.
- `lstm_ae_config.json`: model, threshold, and training configuration.
- `lstm_ae_results.json`: reported test metrics.
- `requirements.txt`: Python dependencies for this folder.

## How it works

1. Convert each sequence to integer event IDs.
2. Train the autoencoder only on normal sequences.
3. Encode the sequence with an embedding and LSTM.
4. Project the final hidden state to a latent vector.
5. Repeat the latent vector across the sequence length and reconstruct event logits with a decoder LSTM.
6. Calculate mean cross-entropy reconstruction loss for each sequence.
7. Mark sequences above the selected threshold as anomalies.

Padding or unknown event ID `0` is currently included in the loss because `ignore_zero_in_loss` is `false`.

## Dataset format

`prepared_dataset.npz` is expected to contain:

| Array | Shape | Description |
|---|---:|---|
| `X_train` | `(6558, 10)` | Training event-ID sequences |
| `y_train` | `(6558,)` | Training labels |
| `X_val` | `(1371, 10)` | Validation event-ID sequences |
| `y_val` | `(1371,)` | Validation labels |
| `X_test` | `(1586, 10)` | Test event-ID sequences |
| `y_test` | `(1586,)` | Test labels |
| `vocab_size` | scalar | Vocabulary size |

The notebook also normalizes a scalar NumPy vocabulary value to an integer and reads `X_train.shape[1]` as the sequence length.

## Model configuration

| Setting | Value |
|---|---:|
| Vocabulary size | 1647 |
| Sequence length | 10 |
| Embedding dimension | 64 |
| Encoder/decoder hidden dimension | 64 |
| Latent dimension | 32 |
| Dropout | 0.2 |
| Batch size | 64 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 1e-5 |
| Maximum epochs | 40 |
| Early-stopping patience | 5 |
| Training word dropout | 5% |
| Gradient clipping norm | 5.0 |
| Best epoch | 39 |

The notebook uses a `ReduceLROnPlateau` scheduler with factor `0.5`, patience `2`, absolute threshold `1e-4`, and minimum learning rate `1e-6`.

## Threshold and labels

The model treats label `0` as **Normal** and label `1` as **Anomaly**.

The main threshold is selected from the validation set by maximizing the anomaly F1 score from the precision-recall curve:

| Threshold | Value |
|---|---:|
| Optimal validation F1 threshold | 6.735970 |
| 95th-percentile normal validation threshold | 7.424493 |
| Validation normal median score | 0.613578 |
| Sigmoid scale | 2.642476 |

For a sequence score `s`, the notebook predicts an anomaly when `s >= threshold`.

## Reported results

The supplied test metrics are:

| Metric | Value |
|---|---:|
| Accuracy | 0.9508 |
| ROC-AUC | 0.9802 |
| Macro precision | 0.9487 |
| Macro recall | 0.9455 |
| Macro F1 | 0.9470 |
| Anomaly precision | 0.9410 |
| Anomaly recall | 0.9249 |
| Anomaly F1 | 0.9329 |
| Model size | 1.045 MB |

The test confusion matrix recorded in the notebook is `[[966, 34], [44, 542]]`: 966 true normals, 542 true anomalies, 34 normal false positives, and 44 anomaly false negatives.

## Setup

Run from this folder so the notebook's relative paths resolve correctly:

```powershell
cd "autoencoder_lstm"
python -m pip install -r requirements.txt
python -m jupyter notebook train_code.ipynb
```

A CUDA-enabled PyTorch build is used automatically when CUDA is available; otherwise the notebook uses CPU.

## Run

1. Keep `prepared_dataset.npz` beside `train_code.ipynb`.
2. Open the notebook and run the cells from top to bottom.
3. The notebook saves:
   - `best_lstm_ae_model.pth`
   - `lstm_ae_config.json`
   - `lstm_ae_results.json`

The notebook also generates training-loss, threshold, score-distribution, and confusion-matrix plots.

## Loading the checkpoint

The checkpoint is a plain PyTorch state dictionary, not a serialized complete model. Recreate `LSTMAutoencoder` with the values in `lstm_ae_config.json`, then load it with:

```python
import json
import torch

with open("lstm_ae_config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

# Instantiate the LSTMAutoencoder class from train_code.ipynb before loading.
model.load_state_dict(torch.load("best_lstm_ae_model.pth", map_location="cpu"))
model.eval()
threshold = config["threshold"]
```

## Limitations

- No standalone inference script is included.
- The raw log source, preprocessing pipeline, and event-to-ID vocabulary construction are not fully described here.
- The notebook output alone does not document the exact train/validation/test split strategy or whether it prevents dataset leakage.
- Reproducibility requires exact dependency versions and the hardware/runtime used for the supplied run.
- The supplied metrics describe the prepared dataset and should be revalidated on new log sources.
