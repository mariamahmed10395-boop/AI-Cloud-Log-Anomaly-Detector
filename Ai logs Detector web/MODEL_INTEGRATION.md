# Real Model Integration Guide

This guide documents the trained **LSTM**, **BiLSTM**, and **LSTM Autoencoder** checkpoints currently integrated in the web app. Inference uses event-ID sequences from the training vocabulary; it does not use the app's temporary numeric demo features.

---

## Architecture Overview

```
Raw Logs (Manual Upload or AWS CloudWatch)
        │
        ▼
preprocessing/processor.py  (LogPreprocessor)
        │  - Parses with the bundled Drain model and original event vocabulary
        ▼
models/predictor.py         (predict_logs / run_detection_pipeline)
        │
        ├── MODEL_MODE == "demo" ──► models/demo_models.py
        └── MODEL_MODE == "real" ──► models/real_models.py (Adapters)
```

---

## Step 1: Add the Trained Model Files

The supplied checkpoints and matching metadata are already in `model_artifacts/`:

| Registered Model | Default Model File | Format Notes |
| --- | --- | --- |
| `LSTM` | `best_lstm_model.pth` | `LogLSTMClassifier` state dict; 1,647 tokens, sequence length 10 |
| `BiLSTM` | `best_bilstm_model.pth` | `BiLSTMModel` state dict; 1,647 tokens, sequence length 10 |
| `LSTM Autoencoder` | `best_lstm_ae_model.pth` | `LSTMAutoencoder` state dict; settings in `lstm_ae_config.json` |

`lstm_results.json`, `bilstm_results.json`, and `lstm_ae_results.json` preserve the training-reported metrics. They are not required for inference.

---

## Step 2: Include Training Preprocessing Artifacts

Raw log inference uses `vocab.json`, `drain3_miner.pkl`, and `preprocessing_config.json`, copied from the model's training preprocessing artifacts. `drain3` and `torch` are declared in `requirements.txt`. Keep the original training vocabulary: unknown events map to ID `0`. Already tokenized inputs can supply `token_ids` in record metadata and do not require Drain parsing.

---

## Step 3: Register Each Model

Model filenames and configs are centrally registered in `config.py` under `REAL_MODEL_REGISTRY`. `bilstm_config.json` records the architecture and labels from the BiLSTM training materials. The LSTM uses one sigmoid probability from its BCE logit; the BiLSTM uses the anomaly class softmax probability and argmax class; the autoencoder uses per-sequence reconstruction cross-entropy and its configured threshold.

```python
REAL_MODEL_REGISTRY = {
    "LSTM": {
        "model_file": "best_lstm_model.pth",
        "scaler_file": "lstm_scaler.joblib",
        "encoder_file": "lstm_encoders.joblib",
        "config_file": "lstm_config.json",
        "framework": "pytorch",
    },
    "BiLSTM": {
        "model_file": "best_bilstm_model.pth",
        "scaler_file": "bilstm_scaler.joblib",
        "encoder_file": "bilstm_encoders.joblib",
        "config_file": "bilstm_config.json",
        "framework": "pytorch",
    },
    "LSTM Autoencoder": {
        "model_file": "best_lstm_ae_model.pth",
        "scaler_file": "autoencoder_scaler.joblib",
        "encoder_file": "autoencoder_encoders.joblib",
        "config_file": "lstm_ae_config.json",
        "framework": "pytorch",
    },
}
```

The optional scaler and encoder entries are retained for compatibility with the web adapter contract; these event-ID models do not use them.

---

## Step 4: Configure Token Input and Sequence Length

Each model config records `vocab_size: 1647` and a sequence length of 10. The standalone LSTM config defines its 32-dimensional embedding, 64-unit LSTM, one-layer setup, padding ID, and 0.5 logit threshold. `bilstm_config.json` records its 64-dimensional embedding and hidden size, two output classes, 0.3 dropout, and label order. `lstm_ae_config.json` holds its embedding/hidden/latent dimensions, dropout, token-loss settings, labels, and validated error thresholds.

- Event ID `0` is the training vocabulary's unknown ID and must not be remapped.
- Model input shape is `(batch, 10)` integer event-ID windows, not the demo feature tensor.
- Classifier thresholds and autoencoder reconstruction thresholds are model-specific and must stay in their matching JSON config.

### Optional: Real Evaluation Metrics (`Model Performance` Page)

The **Model Performance** page reads the supplied `*_results.json` files. An optional combined `model_artifacts/evaluation_metrics.json` takes precedence:

```json
{
  "models": [
    {
      "model_name": "LSTM",
      "precision": 0.94,
      "recall": 0.91,
      "f1_score": 0.92,
      "accuracy": 0.96,
      "inference_time_ms_per_100": 12.4,
      "confusion_matrix": [[950, 18], [21, 211]]
    }
  ]
}
```

---

## Step 5: Implement or Customize the Prediction Adapter

The reusable model definitions, strict state-dict loading, and token-sequence CLI are in `model_artifacts/predict_all.py`. The adapters in `models/real_models.py` feed those same models through the web pipeline and preserve one prediction per input log. For raw logs, the app forms a left-padded rolling window of the configured length ending at each record; pre-tokenized `token_ids` or `sequence` metadata is passed as a complete window.

The standalone CLI accepts pre-tokenized integer windows, using the same vocabulary and sequence length as training:

```bash
python model_artifacts/predict_all.py --input sequences.json --output predictions.json
```

For example, `sequences.json` can be `{"sequences": [[12, 45, 18, 77, 9, 3, 21, 6, 11, 4]]}`. Use `--model LSTM` (repeatable) to run a subset. The CLI intentionally does not tokenize raw log text.

---

## Step 6: Real Mode Default and Demo Mode

The app defaults to Real Mode (`MODEL_MODE=real`) when no environment override is set. You can also choose the mode explicitly:

1. **Environment / `.env`:**
   ```env
   MODEL_MODE=real
   ```
   Use `MODEL_MODE=demo` to opt into the deterministic demo models.
2. **Runtime UI toggle:**
   Go to **Settings** -> **Model Execution Mode** -> select **Real Mode** or **Demo Mode**.

> **Safety Check:** If any required artifact is missing when Real Mode runs, the system raises `MissingModelArtifactError` and displays an explicit error in the UI—it will never silently fall back to demo rules.

---

## Step 7: Test Predictions

Run a standalone check against the web pipeline with records that include `token_ids`, or supply logs for Drain parsing:

```python
from models.predictor import run_detection_pipeline
from utils.helpers import generate_sample_demo_logs

batch = run_detection_pipeline(
    raw_records=[
        {"timestamp": "2026-12-13T10:00:00Z", "message": "event 1", "token_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}
    ],
    source_name="Integration Smoke Test",
    model_name="LSTM",
    model_mode="real",
)
print(batch.stats)
print(batch.results_df.head())
```

---

## Step 8: Verify Dashboard Display

1. Start the application: `streamlit run app.py`
2. Confirm the sidebar displays **REAL MODE** and the Overview page has no Demo Mode warning.
3. Open **Settings** and verify all models show `✅ Ready`.
4. Open **Log Analysis**, analyze either a manual upload or AWS CloudWatch log group, and confirm **Overview**, **Detection Results**, **Anomaly Details**, and **Model Performance** display real inference outputs (`is_simulated=False`).
