# Real Model Integration Guide

This guide explains how the Machine Learning team replaces the temporary Demo Models with the trained **LSTM**, **BiLSTM**, and **LSTM Autoencoder** models without modifying any Streamlit frontend pages or AWS CloudWatch connectors.

---

## Architecture Overview

```
Raw Logs (Manual Upload or AWS CloudWatch)
        │
        ▼
preprocessing/processor.py  (LogPreprocessor)
        │  - Uses config, feature order, sequence length, scaler, and encoders
        ▼
models/predictor.py         (predict_logs / run_detection_pipeline)
        │
        ├── MODEL_MODE == "demo" ──► models/demo_models.py
        └── MODEL_MODE == "real" ──► models/real_models.py (Adapters)
```

---

## Step 1: Add the Trained Model Files

Place your exported model files inside `model_artifacts/`:

| Registered Model | Default Model File | Format Notes |
| --- | --- | --- |
| `LSTM` | `model_artifacts/lstm_model.pt` | TorchScript (`torch.jit.script` / `torch.jit.trace`) recommended |
| `BiLSTM` | `model_artifacts/bilstm_model.pt` | TorchScript recommended |
| `LSTM Autoencoder` | `model_artifacts/lstm_autoencoder.pt` | TorchScript recommended |

> **Note:** If you export Keras (`.keras`/`.h5`), ONNX (`.onnx`), or a PyTorch `state_dict`, see Step 5 for updating `BaseRealModelAdapter.load_model()`.

---

## Step 2: Add Preprocessing, Scaler, and Encoder Artifacts

Save the exact preprocessing artifacts used during training into `model_artifacts/`:

- `lstm_scaler.joblib`, `bilstm_scaler.joblib`, `autoencoder_scaler.joblib` (e.g., `StandardScaler` or `MinMaxScaler` saved with `joblib.dump`)
- `lstm_encoders.joblib`, `bilstm_encoders.joblib`, `autoencoder_encoders.joblib` (optional categorical encoders)

If your trained models require additional or different feature extraction columns than `DEMO_FEATURE_COLUMNS`, implement your feature extractor inside `LogPreprocessor.extract_features()` in `preprocessing/processor.py` and list the exact ordered columns in each model's JSON config (Step 4).

---

## Step 3: Register Each Model

Model filenames are centrally registered in `config.py` under `REAL_MODEL_REGISTRY`:

```python
REAL_MODEL_REGISTRY = {
    "LSTM": {
        "model_file": "lstm_model.pt",
        "scaler_file": "lstm_scaler.joblib",
        "encoder_file": "lstm_encoders.joblib",
        "config_file": "lstm_config.json",
        "framework": "pytorch",
    },
    ...
}
```

Update filenames here if your exported artifact names differ.

---

## Step 4: Configure Input Shape, Feature Order, and Sequence Length

Create a configuration JSON file for each model in `model_artifacts/` (e.g., `model_artifacts/lstm_config.json`):

```json
{
  "model_name": "LSTM",
  "sequence_length": 16,
  "threshold": 0.50,
  "output_is_probability": false,
  "feature_columns": [
    "msg_length",
    "token_count",
    "digit_ratio",
    "special_char_ratio",
    "has_ip_address",
    "has_failed_auth_kw",
    "has_privilege_kw",
    "has_error_kw",
    "has_network_probe_kw",
    "hour_of_day",
    "time_delta_sec",
    "burst_count_60s",
    "failed_auth_burst_60s",
    "ip_frequency",
    "severity_hint"
  ]
}
```

- `sequence_length`: Controls the `(N, sequence_length, num_features)` tensor shape produced by `LogPreprocessor.prepare_sequences()`.
- `feature_columns`: Guarantees strict column ordering aligned with your training pipeline and fitted scaler.
- `threshold`: Decision cutoff (`score >= threshold` -> `"Anomaly"`, else `"Normal"`).

### Optional: Real Evaluation Metrics (`Model Performance` Page)

To populate the **Model Performance** page with genuine test-set evaluation metrics, create `model_artifacts/evaluation_metrics.json`:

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

Each model has its own adapter class in `models/real_models.py`:

- `LSTMModelAdapter`
- `BiLSTMModelAdapter`
- `LSTMAutoencoderAdapter`

Each adapter implements:
1. `prepare_model_input(processed_logs)` -> builds the exact tensor shape expected by that model.
2. `score_batch(model_input)` -> executes model forward pass and returns `(scores_1d, extra_info)`.

If one of your models uses a different framework (e.g., TensorFlow/Keras or ONNX Runtime) or requires custom PyTorch `nn.Module` instantiation before `load_state_dict`, override `load_model()`, `prepare_model_input()`, and `score_batch()` on that model's adapter without changing `models/predictor.py` or any UI page.

---

## Step 6: Switch from Demo Mode to Real Mode

You can enable Real Mode in any of three ways:

1. **Environment / `.env`:**
   ```env
   MODEL_MODE=real
   ```
2. **Code default in `config.py`:**
   Update `MODEL_MODE = "real"`.
3. **Runtime UI toggle:**
   Go to **Settings** -> **Model Execution Mode** -> select **Real Mode**.

> **Safety Check:** If any required artifact is missing when Real Mode runs, the system raises `MissingModelArtifactError` and displays an explicit error in the UI—it will never silently fall back to demo rules.

---

## Step 7: Test Predictions

Run a standalone check against `models/predictor.py`:

```python
from models.predictor import run_detection_pipeline
from utils.helpers import generate_sample_demo_logs

batch = run_detection_pipeline(
    raw_records=generate_sample_demo_logs(),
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
2. Confirm the top banner displays **REAL MODEL MODE — Trained Deep Learning Inference Active**.
3. Open **Settings** and verify all models show `✅ Ready`.
4. Open **Log Analysis**, analyze either a manual upload or AWS CloudWatch log group, and confirm **Overview**, **Detection Results**, **Anomaly Details**, and **Model Performance** display real inference outputs (`is_simulated=False`).
