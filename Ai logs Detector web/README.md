# AI Cloud Log Anomaly Detector

A modular cybersecurity / SOC analytics web application built with **Python**, **Streamlit**, **Plotly**, **Pandas**, **NumPy**, **Scikit-learn**, and **Boto3** to analyze Linux and AWS CloudWatch logs for anomalous behavior.

---

## 1. Project Overview

**AI Cloud Log Anomaly Detector** provides security analysts and ML engineers with an operational dashboard featuring:

- **Dark SOC Interface**: Navy/near-black theme with cyan/blue accents and interactive Plotly telemetry charts.
- **Dual Ingestion Sources**:
  - **Manual Log Upload**: Validated parsing for `CSV`, `JSON` (arrays, wrapped objects, NDJSON), and `TXT` (syslog, ISO-8601, plain logs).
  - **AWS CloudWatch Logs Integration**: Live Boto3 retrieval with region selection, cached log group listing, time-range filtering, and read-only credential support.
- **Shared Preprocessing Pipeline**: Identical parsing, cleaning, feature extraction, normalization, and sequence windowing for both manual and AWS inputs.
- **Demo Mode & Real Model Architecture**: Fully functional immediately with three deterministic simulated models (`Demo LSTM`, `Demo BiLSTM`, `Demo LSTM Autoencoder`), architected for zero-UI-change swap-in of real trained models (`LSTM`, `BiLSTM`, `LSTM Autoencoder`).

---

## 2. Project Architecture

```
┌─────────────────────────┐      ┌──────────────────────────────┐
│  Manual Upload (CSV/    │      │  AWS CloudWatch Logs (Boto3) │
│  JSON/TXT)              │      │  aws/cloudwatch.py           │
└───────────┬─────────────┘      └──────────────┬───────────────┘
            │                                   │
            └───────────────┬───────────────────┘
                            ▼
          preprocessing/processor.py (Shared Pipeline)
          Parse -> Clean -> Feature Extract -> Normalize -> Sequences
                            │
                            ▼
             models/predictor.py (Unified Interface)
                 ├── MODEL_MODE="demo" ──► models/demo_models.py
                 └── MODEL_MODE="real" ──► models/real_models.py
                            │
                            ▼
      Streamlit Pages (Overview, Log Analysis, Detection Results,
      Anomaly Details, Model Performance, Settings)
```

---

## 3. Folder Structure

```
project/
├── .streamlit/
│   └── config.toml             # Dark theme & custom sidebar navigation config
├── app.py                      # Main Streamlit entrypoint & SOC sidebar
├── config.py                   # Central config, MODEL_MODE, real model registry
├── pages/
│   ├── overview.py             # KPIs, time-series, distributions, security alerts
│   ├── log_analysis.py         # Manual upload & live AWS CloudWatch ingestion
│   ├── detection_results.py    # Searchable/filterable results table & CSV export
│   ├── anomaly_details.py      # Deep event inspection, features & related logs
│   ├── model_performance.py    # Model comparison, confusion matrices, latency
│   └── settings.py             # Mode switcher, artifact checks, AWS diagnostics
├── aws/
│   ├── __init__.py
│   └── cloudwatch.py           # Boto3 CloudWatch Logs connector & error handling
├── preprocessing/
│   ├── __init__.py
│   └── processor.py            # Shared parsing, cleaning, features & sequences
├── models/
│   ├── __init__.py
│   ├── predictor.py            # Unified predict_logs() & run_detection_pipeline()
│   ├── demo_models.py          # Deterministic rule-based Demo LSTM/BiLSTM/AE
│   └── real_models.py          # Adapters for trained DL models & artifacts
├── utils/
│   ├── __init__.py
│   ├── visualization.py        # Plotly dark cybersecurity charts
│   ├── helpers.py              # CSS loader, KPI cards, sample log generator
│   └── session_manager.py      # Centralized Streamlit session state management
├── assets/
│   └── style.css               # Custom dark SOC CSS styling
├── model_artifacts/            # Place trained models, scalers & configs here
├── tests/
│   └── test_pipeline.py        # Automated unit & integration tests
├── requirements.txt
├── .env.example
├── .gitignore
├── MODEL_INTEGRATION.md
└── README.md
```

---

## 4. Installation Steps

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## 5. How to Run the Application

```bash
streamlit run app.py
```

By default, the app starts in **Demo Mode** (`MODEL_MODE=demo`) and displays an initial sample dataset computed through the shared pipeline.

---

## 6. How to Use Demo Mode

1. Observe the prominent **DEMO MODE — Simulated AI Predictions** warning banner at the top of the dashboard.
2. Navigate to **Log Analysis**, select one of the three simulated models:
   - `Demo LSTM`
   - `Demo BiLSTM`
   - `Demo LSTM Autoencoder`
3. Upload a file (or click **Load Sample Logs**) and click **Analyze Logs**.
4. Inspect results across **Overview**, **Detection Results**, **Anomaly Details**, and **Model Performance**.

> **Note:** Demo Mode uses deterministic heuristic rules (e.g., repeated failed login bursts, privilege keywords, network probe keywords) for pipeline testing—never real AI inference.

---

## 7. How to Upload Log Files

1. Open **Log Analysis** → **Manual Log Upload**.
2. Upload a `.csv`, `.json`, or `.txt` log file (up to 25 MB).
   - **CSV**: Must include a recognizable log/message column (e.g., `message`, `msg`, `log`, `event`) or timestamp column.
   - **JSON**: Supports JSON arrays, `{ "events": [...] }` / `{ "records": [...] }` / `{ "Records": [...] }`, or NDJSON lines.
   - **TXT**: Supports Linux syslog lines, ISO-8601 prefixed logs, and plain log lines.
3. Review the parsed record count and preview table, then click **Analyze Logs**.

---

## 8. How to Connect AWS CloudWatch

1. Open **Log Analysis** → **AWS CloudWatch Integration**.
2. Choose your AWS Region (e.g., `us-east-1`).
3. Click **Connect to AWS**. The app verifies authentication using `sts:GetCallerIdentity` and checks `logs:DescribeLogGroups`.
4. Select a CloudWatch Log Group (filter by prefix if needed), choose a UTC time range, and optionally enter a CloudWatch filter pattern.
5. Click **Fetch Logs from AWS**, preview retrieved records, and click **Analyze AWS Logs**.

---

## 9. How to Configure AWS Credentials Securely

Never hardcode credentials or paste secret keys into source code. Configure one of the following:

1. **IAM Role (Recommended on AWS EC2 / ECS / EKS):** Attach an IAM role with read-only CloudWatch permissions.
2. **Environment Variables / `.env`:** Copy `.env.example` to `.env` (git-ignored) and set `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_DEFAULT_REGION` (or use `aws configure` for `~/.aws/credentials`).
3. **Streamlit Secrets:** Create `.streamlit/secrets.toml` (git-ignored):
   ```toml
   [aws]
   aws_access_key_id = "YOUR_KEY_ID"
   aws_secret_access_key = "YOUR_SECRET_KEY"
   ```

Minimum recommended read-only IAM policy:
- `logs:DescribeLogGroups`
- `logs:FilterLogEvents`
- `sts:GetCallerIdentity`

---

## 10. How to Replace Demo Models with Real Models

See **[MODEL_INTEGRATION.md](MODEL_INTEGRATION.md)** for the full step-by-step ML engineering guide covering:
- Saving `.pt` model files and `.joblib` scalers/encoders in `model_artifacts/`
- Writing `<model>_config.json` with exact `feature_columns`, `sequence_length`, and `threshold`
- Customizing `models/real_models.py` adapters if needed

---

## 11. How to Switch to Real Mode

1. Place all required trained model files and config JSONs in `model_artifacts/`.
2. Set `MODEL_MODE=real` in `.env` (or `config.py`), or toggle **Real Mode** on the **Settings** page.
3. Verify readiness indicators show `✅ Ready` in **Settings**, then run log analysis normally.
