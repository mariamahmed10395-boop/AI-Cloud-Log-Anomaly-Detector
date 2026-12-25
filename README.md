# AI Cloud Log Anomaly Detector
### Deep Learning-Based Anomaly Detection for Linux and AWS Cloud Logs

## 1. Project Overview

AI Cloud Log Anomaly Detector is a cybersecurity project that uses Deep Learning techniques to detect abnormal and potentially suspicious activities in Linux system logs and AWS CloudTrail events.

The project aims to help security analysts identify unusual patterns in system activity by analyzing sequences of log events and classifying them as **Normal** or **Anomalous**.

The system combines three Deep Learning architectures (LSTM, BiLSTM, and LSTM Autoencoder) with a web-based Security Operations Center (SOC) dashboard that allows users to upload log files, retrieve AWS CloudWatch logs, run anomaly detection, and visualize results.

## 2. Project Objectives

- Detect abnormal patterns in Linux system logs and AWS Cloud events.
- Apply Deep Learning models to sequential log data.
- Compare different neural network architectures for log anomaly detection.
- Identify suspicious activities and provide detailed detection results.
- Integrate trained models into an interactive web application.
- Support both manual log analysis and AWS CloudWatch log ingestion.
- Provide visual analytics to help security analysts understand detected anomalies.

## 3. System Architecture

The project consists of five main stages:

1. **Log Collection:** Collect Linux system logs and AWS CloudTrail events.
2. **Data Preprocessing:** Clean log messages, extract event templates, convert events into numerical IDs, and generate fixed-length sequences.
3. **Deep Learning Models:** Train and evaluate LSTM, BiLSTM, and LSTM Autoencoder architectures.
4. **Anomaly Detection:** Analyze incoming log sequences and identify suspicious behavior.
5. **Web Dashboard:** Display detection results, model performance, statistics, and anomaly details.

### Processing Pipeline

```text
Linux System Logs       AWS CloudTrail Events
        |                       |
        +-----------+-----------+
                    |
                    v
             Log Preprocessing
                    |
                    v
             Log Normalization
                    |
                    v
             Drain3 / Event IDs
                    |
                    v
           Sequence Generation
             (Window Size: 10)
                    |
                    v
          Deep Learning Models
           /        |        \
          /         |         \
        LSTM      BiLSTM    LSTM Autoencoder
          \         |         /
           \        |        /
                    |
                    v
             Anomaly Detection
                    |
                    v
             Streamlit Web GUI
                    |
                    v
          Visualization & Reports
```

## 4. Dataset Description

The project uses a unified log dataset containing two sources:

- **Linux System Logs:** System events and activities represented by log messages.
- **AWS CloudTrail Events:** Cloud activity events containing information such as event names, event sources, user identities, and error codes.

### Data Preprocessing

The preprocessing pipeline includes:

1. Cleaning log messages and removing unnecessary variations.
2. Normalizing IP addresses and hexadecimal values.
3. Extracting Linux log templates using Drain3.
4. Representing AWS events using structured event information.
5. Assigning numerical IDs to log events using a vocabulary.
6. Converting events into fixed-length sequences.

### Sequence Generation

Each sample represents a window of 10 consecutive log events.

- Window size: 10 events.
- Sliding step: 5 events.
- Label `0`: Normal.
- Label `1`: Anomaly.

A sequence is labeled as anomalous if it contains at least one anomalous event.

### Dataset Splitting

The prepared dataset contains:

| Dataset | Number of Sequences |
|---|---:|
| Training | 6,558 |
| Validation | 1,371 |
| Testing | 1,586 |
| **Total** | **9,515** |

The dataset also contains source identifiers to distinguish Linux and AWS sequences.

### Vocabulary

- Vocabulary size: 1,647 event IDs.
- Unknown event ID: 0.
- Sequence length: 10.

The vocabulary is built from the training data, and previously unseen events are mapped to ID `0`.

The prepared dataset also includes normal-only training sequences for the LSTM Autoencoder and indicators used to evaluate previously unseen sequences.

## 5. Deep Learning Models

Three different Deep Learning architectures were implemented and evaluated.

### 5.1 LSTM (Long Short-Term Memory)

LSTM is a recurrent neural network architecture designed to learn dependencies in sequential data.

It uses memory cells and gating mechanisms to retain relevant information and reduce the vanishing gradient problem.

**Architecture:**

```text
Input Sequence (10 Events)
          |
          v
Embedding Layer (32)
          |
          v
LSTM Layer (64 Hidden Units)
          |
          v
Linear Layer (1 Output)
          |
          v
Binary Classification
          |
          v
Normal / Anomaly
```

**Training Configuration:**

| Parameter | Value |
|---|---|
| Embedding Dimension | 32 |
| Hidden Size | 64 |
| LSTM Layers | 1 |
| Loss Function | BCEWithLogitsLoss |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 64 |
| Maximum Epochs | 30 |
| Early Stopping Patience | 5 |
| Gradient Clipping | 1.0 |

### 5.2 BiLSTM (Bidirectional LSTM)

BiLSTM extends the traditional LSTM architecture by processing sequences in two directions:

- Forward direction: Processes events from beginning to end.
- Backward direction: Processes events from end to beginning.

The two hidden representations are combined to capture contextual information from both directions.

**Architecture:**

```text
Input Sequence (10 Events)
          |
          v
Embedding Layer (64)
          |
          v
Bidirectional LSTM
(64 Hidden Units per Direction)
          |
          v
Concatenation
(128 Features)
          |
          v
Dropout (0.3)
          |
          v
Fully Connected Layer
          |
          v
Softmax Classification
          |
          v
Normal / Anomaly
```

**Training Configuration:**

| Parameter | Value |
|---|---|
| Embedding Dimension | 64 |
| Hidden Dimension | 64 |
| Number of Directions | 2 |
| Dropout | 0.3 |
| Loss Function | Weighted CrossEntropyLoss |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Weight Decay | 0.00001 |
| Batch Size | 64 |
| Maximum Epochs | 30 |
| Early Stopping Patience | 5 |
| Gradient Clipping | 5.0 |

### 5.3 LSTM Autoencoder

The LSTM Autoencoder is an unsupervised anomaly detection architecture.

It learns to reconstruct normal log sequences. When an unusual sequence is presented, its reconstruction error is expected to be higher.

**Architecture:**

```text
Input Sequence (10 Events)
          |
          v
Embedding Layer (64)
          |
          v
LSTM Encoder (64)
          |
          v
Latent Representation (32)
          |
          v
LSTM Decoder (64)
          |
          v
Reconstructed Sequence
          |
          v
Reconstruction Error
          |
          v
Threshold Comparison
          |
          v
Normal / Anomaly
```

**Training Configuration:**

| Parameter | Value |
|---|---|
| Embedding Dimension | 64 |
| Hidden Dimension | 64 |
| Latent Dimension | 32 |
| Dropout | 0.2 |
| Loss Function | Reconstruction Cross-Entropy |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 64 |
| Maximum Epochs | 40 |
| Early Stopping Patience | 5 |
| Best Epoch | 39 |
| Anomaly Threshold | 6.73597 |

The model is trained using normal sequences, and the reconstruction threshold is selected using validation data.

## 6. Model Evaluation

The three models were evaluated using several classification metrics.

### Evaluation Metrics

- **Accuracy:** Measures the percentage of correctly classified samples.
- **Precision:** Measures how many predicted anomalies are actually anomalies.
- **Recall:** Measures how many actual anomalies were successfully detected.
- **F1-Score:** The harmonic mean of Precision and Recall.
- **ROC-AUC:** Measures the model's ability to distinguish between normal and anomalous samples.
- **Confusion Matrix:** Shows True Positives, True Negatives, False Positives, and False Negatives.

### Experimental Results

The following results are taken from the saved evaluation files of the three trained models.

| Metric | LSTM | BiLSTM | LSTM Autoencoder |
|---|---:|---:|---:|
| Accuracy | 98.87% | 99.05% | 95.08% |
| ROC-AUC | 99.88% | 99.94% | 98.02% |
| Anomaly Precision | 98.46% | 97.98% | 94.10% |
| Anomaly Recall | 98.46% | 99.49% | 92.49% |
| Anomaly F1-Score | 98.46% | 98.73% | 93.29% |

**Note:** Macro-averaged metrics are also available for BiLSTM and LSTM Autoencoder. Their reported Macro F1-scores are 98.99% and 94.70%, respectively. The LSTM results file reports binary classification metrics rather than macro-averaged metrics.

### Evaluation on Unseen Sequences

The LSTM evaluation also includes a separate analysis of test sequences that did not appear in the training data.

| Metric | Unseen Test Sequences |
|---|---:|
| Number of Sequences | 869 |
| Accuracy | 97.93% |
| Precision | 97.26% |
| Recall | 97.26% |
| F1-Score | 97.26% |
| ROC-AUC | 99.64% |

This additional evaluation helps assess the model's performance on previously unseen event sequences.

## 7. Web Application

The project includes an interactive web application developed using Streamlit.

The dashboard provides a centralized interface for log analysis, anomaly detection, and model performance monitoring.

### Main Features

- Dark-themed cybersecurity dashboard.
- Manual log file upload.
- AWS CloudWatch integration.
- Real-time log retrieval from selected CloudWatch log groups.
- Multiple trained model selection.
- Automated log preprocessing and anomaly detection.
- Interactive charts and visualizations.
- Detailed anomaly inspection.
- Model performance comparison.
- CSV export of detection results.

### Dashboard Pages

| Page | Description |
|---|---|
| Overview | Displays system statistics, security alerts, and log activity. |
| Log Analysis | Supports manual log uploads and AWS CloudWatch log retrieval. |
| Detection Results | Displays searchable and filterable anomaly detection results. |
| Anomaly Details | Provides detailed information about suspicious events. |
| Model Performance | Compares the performance of the three Deep Learning models. |
| Settings | Manages model execution modes and system configuration. |

### Model Execution Modes

The application supports two execution modes:

**Real Mode**
- Uses the trained PyTorch models.
- Loads actual model checkpoints.
- Processes log event sequences using the original vocabulary and preprocessing artifacts.
- Produces predictions using the trained models.

**Demo Mode**
- Uses deterministic rule-based simulated predictions.
- Supports testing the dashboard and its visualization pipeline.
- Does not perform actual Deep Learning inference.

Real Mode is the default execution mode.

## 8. AWS CloudWatch Integration

The application integrates with AWS CloudWatch Logs using Boto3.

This allows users to retrieve logs directly from AWS without manually downloading log files.

### Integration Features

- AWS authentication verification.
- AWS region selection.
- CloudWatch log group listing.
- Time-range filtering.
- Optional CloudWatch filter patterns.
- Log retrieval and preview.
- Integration with the shared preprocessing and anomaly detection pipeline.

### AWS Permissions

The application uses read-only AWS permissions for log retrieval.

Recommended minimum permissions:

- `logs:DescribeLogGroups`
- `logs:FilterLogEvents`
- `sts:GetCallerIdentity`

AWS credentials should be configured securely using an IAM role, AWS CLI credentials, environment variables, or Streamlit secrets.

## 9. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Neural Network Architectures | LSTM, BiLSTM, LSTM Autoencoder |
| Data Processing | Pandas, NumPy |
| Machine Learning Evaluation | Scikit-learn |
| Log Parsing | Drain3 |
| Visualization | Plotly, Matplotlib |
| Web Framework | Streamlit |
| Cloud Integration | AWS, Boto3 |
| Model Storage | PyTorch State Dictionaries |
| Data Storage | CSV, JSON, NPZ |

## 10. Project Structure

```text
AI-Cloud-Log-Anomaly-Detector/
│
├── Ai logs Detector web/
│   ├── app.py
│   ├── config.py
│   ├── requirements.txt
│   ├── MODEL_INTEGRATION.md
│   │
│   ├── pages/
│   │   ├── overview.py
│   │   ├── log_analysis.py
│   │   ├── detection_results.py
│   │   ├── anomaly_details.py
│   │   ├── model_performance.py
│   │   └── settings.py
│   │
│   ├── models/
│   │   ├── predictor.py
│   │   ├── real_models.py
│   │   └── demo_models.py
│   │
│   ├── preprocessing/
│   │   └── processor.py
│   │
│   ├── aws/
│   │   └── cloudwatch.py
│   │
│   ├── model_artifacts/
│   │   ├── best_lstm_model.pth
│   │   ├── best_bilstm_model.pth
│   │   ├── best_lstm_ae_model.pth
│   │   ├── vocab.json
│   │   ├── drain3_miner.pkl
│   │   └── model configurations and results
│   │
│   ├── utils/
│   │   ├── helpers.py
│   │   ├── visualization.py
│   │   └── session_manager.py
│   │
│   ├── assets/
│   │   └── style.css
│   │
│   └── tests/
│       ├── test_pipeline.py
│       └── test_ui.py
│
├── BiLSTM/
│   ├── BiLSTM_log_anomaly.ipynb
│   ├── best_bilstm_model.pth
│   └── training documentation and results
│
├── autoencoder_lstm/
│   ├── train_code.ipynb
│   ├── best_lstm_ae_model.pth
│   └── configuration and results
│
├── src/
│   ├── normalize_logs.py
│   ├── build_sequences.py
│   ├── preprocess_logs.py
│   └── prepare_unified_dataset.py
│
├── notebooks/
│   ├── eda_and_check.ipynb
│   └── preprocessing_logs.ipynb
│
├── artifacts/
│   └── prep/
│       ├── prepared_dataset.npz
│       ├── vocab.json
│       ├── config.json
│       └── drain3_miner.pkl
│
├── data/
│   └── sample/
│       └── sample_unified_logs.csv
│
├── lstm_model.ipynb
├── lstm_results.png
├── requirements.txt
└── README.md
```

## 11. Installation and Setup

### Prerequisites

- Python 3.10 or later.
- pip package manager.
- Git.
- AWS account (only required for AWS CloudWatch integration).

### Clone the Repository

```bash
git clone https://github.com/mariamahmed10395-boop/AI-Cloud-Log-Anomaly-Detector.git

cd AI-Cloud-Log-Anomaly-Detector
```

### Install Deep Learning Dependencies

```bash
pip install -r requirements.txt
```

### Run the Web Application

Navigate to the web application directory:

```bash
cd "Ai logs Detector web"
```

Install the web dependencies:

```bash
pip install -r requirements.txt
```

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your default browser.

### Selecting the Execution Mode

Real Mode is enabled by default.

To explicitly select Real Mode:

```bash
# Windows PowerShell
$env:MODEL_MODE="real"
streamlit run app.py
```

To run Demo Mode:

```bash
# Windows PowerShell
$env:MODEL_MODE="demo"
streamlit run app.py
```

## 12. Using the Application

1. Launch the Streamlit application.
2. Open the Overview page to inspect the dashboard.
3. Navigate to Log Analysis.
4. Choose manual upload or AWS CloudWatch integration.
5. Upload a supported log file or retrieve logs from AWS.
6. Select one of the three available models.
7. Run the anomaly detection pipeline.
8. Review the detection results.
9. Open Anomaly Details to inspect suspicious events.
10. Open Model Performance to compare model evaluation results.

### Supported Upload Formats

- CSV
- JSON
- TXT

Maximum supported upload size: 25 MB.

## 13. Limitations and Future Improvements

Potential future improvements include:

- Expanding the training dataset with more diverse real-world logs.
- Evaluating models on additional unseen environments.
- Improving generalization across different log sources.
- Adding additional Deep Learning architectures.
- Enhancing detection of previously unknown attack patterns.
- Implementing automated alert notifications.
- Adding incident response and security orchestration capabilities.
- Improving model explainability and anomaly investigation.

## 14. Project Conclusion

AI Cloud Log Anomaly Detector demonstrates how Deep Learning can be applied to cybersecurity log analysis.

By combining sequential learning architectures with Linux and AWS log processing, the project provides a framework for identifying anomalous system activities.

The comparison between LSTM, BiLSTM, and LSTM Autoencoder demonstrates different approaches to supervised and unsupervised log anomaly detection.

The Streamlit dashboard brings these capabilities together in an interactive interface, allowing users to analyze logs, inspect suspicious events, and monitor model performance.

---

**Project:** AI Cloud Log Anomaly Detector  
**Domain:** Deep Learning & Cybersecurity  
**Focus:** Log Anomaly Detection  
**Repository:** https://github.com/mariamahmed10395-boop/AI-Cloud-Log-Anomaly-Detector
