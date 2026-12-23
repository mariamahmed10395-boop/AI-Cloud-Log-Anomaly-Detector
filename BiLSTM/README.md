# BiLSTM Log Anomaly Detection

A sequence-classification project that uses a Bidirectional LSTM (BiLSTM) to classify log-event windows as **Normal (0)** or **Anomaly (1)**.

## Project contents

- `BiLSTM_log_anomaly.ipynb` — training, validation, testing, and evaluation notebook.
- `prepared_dataset.npz` — prepared train/validation/test arrays.
- `bilstm_results.json` — reported test metrics.
- `best_bilstm_model.pth` — expected model checkpoint (not included in the files currently supplied).

## Dataset format

The notebook expects `prepared_dataset.npz` in the working directory, with these arrays:

| Array | Shape | Description |
|---|---:|---|
| `X_train` | (6558, 10) | Training event-token sequences |
| `y_train` | (6558,) | Training labels |
| `X_val` | (1371, 10) | Validation sequences |
| `y_val` | (1371,) | Validation labels |
| `X_test` | (1586, 10) | Test sequences |
| `y_test` | (1586,) | Test labels |
| `vocab_size` | scalar | Vocabulary size (1647) |
| `new_val` | (1371,) | Boolean indicator used for seen/unseen validation analysis |
| `new_test` | (1586,) | Boolean indicator used for seen/unseen test analysis |

The archive also contains `s_train`, `s_val`, `s_test`, and `X_train_normal`; their meaning is not documented in the supplied notebook.

Observed label counts:
- Train: 3,536 Normal and 3,022 Anomaly.
- Validation: 714 Normal and 657 Anomaly.
- Test: 1,000 Normal and 586 Anomaly.

Sequences have length 10. Training token IDs range from 1 to 1646; ID 0 is used as the embedding padding/unknown ID and occurs in validation/test data.

## Model

- Embedding dimension: 64
- BiLSTM hidden dimension: 64 per direction
- Number of classes: 2
- Dropout: 0.3
- Loss: weighted CrossEntropyLoss
- Optimizer: Adam, learning rate 0.001, weight decay 1e-5
- Scheduler: ReduceLROnPlateau
- Maximum epochs: 30
- Early-stopping patience: 5
- Batch size: 64
- Training-time token masking: 5% (`word_dropout`)
- Gradient clipping: max norm 5

## Reported test results

| Metric | Value |
|---|---:|
| Accuracy | 0.9905 |
| Macro precision | 0.9884 |
| Macro recall | 0.9914 |
| Macro F1 | 0.9899 |
| Anomaly precision | 0.9798 |
| Anomaly recall | 0.9949 |
| Anomaly F1 | 0.9873 |

These values are copied from the supplied `bilstm_results.json`. They are not independently reproducible from the supplied files alone because the trained checkpoint is missing.

## Run

1. Install dependencies from `requirements.txt`.
2. Put `prepared_dataset.npz` beside the notebook.
3. Open and run `BiLSTM_log_anomaly.ipynb` from top to bottom.
4. The training cell saves the best validation-loss checkpoint as `best_bilstm_model.pth`.
5. Evaluation cells calculate validation/test metrics and write `bilstm_results.json`.

## Important limitations / items to complete

- Add the original dataset name, source URL/license, collection period, and preprocessing description.
- Document how raw logs are converted to event IDs, how the vocabulary is built, and how windows/labels are generated.
- Explain the exact meaning of `s_train`, `s_val`, `s_test`, and `X_train_normal`.
- Include the trained `best_bilstm_model.pth` checkpoint if the project must support inference without retraining.
- Add a standalone inference script and document its expected input format.
- Record exact tested dependency versions and the hardware/runtime used.
- Verify the split strategy prevents leakage between train, validation, and test data.

## Label convention

The notebook uses class index `0` as Normal and class index `1` as Anomaly. Keep this convention consistent in any inference or downstream application.
