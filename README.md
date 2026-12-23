# LSTM Log Anomaly Detection (Model 1)

Part of the log anomaly detection project. Sequences of 10 log-template IDs are classified as normal or anomalous with an LSTM.

## Model

Embedding(446 x 32) -> LSTM(64) -> Linear(1)

Loss: BCEWithLogitsLoss. Optimizer: Adam, lr 1e-3. Early stopping with patience 5, best checkpoint kept.

## Data

`merged_sequences_dataset.npz` (provided by the team): X_train (7652, 10), X_test (1914, 10), vocab size 446. 15% of the training set is held out for validation.

## Results

| Split | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Team split | 99.06 | 99.18 | 98.72 | 98.95 | 0.9994 |
| Unseen sequences | 95.94 | 97.12 | 95.55 | 96.33 | 0.9923 |

77.6% of the test rows also appear in the training set, which inflates the first row. The second row counts only the 443 test rows that never appear in training.

## Run

Open `lstm_model.ipynb`, put the dataset in the same folder, and run all cells.

## Files

- `lstm_model.ipynb` - data loading, model, training, evaluation
- `lstm_results.png` - loss curves, confusion matrix, ROC curve
