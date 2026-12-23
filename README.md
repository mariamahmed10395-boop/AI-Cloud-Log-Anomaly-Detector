# LSTM Model for Log Anomaly Detection

My part of the project is an LSTM model that takes a sequence of 10 log templates and predicts if it is normal or an anomaly.

## Data

I used `merged_sequences_dataset.npz`.

- Train: 7652 sequences (15% of them used for validation)
- Test: 1914 sequences
- Vocabulary size: 446

## Model

Embedding (32), then one LSTM layer (64), then a linear layer with one output.

## Training

- Loss: BCEWithLogitsLoss
- Optimizer: Adam, learning rate 0.001
- Batch size: 64
- Gradient clipping: 1.0
- Up to 30 epochs, with early stopping (patience 5)

## Results

| Metric | Full test set | Unseen sequences only (428) |
|---|---|---|
| Accuracy | 0.9906 | 0.9626 |
| Precision | 0.9918 | 0.9705 |
| Recall | 0.9872 | 0.9623 |
| F1-score | 0.9895 | 0.9664 |
| ROC-AUC | 0.9994 | 0.9921 |

Many test sequences also appear in the training data, so I also tested the model on the ones it had not seen.

## How to run

Put `merged_sequences_dataset.npz` next to the notebook and run all cells. You need Python with numpy, torch, scikit-learn and matplotlib.

The best model is saved as `lstm_model.pt` and the plots as `lstm_results.png`.
