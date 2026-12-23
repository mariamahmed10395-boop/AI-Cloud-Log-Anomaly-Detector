# Training Recipe — BiLSTM Log Anomaly Detection

This document records the training procedure implemented in `BiLSTM_log_anomaly.ipynb`.

## 1. Prepare the data

Load `prepared_dataset.npz` and read:
- `X_train`, `y_train`
- `X_val`, `y_val`
- `X_test`, `y_test`
- `vocab_size`

Each input example is a sequence of 10 integer event IDs. Labels are integer class IDs: `0 = Normal`, `1 = Anomaly`.

## 2. Reproducibility

The notebook sets Python, NumPy, and PyTorch seeds to 42. It selects CUDA when available, otherwise CPU. For stricter reproducibility, document the PyTorch/CUDA versions and deterministic-kernel settings; the current notebook does not enable all deterministic options.

## 3. Data loading

A custom PyTorch `Dataset` converts sequences to `torch.long` and labels to `torch.long`. DataLoaders use batch size 64. Training shuffles; validation does not.

## 4. Model architecture

1. Embedding layer: `vocab_size` tokens mapped to 64-dimensional vectors; `padding_idx=0`.
2. Bidirectional LSTM: input size 64, hidden size 64 per direction, batch-first.
3. Concatenate the final forward and backward hidden states (128 features).
4. Dropout 0.3.
5. Fully connected layer: 128 to 2 logits.

## 5. Optimization

- Loss: class-weighted cross entropy. Weights are calculated from training-label frequencies.
- Optimizer: Adam (`lr=0.001`, `weight_decay=1e-5`).
- Scheduler: ReduceLROnPlateau, monitoring validation loss, factor 0.5, patience 2.
- Gradient clipping: max norm 5.
- Maximum epochs: 30.
- Early stopping: stop after 5 consecutive epochs without a lower validation loss.
- During training, each input token has a 5% chance of being replaced with ID 0 (`word_dropout`).

## 6. Checkpoint selection

Whenever validation loss improves, the notebook saves `model.state_dict()` to `best_bilstm_model.pth`. After training, it reloads this checkpoint before evaluation.

## 7. Evaluation

The notebook evaluates validation and test sets using accuracy, ROC-AUC, precision, recall, F1, and a confusion matrix. It also reports binary precision/recall/F1 separately for seen and unseen test windows using `new_test`.

## Notes to resolve

- The supplied folder does not include `best_bilstm_model.pth`; therefore, the reported results JSON cannot be independently reproduced or the trained model loaded from the supplied artifacts.
- The notebook computes training accuracy using the logits from the batch after applying token masking; interpret it as training-time masked-input accuracy.
- Confirm the intended definition of “seen” and “unseen” and document how `new_test` is generated.
- Save the full test classification report, confusion matrix, ROC-AUC, and seen/unseen metrics in the results artifact for a complete experiment record.
