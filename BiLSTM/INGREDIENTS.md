# Ingredients — BiLSTM Log Anomaly Detection

## Required input artifact

- `prepared_dataset.npz`

Required keys used by the notebook:
- `X_train`, `y_train`
- `X_val`, `y_val`
- `X_test`, `y_test`
- `vocab_size`
- `new_test` (used in seen/unseen test evaluation)

Additional keys present in the supplied archive:
- `s_train`, `s_val`, `s_test`
- `X_train_normal`
- `new_val`

The supplied notebook does not explain the meaning or downstream use of the additional keys.

## Python packages

See `requirements.txt`:
- PyTorch
- NumPy
- Matplotlib
- scikit-learn

The notebook uses these packages directly. Exact tested versions were not supplied, so the requirements file uses unpinned minimum versions rather than claiming exact reproducible versions.

## Expected outputs

- `best_bilstm_model.pth` — best checkpoint by validation loss.
- `bilstm_results.json` — summary test metrics.
- Training/validation loss and accuracy plots.
- Test confusion matrix.

## Data assumptions to document

Before calling the project complete, record:
1. Source and license of the original log dataset.
2. Event parsing and event-ID vocabulary construction.
3. Sequence/window creation method and window stride.
4. Label-generation rule and label mapping.
5. Train/validation/test split method and leakage controls.
6. Meaning of the `s_*` arrays and `X_train_normal`.
7. Whether token ID 0 means padding, unknown event, or both. The notebook comment calls it padding/unknown, but the actual preprocessing implementation is not included.
