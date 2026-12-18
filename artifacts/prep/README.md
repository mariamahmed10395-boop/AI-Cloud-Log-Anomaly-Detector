# Prepared data for the log anomaly models

One sample = a window of 10 log lines (moves 5 lines each time).
Every line is an event id. Label 1 = at least one anomaly inside the window.

## Files
- prepared_dataset.npz
  - X_train / X_val / X_test: the windows, y_*: labels, s_*: source of each window (0 linux, 1 aws)
  - X_train_normal: train windows with label 0 (for the autoencoder)
  - new_val / new_test: True for windows that do not appear in train. Many windows repeat, so report the score on these too
- vocab.json: event -> id (0 = event never seen in training)
- config.json: window, step, vocab_size, class weights
- preprocess_logs.py + drain3_miner.pkl: raw log -> windows (web app)

## What we did
1. Mariam: clean the text, Drain3 templates, labels
2. Linux event = Drain3 template id. AWS event = the message (Drain3 gave only 5 templates for all AWS events)
3. Windows of 10 lines, step 5
4. Split by blocks: train 6558 / val 1371 / test 1586 windows, no log line is shared between them
5. Vocabulary built from train only, size 1647

## For the models
- Embedding(input_dim=vocab_size, ...). No mask_zero: 0 is a real "unknown event", not padding
- LSTM / BiLSTM: train on X_train, tune on X_val, test once on X_test
- Autoencoder: train on X_train_normal, pick the threshold on X_val
- Report linux and aws separately (use s_test)
