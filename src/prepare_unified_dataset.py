import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from normalize_logs import normalize_linux, normalize_aws
from build_sequences import init_drain3, assign_templates, build_sequences


def main() -> None:
    linux_path = "data/raw/linux/logs-full-structured-labeled.csv.xls"
    aws_path = "data/raw/aws/aws_40k_labeled_raw.csv.xls"

    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("data/sample", exist_ok=True)

    df_linux = normalize_linux(linux_path)
    df_aws = normalize_aws(aws_path, target_count=len(df_linux), random_state=42)

    miner = init_drain3()
    df_linux, df_aws = assign_templates([df_linux, df_aws], miner)

    with open("artifacts/drain3_miner.pkl", "wb") as f:
        pickle.dump(miner, f)

    X_linux, y_linux = build_sequences(df_linux, window_size=10, step=5)
    X_aws, y_aws = build_sequences(df_aws, window_size=10, step=5)

    X_all = np.concatenate([X_linux, X_aws], axis=0)
    y_all = np.concatenate([y_linux, y_aws], axis=0)

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
    )

    vocab_size = int(X_all.max()) + 1

    unified_df = pd.concat([df_linux, df_aws], ignore_index=True)
    unified_df.to_csv("data/processed/unified_logs_clean.csv", index=False)
    unified_df.sample(n=500, random_state=42).to_csv("data/sample/sample_unified_logs.csv", index=False)

    np.savez(
        "data/processed/merged_sequences_dataset.npz",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        vocab_size=vocab_size,
    )

    print("Unified dataset prepared successfully:")
    print(f"Linux rows: {len(df_linux)} | AWS rows: {len(df_aws)}")
    print(f"vocab_size: {vocab_size}")
    print(f"X_train: {X_train.shape} | y_train anomalies: {int(y_train.sum())}/{len(y_train)}")
    print(f"X_test : {X_test.shape} | y_test anomalies : {int(y_test.sum())}/{len(y_test)}")


if __name__ == "__main__":
    main()