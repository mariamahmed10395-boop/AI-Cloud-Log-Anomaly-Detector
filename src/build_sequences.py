import numpy as np
import pandas as pd
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig


def init_drain3(sim_th: float = 0.4, depth: int = 4, max_children: int = 100) -> TemplateMiner:
    config = TemplateMinerConfig()
    config.drain_sim_th = sim_th
    config.drain_depth = depth
    config.drain_max_children = max_children
    return TemplateMiner(config=config)


def assign_templates(dfs: list[pd.DataFrame], miner: TemplateMiner) -> list[pd.DataFrame]:
    for df in dfs:
        df["template_id"] = [
            miner.add_log_message(msg)["cluster_id"] for msg in df["event_message"]
        ]
    return dfs


def build_sequences(df: pd.DataFrame, window_size: int = 10, step: int = 5) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    template_ids = df["template_id"].to_numpy()
    labels = df["label"].to_numpy()

    for start in range(0, len(df) - window_size + 1, step):
        X.append(template_ids[start : start + window_size])
        y.append(1 if np.any(labels[start : start + window_size] == 1) else 0)

    return np.array(X, dtype=np.int32), np.array(y, dtype=np.int64)