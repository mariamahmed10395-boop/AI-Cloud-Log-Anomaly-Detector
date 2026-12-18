# raw logs -> windows of event ids, same steps as in training
# keep this file next to config.json, vocab.json and drain3_miner.pkl
import json
import pickle
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

with open(HERE / "config.json", encoding="utf-8") as f:
    config = json.load(f)
with open(HERE / "vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)
with open(HERE / "drain3_miner.pkl", "rb") as f:
    miner = pickle.load(f)

WINDOW = config["window"]
STEP = config["step"]


def clean_text(text):
    text = str(text or "")
    text = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<IP>", text)
    text = re.sub(r"\b0x[0-9a-fA-F]+\b", "<HEX>", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def syslog_message(line):
    # "Jun 14 15:16:01 combo sshd[19939]: authentication failure" -> "authentication failure"
    header = r"^[A-Z][a-z]{2}\s+\d+\s+\d{2}:\d{2}:\d{2}\s+\S+\s+[^:]+:\s*"
    return re.sub(header, "", line.strip())


def aws_message(event):
    # builds the same text we used for aws rows in training
    source = str(event.get("eventSource") or "unknown").split(".")[0]
    name = str(event.get("eventName") or "UnknownEvent")
    user = str((event.get("userIdentity") or {}).get("type") or "Unknown")
    status = str(event.get("errorCode") or "").strip() or "OK"
    return clean_text("AWS " + source + " " + name + " user=" + user + " status=" + status)


def linux_token(line):
    message = clean_text(syslog_message(line))
    cluster = miner.match(message, full_search_strategy="fallback")
    if cluster is None:
        return "linux:unknown"
    return "linux:" + str(cluster.cluster_id)


def aws_token(event):
    return "aws:" + aws_message(event)


def to_ids(tokens):
    # id 0 = event the model never saw in training
    return [vocab.get(t, 0) for t in tokens]


def make_windows(ids):
    ids = list(ids)
    if len(ids) < WINDOW:
        ids = [0] * (WINDOW - len(ids)) + ids
    windows = []
    for i in range(0, len(ids) - WINDOW + 1, STEP):
        windows.append(ids[i:i + WINDOW])
    if (len(ids) - WINDOW) % STEP != 0:
        windows.append(ids[-WINDOW:])
    return np.array(windows, dtype=np.int32)


def linux_lines_to_windows(lines):
    lines = [line for line in lines if line.strip()]
    return make_windows(to_ids([linux_token(line) for line in lines]))


def aws_events_to_windows(events):
    return make_windows(to_ids([aws_token(e) for e in events]))


def unknown_rate(windows):
    return float((windows == 0).mean())
