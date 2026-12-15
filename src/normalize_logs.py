import re
import pandas as pd


def clean_text(text: str) -> str:
    text = str(text or "")
    text = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<IP>", text)
    text = re.sub(r"\b0x[0-9a-fA-F]+\b", "<HEX>", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_linux(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path, low_memory=False)
    df = df.dropna(subset=["Content", "label"]).drop_duplicates(subset=["LineId"]).copy()
    df = df.sort_values("LineId", kind="mergesort")

    return pd.DataFrame({
        "timestamp": df["LineId"].astype(str),
        "source_type": "linux",
        "event_message": df["Content"].apply(clean_text),
        "label": df["label"].astype(int).clip(0, 1),
    })


def normalize_aws(file_path: str, target_count: int | None = None, random_state: int = 42) -> pd.DataFrame:
    df = pd.read_csv(file_path, low_memory=False)
    df = df.dropna(subset=["eventName", "Label"]).drop_duplicates(subset=["eventID"]).copy()

    if target_count is not None and len(df) > target_count:
        n_class_0 = target_count // 2
        n_class_1 = target_count - n_class_0
        df_0 = df[df["Label"].astype(int) == 0].sample(n=n_class_0, random_state=random_state)
        df_1 = df[df["Label"].astype(int) == 1].sample(n=n_class_1, random_state=random_state)
        df = pd.concat([df_0, df_1], ignore_index=True)

    df = df.sort_values("eventTime", kind="mergesort")

    err_col = df["errorCode"].fillna("OK").astype(str).str.strip().replace("", "OK")
    src_col = df["eventSource"].fillna("unknown").astype(str).str.split(".").str[0]
    ev_col = df["eventName"].fillna("UnknownEvent").astype(str)
    usr_col = df["userIdentitytype"].fillna("Unknown").astype(str)
    etype_col = df["eventType"].fillna("none").astype(str)
    ua_col = df["userAgent"].fillna("none").astype(str).str.slice(0, 40)

    messages = (
        "AWS "
        + src_col
        + " "
        + ev_col
        + " type="
        + etype_col
        + " user="
        + usr_col
        + " status="
        + err_col
        + " ua="
        + ua_col
    ).apply(clean_text)

    return pd.DataFrame({
        "timestamp": pd.to_datetime(df["eventTime"], errors="coerce").astype(str),
        "source_type": "aws",
        "event_message": messages,
        "label": df["Label"].astype(int).clip(0, 1),
    })
