"""Shared Log Parsing & Preprocessing Pipeline.

Both manual file uploads (CSV, JSON, TXT) and AWS CloudWatch Logs records
pass through this unified pipeline:

    Raw Logs -> Parsing -> Cleaning -> Feature Extraction -> Normalization -> Sequence Preparation

Architecture Notes:
- Parsing is strictly decoupled from feature extraction so new log formats can be added
  to `PARSER_REGISTRY` without touching downstream feature or model logic.
- `DEMO_FEATURE_COLUMNS` is a documented temporary schema for Demo Mode validation.
  The ML team can supply custom feature schemas, encoders, scalers, and sequence lengths
  for Real Mode without modifying frontend pages or the AWS connector.
"""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Temporary Demo Feature Schema (Replaceable via ML team config in Real Mode)
# ---------------------------------------------------------------------------
DEMO_FEATURE_COLUMNS: List[str] = [
    "msg_length",
    "token_count",
    "digit_ratio",
    "special_char_ratio",
    "has_ip_address",
    "has_failed_auth_kw",
    "has_privilege_kw",
    "has_error_kw",
    "has_network_probe_kw",
    "hour_of_day",
    "time_delta_sec",
    "burst_count_60s",
    "failed_auth_burst_60s",
    "ip_frequency",
    "severity_hint",
]

DEFAULT_DEMO_SEQUENCE_LENGTH: int = 8

_IP_REGEX = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_SYSLOG_REGEX = re.compile(
    r"^(?P<month>[A-Z][a-z]{2})\s+(?P<day>\d{1,2})\s+(?P<time>\d{2}:\d{2}:\d{2})\s+"
    r"(?P<host>\S+)\s+(?P<process>[^:]+):\s*(?P<message>.*)$"
)
_ISO_PREFIX_REGEX = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+"
    r"(?:\[(?P<level>[A-Za-z]+)\]\s+)?(?P<message>.*)$"
)

_TIMESTAMP_FIELD_CANDIDATES = (
    "timestamp",
    "time",
    "datetime",
    "date",
    "eventtime",
    "event_time",
    "created_at",
    "@timestamp",
    "ts",
)
_MESSAGE_FIELD_CANDIDATES = (
    "message",
    "event_message",
    "msg",
    "log",
    "raw_log",
    "original_log",
    "event",
    "eventname",
    "description",
    "detail",
    "line",
)
_LEVEL_FIELD_CANDIDATES = ("level", "severity", "loglevel", "status", "priority")
_HOST_FIELD_CANDIDATES = ("host", "hostname", "source_ip", "ip", "instance", "log_stream", "service")


@dataclass
class ParseResult:
    """Output from raw log file parsing."""

    success: bool
    records: List[Dict[str, Any]] = field(default_factory=list)
    format_detected: str = ""
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class ProcessedLogs:
    """Standardized output passed from preprocessing to the model predictor."""

    records_df: pd.DataFrame
    features_df: pd.DataFrame
    normalized_features: np.ndarray
    sequences: np.ndarray
    feature_names: List[str]
    sequence_length: int
    source_name: str
    pipeline_mode: str = "demo"
    stats: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Stage 1: Modular Log Parsing
# ---------------------------------------------------------------------------

def _decode_bytes(raw_bytes: bytes) -> Tuple[Optional[str], Optional[str]]:
    """Validate non-empty text content and decode UTF-8/Latin-1 safely."""
    if not raw_bytes or len(raw_bytes.strip()) == 0:
        return None, "Uploaded file is empty."
    if b"\x00" in raw_bytes[:4096]:
        return None, "File appears to contain binary data rather than text logs."

    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            if not text.strip():
                return None, "Uploaded file contains only whitespace."
            return text, None
        except UnicodeDecodeError:
            continue
    return None, "Unable to decode file text using UTF-8 or Latin-1 encoding."


def _pick_case_insensitive_key(row: Dict[str, Any], candidates: Sequence[str]) -> Optional[str]:
    lower_map = {str(k).strip().lower(): k for k in row.keys()}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _normalize_dict_record(row: Dict[str, Any], source_label: str) -> Optional[Dict[str, Any]]:
    """Map an arbitrary dictionary log row into the canonical intermediate record."""
    if not isinstance(row, dict) or not row:
        return None

    ts_key = _pick_case_insensitive_key(row, _TIMESTAMP_FIELD_CANDIDATES)
    msg_key = _pick_case_insensitive_key(row, _MESSAGE_FIELD_CANDIDATES)
    lvl_key = _pick_case_insensitive_key(row, _LEVEL_FIELD_CANDIDATES)
    host_key = _pick_case_insensitive_key(row, _HOST_FIELD_CANDIDATES)

    if msg_key is None:
        # Check if structured AWS/security keys exist (e.g. eventSource + errorCode)
        meaningful_pairs = [
            f"{k}={v}"
            for k, v in row.items()
            if k != ts_key and v is not None and str(v).strip() != ""
        ]
        if not meaningful_pairs:
            return None
        message = " | ".join(meaningful_pairs)
    else:
        raw_msg = row.get(msg_key)
        if raw_msg is None or (isinstance(raw_msg, float) and np.isnan(raw_msg)):
            message = ""
        else:
            message = str(raw_msg).strip()

    if not message:
        return None

    ts_val = row.get(ts_key) if ts_key else ""
    if ts_val is None or (isinstance(ts_val, float) and np.isnan(ts_val)):
        ts_val = ""

    metadata = {
        str(k): v
        for k, v in row.items()
        if k not in {ts_key, msg_key} and v is not None and str(v).strip() != ""
    }

    return {
        "timestamp": str(ts_val).strip(),
        "message": message,
        "source": str(row.get("source") or "").strip() or str(row.get("source_type") or "").strip() or source_label,
        "level": str(row.get(lvl_key, "")).strip() if lvl_key else "",
        "host": str(row.get(host_key, "")).strip() if host_key else "",
        "metadata": metadata,
    }


def parse_csv_logs(text: str, source_label: str = "Manual Upload (CSV)") -> ParseResult:
    """Parse CSV log exports with schema validation."""
    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except Exception as exc:
        return ParseResult(success=False, format_detected="CSV", errors=[f"Invalid CSV syntax: {exc}"])

    if df.empty or len(df.columns) == 0:
        return ParseResult(success=False, format_detected="CSV", errors=["CSV file has no rows or columns."])

    cols_lower = {str(c).strip().lower() for c in df.columns}
    has_recognized_msg = any(c in cols_lower for c in _MESSAGE_FIELD_CANDIDATES)
    has_recognized_ts = any(c in cols_lower for c in _TIMESTAMP_FIELD_CANDIDATES)

    if not has_recognized_msg and not has_recognized_ts:
        return ParseResult(
            success=False,
            format_detected="CSV",
            errors=[
                "Incompatible CSV schema. Expected at least a log/message column "
                f"(e.g., {', '.join(_MESSAGE_FIELD_CANDIDATES[:5])}) or timestamp column. "
                f"Found columns: {', '.join(map(str, df.columns[:8]))}"
            ],
        )

    records: List[Dict[str, Any]] = []
    skipped = 0
    for row in df.to_dict(orient="records"):
        norm = _normalize_dict_record(row, source_label)
        if norm is not None:
            records.append(norm)
        else:
            skipped += 1

    if not records:
        return ParseResult(
            success=False,
            format_detected="CSV",
            errors=["No valid log messages could be extracted from the CSV rows."],
        )

    warnings = [f"Skipped {skipped} empty/incomplete row(s)."] if skipped else []
    return ParseResult(success=True, records=records, format_detected="CSV", warnings=warnings)


def parse_json_logs(text: str, source_label: str = "Manual Upload (JSON)") -> ParseResult:
    """Parse JSON array, wrapped event objects, or NDJSON log files."""
    raw_items: List[Any] = []
    stripped = text.strip()

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, list):
            raw_items = parsed
        elif isinstance(parsed, dict):
            # Support common CloudWatch/CloudTrail/log wrappers
            for wrapper_key in ("events", "records", "logs", "Records", "items"):
                if isinstance(parsed.get(wrapper_key), list):
                    raw_items = parsed[wrapper_key]
                    break
            if not raw_items:
                raw_items = [parsed]
        else:
            return ParseResult(
                success=False,
                format_detected="JSON",
                errors=["JSON root must be an array of log objects or a log object."],
            )
    except json.JSONDecodeError:
        # Try NDJSON (one JSON object per line)
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        ndjson_errors = 0
        for ln in lines:
            try:
                obj = json.loads(ln)
                raw_items.append(obj)
            except json.JSONDecodeError:
                ndjson_errors += 1
        if not raw_items or ndjson_errors == len(lines):
            return ParseResult(
                success=False,
                format_detected="JSON",
                errors=["Invalid JSON / NDJSON format. Could not parse JSON log records."],
            )

    records: List[Dict[str, Any]] = []
    skipped = 0
    for item in raw_items:
        if isinstance(item, dict):
            norm = _normalize_dict_record(item, source_label)
            if norm is not None:
                records.append(norm)
            else:
                skipped += 1
        elif isinstance(item, str) and item.strip():
            records.extend(parse_txt_logs(item, source_label=source_label).records)
        else:
            skipped += 1

    if not records:
        return ParseResult(
            success=False,
            format_detected="JSON",
            errors=["JSON parsed successfully, but no usable log records were found."],
        )

    warnings = [f"Ignored {skipped} incompatible or empty JSON item(s)."] if skipped else []
    return ParseResult(success=True, records=records, format_detected="JSON", warnings=warnings)


def parse_txt_logs(text: str, source_label: str = "Manual Upload (TXT)") -> ParseResult:
    """Parse plain-text syslog, ISO-timestamped, or generic line-based log files."""
    lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ParseResult(success=False, format_detected="TXT", errors=["TXT file contains no log lines."])

    # Reject structured HTML/XML or clearly non-log files
    first_non_empty = lines[0].lstrip()
    if first_non_empty.startswith("<!DOCTYPE") or first_non_empty.startswith("<html"):
        return ParseResult(
            success=False,
            format_detected="TXT",
            errors=["File appears to be HTML markup rather than plain-text system or cloud logs."],
        )

    current_year = datetime.now(timezone.utc).year
    records: List[Dict[str, Any]] = []

    for line in lines:
        iso_match = _ISO_PREFIX_REGEX.match(line)
        if iso_match:
            records.append(
                {
                    "timestamp": iso_match.group("ts"),
                    "message": iso_match.group("message").strip() or line,
                    "source": source_label,
                    "level": (iso_match.group("level") or "").upper(),
                    "host": "",
                    "metadata": {"format": "iso_text"},
                }
            )
            continue

        sys_match = _SYSLOG_REGEX.match(line)
        if sys_match:
            ts_str = f"{current_year} {sys_match.group('month')} {sys_match.group('day')} {sys_match.group('time')}"
            try:
                parsed_ts = datetime.strptime(ts_str, "%Y %b %d %H:%M:%S").replace(tzinfo=timezone.utc).isoformat()
            except ValueError:
                parsed_ts = ""
            records.append(
                {
                    "timestamp": parsed_ts,
                    "message": line,
                    "source": source_label,
                    "level": "",
                    "host": sys_match.group("host"),
                    "metadata": {"format": "syslog", "process": sys_match.group("process")},
                }
            )
            continue

        # Generic plain log line (preserve full line)
        records.append(
            {
                "timestamp": "",
                "message": line,
                "source": source_label,
                "level": "",
                "host": "",
                "metadata": {"format": "plain_text"},
            }
        )

    return ParseResult(success=True, records=records, format_detected="TXT")


PARSER_REGISTRY: Dict[str, Callable[[str, str], ParseResult]] = {
    "csv": parse_csv_logs,
    "json": parse_json_logs,
    "txt": parse_txt_logs,
}


def parse_uploaded_file(filename: str, raw_bytes: bytes) -> ParseResult:
    """Validate file extension, decode bytes, and dispatch to the modular parser."""
    if not filename or "." not in filename:
        return ParseResult(success=False, errors=["Invalid filename or missing file extension."])

    ext = filename.rsplit(".", 1)[-1].strip().lower()
    if ext not in PARSER_REGISTRY:
        return ParseResult(
            success=False,
            errors=[f"Unsupported file extension '.{ext}'. Supported formats: CSV, JSON, TXT."],
        )

    text, decode_err = _decode_bytes(raw_bytes)
    if decode_err or text is None:
        return ParseResult(success=False, format_detected=ext.upper(), errors=[decode_err or "Empty file."])

    return PARSER_REGISTRY[ext](text, f"Manual Upload ({ext.upper()})")


# ---------------------------------------------------------------------------
# Stage 2-5: Cleaning, Feature Extraction, Normalization, Sequence Prep
# ---------------------------------------------------------------------------

class LogPreprocessor:
    """Modular shared preprocessor used by both Manual Upload and AWS CloudWatch."""

    def __init__(
        self,
        feature_columns: Optional[List[str]] = None,
        sequence_length: int = DEFAULT_DEMO_SEQUENCE_LENGTH,
        scaler: Any = None,
        encoders: Any = None,
    ) -> None:
        self.feature_columns: List[str] = list(feature_columns or DEMO_FEATURE_COLUMNS)
        self.sequence_length: int = max(1, int(sequence_length))
        self.scaler = scaler
        self.encoders = encoders

    @staticmethod
    def clean_records(raw_records: List[Dict[str, Any]], source_name: str) -> pd.DataFrame:
        """Clean raw records, normalize timestamps, and handle missing values."""
        if not raw_records:
            return pd.DataFrame(
                columns=[
                    "record_id",
                    "timestamp",
                    "timestamp_dt",
                    "timestamp_valid",
                    "original_log",
                    "clean_message",
                    "source",
                    "level",
                    "host",
                    "metadata",
                ]
            )

        cleaned_rows: List[Dict[str, Any]] = []
        for idx, rec in enumerate(raw_records):
            if not isinstance(rec, dict):
                continue
            raw_msg = str(rec.get("message") or rec.get("original_log") or "").strip()
            if not raw_msg:
                continue
            clean_msg = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", raw_msg)
            clean_msg = re.sub(r"\s+", " ", clean_msg).strip()

            raw_ts = rec.get("timestamp", "")
            ts_parsed = pd.to_datetime(raw_ts, utc=True, errors="coerce") if raw_ts not in (None, "") else pd.NaT
            ts_valid = not pd.isna(ts_parsed)
            ts_display = ts_parsed.strftime("%Y-%m-%d %H:%M:%S UTC") if ts_valid else "N/A (Unparsed)"

            cleaned_rows.append(
                {
                    "_orig_idx": idx,
                    "timestamp": ts_display,
                    "timestamp_dt": ts_parsed,
                    "timestamp_valid": ts_valid,
                    "original_log": raw_msg,
                    "clean_message": clean_msg,
                    "source": str(rec.get("source") or source_name),
                    "level": str(rec.get("level") or "").upper(),
                    "host": str(rec.get("host") or rec.get("log_stream") or ""),
                    "metadata": rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {
                        k: v for k, v in rec.items() if k not in {"timestamp", "message", "source", "level", "host"}
                    },
                }
            )

        df = pd.DataFrame(cleaned_rows)
        if df.empty:
            return df

        # Sort records with valid timestamps chronologically while keeping unparsed rows stable at end
        df["_sort_ts"] = df["timestamp_dt"].fillna(pd.Timestamp.max.tz_localize("UTC"))
        df = df.sort_values(by=["_sort_ts", "_orig_idx"], kind="mergesort").reset_index(drop=True)
        df.drop(columns=["_sort_ts", "_orig_idx"], inplace=True)
        df.insert(0, "record_id", [f"REC-{i + 1:04d}" for i in range(len(df))])
        return df

    def extract_features(self, records_df: pd.DataFrame) -> pd.DataFrame:
        """Extract deterministic telemetry features from cleaned records."""
        if records_df.empty:
            return pd.DataFrame(columns=self.feature_columns)

        messages = records_df["clean_message"].astype(str).tolist()
        levels = records_df["level"].astype(str).tolist()
        timestamps = records_df["timestamp_dt"].tolist()
        valid_flags = records_df["timestamp_valid"].tolist()

        extracted_ips = [_IP_REGEX.findall(m) for m in messages]
        ip_counts: Dict[str, int] = {}
        for ips in extracted_ips:
            for ip in set(ips):
                ip_counts[ip] = ip_counts.get(ip, 0) + 1

        failed_auth_terms = (
            "failed password",
            "authentication failure",
            "invalid user",
            "accessdenied",
            "access denied",
            "unauthorized",
            "login failed",
            "bad password",
            "invalidclienttokenid",
        )
        privilege_terms = (
            "sudo",
            "root",
            "privilege",
            "iam:",
            "createuser",
            "attachrolepolicy",
            "putuserpolicy",
            "chmod 777",
            "escalat",
            "assumerole",
        )
        error_terms = (
            "error",
            "fatal",
            "panic",
            "critical",
            "exception",
            "segfault",
            "oom-killer",
            "out of memory",
            "traceback",
            "500",
        )
        network_probe_terms = (
            "port scan",
            "nmap",
            "syn flood",
            "connection refused",
            "dropped",
            "blocked",
            "brute",
            "401",
            "403",
            "ddos",
            "exfiltrat",
            "reverse shell",
            "curl http",
            "wget http",
        )

        # Precompute failed-auth flag per event for 60s rolling burst calculation
        failed_flags = [
            1 if any(term in msg.lower() for term in failed_auth_terms) else 0
            for msg in messages
        ]

        rows: List[Dict[str, float]] = []
        for idx, msg in enumerate(messages):
            low = msg.lower()
            length = max(len(msg), 1)
            digits = sum(ch.isdigit() for ch in msg)
            specials = sum(not ch.isalnum() and not ch.isspace() for ch in msg)
            ips = extracted_ips[idx]
            primary_ip_freq = max((ip_counts.get(ip, 1) for ip in ips), default=0)

            ts = timestamps[idx]
            is_valid_ts = bool(valid_flags[idx]) and not pd.isna(ts)
            hour_val = float(ts.hour) if is_valid_ts else -1.0

            if idx > 0 and is_valid_ts and bool(valid_flags[idx - 1]) and not pd.isna(timestamps[idx - 1]):
                delta = max(0.0, float((ts - timestamps[idx - 1]).total_seconds()))
                delta_clipped = min(delta, 3600.0)
            else:
                delta_clipped = 0.0

            # Rolling 60-second window counts
            burst_60 = 1
            failed_burst_60 = failed_flags[idx]
            if is_valid_ts:
                for back in range(idx - 1, -1, -1):
                    if not bool(valid_flags[back]) or pd.isna(timestamps[back]):
                        continue
                    diff = (ts - timestamps[back]).total_seconds()
                    if diff <= 60.0:
                        burst_60 += 1
                        failed_burst_60 += failed_flags[back]
                    else:
                        break

            lvl = levels[idx]
            if any(k in lvl for k in ("CRIT", "FATAL", "ERR")) or any(k in low for k in error_terms):
                sev_hint = 2.0
            elif any(k in lvl for k in ("WARN",)) or failed_flags[idx] == 1:
                sev_hint = 1.0
            else:
                sev_hint = 0.0

            row_features: Dict[str, float] = {
                "msg_length": float(len(msg)),
                "token_count": float(len(msg.split())),
                "digit_ratio": round(digits / length, 4),
                "special_char_ratio": round(specials / length, 4),
                "has_ip_address": 1.0 if ips else 0.0,
                "has_failed_auth_kw": float(failed_flags[idx]),
                "has_privilege_kw": 1.0 if any(t in low for t in privilege_terms) else 0.0,
                "has_error_kw": 1.0 if any(t in low for t in error_terms) else 0.0,
                "has_network_probe_kw": 1.0 if any(t in low for t in network_probe_terms) else 0.0,
                "hour_of_day": hour_val,
                "time_delta_sec": round(delta_clipped, 3),
                "burst_count_60s": float(burst_60),
                "failed_auth_burst_60s": float(failed_burst_60),
                "ip_frequency": float(primary_ip_freq),
                "severity_hint": sev_hint,
            }
            rows.append(row_features)

        feat_df = pd.DataFrame(rows)
        # Ensure strict consistent feature column ordering
        for col in self.feature_columns:
            if col not in feat_df.columns:
                feat_df[col] = 0.0
        return feat_df[self.feature_columns].fillna(0.0)

    def normalize_features(self, features_df: pd.DataFrame) -> np.ndarray:
        """Normalize features using a fitted Real Mode scaler or deterministic demo scaling."""
        if features_df.empty:
            return np.empty((0, len(self.feature_columns)), dtype=np.float32)

        matrix = features_df[self.feature_columns].to_numpy(dtype=np.float32)
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)

        if self.scaler is not None:
            return np.asarray(self.scaler.transform(matrix), dtype=np.float32)

        # Deterministic batch-independent reference scaling for Demo Mode
        reference_scales = np.array(
            [
                250.0,  # msg_length
                40.0,   # token_count
                1.0,    # digit_ratio
                1.0,    # special_char_ratio
                1.0,    # has_ip_address
                1.0,    # has_failed_auth_kw
                1.0,    # has_privilege_kw
                1.0,    # has_error_kw
                1.0,    # has_network_probe_kw
                24.0,   # hour_of_day
                3600.0, # time_delta_sec
                20.0,   # burst_count_60s
                10.0,   # failed_auth_burst_60s
                20.0,   # ip_frequency
                2.0,    # severity_hint
            ],
            dtype=np.float32,
        )
        if len(reference_scales) == matrix.shape[1]:
            return np.clip(matrix / reference_scales, -1.0, 5.0)

        # Fallback z-score for custom feature lengths without scaler
        col_std = np.where(matrix.std(axis=0) == 0, 1.0, matrix.std(axis=0))
        return (matrix - matrix.mean(axis=0)) / col_std

    def prepare_sequences(self, normalized_matrix: np.ndarray) -> np.ndarray:
        """Build sliding-window sequences of shape (N, sequence_length, num_features)."""
        n_samples, n_features = normalized_matrix.shape
        seq_len = self.sequence_length
        if n_samples == 0:
            return np.empty((0, seq_len, n_features), dtype=np.float32)

        sequences = np.zeros((n_samples, seq_len, n_features), dtype=np.float32)
        for idx in range(n_samples):
            start = max(0, idx - seq_len + 1)
            window = normalized_matrix[start : idx + 1]
            # Left-pad early events with zeros so sequence length is uniform
            sequences[idx, seq_len - len(window) :] = window
        return sequences

    def process(
        self,
        raw_records: List[Dict[str, Any]],
        source_name: str = "Unknown",
        pipeline_mode: str = "demo",
    ) -> ProcessedLogs:
        """Execute full shared pipeline: Cleaning -> Feature Extraction -> Normalization -> Sequences."""
        records_df = self.clean_records(raw_records, source_name=source_name)
        features_df = self.extract_features(records_df)
        normalized = self.normalize_features(features_df)
        sequences = self.prepare_sequences(normalized)

        valid_ts_count = int(records_df["timestamp_valid"].sum()) if not records_df.empty else 0
        total_count = len(records_df)
        stats = {
            "total_records": total_count,
            "valid_timestamps": valid_ts_count,
            "missing_or_invalid_timestamps": total_count - valid_ts_count,
            "feature_count": len(self.feature_columns),
            "sequence_length": self.sequence_length,
            "sequence_shape": list(sequences.shape),
            "source_name": source_name,
        }

        return ProcessedLogs(
            records_df=records_df,
            features_df=features_df,
            normalized_features=normalized,
            sequences=sequences,
            feature_names=list(self.feature_columns),
            sequence_length=self.sequence_length,
            source_name=source_name,
            pipeline_mode=pipeline_mode,
            stats=stats,
        )


def preprocess_logs(
    raw_records: List[Dict[str, Any]],
    source_name: str = "Manual Upload",
    pipeline_mode: str = "demo",
    sequence_length: int = DEFAULT_DEMO_SEQUENCE_LENGTH,
    feature_columns: Optional[List[str]] = None,
    scaler: Any = None,
    encoders: Any = None,
) -> ProcessedLogs:
    """Convenience function to run the unified preprocessing pipeline."""
    processor = LogPreprocessor(
        feature_columns=feature_columns,
        sequence_length=sequence_length,
        scaler=scaler,
        encoders=encoders,
    )
    return processor.process(
        raw_records=raw_records,
        source_name=source_name,
        pipeline_mode=pipeline_mode,
    )