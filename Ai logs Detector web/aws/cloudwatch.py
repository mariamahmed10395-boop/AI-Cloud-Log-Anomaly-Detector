"""AWS CloudWatch Logs connector using Boto3.

Security & Operational Guarantees:
- Never hardcodes AWS credentials.
- Supports IAM roles, environment variables, AWS shared config/credentials, and Streamlit secrets.
- Never exposes raw credentials or secret tokens in return values or UI messages.
- Uses read-only CloudWatch Logs and STS API calls.
- Never fabricates or simulates a successful AWS connection when no real connection exists.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

try:
    import boto3
    from botocore.config import Config as BotoConfig
    from botocore.exceptions import (
        BotoCoreError,
        ClientError,
        EndpointConnectionError,
        NoCredentialsError,
        PartialCredentialsError,
        ProfileNotFound,
    )

    BOTO3_AVAILABLE = True
except ImportError:  # pragma: no cover
    boto3 = None
    BotoConfig = None
    BotoCoreError = Exception
    ClientError = Exception
    EndpointConnectionError = Exception
    NoCredentialsError = Exception
    PartialCredentialsError = Exception
    ProfileNotFound = Exception
    BOTO3_AVAILABLE = False


@dataclass
class AWSConnectionStatus:
    """Result of an AWS connectivity verification check."""

    connected: bool
    region: str
    message: str
    credential_source: str = "None detected"
    account_masked: Optional[str] = None
    error_code: Optional[str] = None
    log_group_access: bool = False


@dataclass
class LogGroupInfo:
    """Metadata describing an AWS CloudWatch Log Group."""

    name: str
    stored_bytes: int = 0
    retention_days: Optional[int] = None
    creation_time: Optional[datetime] = None


@dataclass
class CloudWatchFetchResult:
    """Structured result returned when retrieving events from CloudWatch Logs."""

    success: bool
    records: List[Dict[str, Any]] = field(default_factory=list)
    message: str = ""
    error_code: Optional[str] = None
    searched_streams: int = 0


def _read_streamlit_aws_secrets() -> Optional[Dict[str, str]]:
    """Safely inspect Streamlit secrets for optional AWS credentials without exposing values."""
    try:
        import streamlit as st

        secrets = st.secrets
        # Support either [aws] section or top-level keys
        if "aws" in secrets:
            aws_sec = secrets["aws"]
            key_id = aws_sec.get("aws_access_key_id") or aws_sec.get("AWS_ACCESS_KEY_ID")
            secret = aws_sec.get("aws_secret_access_key") or aws_sec.get("AWS_SECRET_ACCESS_KEY")
            token = aws_sec.get("aws_session_token") or aws_sec.get("AWS_SESSION_TOKEN")
            region = aws_sec.get("region_name") or aws_sec.get("AWS_DEFAULT_REGION")
            if key_id and secret:
                return {
                    "aws_access_key_id": str(key_id),
                    "aws_secret_access_key": str(secret),
                    "aws_session_token": str(token) if token else "",
                    "region_name": str(region) if region else "",
                }

        key_id = secrets.get("AWS_ACCESS_KEY_ID")
        secret = secrets.get("AWS_SECRET_ACCESS_KEY")
        token = secrets.get("AWS_SESSION_TOKEN")
        if key_id and secret:
            return {
                "aws_access_key_id": str(key_id),
                "aws_secret_access_key": str(secret),
                "aws_session_token": str(token) if token else "",
                "region_name": str(secrets.get("AWS_DEFAULT_REGION", "")),
            }
    except Exception:
        # Secrets file may not exist or Streamlit runtime may not be active
        return None
    return None


def detect_credential_sources() -> Dict[str, Any]:
    """Identify which credential configuration mechanisms are present (without reading secrets)."""
    has_env = bool(os.getenv("AWS_ACCESS_KEY_ID") and os.getenv("AWS_SECRET_ACCESS_KEY"))
    has_profile = bool(os.getenv("AWS_PROFILE") or os.path.exists(os.path.expanduser("~/.aws/credentials")))
    has_web_identity = bool(os.getenv("AWS_WEB_IDENTITY_TOKEN_FILE"))
    has_ecs_container = bool(os.getenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI"))
    has_st_secrets = _read_streamlit_aws_secrets() is not None

    active_sources: List[str] = []
    if has_env:
        active_sources.append("Environment Variables")
    if has_st_secrets:
        active_sources.append("Streamlit Secrets")
    if has_web_identity or has_ecs_container:
        active_sources.append("IAM Role (Container/OIDC)")
    if has_profile:
        active_sources.append("AWS Shared Credentials/Profile")

    return {
        "has_env": has_env,
        "has_streamlit_secrets": has_st_secrets,
        "has_profile": has_profile,
        "has_iam_metadata_hints": has_web_identity or has_ecs_container,
        "summary": ", ".join(active_sources) if active_sources else "IAM Instance Role / Default Chain",
    }


def _build_session(region_name: str) -> Tuple[Any, str]:
    """Build a boto3 Session using environment/IAM role first, then Streamlit secrets."""
    if not BOTO3_AVAILABLE:
        raise ImportError("boto3 is not installed. Run `pip install boto3` to enable AWS CloudWatch integration.")

    # Prefer standard AWS credential chain (env vars, IAM role, AWS profile)
    if os.getenv("AWS_ACCESS_KEY_ID") and os.getenv("AWS_SECRET_ACCESS_KEY"):
        session = boto3.Session(region_name=region_name)
        return session, "Environment Variables"

    st_creds = _read_streamlit_aws_secrets()
    if st_creds:
        kwargs: Dict[str, Any] = {
            "aws_access_key_id": st_creds["aws_access_key_id"],
            "aws_secret_access_key": st_creds["aws_secret_access_key"],
            "region_name": region_name or st_creds.get("region_name") or "us-east-1",
        }
        if st_creds.get("aws_session_token"):
            kwargs["aws_session_token"] = st_creds["aws_session_token"]
        return boto3.Session(**kwargs), "Streamlit Secrets"

    session = boto3.Session(region_name=region_name)
    source = "AWS Profile / IAM Role"
    if os.getenv("AWS_PROFILE"):
        source = f"AWS Profile ({os.getenv('AWS_PROFILE')})"
    return session, source


def _boto_client_config() -> Any:
    """Create conservative timeouts and retries for responsive UI behavior."""
    return BotoConfig(
        connect_timeout=5,
        read_timeout=10,
        retries={"max_attempts": 2, "mode": "standard"},
    )


def create_cloudwatch_client(region_name: str) -> Any:
    """Create a Boto3 CloudWatch Logs client for the requested AWS region."""
    session, _ = _build_session(region_name)
    return session.client("logs", region_name=region_name, config=_boto_client_config())


def _mask_account_id(account_id: str) -> str:
    """Mask an AWS Account ID so only the last 4 digits are shown."""
    if not account_id or len(account_id) < 4:
        return "****"
    return f"********{account_id[-4:]}"


def _format_aws_error(exc: Exception, context: str) -> Tuple[str, str]:
    """Translate AWS exceptions into safe, actionable user messages without leaking secrets."""
    if isinstance(exc, ImportError):
        return str(exc), "Boto3NotInstalled"
    if isinstance(exc, (NoCredentialsError, PartialCredentialsError)):
        return (
            "AWS credentials are not configured or incomplete. Configure an IAM role, "
            "set AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY environment variables, or add "
            "credentials to .streamlit/secrets.toml.",
            "NoCredentialsError",
        )
    if isinstance(exc, ProfileNotFound):
        return (
            "Configured AWS profile was not found. Check AWS_PROFILE or ~/.aws/credentials.",
            "ProfileNotFound",
        )
    if isinstance(exc, EndpointConnectionError):
        return (
            f"Unable to reach AWS endpoint during {context}. Verify internet connectivity and region.",
            "EndpointConnectionError",
        )
    if isinstance(exc, ClientError):
        err = exc.response.get("Error", {})
        code = err.get("Code", "ClientError")
        if code in {"AccessDeniedException", "UnauthorizedOperation", "AccessDenied"}:
            return (
                f"Access denied during {context} ({code}). Ensure the IAM principal has read-only "
                "permissions: logs:DescribeLogGroups and logs:FilterLogEvents.",
                code,
            )
        if code in {"InvalidClientTokenId", "UnrecognizedClientException", "SignatureDoesNotMatch", "ExpiredToken", "ExpiredTokenException"}:
            return (
                f"AWS authentication failed ({code}). Verify that your access keys or session token are valid and not expired.",
                code,
            )
        if code == "ResourceNotFoundException":
            return (
                "The selected CloudWatch Log Group does not exist in this region.",
                code,
            )
        if code == "ThrottlingException":
            return (
                "AWS CloudWatch Logs API rate limit reached. Wait a moment and retry.",
                code,
            )
        return (f"AWS service error during {context}: {code}.", code)
    if isinstance(exc, BotoCoreError):
        return (f"AWS client error during {context}: {type(exc).__name__}.", type(exc).__name__)
    return (f"Unexpected error during {context}: {type(exc).__name__}.", type(exc).__name__)


def check_aws_connectivity(region_name: str) -> AWSConnectionStatus:
    """Verify real AWS authentication and CloudWatch Logs read access.

    Calls STS `get_caller_identity` and `logs:DescribeLogGroups(limit=1)` so
    both identity and CloudWatch Logs permissions are validated.
    """
    if not BOTO3_AVAILABLE:
        return AWSConnectionStatus(
            connected=False,
            region=region_name,
            message="Boto3 is not installed. Install `boto3` to connect to AWS CloudWatch.",
            error_code="Boto3NotInstalled",
        )

    try:
        session, cred_source = _build_session(region_name)
        cfg = _boto_client_config()
        sts_client = session.client("sts", region_name=region_name, config=cfg)
        identity = sts_client.get_caller_identity()
        account_masked = _mask_account_id(identity.get("Account", ""))

        logs_client = session.client("logs", region_name=region_name, config=cfg)
        logs_client.describe_log_groups(limit=1)

        return AWSConnectionStatus(
            connected=True,
            region=region_name,
            message=f"Connected to AWS CloudWatch Logs ({region_name}).",
            credential_source=cred_source,
            account_masked=account_masked,
            log_group_access=True,
        )
    except Exception as exc:
        msg, code = _format_aws_error(exc, "AWS connectivity check")
        return AWSConnectionStatus(
            connected=False,
            region=region_name,
            message=msg,
            credential_source=detect_credential_sources()["summary"],
            error_code=code,
            log_group_access=False,
        )


def list_log_groups(
    region_name: str,
    prefix: Optional[str] = None,
    max_groups: int = 100,
) -> Tuple[bool, List[LogGroupInfo], str]:
    """List available CloudWatch Log Groups in the selected region.

    Returns:
        Tuple of (success, list of LogGroupInfo, status_message).
    """
    try:
        client = create_cloudwatch_client(region_name)
        paginator = client.get_paginator("describe_log_groups")
        paginate_kwargs: Dict[str, Any] = {"PaginationConfig": {"MaxItems": max_groups, "PageSize": 50}}
        if prefix and prefix.strip():
            paginate_kwargs["logGroupNamePrefix"] = prefix.strip()

        groups: List[LogGroupInfo] = []
        for page in paginator.paginate(**paginate_kwargs):
            for item in page.get("logGroups", []):
                ctime_ms = item.get("creationTime")
                ctime = (
                    datetime.fromtimestamp(ctime_ms / 1000.0, tz=timezone.utc)
                    if ctime_ms
                    else None
                )
                groups.append(
                    LogGroupInfo(
                        name=item.get("logGroupName", ""),
                        stored_bytes=int(item.get("storedBytes", 0) or 0),
                        retention_days=item.get("retentionInDays"),
                        creation_time=ctime,
                    )
                )

        if not groups:
            return True, [], f"No CloudWatch Log Groups found in {region_name}."
        return True, groups, f"Found {len(groups)} log group(s) in {region_name}."
    except Exception as exc:
        msg, _ = _format_aws_error(exc, "listing CloudWatch Log Groups")
        return False, [], msg


def fetch_log_events(
    region_name: str,
    log_group_name: str,
    start_time: datetime,
    end_time: datetime,
    filter_pattern: str = "",
    limit: int = 500,
) -> CloudWatchFetchResult:
    """Retrieve and structure CloudWatch log events filtered by time range.

    Args:
        region_name: AWS region identifier (e.g., 'us-east-1').
        log_group_name: Exact CloudWatch Log Group name.
        start_time: Inclusive UTC start datetime.
        end_time: Inclusive UTC end datetime.
        filter_pattern: Optional CloudWatch Logs filter pattern.
        limit: Maximum number of events to retrieve.
    """
    if not log_group_name:
        return CloudWatchFetchResult(success=False, message="No CloudWatch Log Group selected.", error_code="ValidationError")

    start_utc = start_time.astimezone(timezone.utc) if start_time.tzinfo else start_time.replace(tzinfo=timezone.utc)
    end_utc = end_time.astimezone(timezone.utc) if end_time.tzinfo else end_time.replace(tzinfo=timezone.utc)

    if end_utc <= start_utc:
        return CloudWatchFetchResult(
            success=False,
            message="End time must be after start time.",
            error_code="InvalidTimeRange",
        )

    start_ms = int(start_utc.timestamp() * 1000)
    end_ms = int(end_utc.timestamp() * 1000)

    try:
        client = create_cloudwatch_client(region_name)
        records: List[Dict[str, Any]] = []
        next_token: Optional[str] = None
        searched_streams = 0

        while len(records) < limit:
            page_limit = min(100, limit - len(records))
            params: Dict[str, Any] = {
                "logGroupName": log_group_name,
                "startTime": start_ms,
                "endTime": end_ms,
                "limit": page_limit,
            }
            if filter_pattern and filter_pattern.strip():
                params["filterPattern"] = filter_pattern.strip()
            if next_token:
                params["nextToken"] = next_token

            response = client.filter_log_events(**params)
            searched_streams += len(response.get("searchedLogStreams", []))

            for event in response.get("events", []):
                ts_ms = event.get("timestamp")
                ts_iso = (
                    datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat()
                    if ts_ms is not None
                    else ""
                )
                ing_ms = event.get("ingestionTime")
                ing_iso = (
                    datetime.fromtimestamp(ing_ms / 1000.0, tz=timezone.utc).isoformat()
                    if ing_ms is not None
                    else None
                )
                records.append(
                    {
                        "timestamp": ts_iso,
                        "message": str(event.get("message", "")).rstrip("\r\n"),
                        "source": "AWS CloudWatch",
                        "log_group": log_group_name,
                        "log_stream": event.get("logStreamName", ""),
                        "event_id": event.get("eventId", ""),
                        "ingestion_time": ing_iso,
                        "region": region_name,
                    }
                )
                if len(records) >= limit:
                    break

            next_token = response.get("nextToken")
            if not next_token:
                break

        if not records:
            return CloudWatchFetchResult(
                success=True,
                records=[],
                message=(
                    f"Log group '{log_group_name}' returned 0 events between "
                    f"{start_utc.strftime('%Y-%m-%d %H:%M UTC')} and {end_utc.strftime('%Y-%m-%d %H:%M UTC')}."
                ),
                searched_streams=searched_streams,
            )

        return CloudWatchFetchResult(
            success=True,
            records=records,
            message=f"Retrieved {len(records)} log event(s) from '{log_group_name}'.",
            searched_streams=searched_streams,
        )
    except Exception as exc:
        msg, code = _format_aws_error(exc, f"fetching logs from '{log_group_name}'")
        return CloudWatchFetchResult(success=False, records=[], message=msg, error_code=code)
