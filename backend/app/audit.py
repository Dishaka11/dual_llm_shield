import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.orm import Session

from app.config import settings
from app.crypto import decrypt_text, encrypt_text
from app.models import SecurityAuditLog


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def write_audit_json(event: dict) -> str:
    audit_dir = Path(settings.AUDIT_LOG_DIR)
    audit_dir.mkdir(parents=True, exist_ok=True)

    trace_id = event["trace_id"]
    timestamp = event["timestamp"]
    encrypted = settings.AUDIT_ENCRYPTION_KEY.strip() != ""
    suffix = ".json.enc" if encrypted else ".json"
    audit_path = audit_dir / f"{timestamp.replace(':', '').replace('-', '').replace('.', '')}_{trace_id}{suffix}"

    payload = json.dumps(event, ensure_ascii=False, indent=2)
    if encrypted:
        payload = encrypt_text(payload)

    with audit_path.open("w", encoding="utf-8") as handle:
        handle.write(payload)

    event["audit_encrypted"] = encrypted
    return str(audit_path)


def read_audit_json_file(path: str) -> dict:
    content = Path(path).read_text(encoding="utf-8")
    if path.endswith(".json.enc") or settings.AUDIT_ENCRYPTION_KEY.strip():
        content = decrypt_text(content)
    return json.loads(content)


def serialize_audit_log(record: SecurityAuditLog) -> dict:
    return {
        "id": record.id,
        "trace_id": record.trace_id,
        "timestamp": record.timestamp.isoformat() if record.timestamp else None,
        "user_prompt": record.user_prompt,
        "raw_prompt": record.raw_prompt,
        "sanitized_prompt": record.sanitized_prompt,
        "user_intent": record.user_intent,
        "untrusted_source_data": record.untrusted_source_data,
        "ai_response": record.ai_response,
        "layer2_score": record.layer2_score,
        "layer3_similarity": record.layer3_similarity,
        "threat_score": record.threat_score,
        "blocked_layer": record.blocked_layer,
        "final_verdict": record.final_verdict,
        "verdict_status": record.verdict_status,
        "is_attack_flag": record.is_attack_flag,
        "human_approval_required": record.human_approval_required,
        "human_approval_confirmed": record.human_approval_confirmed,
        "command_match": record.command_match,
        "audit_file_path": record.audit_file_path,
        "source_endpoint": record.source_endpoint,
        "model_utilized": record.model_utilized,
    }


def persist_audit_event(
    db: Session,
    *,
    trace_id: str | None,
    user_prompt: str,
    sanitized_prompt: str,
    user_intent: str,
    untrusted_source_data: str,
    verdict: str,
    ai_reply: str | None,
    threat_score: float,
    layer2_score: float,
    layer3_similarity: float,
    is_attack_flag: bool,
    blocked_layer: str,
    model_utilized: str,
    source_endpoint: str = "chat",
    human_approval_required: bool = False,
    human_approval_confirmed: bool = False,
    command_match: str | None = None,
    layer_timings: dict | None = None,
) -> str:
    resolved_trace_id = trace_id or uuid.uuid4().hex
    timestamp = _utc_now()
    timestamp_iso = timestamp.isoformat(timespec="microseconds")

    audit_event = {
        "trace_id": resolved_trace_id,
        "timestamp": timestamp_iso,
        "blocked_layer": blocked_layer,
        "verdict_status": verdict,
        "final_verdict": verdict,
        "is_attack_flag": is_attack_flag,
        "threat_score": threat_score,
        "layer2_score": layer2_score,
        "layer3_similarity": layer3_similarity,
        "semantic_similarity_score": layer3_similarity,
        "human_approval_required": human_approval_required,
        "human_approval_confirmed": human_approval_confirmed,
        "command_match": command_match,
        "model_utilized": model_utilized,
        "source_endpoint": source_endpoint,
        "user_prompt": user_prompt,
        "raw_prompt": user_prompt,
        "sanitized_prompt": sanitized_prompt,
        "user_intent": user_intent,
        "untrusted_source_data": untrusted_source_data,
        "ai_response": ai_reply,
        "layer_timings_ms": layer_timings or {},
    }

    audit_file_path = write_audit_json(audit_event)

    db_log = SecurityAuditLog(
        trace_id=resolved_trace_id,
        timestamp=timestamp,
        user_prompt=user_prompt,
        raw_prompt=user_prompt,
        sanitized_prompt=sanitized_prompt,
        user_intent=user_intent,
        untrusted_source_data=untrusted_source_data,
        ai_response=ai_reply,
        layer2_score=layer2_score,
        layer3_similarity=layer3_similarity,
        threat_score=threat_score,
        blocked_layer=blocked_layer,
        final_verdict=verdict,
        verdict_status=verdict,
        is_attack_flag=is_attack_flag,
        human_approval_required=human_approval_required,
        human_approval_confirmed=human_approval_confirmed,
        command_match=command_match,
        audit_file_path=audit_file_path,
        source_endpoint=source_endpoint,
        model_utilized=model_utilized,
    )

    db.add(db_log)
    db.commit()
    db.refresh(db_log)
    return audit_file_path


def list_audit_logs(
    db: Session,
    *,
    limit: int = 50,
    session_id: str | None = None,
    blocked_only: bool = False,
) -> list[SecurityAuditLog]:
    query = db.query(SecurityAuditLog).order_by(SecurityAuditLog.id.desc())

    if session_id:
        query = query.filter(SecurityAuditLog.trace_id == session_id)

    if blocked_only:
        query = query.filter(SecurityAuditLog.is_attack_flag.is_(True))

    return query.limit(limit).all()


def get_audit_log_by_trace_id(db: Session, trace_id: str) -> SecurityAuditLog | None:
    return (
        db.query(SecurityAuditLog)
        .filter(SecurityAuditLog.trace_id == trace_id)
        .order_by(SecurityAuditLog.id.desc())
        .first()
    )


def get_session_history(db: Session, session_id: str, limit: int = 4) -> list[SecurityAuditLog]:
    return (
        db.query(SecurityAuditLog)
        .filter(
            SecurityAuditLog.trace_id == session_id,
            SecurityAuditLog.verdict_status == "PASSED",
        )
        .order_by(SecurityAuditLog.id.desc())
        .limit(limit)
        .all()
    )
