from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.audit import get_audit_log_by_trace_id, list_audit_logs, read_audit_json_file, serialize_audit_log
from app.database import get_db

router = APIRouter(prefix="/api/audit", tags=["audit"])


@router.get("/logs")
async def get_audit_logs(
    limit: int = Query(default=50, ge=1, le=200),
    session_id: str | None = Query(default=None),
    blocked_only: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    records = list_audit_logs(
        db,
        limit=limit,
        session_id=session_id,
        blocked_only=blocked_only,
    )
    return {
        "count": len(records),
        "logs": [serialize_audit_log(record) for record in records],
    }


@router.get("/logs/{trace_id}")
async def get_audit_log(trace_id: str, db: Session = Depends(get_db)):
    record = get_audit_log_by_trace_id(db, trace_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Audit record not found for the provided trace ID.")

    payload = serialize_audit_log(record)
    if record.audit_file_path:
        try:
            payload["audit_payload"] = read_audit_json_file(record.audit_file_path)
        except Exception:
            payload["audit_payload"] = None

    return payload
