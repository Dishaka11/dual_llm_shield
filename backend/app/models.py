import datetime

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text

from app.database import Base


class SecurityAuditLog(Base):
    __tablename__ = "security_audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    trace_id = Column(String(64), index=True, nullable=False)
    timestamp = Column(DateTime(timezone=True), default=lambda: datetime.datetime.now(datetime.timezone.utc), index=True)

    user_prompt = Column(Text, nullable=False)
    raw_prompt = Column(Text, nullable=True)
    sanitized_prompt = Column(Text, nullable=True)
    user_intent = Column(Text, nullable=True)
    untrusted_source_data = Column(Text, nullable=True)
    ai_response = Column(Text, nullable=True)

    layer2_score = Column(Float, default=0.0)
    layer3_similarity = Column(Float, default=1.0)
    threat_score = Column(Float, default=0.0)

    blocked_layer = Column(String(32), default="NONE", index=True)
    final_verdict = Column(String(64), default="UNKNOWN", index=True)
    verdict_status = Column(String(64), default="UNKNOWN")
    is_attack_flag = Column(Boolean, default=False, index=True)

    human_approval_required = Column(Boolean, default=False)
    human_approval_confirmed = Column(Boolean, default=False)
    command_match = Column(String(255), nullable=True)

    audit_file_path = Column(Text, nullable=True)
    source_endpoint = Column(String(64), default="chat")
    model_utilized = Column(String(128), default="llama3-8b-8192")
