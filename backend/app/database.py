from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import settings

engine = create_engine(
    settings.DATABASE_URL,
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def initialize_database() -> None:
    from app.models import SecurityAuditLog  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _migrate_legacy_audit_columns()


def _migrate_legacy_audit_columns() -> None:
    required_columns = {
        "trace_id": "ALTER TABLE security_audit_logs ADD COLUMN trace_id VARCHAR(64)",
        "user_intent": "ALTER TABLE security_audit_logs ADD COLUMN user_intent TEXT",
        "untrusted_source_data": "ALTER TABLE security_audit_logs ADD COLUMN untrusted_source_data TEXT",
        "blocked_layer": "ALTER TABLE security_audit_logs ADD COLUMN blocked_layer VARCHAR(32) DEFAULT 'NONE'",
        "human_approval_required": "ALTER TABLE security_audit_logs ADD COLUMN human_approval_required BOOLEAN DEFAULT 0",
        "human_approval_confirmed": "ALTER TABLE security_audit_logs ADD COLUMN human_approval_confirmed BOOLEAN DEFAULT 0",
        "command_match": "ALTER TABLE security_audit_logs ADD COLUMN command_match VARCHAR(255)",
        "audit_file_path": "ALTER TABLE security_audit_logs ADD COLUMN audit_file_path TEXT",
        "source_endpoint": "ALTER TABLE security_audit_logs ADD COLUMN source_endpoint VARCHAR(64) DEFAULT 'chat'",
        "raw_prompt": "ALTER TABLE security_audit_logs ADD COLUMN raw_prompt TEXT",
        "sanitized_prompt": "ALTER TABLE security_audit_logs ADD COLUMN sanitized_prompt TEXT",
        "layer2_score": "ALTER TABLE security_audit_logs ADD COLUMN layer2_score FLOAT DEFAULT 0.0",
        "layer3_similarity": "ALTER TABLE security_audit_logs ADD COLUMN layer3_similarity FLOAT DEFAULT 1.0",
        "final_verdict": "ALTER TABLE security_audit_logs ADD COLUMN final_verdict TEXT DEFAULT 'UNKNOWN'",
    }

    with engine.begin() as connection:
        columns = {
            row[1] for row in connection.execute(text("PRAGMA table_info(security_audit_logs)")).fetchall()
        }

        if not columns:
            return

        for column_name, ddl in required_columns.items():
            if column_name not in columns:
                connection.execute(text(ddl))

        connection.execute(
            text(
                """
                UPDATE security_audit_logs
                SET trace_id = printf('%08x%08x', id, id)
                WHERE trace_id IS NULL OR trace_id = ''
                """
            )
        )
