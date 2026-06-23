import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()


class Settings:
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_API_URL: str = "https://api.groq.com/openai/v1/chat/completions"
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./dev_shield.db")
    ML_SERVICE_URL: str = os.getenv("ML_SERVICE_URL", "http://127.0.0.1:8001/scan")
    AUDIT_LOG_DIR: str = os.getenv(
        "AUDIT_LOG_DIR",
        str((Path(__file__).resolve().parents[1] / "audit_logs").resolve()),
    )
    AUDIT_ENCRYPTION_KEY: str = os.getenv("AUDIT_ENCRYPTION_KEY", "")
    SHIELD_API_KEY: str = os.getenv("SHIELD_API_KEY", "")


settings = Settings()
