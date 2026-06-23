from fastapi import APIRouter

from app.config import settings

router = APIRouter(tags=["health"])


@router.get("/api/health")
async def gateway_health():
    return {
        "status": "online",
        "service": "dual-llm-shield-gateway",
        "layers": ["sanitization", "threat-monitor", "semantic-gate", "sandbox-audit"],
        "ml_service_url": settings.ML_SERVICE_URL,
    }
