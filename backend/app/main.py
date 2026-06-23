from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.auth import require_gateway_auth
from app.database import initialize_database
from app.routes import audit_router, chat_router, health_router, metrics_router, shield_router

initialize_database()

app = FastAPI(title="Arbiter Dual-LLM Security Gateway Pro")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

protected = [Depends(require_gateway_auth)]

app.include_router(health_router)
app.include_router(chat_router, dependencies=protected)
app.include_router(shield_router, dependencies=protected)
app.include_router(audit_router, dependencies=protected)
app.include_router(metrics_router, dependencies=protected)
