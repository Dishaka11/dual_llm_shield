from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.firewall import run_shield_validation_pipeline
from app.schemas import PromptRequest

router = APIRouter(prefix="/api/v1/shield", tags=["shield"])


@router.post("/validate")
async def validate_shield(request: PromptRequest, db: Session = Depends(get_db)):
    return await run_shield_validation_pipeline(request, db)
