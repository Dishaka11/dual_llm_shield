from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.firewall import run_secure_chat_pipeline
from app.schemas import ChatPayload

router = APIRouter(tags=["chat"])


@router.post("/api/chat")
async def secure_chat_gateway(payload: ChatPayload, db: Session = Depends(get_db)):
    return await run_secure_chat_pipeline(payload, db)
