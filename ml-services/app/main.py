from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.guardian import PromptGuardian

app = FastAPI(title="ML Prompt Security Shield Service")

guardian = PromptGuardian()


class ScanRequest(BaseModel):
    prompt: str = ""
    user_intent: str = ""
    untrusted_source_data: str = ""


@app.post("/scan")
async def check_prompt(payload: ScanRequest):
    try:
        metrics = guardian.scan_prompt(
            payload.prompt,
            user_intent=payload.user_intent,
            untrusted_source_data=payload.untrusted_source_data,
        )
        return metrics
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def service_health():
    return {
        "status": "online",
        "service": "ml-threat-monitor",
        "backend_mode": guardian.backend_mode,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8001)
