from fastapi import APIRouter
from pathlib import Path
import json

router = APIRouter(prefix="/api/metrics", tags=["metrics"])

REPORTS_DIR = Path(__file__).resolve().parents[2].parent / "reports"


def _load_report(name: str) -> dict:
    path = REPORTS_DIR / name
    if not path.exists():
        return {"available": False, "message": f"{name} not generated yet"}
    with path.open("r", encoding="utf-8") as handle:
        return {"available": True, "data": json.load(handle)}


@router.get("/evaluation")
async def get_evaluation_report():
    return _load_report("evaluation.json")


@router.get("/benchmark")
async def get_benchmark_report():
    return _load_report("benchmark_layer2.json")


@router.get("/training")
async def get_training_report():
    return _load_report("training_metrics.json")
