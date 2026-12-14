from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from backend.auth import require_api_key
from backend.schemas import GridRecord, DetectionResult, BatchDetectionResult
from backend import db

router = APIRouter(prefix="/detect", tags=["detection"], dependencies=[Depends(require_api_key)])


def _get_detector(request: Request):
    det = request.app.state.detector
    if not det.is_trained:
        raise HTTPException(503, "Model not trained. POST /train first.")
    return det


@router.post("", response_model=DetectionResult)
async def detect_one(record: GridRecord, request: Request):
    det = _get_detector(request)
    result = await run_in_threadpool(det.predict_one, record.model_dump())
    if result["is_anomaly"]:
        await db.insert_alert(result, record.model_dump())
    return result


MAX_BATCH_SIZE = 5000


@router.post("/batch", response_model=BatchDetectionResult)
async def detect_batch(records: list[GridRecord], request: Request):
    if not records:
        raise HTTPException(400, "Empty batch.")
    if len(records) > MAX_BATCH_SIZE:
        raise HTTPException(413, f"Batch size {len(records)} exceeds limit of {MAX_BATCH_SIZE}.")
    det = _get_detector(request)
    raw = [r.model_dump() for r in records]
    results = await run_in_threadpool(det.predict_batch, raw)
    # Persist anomalies in a single SQLite transaction
    anom_items = [(res, rec) for res, rec in zip(results, raw) if res["is_anomaly"]]
    if anom_items:
        await db.insert_alerts_batch(anom_items)
    anomalies = len(anom_items)
    return BatchDetectionResult(
        total=len(results),
        anomalies=anomalies,
        anomaly_rate=round(anomalies / len(results), 4),
        results=results,
    )
