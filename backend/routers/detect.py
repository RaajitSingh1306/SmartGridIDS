"""Single-record and batch intrusion detection endpoints."""
from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from backend.auth import require_api_key
from backend.schemas import GridRecord, DetectionResult, BatchDetectionResult
from backend import db

router = APIRouter(prefix="/detect", tags=["detection"], dependencies=[Depends(require_api_key)])


def _get_detector(request: Request):
    """Return the active trained detector from app state or raise HTTP 503."""
    detector = request.app.state.detector
    if not detector.is_trained:
        raise HTTPException(503, "Model not trained. POST /train first.")
    return detector


@router.post("", response_model=DetectionResult)
async def detect_one(record: GridRecord, request: Request):
    """Score a single telemetry record and persist an alert if flagged."""
    detector = _get_detector(request)
    result = await run_in_threadpool(detector.predict_one, record.model_dump())
    if result["is_anomaly"]:
        await db.insert_alert(result, record.model_dump())
    return result


MAX_BATCH_SIZE = 5000


@router.post("/batch", response_model=BatchDetectionResult)
async def detect_batch(records: list[GridRecord], request: Request):
    """Score up to MAX_BATCH_SIZE records and persist flagged alerts in one transaction."""
    if not records:
        raise HTTPException(400, "Empty batch.")
    if len(records) > MAX_BATCH_SIZE:
        raise HTTPException(413, f"Batch size {len(records)} exceeds limit of {MAX_BATCH_SIZE}.")
    detector = _get_detector(request)
    raw_records = [record.model_dump() for record in records]
    results = await run_in_threadpool(detector.predict_batch, raw_records)
    # Persist anomalies in a single SQLite transaction
    anomaly_items = [(res, rec) for res, rec in zip(results, raw_records) if res["is_anomaly"]]
    if anomaly_items:
        await db.insert_alerts_batch(anomaly_items)
    anomalies = len(anomaly_items)
    return BatchDetectionResult(
        total=len(results),
        anomalies=anomalies,
        anomaly_rate=round(anomalies / len(results), 4),
        results=results,
    )
