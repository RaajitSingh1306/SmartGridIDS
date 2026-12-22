"""Alert log query and management endpoints."""
from fastapi import APIRouter, Depends, Query
from backend.auth import require_api_key
from backend import db

router = APIRouter(prefix="/alerts", tags=["alerts"], dependencies=[Depends(require_api_key)])


@router.get("")
async def list_alerts(
    limit: int = Query(50, ge=1, le=500),
    severity: str | None = Query(None, description="Filter: LOW|MEDIUM|HIGH|CRITICAL"),
):
    """Return recent persisted anomaly alerts, optionally filtered by severity."""
    return await db.get_alerts(limit=limit, severity=severity)


@router.get("/count")
async def alert_count():
    """Return total number of stored anomaly alerts."""
    return {"count": await db.count_alerts()}


@router.delete("/clear")
@router.post("/clear")
async def clear_all():
    """Delete all alerts from the SQLite audit log."""
    deleted = await db.clear_alerts()
    return {"deleted": deleted}
