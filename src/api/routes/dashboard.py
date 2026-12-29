"""
Dashboard API routes.

Provides endpoints for dashboard metrics, activity,
and system overview data.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Query, Request

from src.api.routes.tasks import task_history
from src.config import get_logger
from src.queue.task_history import PENDING_STATUSES, TrackedTask


logger = get_logger(__name__)
router = APIRouter()


def _get_system_metrics() -> dict[str, Any]:
    """Get system resource metrics."""
    try:
        import psutil

        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage("/")

        return {
            "cpu_usage": cpu_percent,
            "memory_usage": memory.percent,
            "disk_usage": disk.percent,
        }
    except ImportError:
        # psutil not installed - return zeros silently as this is optional
        return {
            "cpu_usage": 0,
            "memory_usage": 0,
            "disk_usage": 0,
        }
    except PermissionError as e:
        logger.warning(
            "system_metrics_permission_error",
            error=str(e),
            message="Insufficient permissions to read system metrics",
        )
        return {
            "cpu_usage": 0,
            "memory_usage": 0,
            "disk_usage": 0,
        }
    except Exception as e:
        logger.error(
            "system_metrics_error",
            error=str(e),
            error_type=type(e).__name__,
        )
        return {
            "cpu_usage": 0,
            "memory_usage": 0,
            "disk_usage": 0,
        }


def _get_processing_metrics(
    tasks: list[TrackedTask], now: datetime, *, queue_available: bool
) -> dict[str, Any]:
    """Summarize terminal tasks since midnight UTC using tracked outcomes."""
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    completed = [task for task in tasks if task.status == "completed" and task.activity_at >= midnight]
    failed = sum(task.status == "failed" and task.activity_at >= midnight for task in tasks)
    processed = len(completed) + failed
    return {
        "completed_tasks_today": len(completed) if queue_available else None,
        "failed_tasks_today": failed if queue_available else None,
        "documents_processed_today": (
            sum(task.queue == "document_processing" for task in completed) if queue_available else None
        ),
        "documents_processed_week": None,
        "documents_processed_month": None,
        "average_processing_time_ms": None,
        "success_rate": len(completed) / processed if processed else None,
        "error_rate": failed / processed if processed else None,
    }


def _get_queue_metrics(tasks: list[TrackedTask]) -> dict[str, Any]:
    """Count waiting and executing jobs from the same records as the task list."""
    from src.queue import is_redis_available

    available = is_redis_available()
    pending = sum(task.status in PENDING_STATUSES for task in tasks)
    return {
        "pending_tasks": pending if available else None,
        "active_tasks": sum(not task.ready for task in tasks) - pending if available else None,
        "worker_count": None,
        "mode": "asynchronous" if available else "synchronous",
    }


@router.get(
    "/dashboard/metrics",
    summary="Get dashboard metrics",
    description="Get aggregated metrics for the dashboard.",
)
def get_dashboard_metrics(
    http_request: Request,
) -> dict[str, Any]:
    """
    Get dashboard metrics.

    Args:
        http_request: HTTP request object.

    Returns:
        Dashboard metrics including system, processing, and queue stats.
    """
    request_id = getattr(http_request.state, "request_id", "")

    logger.info(
        "dashboard_metrics_request",
        request_id=request_id,
    )

    now = datetime.now(UTC)
    tasks = task_history(http_request)
    queue = _get_queue_metrics(tasks)

    return {
        "system": _get_system_metrics(),
        "processing": _get_processing_metrics(tasks, now, queue_available=queue["mode"] == "asynchronous"),
        "queue": queue,
        "timestamp": now.isoformat(),
    }


@router.get(
    "/dashboard/activity",
    summary="Get recent activity",
    description="Get recent processing activity.",
)
def get_recent_activity(
    http_request: Request,
    limit: int = Query(10, ge=1, le=100),
) -> list[dict[str, Any]]:
    """
    Get recent processing activity.

    Args:
        http_request: HTTP request object.
        limit: Maximum number of activities to return.

    Returns:
        List of recent activities.
    """
    request_id = getattr(http_request.state, "request_id", "")

    logger.info(
        "dashboard_activity_request",
        request_id=request_id,
        limit=limit,
    )

    descriptions = {
        "pending": "Document queued",
        "retrying": "Document waiting to retry",
        "completed": "Processing completed",
        "failed": "Processing failed",
        "cancelling": "Cancellation requested",
        "cancelled": "Processing cancelled",
    }
    return [
        {
            "id": task.task_id,
            "type": "error" if task.status == "failed" else "process",
            "description": descriptions.get(task.status, "Processing document"),
            "timestamp": task.activity_at,
            "status": task.status,
            "document_name": task.document_name,
        }
        for task in task_history(http_request)[:limit]
    ]


@router.get(
    "/dashboard/summary",
    summary="Get dashboard summary",
    description="Get overall system summary for dashboard.",
)
def get_dashboard_summary(
    http_request: Request,
) -> dict[str, Any]:
    """
    Get dashboard summary.

    Args:
        http_request: HTTP request object.

    Returns:
        Overall system summary.
    """
    request_id = getattr(http_request.state, "request_id", "")

    logger.info(
        "dashboard_summary_request",
        request_id=request_id,
    )

    from src.api.routes.health import _check_redis_health, _check_vlm_health

    now = datetime.now(UTC)
    services = {
        "api": "healthy",
        "database": "unknown",
        "queue": _check_redis_health()["status"],
        "vlm": _check_vlm_health()["status"],
    }

    return {
        "status": "operational" if services["queue"] == services["vlm"] == "healthy" else "degraded",
        "services": services,
        "metrics": {
            **_get_system_metrics(),
            **_get_processing_metrics(task_history(http_request), now, queue_available=services["queue"] == "healthy"),
        },
        "timestamp": now.isoformat(),
    }
