"""
Queue management API routes.

Provides endpoints for queue statistics,
worker status, and queue management.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from src.api.middleware import require_permission
from src.api.routes.tasks import task_history
from src.config import get_logger
from src.queue.task_history import PENDING_STATUSES
from src.security.rbac import Permission


logger = get_logger(__name__)
router = APIRouter()


@router.get(
    "/queue/stats",
    summary="Get queue statistics",
    description="Get statistics for all task queues.",
)
def get_queue_stats(http_request: Request) -> list[dict[str, Any]]:
    """Report queued and running jobs even when a worker cannot answer inspection."""
    from src.queue.celery_app import celery_app

    queues = {
        name: {"name": name, "pending": 0, "active": 0, "completed": 0, "failed": 0}
        for name in celery_app.conf.task_queues
    }
    for task in task_history(http_request):
        if task.queue not in queues or task.status == "cancelled":
            continue
        if task.status in PENDING_STATUSES:
            counter = "pending"
        else:
            counter = task.status if task.ready else "active"
        queues[task.queue][counter] += 1
    return list(queues.values())


@router.get(
    "/queue/workers",
    summary="Get worker status",
    description="Get status of all Celery workers.",
)
def get_workers(
    http_request: Request,
) -> list[dict[str, Any]]:
    """
    Get status of all Celery workers.

    Args:
        http_request: HTTP request object.

    Returns:
        List of worker status objects.
    """
    request_id = getattr(http_request.state, "request_id", "")

    logger.info(
        "queue_workers_request",
        request_id=request_id,
    )

    # Quick Redis availability check (avoids 5+ second timeout)
    from src.queue import is_redis_available

    if not is_redis_available():
        logger.debug(
            "queue_workers_redis_unavailable",
            request_id=request_id,
        )
        return []

    try:
        from src.queue.worker import WorkerManager

        manager = WorkerManager()
        status = manager.get_worker_status()

        workers = status.get("workers", [])

        # Format workers for frontend
        result = []
        for worker in workers:
            result.append(
                {
                    "id": worker.get("id", "unknown"),
                    "name": worker.get("name", "unknown"),
                    "status": worker.get("status", "unknown"),
                    "active_tasks": worker.get("active_tasks", 0),
                    "processed": worker.get("processed", 0),
                    "last_heartbeat": worker.get("last_heartbeat"),
                }
            )

        return result

    except Exception as e:
        logger.warning(
            "queue_workers_error",
            request_id=request_id,
            error=str(e),
        )
        return []


@router.post(
    "/queue/{queue_name}/purge",
    summary="Purge queue",
    description="Purge all messages from a queue.",
)
async def purge_queue(
    queue_name: str,
    http_request: Request,
    # P0 fix: purging a Celery queue kills every in-flight extraction.
    # Locking this behind ``system:admin`` keeps a viewer JWT from
    # DOS-ing the worker pool with a single POST.
    _: None = Depends(require_permission(Permission.SYSTEM_ADMIN)),
) -> dict[str, Any]:
    """
    Purge all messages from a queue.

    Args:
        queue_name: Name of queue to purge.
        http_request: HTTP request object.

    Returns:
        Purge result.
    """
    request_id = getattr(http_request.state, "request_id", "")

    logger.info(
        "queue_purge_request",
        request_id=request_id,
        queue_name=queue_name,
    )

    # Quick Redis availability check (avoids 5+ second timeout)
    from src.queue import is_redis_available

    if not is_redis_available():
        raise HTTPException(
            status_code=503,
            detail="Redis is not available. Cannot purge queue.",
        )

    try:
        from src.queue.worker import WorkerManager

        manager = WorkerManager()
        result = manager.purge_queue(queue_name)

        if result.get("status") == "error":
            raise HTTPException(
                status_code=400,
                detail=result.get("error", "Unknown error"),
            )

        return {"purged": result.get("purged", 0)}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "queue_purge_error",
            request_id=request_id,
            error=str(e),
        )
        raise HTTPException(
            status_code=500,
            detail=f"Failed to purge queue: {e!s}",
        )
