"""Track document submissions and read their status without contacting workers."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from celery import Task
from celery.result import AsyncResult
from redis.exceptions import RedisError

from src.config import get_logger, get_settings
from src.queue.celery_app import celery_app


logger = get_logger(__name__)
HISTORY_SECONDS = 24 * 60 * 60
PENDING_STATUSES = {"pending", "retrying"}
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}
_PREFIX = "document-task-history:"
_PRIORITIES = {"high": 0, "normal": 3, "low": 9}
_CANCELLATION_STATUSES = {"cancelling", "cancelled"}


@dataclass(frozen=True)
class TrackedTask:
    task_id: str
    status: str
    activity_at: str
    submitted_at: str | None = None
    document_name: str | None = None
    progress: dict[str, Any] | None = None
    queue: str = "document_processing"
    processing_id: str | None = None
    error: str | None = None

    @property
    def ready(self) -> bool:
        return self.status in TERMINAL_STATUSES


def _index_key(tenant_id: str | None, user_id: str | None) -> str:
    return _PREFIX + "index:" + json.dumps([tenant_id, user_id])


def submit_document_task(
    task: Task,
    *,
    tenant_id: str | None,
    user_id: str | None,
    document_name: str,
    managed_upload: bool = False,
    **kwargs: Any,
) -> AsyncResult:
    """Register a task before publication so queued work is immediately visible."""
    task_id = str(uuid4())
    now = datetime.now(UTC)
    index = _index_key(tenant_id, user_id)
    details_key = _PREFIX + task_id
    redis = celery_app.backend.client
    with redis.pipeline() as transaction:
        transaction.set(
            details_key,
            json.dumps({
                "document_name": document_name,
                "submitted_at": now.isoformat(),
                "queue": task.queue,
                    "tenant_id": tenant_id,
                    "user_id": user_id,
            }),
            ex=HISTORY_SECONDS,
        )
        transaction.zadd(index, {task_id: now.timestamp()})
        transaction.zremrangebyscore(index, "-inf", now.timestamp() - HISTORY_SECONDS)
        transaction.expire(index, HISTORY_SECONDS)
        transaction.execute()

    try:
        return task.apply_async(
            kwargs=kwargs,
            task_id=task_id,
            priority=_PRIORITIES[kwargs.get("priority", "normal")],
            headers={"document_job": {
                "tenant_id": tenant_id, "user_id": user_id, "document_name": document_name,
                "managed_upload": managed_upload,
            }},
        )
    except Exception:
        try:
            with redis.pipeline() as transaction:
                transaction.delete(details_key)
                transaction.zrem(index, task_id)
                transaction.execute()
        except Exception:
            logger.warning("task_history_rollback_failed", task_id=task_id)
        raise


def _status(state: str, result: Any) -> str:
    if state == "SUCCESS":
        # Document tasks may return an application-level failure successfully to Celery.
        outcome = result.get("status") if isinstance(result, dict) else None
        return outcome if outcome in TERMINAL_STATUSES else "completed"
    return {"FAILURE": "failed", "REVOKED": "cancelled", "RETRY": "retrying", "PROGRESS": "processing"}.get(
        state, state.lower()
    )


def _snapshot(status: str) -> dict[str, str]:
    now = datetime.now(UTC).isoformat()
    snapshot = {"status": status, "updated_at": now}
    if status in TERMINAL_STATUSES:
        snapshot["date_done"] = now
    return snapshot


def task_cancellation_requested(task_id: str) -> bool:
    try:
        data = celery_app.backend.client.get(_PREFIX + "done:" + task_id)
    except RedisError:
        return False
    return bool(data and json.loads(data)["status"] in _CANCELLATION_STATUSES)


def request_task_cancellation(task_id: str) -> dict[str, Any] | None:
    """Persist a cancellation without relying on an idle worker's control channel."""
    backend = celery_app.backend
    details_key = _PREFIX + task_id
    history_key = _PREFIX + "done:" + task_id
    result_key = backend.get_key_for_task(task_id)

    def cancel(transaction):
        if not transaction.exists(details_key):
            return None
        saved, result = transaction.mget([history_key, result_key])
        current = json.loads(saved)["status"] if saved else "pending"
        if result and current not in _CANCELLATION_STATUSES:
            info = backend.decode(result)
            live = _status(info["status"], info.get("result"))
            if live in TERMINAL_STATUSES or not saved:
                current = live

        if current in _CANCELLATION_STATUSES:
            return {"cancelled": current == "cancelled", "status": current}
        if current in TERMINAL_STATUSES or current == "exporting":
            return {"cancelled": False, "status": current, "reason": "This task can no longer be cancelled."}

        status = "cancelled" if current in PENDING_STATUSES else "cancelling"
        transaction.multi()
        transaction.set(history_key, json.dumps(_snapshot(status)), ex=HISTORY_SECONDS)
        return {"cancelled": status == "cancelled", "status": status}

    return backend.client.transaction(cancel, details_key, history_key, result_key, value_from_callable=True)


def remember_task_completion(task_id: str, state: str, result: Any) -> bool:
    """Retain lightweight progress and outcomes independently of Celery results."""
    try:
        redis = celery_app.backend.client
        if not redis.exists(_PREFIX + task_id):
            return True
        history_key = _PREFIX + "done:" + task_id
        requested_status = _status(state, result)

        def publish(transaction):
            existing = transaction.get(history_key)
            status = requested_status
            if existing and json.loads(existing)["status"] in _CANCELLATION_STATUSES:
                if status not in TERMINAL_STATUSES:
                    return False
                status = "cancelled"
            snapshot: dict[str, Any] = _snapshot(status)
            if status != "cancelled" and isinstance(result, dict):
                snapshot["processing_id"] = result.get("processing_id")
                if status == "failed" and result.get("errors"):
                    snapshot["error"] = result["errors"][0]
            transaction.multi()
            transaction.set(history_key, json.dumps(snapshot), ex=HISTORY_SECONDS)
            return True

        return redis.transaction(publish, history_key, value_from_callable=True)
    except Exception:
        logger.warning("task_history_completion_failed", task_id=task_id)
        return True


def list_document_tasks(tenant_id: str | None, user_id: str | None) -> list[TrackedTask]:
    """Read the submission index and Celery results in bulk."""
    from src.queue import is_redis_available

    if not is_redis_available():
        return []

    backend = celery_app.backend
    redis = backend.client
    index = _index_key(tenant_id, user_id)
    now = datetime.now(UTC)
    task_ids = [
        key.decode()
        for key in redis.zrevrangebyscore(index, "+inf", now.timestamp() - HISTORY_SECONDS)
    ]
    tracked_ids = set(task_ids)
    # Older submissions have Celery results but no index entry. Only discover
    # them for installations without an authenticated task owner.
    if user_id is None and not get_settings().api.multi_tenant_enabled:
        pattern = backend.get_key_for_task("*")
        prefix = pattern[:-1]
        task_ids.extend(
            {
                task_id
                for key in redis.scan_iter(match=pattern)
                if (task_id := key.removeprefix(prefix).decode()) not in tracked_ids
            }
        )

    tasks = []
    # Bound the size of each Redis response, including older Celery results.
    for offset in range(0, len(task_ids), 100):
        ids = task_ids[offset : offset + 100]
        legacy_ids = [task_id for task_id in ids if task_id not in tracked_ids]
        with redis.pipeline(transaction=False) as query:
            query.mget([_PREFIX + task_id for task_id in ids])
            query.mget([_PREFIX + "done:" + task_id for task_id in ids])
            query.mget([backend.get_key_for_task(task_id) for task_id in ids])
            for task_id in legacy_ids:
                query.ttl(backend.get_key_for_task(task_id))
            submissions, terminal, results, *ttls = query.execute()
        legacy_ttls = dict(zip(legacy_ids, ttls, strict=True))
        for task_id, details_data, terminal_data, result_data in zip(ids, submissions, terminal, results, strict=True):
            if (task_id in tracked_ids) != bool(details_data):
                continue
            details = json.loads(details_data) if details_data else {}
            meta = backend.decode(result_data) if result_data else {}
            saved = json.loads(terminal_data) if terminal_data else {}
            state, result = meta.get("status", "PENDING"), meta.get("result")
            if task_id not in tracked_ids and not _is_legacy_document_task(state, result):
                continue
            status = _status(state, result) if meta else saved.get("status", "pending")
            if saved.get("status") in _CANCELLATION_STATUSES:
                status = saved["status"]
            submitted = details.get("submitted_at")
            activity_at = meta.get("date_done") or saved.get("date_done") or submitted
            if not activity_at:
                ttl = legacy_ttls.get(task_id, -1)
                elapsed = max(backend.expires - ttl, 0) if backend.expires and ttl >= 0 else 0
                activity_at = (now - timedelta(seconds=elapsed)).isoformat()
            progress = None
            is_batch = isinstance(result, dict) and (
                result.get("status") == "processing_batch" or "total_documents" in result
            )
            if status not in TERMINAL_STATUSES and is_batch:
                progress = {"current": result["current"], "total": result["total"], "stage": "Processing documents"}
            tasks.append(TrackedTask(
                task_id=task_id,
                status=status,
                activity_at=activity_at,
                submitted_at=submitted,
                document_name=details.get("document_name"),
                progress=progress,
                queue=details.get("queue") or ("batch_processing" if is_batch else "document_processing"),
                processing_id=(result.get("processing_id") if isinstance(result, dict) else None)
                or saved.get("processing_id"),
                error=saved.get("error"),
            ))
    return sorted(tasks, key=lambda task: (task.activity_at, task.task_id), reverse=True)


def _is_legacy_document_task(state: str, result: Any) -> bool:
    if not isinstance(result, dict):
        return False
    if state == "SUCCESS":
        return "pdf_path" in result or "total_documents" in result
    return state in {"PROCESSING", "VALIDATING", "EXPORTING"} and result.get("status") in {
        state.lower(),
        "processing_batch",
    }
