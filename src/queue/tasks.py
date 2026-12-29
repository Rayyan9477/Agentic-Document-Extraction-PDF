"""
Celery task definitions for document processing.

Provides async task wrappers for the document extraction pipeline
with comprehensive error handling and status tracking.
"""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from celery import Task, current_task
from celery.exceptions import MaxRetriesExceededError, SoftTimeLimitExceeded
from celery.signals import task_revoked

from src.config import get_logger
from src.queue.celery_app import celery_app
from src.pipeline.document_job import ExtractionCancelled
from src.queue.task_history import remember_task_completion, request_task_cancellation, task_cancellation_requested


logger = get_logger(__name__)


class TaskStatus(str, Enum):
    """Task execution status."""

    PENDING = "pending"
    STARTED = "started"
    PROCESSING = "processing"
    VALIDATING = "validating"
    EXPORTING = "exporting"
    COMPLETED = "completed"
    FAILED = "failed"
    RETRYING = "retrying"
    CANCELLED = "cancelled"


@dataclass(slots=True)
class TaskResult:
    """
    Result of a document processing task.

    Attributes:
        task_id: Celery task ID.
        processing_id: Document processing ID.
        status: Task execution status.
        pdf_path: Path to processed PDF.
        output_path: Path to output file(s).
        started_at: Task start timestamp.
        completed_at: Task completion timestamp.
        duration_ms: Processing duration in milliseconds.
        field_count: Number of extracted fields.
        overall_confidence: Overall extraction confidence.
        requires_human_review: Whether human review is needed.
        human_review_reason: Reason for human review.
        errors: List of errors encountered.
        warnings: List of warnings.
        retry_count: Number of retries.
    """

    task_id: str
    processing_id: str
    status: TaskStatus
    pdf_path: str = ""
    output_path: str = ""
    started_at: str = ""
    completed_at: str = ""
    duration_ms: int = 0
    field_count: int = 0
    overall_confidence: float = 0.0
    requires_human_review: bool = False
    human_review_reason: str = ""
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    retry_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "task_id": self.task_id,
            "processing_id": self.processing_id,
            "status": self.status.value,
            "pdf_path": self.pdf_path,
            "output_path": self.output_path,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "duration_ms": self.duration_ms,
            "field_count": self.field_count,
            "overall_confidence": self.overall_confidence,
            "requires_human_review": self.requires_human_review,
            "human_review_reason": self.human_review_reason,
            "errors": self.errors,
            "warnings": self.warnings,
            "retry_count": self.retry_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskResult":
        """Create from dictionary."""
        status = data.get("status", "pending")
        if isinstance(status, str):
            status = TaskStatus(status)
        return cls(
            task_id=data.get("task_id", ""),
            processing_id=data.get("processing_id", ""),
            status=status,
            pdf_path=data.get("pdf_path", ""),
            output_path=data.get("output_path", ""),
            started_at=data.get("started_at", ""),
            completed_at=data.get("completed_at", ""),
            duration_ms=data.get("duration_ms", 0),
            field_count=data.get("field_count", 0),
            overall_confidence=data.get("overall_confidence", 0.0),
            requires_human_review=data.get("requires_human_review", False),
            human_review_reason=data.get("human_review_reason", ""),
            errors=data.get("errors", []),
            warnings=data.get("warnings", []),
            retry_count=data.get("retry_count", 0),
        )


class DocumentProcessingTask(Task):
    """Base task class with common processing functionality."""

    abstract = True
    autoretry_for = (ConnectionError, TimeoutError)
    retry_backoff = True
    retry_backoff_max = 600
    retry_jitter = True
    max_retries = 3

    def on_failure(
        self,
        exc: Exception,
        task_id: str,
        args: tuple,
        kwargs: dict,
        einfo: Any,
    ) -> None:
        """Handle task failure."""
        logger.error(
            "task_failed",
            task_id=task_id,
            exception=str(exc),
            args=args,
        )

    def on_retry(
        self,
        exc: Exception,
        task_id: str,
        args: tuple,
        kwargs: dict,
        einfo: Any,
    ) -> None:
        """Handle task retry."""
        remember_task_completion(task_id, "RETRY", None)
        logger.warning(
            "task_retry",
            task_id=task_id,
            exception=str(exc),
            retry_count=self.request.retries,
        )

    def on_success(
        self,
        retval: Any,
        task_id: str,
        args: tuple,
        kwargs: dict,
    ) -> None:
        """Handle task success."""
        logger.info(
            "task_success",
            task_id=task_id,
        )

    def after_return(
        self, status: str, retval: Any, task_id: str, args: tuple, kwargs: dict, einfo: Any
    ) -> None:
        """Retain the final status for the task history."""
        remember_task_completion(task_id, status, retval)


@task_revoked.connect
def _remember_revoked_task(request: Any, **_kwargs: Any) -> None:
    remember_task_completion(request.id, "REVOKED", None)


def _update_task_state(state: str, meta: dict[str, Any]) -> None:
    """Update current task state with metadata."""
    if current_task:
        if current_task.request.id:
            if remember_task_completion(current_task.request.id, state, meta) is False:
                raise ExtractionCancelled
        current_task.update_state(state=state, meta=meta)


def _send_completion_webhook(
    callback_url: str,
    task_id: str,
    processing_id: str,
    status: str,
    result_data: dict[str, Any],
    error: str | None = None,
) -> None:
    """
    Send webhook notification for task completion.

    This function is designed to be non-blocking and failure-tolerant.
    Webhook delivery failures are logged but do not affect task results.

    Args:
        callback_url: URL to send webhook to.
        task_id: Celery task ID.
        processing_id: Document processing ID.
        status: Task status (completed/failed).
        result_data: Full task result data.
        error: Error message if failed.
    """
    try:
        from src.queue.webhook import (
            WebhookEventType,
            send_webhook_notification,
        )

        # Determine event type based on status
        event_type = (
            WebhookEventType.PROCESSING_COMPLETED
            if status == "completed"
            else WebhookEventType.PROCESSING_FAILED
        )

        # Build webhook data payload
        data = {
            "status": status,
            "field_count": result_data.get("field_count", 0),
            "overall_confidence": result_data.get("overall_confidence", 0.0),
            "requires_human_review": result_data.get("requires_human_review", False),
            "duration_ms": result_data.get("duration_ms", 0),
            "output_path": result_data.get("output_path", ""),
        }

        if error:
            data["error"] = error

        if result_data.get("warnings"):
            data["warnings"] = result_data["warnings"]

        # Send webhook (synchronously since we're in a Celery task)
        delivery_result = send_webhook_notification(
            callback_url=callback_url,
            event_type=event_type,
            processing_id=processing_id,
            task_id=task_id,
            data=data,
        )

        logger.info(
            "webhook_delivery_result",
            task_id=task_id,
            processing_id=processing_id,
            callback_url=callback_url,
            delivery_status=delivery_result.status.value,
            attempts=delivery_result.attempts,
        )

        # Fan out to all registered webhook subscriptions
        _fan_out_to_subscriptions(
            event_type=event_type,
            processing_id=processing_id,
            task_id=task_id,
            data=data,
        )

    except Exception as e:
        # Webhook failures should not affect task completion
        logger.error(
            "webhook_send_error",
            task_id=task_id,
            processing_id=processing_id,
            callback_url=callback_url,
            error=str(e),
            error_type=type(e).__name__,
        )


def _fan_out_to_subscriptions(
    event_type: Any,
    processing_id: str,
    task_id: str,
    data: dict[str, Any],
) -> None:
    """
    Fan out a webhook event to all registered subscriptions.

    Uses the WebhookStore to deliver to all matching active subscriptions.
    Failures are logged but never propagated.
    """
    try:
        from src.config import get_settings

        settings = get_settings()
        store_path = settings.webhook.store_path

        if not store_path.exists():
            return  # No subscriptions registered yet

        from src.queue.webhook_store import WebhookStore

        store = WebhookStore(persist_path=store_path)
        fan_out_result = store.fan_out(
            event_type=event_type,
            processing_id=processing_id,
            task_id=task_id,
            data=data,
        )

        if fan_out_result.total_subscriptions > 0:
            logger.info(
                "webhook_fan_out_complete",
                processing_id=processing_id,
                total=fan_out_result.total_subscriptions,
                delivered=fan_out_result.delivered,
                failed=fan_out_result.failed,
            )

    except Exception as e:
        logger.warning(
            "webhook_fan_out_error",
            processing_id=processing_id,
            error=str(e),
        )


@celery_app.task(
    bind=True,
    base=DocumentProcessingTask,
    name="src.queue.tasks.process_document_task",
    queue="document_processing",
)
def process_document_task(
    self: Task,
    pdf_path: str,
    output_dir: str | None = None,
    schema_name: str | None = None,
    export_format: str = "json",
    mask_phi: bool = False,
    priority: str = "normal",
    callback_url: str | None = None,
    extraction_mode: str | None = None,
    profile_override: str | None = None,
    modality_override: list[str] | None = None,
    phi_mode: bool | None = None,
    deadline_seconds: float | None = None,
) -> dict[str, Any]:
    """
    Process a single document asynchronously.

    Args:
        self: Task instance (bound).
        pdf_path: Path to PDF file.
        output_dir: Output directory for results.
        schema_name: Schema to use for extraction.
        export_format: Export format (json/excel/both).
        mask_phi: Whether to mask PHI fields.
        priority: Processing priority (low/normal/high).
        callback_url: URL to call on completion/failure (webhook).
        extraction_mode: Optional extraction mode (multi / single / auto).
        profile_override: Phase K — explicit profile id. ``None`` = auto-detect.
        modality_override: Phase 5 — explicit modality list. ``None`` /
            empty = auto-detect.
        phi_mode: Per-task PHI override. ``None`` = follow settings.

    Returns:
        TaskResult as dictionary.

    Raises:
        FileNotFoundError: If PDF file not found.
        ValueError: If invalid parameters.
    """
    from src.config import get_settings
    from src.pipeline.document_job import (
        ExtractionDeadlineExceeded,
        ExtractionProcessError,
        extraction_deadline,
        protect_document,
        run_with_deadline,
        write_requested_exports,
    )
    from src.storage import save_result

    task_id = self.request.id or "unknown"
    started_at = datetime.now(UTC)
    cfg = get_settings()
    context = (self.request.headers or {}).get("document_job") or {}
    cancellation_id = context.get("batch_task_id", task_id)
    protected = protect_document(mask_phi, phi_mode)
    pdf_file = Path(pdf_path)
    document_name = "Protected document" if protected else context.get("document_name", pdf_file.name)
    result = TaskResult(
        task_id=task_id,
        processing_id="",
        status=TaskStatus.STARTED,
        pdf_path="" if protected else pdf_path,
        started_at=started_at.isoformat(),
        retry_count=self.request.retries or 0,
    )

    try:
        if not pdf_file.is_file():
            raise FileNotFoundError("The input document is unavailable.")
        _update_task_state("PROCESSING", {"status": "processing"})
        timeout = extraction_deadline()
        if deadline_seconds is not None:
            timeout = min(timeout, deadline_seconds) if timeout is not None else deadline_seconds
        state = run_with_deadline(
            timeout,
            is_cancelled=lambda: task_cancellation_requested(cancellation_id),
            pdf_path=pdf_path,
            schema_name=schema_name,
            extraction_mode=extraction_mode or "single",
            profile_override=profile_override,
            modality_override=modality_override,
            protect_phi=protected,
        )
        result.processing_id = state["processing_id"]
        _update_task_state("EXPORTING", {"status": "exporting", "processing_id": result.processing_id})
        if state.get("status") == "failed":
            result.status = TaskStatus.FAILED
            result.errors = ["The extraction pipeline could not process the document."]
        else:
            if output_dir:
                result.output_path = "; ".join(write_requested_exports(state, export_format, output_dir).values())
            result.status = TaskStatus.COMPLETED

        state["_job"] = {
            "tenant_id": context.get("tenant_id", cfg.api.default_tenant_id),
            "user_id": context.get("user_id"),
            "document_name": document_name,
            "source_path": "" if protected else str(pdf_file.resolve()),
            "options": {
                "schema_name": schema_name, "extraction_mode": extraction_mode,
                "profile_override": profile_override, "modality_override": modality_override,
                "priority": priority, "export_format": export_format, "phi_mode": phi_mode,
                "mask_phi": mask_phi,
            },
        }
        save_result(result.processing_id, state)
        if "multi_record" in state:
            result.field_count = sum(len(record["fields"]) for record in state["multi_record"]["records"])
        else:
            result.field_count = len(state.get("merged_extraction") or {})
        result.overall_confidence = state.get("overall_confidence", 0.0)
        result.requires_human_review = bool(state.get("requires_human_review"))
        result.human_review_reason = state.get("human_review_reason") or ""
    except ExtractionCancelled:
        result.processing_id = ""
        result.status = TaskStatus.CANCELLED
    except (ExtractionDeadlineExceeded, SoftTimeLimitExceeded) as exc:
        result.status = TaskStatus.FAILED
        result.errors = [str(exc) or "Extraction exceeded its time limit."]
        logger.warning("task_timeout", task_id=task_id)
    except (FileNotFoundError, ValueError):
        result.status = TaskStatus.FAILED
        result.errors = ["The input document or extraction options could not be used."]
    except ExtractionProcessError as exc:
        result.status = TaskStatus.FAILED
        result.errors = [str(exc)]
        logger.warning(
            "document_extraction_failed", task_id=task_id, causes=exc.causes, location=exc.location
        )
    except Exception as exc:
        result.status = TaskStatus.FAILED
        result.errors = ["Document processing failed."]
        logger.error("task_processing_failed", task_id=task_id, error_type=type(exc).__name__)
    finally:
        if (protected or result.status == TaskStatus.CANCELLED) and context.get("managed_upload"):
            from tempfile import gettempdir

            upload_root = (Path(gettempdir()) / "doc_uploads").resolve()
            if pdf_file.resolve().is_relative_to(upload_root):
                try:
                    pdf_file.unlink(missing_ok=True)
                except OSError:
                    logger.warning("protected_upload_cleanup_failed", task_id=task_id)

    finished = datetime.now(UTC)
    result.completed_at = finished.isoformat()
    result.duration_ms = int((finished - started_at).total_seconds() * 1000)
    payload = result.to_dict()
    if callback_url:
        _send_completion_webhook(
            callback_url=callback_url, task_id=task_id, processing_id=result.processing_id,
            status=result.status.value, result_data=payload, error=result.errors[0] if result.errors else None,
        )
    return payload


@celery_app.task(
    bind=True,
    base=DocumentProcessingTask,
    name="src.queue.tasks.batch_process_task",
    queue="batch_processing",
)
def batch_process_task(
    self: Task,
    pdf_paths: list[str],
    output_dir: str,
    schema_name: str | None = None,
    export_format: str = "json",
    mask_phi: bool = False,
    stop_on_error: bool = False,
    result_timeout: int | None = None,
) -> dict[str, Any]:
    """Process a batch within one deadline, including on a solo worker."""
    from time import monotonic

    from src.pipeline.document_job import extraction_deadline, protect_document

    task_id = self.request.id or "unknown"
    started = datetime.now(UTC)
    timeout = extraction_deadline()
    if result_timeout is not None:
        requested_timeout = max(result_timeout, 0)
        timeout = min(timeout, requested_timeout) if timeout is not None else requested_timeout
    deadline = monotonic() + timeout if timeout is not None else None
    context = (self.request.headers or {}).get("document_job") or {}
    private = protect_document(mask_phi, None)
    results = []
    cancelled = False

    for index, pdf_path in enumerate(pdf_paths):
        remaining = deadline - monotonic() if deadline is not None else None
        if remaining is not None and remaining <= 0:
            results.append({
                "pdf_path": "" if private else pdf_path, "status": "failed",
                "errors": ["The batch processing deadline was exceeded."],
            })
            break
        try:
            _update_task_state("PROCESSING", {"status": "processing_batch", "current": index, "total": len(pdf_paths)})
        except ExtractionCancelled:
            cancelled = True
            break
        job = process_document_task.apply(
            task_id=f"{task_id}-{index}",
            kwargs={
                "pdf_path": pdf_path, "output_dir": output_dir, "schema_name": schema_name,
                "export_format": export_format, "mask_phi": mask_phi, "deadline_seconds": remaining,
            },
            headers={"document_job": {
                **context, "document_name": "Protected document" if private else Path(pdf_path).name,
                "batch_task_id": task_id,
            }},
        )
        if job.successful():
            if job.result["status"] == "cancelled":
                cancelled = True
                break
            results.append(job.result)
        else:
            results.append({
                "pdf_path": "" if private else pdf_path, "status": "failed",
                "errors": ["Document processing failed."],
            })
        if stop_on_error and results[-1]["status"] == "failed":
            break

    finished = datetime.now(UTC)
    failed = sum(item["status"] == "failed" for item in results)
    return {
        "task_id": task_id,
        "status": "cancelled" if cancelled else "failed" if failed else "completed",
        "started_at": started.isoformat(),
        "completed_at": finished.isoformat(),
        "duration_ms": int((finished - started).total_seconds() * 1000),
        "total_documents": len(pdf_paths),
        "successful": len(results) - failed,
        "failed": failed,
        "results": results,
    }


@celery_app.task(
    bind=True,
    base=DocumentProcessingTask,
    name="src.queue.tasks.reprocess_failed_task",
    queue="reprocessing",
)
def reprocess_failed_task(
    self: Task,
    original_task_id: str,
    pdf_path: str,
    output_dir: str | None = None,
    schema_name: str | None = None,
    export_format: str = "json",
    mask_phi: bool = False,
) -> dict[str, Any]:
    """
    Reprocess a previously failed document.

    This task performs the reprocessing inline rather than delegating to another
    task to avoid blocking worker threads. The processing logic is identical to
    process_document_task but with reprocessing metadata.

    Args:
        self: Task instance (bound).
        original_task_id: Original failed task ID.
        pdf_path: Path to PDF file.
        output_dir: Output directory for results.
        schema_name: Schema to use for extraction.
        export_format: Export format (json/excel/both).
        mask_phi: Whether to mask PHI fields.

    Returns:
        TaskResult as dictionary with reprocessing metadata.
    """
    task_id = self.request.id or "unknown"
    started_at = datetime.now(UTC)

    logger.info(
        "reprocess_task_start",
        task_id=task_id,
        original_task_id=original_task_id,
        pdf_path=pdf_path,
    )

    result = TaskResult(
        task_id=task_id,
        processing_id="",
        status=TaskStatus.STARTED,
        pdf_path=pdf_path,
        started_at=started_at.isoformat(),
        retry_count=self.request.retries or 0,
    )

    try:
        # Validate input file
        pdf_file = Path(pdf_path)
        if not pdf_file.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        from src.preprocessing.base_processor import SUPPORTED_EXTENSIONS

        if pdf_file.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {pdf_file.suffix}")

        _update_task_state("PROCESSING", {"status": TaskStatus.PROCESSING.value})

        # Import pipeline here to avoid circular imports
        from src.pipeline.runner import PipelineRunner

        # Run the extraction pipeline
        runner = PipelineRunner(enable_checkpointing=False)
        pipeline_result = runner.extract_from_pdf(
            pdf_path=pdf_path,
            custom_schema=None,
        )

        # Validate pipeline result
        if pipeline_result is None:
            raise RuntimeError("Pipeline returned no result")

        result.processing_id = pipeline_result.get("processing_id", "")
        result.status = TaskStatus.VALIDATING

        _update_task_state("VALIDATING", {"status": TaskStatus.VALIDATING.value})

        # Handle export
        result.status = TaskStatus.EXPORTING
        _update_task_state("EXPORTING", {"status": TaskStatus.EXPORTING.value})

        output_path = ""
        if output_dir:
            output_base = Path(output_dir) / result.processing_id

            if export_format in ("json", "both"):
                from src.export import ExportFormat, export_to_json

                json_path = output_base.with_suffix(".json")
                export_to_json(
                    pipeline_result,
                    output_path=json_path,
                    format=ExportFormat.DETAILED,
                    include_metadata=True,
                    include_confidence=True,
                )
                output_path = str(json_path)

            if export_format in ("excel", "both"):
                from src.export import export_to_excel

                excel_path = output_base.with_suffix(".xlsx")
                export_to_excel(
                    pipeline_result,
                    output_path=excel_path,
                    mask_phi=mask_phi,
                )
                if export_format == "excel":
                    output_path = str(excel_path)
                else:
                    output_path = f"{json_path}; {excel_path}"

        # Build final result
        completed_at = datetime.now(UTC)
        duration_ms = int((completed_at - started_at).total_seconds() * 1000)

        result.status = TaskStatus.COMPLETED
        result.output_path = output_path
        result.completed_at = completed_at.isoformat()
        result.duration_ms = duration_ms
        result.field_count = len(pipeline_result.get("merged_extraction", {}))
        result.overall_confidence = pipeline_result.get("overall_confidence", 0.0)
        result.requires_human_review = pipeline_result.get("requires_human_review", False)
        result.human_review_reason = pipeline_result.get("human_review_reason", "")
        result.warnings = pipeline_result.get("warnings", [])

        # Convert to dict and add reprocessing metadata
        result_dict = result.to_dict()
        result_dict["original_task_id"] = original_task_id
        result_dict["reprocess_task_id"] = task_id
        result_dict["is_reprocess"] = True

        logger.info(
            "reprocess_task_complete",
            task_id=task_id,
            original_task_id=original_task_id,
            processing_id=result.processing_id,
            duration_ms=duration_ms,
            field_count=result.field_count,
        )

        return result_dict

    except SoftTimeLimitExceeded:
        result.status = TaskStatus.FAILED
        result.errors = ["Reprocess task exceeded time limit"]
        result.completed_at = datetime.now(UTC).isoformat()
        logger.error("reprocess_task_timeout", task_id=task_id, original_task_id=original_task_id)
        result_dict = result.to_dict()
        result_dict["original_task_id"] = original_task_id
        result_dict["reprocess_task_id"] = task_id
        result_dict["is_reprocess"] = True
        return result_dict

    except MaxRetriesExceededError:
        result.status = TaskStatus.FAILED
        result.errors = ["Reprocess maximum retries exceeded"]
        result.completed_at = datetime.now(UTC).isoformat()
        logger.error(
            "reprocess_task_max_retries", task_id=task_id, original_task_id=original_task_id
        )
        result_dict = result.to_dict()
        result_dict["original_task_id"] = original_task_id
        result_dict["reprocess_task_id"] = task_id
        result_dict["is_reprocess"] = True
        return result_dict

    except FileNotFoundError as e:
        result.status = TaskStatus.FAILED
        result.errors = [str(e)]
        result.completed_at = datetime.now(UTC).isoformat()
        logger.error(
            "reprocess_task_file_not_found",
            task_id=task_id,
            original_task_id=original_task_id,
            error=str(e),
        )
        result_dict = result.to_dict()
        result_dict["original_task_id"] = original_task_id
        result_dict["reprocess_task_id"] = task_id
        result_dict["is_reprocess"] = True
        return result_dict

    except Exception as e:
        # Attempt retry for transient errors
        if self.request.retries < self.max_retries:
            result.status = TaskStatus.RETRYING
            logger.warning(
                "reprocess_task_retrying",
                task_id=task_id,
                original_task_id=original_task_id,
                error=str(e),
                retry_count=self.request.retries,
            )
            raise self.retry(exc=e, countdown=60 * (2**self.request.retries))

        result.status = TaskStatus.FAILED
        result.errors = [str(e)]
        result.completed_at = datetime.now(UTC).isoformat()
        logger.error(
            "reprocess_task_error", task_id=task_id, original_task_id=original_task_id, error=str(e)
        )
        result_dict = result.to_dict()
        result_dict["original_task_id"] = original_task_id
        result_dict["reprocess_task_id"] = task_id
        result_dict["is_reprocess"] = True
        return result_dict


def get_task_status(task_id: str) -> dict[str, Any]:
    """
    Get the status of a task.

    Args:
        task_id: Celery task ID.

    Returns:
        Task status information.
    """
    from celery.result import AsyncResult

    result = AsyncResult(task_id, app=celery_app)

    status_info = {
        "task_id": task_id,
        "status": result.status,
        "ready": result.ready(),
        "successful": result.successful() if result.ready() else None,
        "failed": result.failed() if result.ready() else None,
    }

    if result.ready():
        try:
            status_info["result"] = result.get(timeout=1)
        except Exception as e:
            status_info["error"] = str(e)
    elif result.info:
        status_info["progress"] = result.info

    return status_info


def cancel_task(task_id: str, terminate: bool = False) -> dict[str, Any]:
    """
    Cancel a pending or running task.

    Args:
        task_id: Celery task ID.
        terminate: Whether to terminate the worker process.

    Returns:
        Cancellation result.
    """
    from celery.result import AsyncResult

    tracked = request_task_cancellation(task_id)
    if tracked is not None:
        return {"task_id": task_id, **tracked}

    result = AsyncResult(task_id, app=celery_app)

    if result.ready():
        return {
            "task_id": task_id,
            "cancelled": False,
            "reason": "Task already completed",
        }

    celery_app.control.revoke(task_id, terminate=terminate)

    logger.info(
        "task_cancelled",
        task_id=task_id,
        terminate=terminate,
    )

    return {
        "task_id": task_id,
        "cancelled": True,
        "terminate": terminate,
    }
