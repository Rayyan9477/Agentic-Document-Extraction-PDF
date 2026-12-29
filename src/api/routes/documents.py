"""
Document processing API routes.

Provides endpoints for sync and async document processing,
batch processing, and result retrieval.
"""

import re
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi import Path as FastAPIPath
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from src.api.models import (
    AsyncProcessResponse,
    BatchItemResult,
    BatchProcessRequest,
    BatchProcessResponse,
    ConfidenceLevelEnum,
    ExportFormatEnum,
    ExtractionModeEnum,
    FieldResult,
    MultiRecordDuplicate,
    MultiRecordItem,
    MultiRecordResponse,
    PreviewRequest,
    PreviewResponse,
    PreviewStyleEnum,
    ProcessingMetadata,
    ProcessingPriority,
    ProcessRequest,
    ProcessResponse,
    TaskStatusEnum,
    ValidationResult,
)
from src.config import get_logger
from src.pipeline.document_job import (
    ExtractionDeadlineExceeded,
    export_document_result,
    extraction_deadline,
    protect_document,
    protect_result,
    resolve_document_schema,
    run_with_deadline,
    write_requested_exports,
)
from src.preprocessing.base_processor import SUPPORTED_EXTENSIONS
from src.security.path_validator import (
    PathTraversalError,
    PathValidationError,
    SecurePathValidator,
)
from src.storage.result_store import get_result_store, result_visible_to


logger = get_logger(__name__)
router = APIRouter()

# SECURITY: Configure allowed directories for file operations
# In production, these should be loaded from configuration
ALLOWED_PDF_DIRECTORIES: list[str] = [
    "./uploads",
    "./data",
    "./input",
    tempfile.gettempdir(),  # For uploaded files
]

ALLOWED_OUTPUT_DIRECTORIES: list[str] = [
    "./output",
    "./exports",
    "./data/output",
]

# Supported document extensions for upload/processing
SUPPORTED_DOCUMENT_EXTENSIONS = sorted(SUPPORTED_EXTENSIONS)

# Initialize validators
_pdf_validator = SecurePathValidator(
    allowed_directories=ALLOWED_PDF_DIRECTORIES,
    allowed_extensions=SUPPORTED_DOCUMENT_EXTENSIONS,
    allow_absolute_paths=True,
    resolve_symlinks=True,
)

_output_validator = SecurePathValidator(
    allowed_directories=ALLOWED_OUTPUT_DIRECTORIES,
    allowed_extensions=[".json", ".xlsx", ".xls", ".md", ".csv"],
    allow_absolute_paths=True,
    resolve_symlinks=True,
)

def _document_owner(request: Request) -> tuple[str | None, str | None]:
    return getattr(request.state, "tenant_id", None), getattr(request.state, "user_id", None)


def _saved_document(processing_id: str, request: Request) -> dict[str, Any]:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{16,64}", processing_id):
        raise HTTPException(status_code=422, detail="Invalid processing ID.")
    result = get_result_store().get(processing_id)
    if not result or not result_visible_to(result, *_document_owner(request)):
        raise HTTPException(status_code=404, detail="Document result not found.")
    return result


def _validate_schema(schema_name: str | None) -> None:
    try:
        resolve_document_schema(schema_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _source_path(state: dict[str, Any]) -> Path | None:
    source = (state.get("_job") or {}).get("source_path", state.get("pdf_path"))
    if not source or state.get("phi_protected"):
        return None
    try:
        path = _pdf_validator.validate(source)
    except (PathValidationError, PathTraversalError):
        return None
    return path if path.is_file() else None


def _map_confidence_level(confidence: float) -> ConfidenceLevelEnum:
    """Map confidence score to level."""
    if confidence >= 0.85:
        return ConfidenceLevelEnum.HIGH
    if confidence >= 0.50:
        return ConfidenceLevelEnum.MEDIUM
    return ConfidenceLevelEnum.LOW


def _build_process_response(
    state: dict[str, Any],
    output_path: str = "",
) -> ProcessResponse:
    """Build ProcessResponse from extraction state."""
    # Extract field values
    merged = state.get("merged_extraction", {})
    data = {}
    for field_name, field_data in merged.items():
        if isinstance(field_data, dict):
            data[field_name] = field_data.get("value") if "value" in field_data else field_data
        else:
            data[field_name] = field_data

    # Build field metadata
    field_meta = state.get("field_metadata", {})
    field_metadata = {}
    for field_name, meta in field_meta.items():
        if isinstance(meta, dict):
            confidence = meta.get("confidence", 0.0)
            field_metadata[field_name] = FieldResult(
                value=data.get(field_name),
                confidence=confidence,
                confidence_level=_map_confidence_level(confidence),
                location=meta.get("location", ""),
                passes_agree=meta.get("passes_agree", True),
                validation_passed=meta.get("validation_passed", True),
            )

    # Build validation result
    validation_data = state.get("validation", {})
    validation = None
    if validation_data:
        validation = ValidationResult(
            is_valid=validation_data.get("is_valid", False),
            field_validations=validation_data.get("field_validations", {}),
            cross_field_validations=validation_data.get("cross_field_validations", []),
            hallucination_flags=validation_data.get("hallucination_flags", []),
            warnings=validation_data.get("warnings", []),
            errors=validation_data.get("errors", []),
        )

    # Build metadata
    metadata = ProcessingMetadata(
        processing_id=state.get("processing_id", ""),
        pdf_path=Path(state.get("pdf_path") or "").name,
        pdf_hash=state.get("pdf_hash", ""),
        document_type=state.get("document_type", ""),
        schema_name=state.get("selected_schema_name", ""),
        page_count=state.get("page_count", len(state.get("page_images") or [])),
        start_time=state.get("start_time", ""),
        end_time=state.get("end_time"),
        processing_time_ms=state.get("total_processing_time_ms") or state.get("total_processing_ms") or 0,
        total_vlm_calls=state.get("total_vlm_calls", 0),
        retry_count=state.get("retry_count", 0),
    )

    # Map status
    status_str = state.get("status", "completed")
    try:
        status = TaskStatusEnum(status_str)
    except ValueError:
        status = TaskStatusEnum.COMPLETED

    overall_confidence = state.get("overall_confidence", 0.0)

    return ProcessResponse(
        processing_id=state.get("processing_id", ""),
        status=status,
        data=data,
        field_metadata=field_metadata,
        validation=validation,
        metadata=metadata,
        overall_confidence=overall_confidence,
        confidence_level=_map_confidence_level(overall_confidence),
        requires_human_review=state.get("requires_human_review", False),
        human_review_reason=state.get("human_review_reason") or "",
        output_path=output_path,
        errors=state.get("errors", []),
        warnings=state.get("warnings", []),
        document_name=(state.get("_job") or {}).get("document_name") or Path(state.get("pdf_path") or "").name or None,
        records=(state.get("multi_record") or {}).get("records", []),
        can_reprocess=_source_path(state) is not None,
        phi_protected=bool(state.get("phi_protected")),
    )


@router.post(
    "/documents/process",
    response_model=ProcessResponse | AsyncProcessResponse | MultiRecordResponse,
    summary="Process a document",
    description="Process a PDF document and extract structured data. Supports single-record (legacy) and multi-record (per-entity) extraction modes.",
)
async def process_document(
    request: ProcessRequest,
    http_request: Request,
) -> ProcessResponse | AsyncProcessResponse | MultiRecordResponse:
    """
    Process a PDF document.

    - **Sync mode**: Returns extracted data immediately.
    - **Async mode**: Queues the document and returns task ID.

    Args:
        request: Processing request parameters.
        http_request: HTTP request object.

    Returns:
        Extraction results or task ID.

    Raises:
        HTTPException: If file not found or processing fails.
    """
    request_id = getattr(http_request.state, "request_id", "")

    logger.info(
        "document_process_request",
        request_id=request_id,
        pdf_path=request.pdf_path,
        async_processing=request.async_processing,
    )

    # SECURITY: Validate path for traversal attacks before any file operations
    try:
        validated_pdf_path = _pdf_validator.validate(request.pdf_path)
    except PathTraversalError as e:
        logger.warning(
            "path_traversal_attempt",
            request_id=request_id,
            path=request.pdf_path[:100],  # Truncate for logging
            error=str(e),
        )
        raise HTTPException(
            status_code=400,
            detail="Invalid file path",  # Generic message to avoid info disclosure
        )
    except PathValidationError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file path: {e}",
        )

    # Validate output_dir if provided
    if request.output_dir:
        try:
            _ = _output_validator.validate(request.output_dir)  # Validate only
        except (PathTraversalError, PathValidationError) as e:
            logger.warning(
                "output_path_validation_failed",
                request_id=request_id,
                path=request.output_dir[:100],
                error=str(e),
            )
            raise HTTPException(
                status_code=400,
                detail="Invalid output directory path",
            )

    # Validate file exists
    pdf_path = validated_pdf_path
    if not pdf_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"PDF file not found: {request.pdf_path}",
        )

    _validate_schema(request.schema_name)
    if request.async_processing:
        # Queue for async processing
        from src.queue.task_history import submit_document_task
        from src.queue.tasks import process_document_task

        task = await run_in_threadpool(
            submit_document_task,
            process_document_task,
            tenant_id=getattr(http_request.state, "tenant_id", None),
            user_id=getattr(http_request.state, "user_id", None),
            document_name=(
                "Protected document" if protect_document(request.mask_phi, request.phi_mode) else validated_pdf_path.name
            ),
            pdf_path=str(validated_pdf_path),
            output_dir=request.output_dir,
            schema_name=request.schema_name,
            export_format=request.export_format.value,
            mask_phi=request.mask_phi,
            priority=request.priority.value,
            callback_url=request.callback_url,
            extraction_mode=request.extraction_mode.value,
            profile_override=request.profile_override,
            modality_override=request.modality_override,
            phi_mode=request.phi_mode,
        )

        return AsyncProcessResponse(
            task_id=task.id,
            status=TaskStatusEnum.PENDING,
            message="Document queued for processing",
            status_url=f"/api/v1/tasks/{task.id}",
        )

    try:
        return await run_in_threadpool(_process_sync, request, pdf_path, _document_owner(http_request))
    except ExtractionDeadlineExceeded as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("document_process_error", request_id=request_id, error_type=type(exc).__name__)
        raise HTTPException(status_code=500, detail="Document extraction failed.") from exc


def _process_sync(
    request: ProcessRequest, source: Path, owner: tuple[str | None, str | None]
) -> ProcessResponse | MultiRecordResponse:
    protected = protect_document(request.mask_phi, request.phi_mode)
    state = run_with_deadline(
        extraction_deadline(), pdf_path=str(source), schema_name=request.schema_name,
        profile_override=request.profile_override, modality_override=request.modality_override,
        extraction_mode=request.extraction_mode.value, protect_phi=protected,
    )
    state["_job"] = {
        "tenant_id": owner[0], "user_id": owner[1],
        "document_name": "Protected document" if protected else source.name,
        "source_path": "" if protected else str(source.resolve()),
        "options": request.model_dump(
            mode="json",
            include={"schema_name", "profile_override", "modality_override", "extraction_mode",
                     "priority", "export_format", "mask_phi", "phi_mode"},
        ),
    }
    processing_id = state["processing_id"]
    get_result_store().save(processing_id, state)
    output_paths = {}
    if request.output_dir and state.get("status") != "failed":
        output_paths = write_requested_exports(state, request.export_format.value, request.output_dir)

    multi = state.get("multi_record")
    if not multi or state.get("status") == "failed":
        return _build_process_response(state, "; ".join(output_paths.values()))

    from src.export.consolidated_export import detect_duplicates
    from src.extraction.multi_record import ExtractedRecord

    records = multi["records"]
    dups = detect_duplicates([ExtractedRecord(**record) for record in records])
    duplicate_indices = set().union(*dups.values())
    return MultiRecordResponse(
        processing_id=processing_id,
        pdf_path="" if protected else source.name,
        document_type=multi["document_type"],
        entity_type=multi["entity_type"],
        total_pages=multi["total_pages"],
        total_records=multi["total_records"],
        unique_records=len(records) - len(duplicate_indices) + len(dups),
        schema_fields=multi["schema"].get("fields", []),
        records=[MultiRecordItem(**record) for record in records],
        duplicates=[
            MultiRecordDuplicate(
                primary_identifier=ident.title(), occurrences=len(indices),
                pages=[records[i]["page_number"] for i in indices], record_ids=[records[i]["record_id"] for i in indices],
            )
            for ident, indices in dups.items()
        ],
        total_vlm_calls=multi["total_vlm_calls"],
        processing_time_ms=multi["total_processing_time_ms"],
        output_paths=output_paths,
    )


@router.post(
    "/documents/upload",
    response_model=AsyncProcessResponse,
    summary="Upload and process a document",
    description="Upload a PDF file and queue it for processing.",
)
async def upload_document(
    http_request: Request,
    file: UploadFile = File(...),
    schema_name: str | None = Form(None),
    export_format: ExportFormatEnum = Form(ExportFormatEnum.JSON),
    mask_phi: bool = Form(False),
    priority: ProcessingPriority = Form(ProcessingPriority.NORMAL),
    extraction_mode: ExtractionModeEnum = Form(ExtractionModeEnum.MULTI),
    profile_override: str | None = Form(None),
    modality_override: str | None = Form(None),
    phi_mode: bool | None = Form(None),
) -> AsyncProcessResponse:
    """
    Upload and process a PDF document.

    - **file**: PDF file to upload and process
    - **schema_name**: Optional schema name for extraction
    - **export_format**: Output format (json/excel/both)
    - **mask_phi**: Whether to mask PHI fields in output
    - **priority**: Processing priority level
    - **profile_override**: Phase K — explicit profile id (e.g.
      ``"medical-rcm"`` for Healthcare mode, ``"generic-document"`` for
      General mode). ``None`` lets the analyzer auto-detect.
    - **modality_override**: JSON-encoded list of modality names
      (``["fax", "handwritten"]``). Empty / missing = auto-detect.
    - **phi_mode**: Override extraction-time PHI redaction. ``None`` =
      use server default; ``true`` = force on; ``false`` = bypass.

    Returns:
        Task ID for async processing.

    Raises:
        HTTPException: If upload or processing fails.
    """
    request_id = getattr(http_request.state, "request_id", "")
    _validate_schema(schema_name)
    protected = protect_document(mask_phi, phi_mode)

    # Phase K — parse modality_override (sent as JSON-encoded list).
    parsed_modality_override: list[str] = []
    if modality_override:
        try:
            import json as _json
            decoded = _json.loads(modality_override)
            allowed_modalities = {"printed", "handwritten", "visual", "fax", "table", "form"}
            if not isinstance(decoded, list) or any(
                not isinstance(item, str) or item not in allowed_modalities for item in decoded
            ):
                raise ValueError
            parsed_modality_override = decoded
        except (ValueError, TypeError):
            raise HTTPException(status_code=422, detail="Invalid document modalities.") from None

    logger.info(
        "document_upload_request",
        request_id=request_id,
        filename="Protected document" if protected else file.filename,
        file_size=file.size,
        schema_name=schema_name,
        profile_override=profile_override,
        modality_override=parsed_modality_override or None,
        phi_mode=phi_mode,
    )

    # Validate file type
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required",
        )
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format: '{file_ext}'. Supported: {', '.join(SUPPORTED_DOCUMENT_EXTENSIONS)}",
        )

    # Validate file size (50MB limit)
    if file.size and file.size > 50 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="File size exceeds 50MB limit",
        )

    from src.queue import is_redis_available, process_document_task

    if not await run_in_threadpool(is_redis_available):
        logger.warning("document_upload_queue_unavailable", request_id=request_id)
        raise HTTPException(
            status_code=503,
            detail="The processing queue is unavailable. Try again when Redis and the document worker are running.",
        )

    # Create temp directory for uploads
    upload_dir = Path(tempfile.gettempdir()) / "doc_uploads"
    upload_dir.mkdir(exist_ok=True)

    # SECURITY: Sanitize filename to prevent path traversal attacks
    def secure_filename(filename: str) -> str:
        """Sanitize filename to prevent path traversal and other attacks."""
        import os

        # Get only the basename (removes any path components)
        filename = os.path.basename(filename)
        # Remove null bytes
        filename = filename.replace("\x00", "")
        # Allow only safe characters: alphanumeric, dash, underscore, dot
        safe_chars = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
        filename = "".join(c if c in safe_chars else "_" for c in filename)
        # Prevent empty or dangerous filenames
        if not filename or filename.startswith("."):
            filename = f"upload{file_ext}"
        return filename

    safe_name = secure_filename(file.filename or f"upload{file_ext}")
    stored_name = f"protected{file_ext}" if protected else safe_name
    temp_file_path = upload_dir / f"{uuid4().hex}_{stored_name}"
    try:
        with temp_file_path.open("xb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        logger.error(
            "file_save_error",
            request_id=request_id,
            error=str(e),
        )
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save uploaded file: {e!s}",
        )

    # Queue for async processing
    try:
        from src.queue.task_history import submit_document_task

        task = await run_in_threadpool(
            submit_document_task,
            process_document_task,
            tenant_id=getattr(http_request.state, "tenant_id", None),
            user_id=getattr(http_request.state, "user_id", None),
            document_name="Protected document" if protected else safe_name,
            managed_upload=True,
            pdf_path=str(temp_file_path),
            output_dir="./output",
            schema_name=schema_name,
            export_format=export_format.value,
            mask_phi=mask_phi,
            priority=priority.value,
            extraction_mode=extraction_mode.value,
            profile_override=profile_override,
            modality_override=parsed_modality_override,
            phi_mode=phi_mode,
        )

        logger.info(
            "document_upload_queued",
            request_id=request_id,
            task_id=task.id,
            temp_path=str(temp_file_path),
            profile_override=profile_override,
        )

        return AsyncProcessResponse(
            task_id=task.id,
            status=TaskStatusEnum.PENDING,
            message="Document uploaded and queued for processing",
            status_url=f"/api/v1/tasks/{task.id}",
        )

    except Exception as e:
        # Clean up temp file on error
        try:
            temp_file_path.unlink(missing_ok=True)
        except Exception:
            pass

        logger.error(
            "document_upload_queue_error",
            request_id=request_id,
            error=str(e),
        )
        raise HTTPException(
            status_code=503,
            detail="The document could not be queued. Check that Redis and the document worker are running, then try again.",
        )


@router.post(
    "/documents/batch",
    response_model=BatchProcessResponse | AsyncProcessResponse,
    summary="Process multiple documents",
    description="Process a batch of PDF documents.",
)
async def batch_process_documents(
    request: BatchProcessRequest,
    http_request: Request,
) -> BatchProcessResponse | AsyncProcessResponse:
    """
    Process multiple PDF documents in batch.

    Args:
        request: Batch processing request parameters.
        http_request: HTTP request object.

    Returns:
        Batch processing results or task ID.

    Raises:
        HTTPException: If any file not found or processing fails.
    """
    request_id = getattr(http_request.state, "request_id", "")

    logger.info(
        "batch_process_request",
        request_id=request_id,
        document_count=len(request.pdf_paths),
        async_processing=request.async_processing,
    )

    # SECURITY: Validate all paths for traversal attacks
    validated_paths: list[Path] = []
    for pdf_path in request.pdf_paths:
        try:
            validated = _pdf_validator.validate(pdf_path)
            validated_paths.append(validated)
        except PathTraversalError as e:
            logger.warning(
                "batch_path_traversal_attempt",
                request_id=request_id,
                path=pdf_path[:100],
                error=str(e),
            )
            raise HTTPException(
                status_code=400,
                detail="Invalid file path in batch",
            )
        except PathValidationError as e:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file path: {e}",
            )

    # Validate output_dir if provided
    if request.output_dir:
        try:
            _output_validator.validate(request.output_dir)
        except (PathTraversalError, PathValidationError) as e:
            logger.warning(
                "batch_output_path_validation_failed",
                request_id=request_id,
                path=request.output_dir[:100],
                error=str(e),
            )
            raise HTTPException(
                status_code=400,
                detail="Invalid output directory path",
            )

    # Validate all files exist
    missing_files = []
    for validated_path in validated_paths:
        if not validated_path.exists():
            missing_files.append(str(validated_path))

    if missing_files:
        raise HTTPException(
            status_code=404,
            detail=f"PDF files not found: {', '.join(missing_files)}",
        )

    _validate_schema(request.schema_name)
    if request.async_processing:
        # Queue for async processing
        from src.queue.task_history import submit_document_task
        from src.queue.tasks import batch_process_task

        task = await run_in_threadpool(
            submit_document_task,
            batch_process_task,
            tenant_id=getattr(http_request.state, "tenant_id", None),
            user_id=getattr(http_request.state, "user_id", None),
            document_name=f"Batch of {len(request.pdf_paths)} documents",
            pdf_paths=[str(path) for path in validated_paths],
            output_dir=request.output_dir,
            schema_name=request.schema_name,
            export_format=request.export_format.value,
            mask_phi=request.mask_phi,
            stop_on_error=request.stop_on_error,
        )

        return AsyncProcessResponse(
            task_id=task.id,
            status=TaskStatusEnum.PENDING,
            message=f"Batch of {len(request.pdf_paths)} documents queued for processing",
            status_url=f"/api/v1/tasks/{task.id}",
        )

    started_at = datetime.now(UTC)
    results = []
    protected = protect_document(request.mask_phi, None)
    for path in validated_paths:
        source_label = "" if protected else str(path)
        try:
            item = ProcessRequest(
                pdf_path=str(path), schema_name=request.schema_name, export_format=request.export_format,
                output_dir=request.output_dir, mask_phi=request.mask_phi, extraction_mode=ExtractionModeEnum.SINGLE,
            )
            result = await run_in_threadpool(_process_sync, item, path, _document_owner(http_request))
            assert isinstance(result, ProcessResponse)
            results.append(BatchItemResult(
                pdf_path=source_label, processing_id=result.processing_id, status=result.status,
                field_count=len(result.data), overall_confidence=result.overall_confidence,
                output_path=result.output_path or "", errors=result.errors,
            ))
        except Exception:
            results.append(BatchItemResult(
                pdf_path=source_label, processing_id="", status=TaskStatusEnum.FAILED,
                errors=["Document processing failed."],
            ))
        if request.stop_on_error and results[-1].status == TaskStatusEnum.FAILED:
            break

    completed_at = datetime.now(UTC)
    failed = sum(item.status == TaskStatusEnum.FAILED for item in results)
    return BatchProcessResponse(
        batch_id=request_id,
        status=TaskStatusEnum.FAILED if failed else TaskStatusEnum.COMPLETED,
        total_documents=len(request.pdf_paths), successful=len(results) - failed, failed=failed,
        started_at=started_at.isoformat(), completed_at=completed_at.isoformat(),
        duration_ms=int((completed_at - started_at).total_seconds() * 1000), results=results,
    )


@router.get("/documents", response_model=list[ProcessResponse], summary="List saved document results")
def list_documents(
    http_request: Request,
    limit: int = Query(100, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> list[ProcessResponse]:
    return [
        _build_process_response({
            "processing_id": item["processing_id"],
            "document_type": item["document_type"],
            "status": item["status"],
            "overall_confidence": item["overall_confidence"],
            "start_time": item["stored_at"] or "",
            "page_count": item["page_count"],
            "total_processing_time_ms": item["processing_time_ms"],
            "requires_human_review": item["requires_human_review"],
            "_job": {"document_name": item["document_name"]},
        })
        for item in get_result_store().list_results(limit, offset, visible_to=_document_owner(http_request))
    ]


@router.get("/documents/{processing_id}", response_model=ProcessResponse, summary="Get a saved result")
def get_processing_result(processing_id: str, http_request: Request, mask_phi: bool = False) -> ProcessResponse:
    result = _saved_document(processing_id, http_request)
    if mask_phi and not result.get("phi_protected"):
        return _build_process_response(protect_result(result))
    return _build_process_response(result)


@router.delete("/documents/{processing_id}", summary="Delete a saved extraction result")
def delete_document(processing_id: str, http_request: Request) -> dict[str, bool]:
    _saved_document(processing_id, http_request)
    if not get_result_store().delete(processing_id):
        raise HTTPException(status_code=409, detail="The saved result could not be removed.")
    return {"deleted": True}


@router.post(
    "/documents/{processing_id}/reprocess",
    response_model=AsyncProcessResponse,
    summary="Reprocess a saved document",
)
def reprocess_document(processing_id: str, http_request: Request) -> AsyncProcessResponse:
    from src.queue import is_redis_available, process_document_task
    from src.queue.task_history import submit_document_task

    result = _saved_document(processing_id, http_request)
    source = _source_path(result)
    if source is None:
        raise HTTPException(status_code=409, detail="Upload the original file again to reprocess this document.")
    if not is_redis_available():
        raise HTTPException(status_code=503, detail="The processing queue is unavailable.")
    job = result.get("_job") or {}
    tenant_id, user_id = _document_owner(http_request)
    options = job.get("options") or {"schema_name": result.get("selected_schema_name") or None}
    if not job:
        # Older adaptive runs have generated schema names that are not registered.
        try:
            resolve_document_schema(options["schema_name"])
        except ValueError:
            options = {}
    task = submit_document_task(
        process_document_task,
        tenant_id=tenant_id,
        user_id=user_id,
        document_name=job.get("document_name") or source.name,
        pdf_path=str(source),
        **options,
    )
    return AsyncProcessResponse(
        task_id=task.id, status=TaskStatusEnum.PENDING, message="Document queued for reprocessing",
        status_url=f"/api/v1/tasks/{task.id}",
    )


@router.get("/documents/{processing_id}/export", summary="Download a saved document result")
def download_document(
    processing_id: str,
    http_request: Request,
    format: str = Query("json", pattern=r"^(json|excel|markdown|fhir)$"),
    mask_phi: bool = False,
) -> Response:
    result = _saved_document(processing_id, http_request)
    if mask_phi and not result.get("phi_protected"):
        result = protect_result(result)
    suffix, mime = {
        "json": (".json", "application/json"),
        "excel": (".xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        "markdown": (".md", "text/markdown"),
        "fhir": (".fhir.json", "application/fhir+json"),
    }[format]
    if format == "fhir" and result.get("multi_record"):
        raise HTTPException(status_code=422, detail="FHIR export requires a single-record result.")
    with tempfile.TemporaryDirectory() as directory:
        filename = processing_id + suffix
        artifact = Path(directory) / filename
        try:
            export_document_result(result, format, artifact)
        except ImportError as exc:
            raise HTTPException(status_code=501, detail="This server is missing the requested exporter.") from exc
        return Response(
            content=artifact.read_bytes(), media_type=mime,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )


@router.post(
    "/documents/preview",
    response_model=PreviewResponse,
    summary="Generate document preview",
    description="Generate a Markdown preview of extraction results.",
)
async def generate_preview(
    request: PreviewRequest,
    http_request: Request,
) -> PreviewResponse:
    """
    Generate a Markdown preview of extraction results.

    Creates a human-readable preview from stored extraction results.
    Useful for reviewing extractions before final export.

    Args:
        request: Preview request parameters.
        http_request: HTTP request object.

    Returns:
        Markdown formatted preview.

    Raises:
        HTTPException: If processing ID not found.
    """
    from src.export import MarkdownStyle, export_to_markdown

    request_id = getattr(http_request.state, "request_id", "")

    logger.info(
        "preview_request",
        request_id=request_id,
        processing_id=request.processing_id,
        style=request.style.value,
    )

    # Map preview style to markdown style
    style_map = {
        PreviewStyleEnum.SIMPLE: MarkdownStyle.SIMPLE,
        PreviewStyleEnum.DETAILED: MarkdownStyle.DETAILED,
        PreviewStyleEnum.SUMMARY: MarkdownStyle.SUMMARY,
        PreviewStyleEnum.TECHNICAL: MarkdownStyle.TECHNICAL,
    }
    md_style = style_map.get(request.style, MarkdownStyle.DETAILED)

    # Retrieve result from storage
    stored_result = await run_in_threadpool(_saved_document, request.processing_id, http_request)
    if request.mask_phi and not stored_result.get("phi_protected"):
        stored_result = await run_in_threadpool(protect_result, stored_result)

    # Generate markdown preview
    if stored_result.get("multi_record"):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "preview.md"
            await run_in_threadpool(export_document_result, stored_result, "markdown", artifact)
            content = artifact.read_text(encoding="utf-8")
    else:
        content = await run_in_threadpool(
            export_to_markdown, stored_result, style=md_style,
            include_confidence_indicators=request.include_confidence,
            include_validation=request.include_validation,
        )

    return PreviewResponse(
        processing_id=request.processing_id,
        format="markdown",
        content=content,
        generated_at=datetime.now(UTC).isoformat(),
    )


@router.get(
    "/documents/{processing_id}/pages/{page_number}",
    summary="Get raw page image (V3 Phase 4)",
    description=(
        "Return the rendered page image (PNG bytes) for one page of a "
        "previously-processed document. Used by the click-to-source UI "
        "to render the source page next to the structured extraction."
    ),
)
def get_document_page_image(
    processing_id: Annotated[
        str,
        FastAPIPath(
            min_length=16,
            max_length=64,
            pattern=r"^[a-zA-Z0-9\-_]+$",
        ),
    ],
    page_number: Annotated[
        int,
        FastAPIPath(ge=1, le=1000),
    ],
    http_request: Request,
):
    """V3 Phase 4 — serve a per-page rendered PNG.

    The rendering pipeline already stores per-page ``data_uri`` strings
    on each page in ``state["page_images"]``; this endpoint extracts
    the requested page, decodes the data URI, and returns raw PNG
    bytes with ``image/png`` content-type.

    Returns 404 when:
    * no orchestrator with a checkpointer is available (the runtime
      isn't configured to retain document state across requests);
    * the requested processing_id has no checkpoint;
    * the page_number is out of range.
    """
    import base64

    from fastapi.responses import Response

    if not re.match(r"^[a-zA-Z0-9\-_]{16,64}$", processing_id):
        raise HTTPException(status_code=400, detail="Invalid processing ID format")

    saved = get_result_store().get(processing_id)
    if saved:
        if not result_visible_to(saved, *_document_owner(http_request)):
            raise HTTPException(status_code=404, detail="Document not found.")
        source = _source_path(saved)
        if not source or source.suffix.lower() != ".pdf":
            raise HTTPException(status_code=404, detail="Source page is unavailable.")
        import pymupdf

        with pymupdf.open(source) as document:
            if page_number > len(document):
                raise HTTPException(status_code=404, detail="Page not found.")
            raw_bytes = document[page_number - 1].get_pixmap(dpi=120).tobytes("png")
        return Response(content=raw_bytes, media_type="image/png")

    if not result_visible_to({}, *_document_owner(http_request)):
        raise HTTPException(status_code=404, detail="Document not found.")
    orch = getattr(http_request.app.state, "orchestrator", None)
    if orch is None:
        raise HTTPException(
            status_code=404,
            detail="Document state retrieval not available in this deployment",
        )

    state = orch.get_checkpoint_state(processing_id)
    if state is None:
        raise HTTPException(
            status_code=404,
            detail=f"Document not found: {processing_id}",
        )

    page_images = state.get("page_images", []) or []
    target_page = next(
        (p for p in page_images if int(p.get("page_number", 0)) == page_number),
        None,
    )
    if target_page is None:
        raise HTTPException(
            status_code=404,
            detail=f"Page {page_number} not found for document {processing_id}",
        )

    data_uri = target_page.get("data_uri") or target_page.get("base64_encoded", "")
    if not data_uri:
        raise HTTPException(status_code=404, detail="Page image not available")

    # Strip the ``data:image/png;base64,`` prefix when present.
    if data_uri.startswith("data:"):
        _, _, b64 = data_uri.partition(",")
    else:
        b64 = data_uri
    try:
        raw_bytes = base64.b64decode(b64)
    except Exception:
        raise HTTPException(status_code=500, detail="Page image decode failed") from None

    return Response(content=raw_bytes, media_type="image/png")


@router.get(
    "/documents/{processing_id}/provenance",
    summary="Get provenance map (V3 Phase 4)",
    description=(
        "Return the per-field provenance map for a previously-processed "
        "document. Used by the click-to-source UI for lazy-loading the "
        "audit timeline without pulling the full extraction payload."
    ),
)
def get_document_provenance(
    processing_id: Annotated[
        str,
        FastAPIPath(
            min_length=16,
            max_length=64,
            pattern=r"^[a-zA-Z0-9\-_]+$",
        ),
    ],
    http_request: Request,
) -> dict[str, Any]:
    """V3 Phase 4 — serve the per-field provenance dict.

    Reads ``merged_extraction_v2`` from checkpointed state, unwraps
    each ``FieldValue`` envelope, and returns the flat
    ``{field_name: Provenance.to_serialisable()}`` map. Empty map
    when the document was processed under the legacy single-VLM
    engine without dual-write enabled.
    """
    if not re.match(r"^[a-zA-Z0-9\-_]{16,64}$", processing_id):
        raise HTTPException(status_code=400, detail="Invalid processing ID format")

    state = get_result_store().get(processing_id)
    if state and not result_visible_to(state, *_document_owner(http_request)):
        raise HTTPException(status_code=404, detail="Document not found.")
    if state is None and result_visible_to({}, *_document_owner(http_request)):
        orch = getattr(http_request.app.state, "orchestrator", None)
        state = orch.get_checkpoint_state(processing_id) if orch else None
    if state is None:
        raise HTTPException(
            status_code=404,
            detail=f"Document not found: {processing_id}",
        )

    from src.pipeline.provenance import unwrap_provenance

    merged_v2 = state.get("merged_extraction_v2") or {}
    if not isinstance(merged_v2, dict):
        merged_v2 = {}

    out: dict[str, dict[str, Any]] = {}
    for field_name, wrapper in merged_v2.items():
        prov = unwrap_provenance(wrapper)
        if prov is None:
            continue
        out[field_name] = prov.to_serialisable()

    return {
        "processing_id": processing_id,
        "engine": state.get("extraction_engine", "legacy"),
        "field_count": len(out),
        "fields": out,
    }


@router.post(
    "/documents/{processing_id}/preview",
    response_model=PreviewResponse,
    summary="Preview specific document",
    description="Generate preview for a specific processing ID.",
)
async def preview_document(
    processing_id: str,
    http_request: Request,
    style: PreviewStyleEnum = PreviewStyleEnum.DETAILED,
    mask_phi: bool = False,
) -> PreviewResponse:
    """
    Generate preview for a specific document.

    Args:
        processing_id: Processing ID to preview.
        http_request: HTTP request object.
        style: Preview style.
        mask_phi: Whether to mask PHI fields.

    Returns:
        Markdown formatted preview.

    Raises:
        HTTPException: If processing ID not found.
    """
    request = PreviewRequest(
        processing_id=processing_id,
        style=style,
        mask_phi=mask_phi,
    )
    return await generate_preview(request, http_request)
