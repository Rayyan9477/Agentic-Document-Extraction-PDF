"""Run queued extraction in a killable process and prepare its stored result."""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import traceback
from collections.abc import Callable
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any


class ExtractionDeadlineExceeded(TimeoutError):
    """The extraction subprocess exceeded the configured deadline."""


class ExtractionCancelled(Exception):
    """The requester stopped the extraction."""


class ExtractionProcessError(RuntimeError):
    """An isolated extraction failed before returning a result."""

    def __init__(self, causes: list[str], location: str = "") -> None:
        self.causes = causes
        self.location = location
        timeout = any("Timeout" in cause for cause in causes)
        super().__init__("The model request timed out during extraction." if timeout else "Document extraction failed.")


def protect_document(mask_phi: bool, phi_mode: bool | None) -> bool:
    from src.config import get_settings

    return mask_phi or (get_settings().phi.enabled if phi_mode is None else phi_mode)


def extraction_deadline() -> int | None:
    from src.config import get_settings

    settings = get_settings().celery
    limits = []
    if settings.task_soft_time_limit:
        limits.append(settings.task_soft_time_limit)
    if settings.task_time_limit:
        limits.append(settings.task_time_limit - 1)
    return min(limits, default=None)


def resolve_document_schema(name: str | None):
    from src.schemas import get_all_schemas

    if name:
        for schema in get_all_schemas():
            if schema.name.casefold() == name.casefold():
                return schema
        raise ValueError("The selected document schema is unavailable.")
    return None


def _stop_extraction(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            # A venv's Python launcher starts a separate interpreter on Windows.
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5,
            )
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except (OSError, subprocess.TimeoutExpired):
        pass
    finally:
        if process.poll() is None:
            process.kill()


def run_with_deadline(
    timeout: float | None, *, is_cancelled: Callable[[], bool] | None = None, **options: Any
) -> dict[str, Any]:
    """Run extraction with optional deadline and cancellation checks on every Celery pool."""
    deadline = monotonic() + timeout if timeout is not None else None
    arguments = json.dumps(options)
    with subprocess.Popen(
        [sys.executable, "-m", "src.pipeline.document_job"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        encoding="utf-8",
        start_new_session=os.name != "nt",
    ) as process:
        try:
            while True:
                if is_cancelled and is_cancelled():
                    raise ExtractionCancelled
                remaining = deadline - monotonic() if deadline is not None else None
                if remaining is not None and remaining <= 0:
                    raise ExtractionDeadlineExceeded(f"Extraction exceeded the {timeout:g}-second deadline.")
                wait_for_child = remaining
                if is_cancelled:
                    wait_for_child = min(remaining, 0.5) if remaining is not None else 0.5
                try:
                    stdout, _ = process.communicate(input=arguments, timeout=wait_for_child)
                    break
                except subprocess.TimeoutExpired:
                    arguments = None
        except BaseException:
            _stop_extraction(process)
            raise
    if process.returncode != 0:
        raise ExtractionProcessError([f"ExitCode{process.returncode}"])
    try:
        payload = json.loads(stdout)
        if "result" in payload and isinstance(payload["result"], dict):
            return payload["result"]
        raise ExtractionProcessError(payload["causes"], payload["location"])
    except (ValueError, TypeError, KeyError) as exc:
        raise ExtractionProcessError(["InvalidWorkerOutput"]) from exc


def _record_values(fields: dict[str, Any]) -> dict[str, Any]:
    return {
        name: value.get("value") if isinstance(value, dict) and "value" in value else value
        for name, value in fields.items()
    }


def protect_result(state: dict[str, Any]) -> dict[str, Any]:
    """Redact canonical values and discard diagnostics that can contain raw copies."""
    from src.security.phi_mask import enforce_mask_phi
    from src.security.phi_redactor import PHIRedactor

    redactor = PHIRedactor.from_settings()

    def mask(fields: dict[str, Any]) -> dict[str, Any]:
        return redactor.redact_record(enforce_mask_phi(fields))

    safe_keys = (
        "processing_id", "status", "start_time", "end_time", "page_count",
        "total_processing_time_ms", "total_vlm_calls", "overall_confidence",
        "requires_human_review", "retry_count",
    )
    protected = {key: state[key] for key in safe_keys if key in state}
    protected.update(
        pdf_path="",
        document_type="document",
        phi_protected=True,
        human_review_reason="Manual verification required." if state.get("requires_human_review") else "",
        errors=["Extraction failed."] if state.get("status") == "failed" else [],
    )
    protected["merged_extraction"] = {
        name: {"value": value}
        for name, value in mask(_record_values(state.get("merged_extraction") or {})).items()
    }
    protected["field_metadata"] = {
        name: {key: info[key] for key in ("confidence", "passes_agree", "validation_passed") if key in info}
        for name, info in (state.get("field_metadata") or {}).items()
        if isinstance(info, dict)
    }
    if "multi_record" in state:
        multi = state["multi_record"]
        protected["multi_record"] = {
            **{key: multi[key] for key in ("total_pages", "total_records", "total_processing_time_ms", "total_vlm_calls")},
            "pdf_path": "",
            "document_type": "document",
            "entity_type": "record",
            "schema": {},
            "records": [
                {
                    **{key: record[key] for key in ("record_id", "page_number", "confidence", "extraction_time_ms")},
                    "primary_identifier": "",
                    "entity_type": "record",
                    "fields": mask(record["fields"]),
                }
                for record in multi["records"]
            ],
        }
    return protected


def extract_document_job(
    pdf_path: str,
    *,
    schema_name: str | None = None,
    extraction_mode: str = "single",
    profile_override: str | None = None,
    modality_override: list[str] | None = None,
    protect_phi: bool = False,
) -> dict[str, Any]:
    from src.agents.orchestrator import generate_processing_id
    from src.pipeline.runner import PipelineRunner

    schema = resolve_document_schema(schema_name)
    schema_def = schema.to_dict() if schema else None
    runner = PipelineRunner(enable_checkpointing=False)

    if extraction_mode in {"multi", "auto"}:
        from src.config import get_extraction_config

        started = datetime.now(UTC).isoformat()
        multi_schema = None
        if schema_def:
            multi_schema = {
                "schema_id": schema.name,
                "fields": [{**field, "field_name": field["name"]} for field in schema_def["fields"]],
            }
        cfg = get_extraction_config()
        multi = runner.extract_multi_record(
            pdf_path,
            schema_override=multi_schema,
            profile_override=profile_override,
            modality_override=modality_override,
            enable_validation=cfg["enable_validation_stage"],
            enable_self_correction=cfg["enable_self_correction"],
            confidence_threshold=cfg["validation_confidence_threshold"],
            enable_consensus=cfg["enable_consensus_for_critical_fields"],
            critical_field_keywords=cfg["critical_field_keywords"],
            max_fields_per_call=cfg["max_fields_per_extraction_call"],
            enable_schema_decomposition=cfg["enable_schema_decomposition"],
            enable_synthetic_examples=cfg["enable_synthetic_few_shot_examples"],
        )
        if extraction_mode == "multi" or multi.records:
            result = {
                "processing_id": generate_processing_id(),
                "status": "completed" if multi.records else "failed",
                "errors": [] if multi.records else ["No records were extracted."],
                "pdf_path": pdf_path,
                "document_type": multi.document_type,
                "selected_schema_name": schema.name if schema else str(multi.schema.get("schema_id", "")),
                "start_time": started,
                "end_time": datetime.now(UTC).isoformat(),
                "page_count": multi.total_pages,
                "total_processing_time_ms": multi.total_processing_time_ms,
                "total_vlm_calls": multi.total_vlm_calls,
                "overall_confidence": (
                    sum(record.confidence for record in multi.records) / multi.total_records
                    if multi.total_records else 0.0
                ),
                "multi_record": multi.to_dict(),
            }
            return protect_result(result) if protect_phi else result

    state = runner.extract_from_pdf(
        pdf_path,
        custom_schema=schema_def,
        profile_override=profile_override,
        modality_override=modality_override,
        phi_mode=False,
    )
    result = dict(state)
    result["page_count"] = len(result.pop("page_images", []))
    if schema:
        result["selected_schema_name"] = schema.name
    return protect_result(result) if protect_phi else result


def export_document_result(state: dict[str, Any], format: str, path: Path) -> None:
    if "multi_record" in state and format != "fhir":
        from src.export.consolidated_export import export_excel, export_json, export_markdown
        from src.extraction.multi_record import DocumentExtractionResult, ExtractedRecord

        multi = state["multi_record"]
        result = DocumentExtractionResult(
            **{**multi, "records": [ExtractedRecord(**item) for item in multi["records"]]},
        )
        {"json": export_json, "excel": export_excel, "markdown": export_markdown}[format](result, path)
        return

    if format == "json":
        from src.export import ExportFormat, export_to_json

        export_to_json(state, path, format=ExportFormat.DETAILED)
    elif format == "excel":
        from src.export import export_to_excel

        export_to_excel(state, path)
    elif format == "markdown":
        from src.export import export_to_markdown

        export_to_markdown(state, path)
    else:
        from src.export.fhir_exporter import export_fhir

        bundle = export_fhir(
            _record_values(state.get("merged_extraction") or {}),
            document_type=state.get("selected_schema_name") or state.get("document_type", ""),
            processing_id=state.get("processing_id"),
        )
        path.write_text(json.dumps(bundle.bundle, ensure_ascii=False), encoding="utf-8")


def write_requested_exports(state: dict[str, Any], format: str, output_dir: str) -> dict[str, str]:
    formats = {
        "json": ("json",), "excel": ("excel",), "markdown": ("markdown",),
        "both": ("json", "excel"), "all": ("json", "excel", "markdown"),
    }
    suffixes = {"json": ".json", "excel": ".xlsx", "markdown": ".md"}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    exported = {}
    for kind in formats[format]:
        path = output / (state["processing_id"] + suffixes[kind])
        export_document_result(state, kind, path)
        exported[kind] = str(path)
    return exported


def _run_child() -> dict[str, Any]:
    with redirect_stdout(sys.stderr):
        try:
            options = json.load(sys.stdin)
            if options.get("protect_phi"):
                logging.disable(logging.CRITICAL)
            return {"result": extract_document_job(**options)}
        except Exception as exc:
            causes = []
            error: BaseException | None = exc
            while error is not None and len(causes) < 8:
                causes.append(type(error).__name__)
                error = error.__cause__ or error.__context__
            frames = traceback.extract_tb(exc.__traceback__)
            last = frames[-1]
            # Exclude exception messages and frame locals, which can include document data.
            return {"causes": causes, "location": f"{Path(last.filename).name}:{last.lineno}"}


if __name__ == "__main__":
    json.dump(_run_child(), sys.stdout, default=str)
