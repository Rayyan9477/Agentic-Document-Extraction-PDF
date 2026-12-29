import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.models import BatchProcessRequest, ProcessRequest
from src.pipeline.document_job import (
    ExtractionCancelled,
    ExtractionDeadlineExceeded,
    export_document_result,
    extract_document_job,
    protect_result,
    run_with_deadline,
)
from src.pipeline.runner import PipelineRunner
from src.queue.task_history import remember_task_completion, request_task_cancellation
from src.queue.tasks import batch_process_task, process_document_task
from src.security.path_validator import SecurePathValidator
from src.storage.result_store import ResultStore, result_visible_to


def test_download_saved_result_and_reprocess_with_original_options(tmp_path: Path) -> None:
    app = create_app()
    client = TestClient(app)
    source = tmp_path / "source.pdf"
    source.write_bytes(b"%PDF-1.4")
    store = ResultStore(tmp_path / "results")
    processing_id = "extract_queue_example"
    store.save(processing_id, {
        "processing_id": processing_id,
        "status": "completed",
        "pdf_path": str(source),
        "merged_extraction": {"invoice_total": {"value": 42}},
        "_job": {
            "tenant_id": "default", "user_id": None, "source_path": str(source),
            "document_name": "source.pdf", "options": {"extraction_mode": "single", "priority": "high"},
        },
    })
    store.save("extract_other_account", {
        "processing_id": "extract_other_account", "status": "completed",
        "_job": {"tenant_id": "default", "user_id": "different-account"},
    })
    with (
        patch("src.api.routes.documents.get_result_store", return_value=store),
        patch(
            "src.api.routes.documents._pdf_validator",
            SecurePathValidator(
                allowed_directories=[str(tmp_path)], allowed_extensions=[".pdf"], allow_absolute_paths=True
            ),
        ),
        patch("src.queue.is_redis_available", return_value=True),
        patch("src.queue.task_history.submit_document_task") as submit,
    ):
        submit.return_value.id = "new-task"
        assert [row["processing_id"] for row in client.get("/api/v1/documents").json()] == [processing_id]
        assert client.get("/api/v1/documents/extract_other_account").status_code == 404
        details = client.get(f"/api/v1/documents/{processing_id}")
        assert details.json()["data"]["invoice_total"] == 42
        download = client.get(f"/api/v1/documents/{processing_id}/export?format=json")
        assert download.status_code == 200
        assert "42" in download.text
        retry = client.post(f"/api/v1/documents/{processing_id}/reprocess")
        assert retry.json()["task_id"] == "new-task"
        assert submit.call_args.kwargs["priority"] == "high"
        assert submit.call_args.kwargs["extraction_mode"] == "single"


def test_protected_result_excludes_original_copies_from_storage_and_exports(tmp_path: Path) -> None:
    state = {
        "processing_id": "extract_protected_record",
        "status": "completed",
        "pdf_path": "Jane Example.pdf",
        "merged_extraction": {
            "patient_name": {"value": "Jane Example"},
            "invoice_total": {"value": 42},
        },
        "page_extractions": [{"raw_response": "Jane Example"}],
        "validation": {"details": "Jane Example"},
        "field_metadata": {"patient_name": {"value": "Jane Example", "confidence": 0.9}},
    }
    with patch("src.security.phi_redactor.PHIRedactor.from_settings") as redactor:
        redactor.return_value.redact_record.side_effect = lambda fields: fields
        protected = protect_result(state)
    assert protected["merged_extraction"]["invoice_total"]["value"] == 42
    assert protected["phi_protected"]
    store = ResultStore(tmp_path / "results")
    assert "Jane Example" not in store.save(state["processing_id"], protected).read_text()
    for kind, suffix in (("json", ".json"), ("markdown", ".md"), ("excel", ".xlsx")):
        artifact = tmp_path / f"export{suffix}"
        export_document_result(protected, kind, artifact)
        if suffix == ".xlsx":
            with ZipFile(artifact) as archive:
                assert all(b"Jane Example" not in archive.read(name) for name in archive.namelist())
        else:
            assert "Jane Example" not in artifact.read_text(encoding="utf-8")
    assert not result_visible_to({"_job": {"tenant_id": "other", "user_id": "a"}}, "default", "a")


def test_hard_deadline_is_enforced_without_celery_signals() -> None:
    with pytest.raises(ExtractionDeadlineExceeded):
        run_with_deadline(0.01, pdf_path="unused.pdf")


@pytest.mark.parametrize("deadline", [30, None])
def test_active_cancellation_kills_the_extraction_process(deadline: float | None) -> None:
    with (
        patch("src.pipeline.document_job.subprocess.Popen") as popen,
        patch("src.pipeline.document_job._stop_extraction") as stop,
    ):
        process = popen.return_value.__enter__.return_value
        process.communicate.side_effect = subprocess.TimeoutExpired("worker", 0.5)
        cancelled = Mock(side_effect=[False, True])
        with pytest.raises(ExtractionCancelled):
            run_with_deadline(deadline, is_cancelled=cancelled, pdf_path="invoice.pdf")
        stop.assert_called_once_with(process)


@pytest.mark.parametrize("initial, expected", [("pending", "cancelled"), ("processing", "cancelling")])
def test_cancellation_state_is_persisted_and_cannot_reenter_processing(initial: str, expected: str) -> None:
    backend = MagicMock()
    transaction = MagicMock()
    transaction.exists.return_value = True
    transaction.mget.return_value = [json.dumps({"status": initial}), None]
    backend.client.transaction.side_effect = lambda operation, *keys, **kwargs: operation(transaction)

    with patch("src.queue.task_history.celery_app", Mock(backend=backend)):
        state = request_task_cancellation("task-id")
        assert state["status"] == expected
        transaction.get.return_value = transaction.set.call_args.args[1]
        assert remember_task_completion("task-id", "PROCESSING", None) is False
        assert remember_task_completion("task-id", "SUCCESS", {"status": "cancelled"}) is True

    assert json.loads(transaction.set.call_args.args[1])["status"] == "cancelled"


def test_worker_records_deadline_as_terminal_failure(tmp_path: Path) -> None:
    source = tmp_path / "invoice.pdf"
    source.touch()
    with (
        patch("src.pipeline.document_job.run_with_deadline", side_effect=ExtractionDeadlineExceeded("Deadline reached")),
        patch("src.queue.tasks._update_task_state"),
        patch("src.queue.tasks.remember_task_completion") as remember,
    ):
        task = process_document_task.apply(args=(str(source),), task_id="deadline-job")
    assert task.result["status"] == "failed"
    assert task.result["errors"] == ["Deadline reached"]
    assert remember.call_args.args[0] == "deadline-job"


@pytest.mark.parametrize("result_timeout", [None, 30])
def test_batch_processes_children_inline_and_honors_stop_on_error(result_timeout: int | None) -> None:
    with (
        patch("src.queue.tasks.process_document_task.apply") as child,
        patch("src.queue.tasks._update_task_state"),
        patch("src.queue.tasks.remember_task_completion"),
        patch("src.pipeline.document_job.extraction_deadline", return_value=None),
    ):
        child.return_value.successful.return_value = True
        child.return_value.result = {"status": "failed", "errors": ["Extraction failed."]}
        completed = batch_process_task.apply(
            kwargs={
                "pdf_paths": ["one.pdf", "two.pdf"], "output_dir": "output",
                "stop_on_error": True, "result_timeout": result_timeout,
            },
            task_id="batch-example",
        )
    assert completed.result["status"] == "failed"
    assert completed.result["failed"] == 1
    child.assert_called_once()
    deadline = child.call_args.kwargs["kwargs"]["deadline_seconds"]
    if result_timeout is None:
        assert deadline is None
    else:
        assert 0 < deadline <= result_timeout


def test_selected_schema_is_passed_to_single_and_multi_record_engines() -> None:
    with patch("src.pipeline.runner.PipelineRunner") as runner:
        instance = runner.return_value
        instance.extract_from_pdf.return_value = {"processing_id": "extract_named_schema", "status": "completed"}
        instance.extract_multi_record.return_value.total_records = 0
        instance.extract_multi_record.return_value.records = []
        instance.extract_multi_record.return_value.to_dict.return_value = {}
        extract_document_job("invoice.pdf", schema_name="invoice", extraction_mode="single")
        extract_document_job("invoice.pdf", schema_name="invoice", extraction_mode="multi")
    assert instance.extract_from_pdf.call_args.kwargs["custom_schema"]["name"] == "invoice"
    multi_schema = instance.extract_multi_record.call_args.kwargs["schema_override"]
    assert multi_schema["schema_id"] == "invoice"
    assert multi_schema["fields"][0]["field_name"]


X12_845 = (
    b"ISA*00*          *00*          *ZZ*SENDER         *ZZ*RECEIVER       *260101*1200*^*00501*000000001*0*T*:~"
    b"GS*PA*SENDER*RECEIVER*20260101*1200*1*X*005010~ST*845*0001~SE*2*0001~GE*1*1~IEA*1*000000001~"
)


@pytest.mark.parametrize("suffix", [".845", ".edi", ".x12"])
def test_x12_formats_reach_pipeline_preprocessing(tmp_path: Path, suffix: str) -> None:
    source = tmp_path / f"transaction{suffix.upper()}"
    source.write_bytes(b"\xef\xbb\xbf" + X12_845)
    assert ProcessRequest(pdf_path=str(source)).pdf_path == str(source)
    assert BatchProcessRequest(pdf_paths=[str(source)], output_dir="output").pdf_paths == [str(source)]
    pages = PipelineRunner(enable_checkpointing=False)._load_and_convert_file(str(source))
    assert pages[0]["data_uri"].startswith("data:image/png;base64,")
    assert "ST*845*0001" in pages[0]["text_content"]


@pytest.mark.parametrize("suffix", [".pdf", ".845", ".edi", ".x12"])
def test_upload_passes_priority_and_options_through_to_worker_and_download(tmp_path: Path, suffix: str) -> None:
    client = TestClient(create_app())
    store = ResultStore(tmp_path / "results")
    extracted = {
        "processing_id": "extract_upload_roundtrip",
        "status": "completed",
        "pdf_path": "",
        "phi_protected": True,
        "merged_extraction": {"invoice_total": {"value": 42}},
    }

    def publish(*, kwargs, task_id, priority, headers):
        assert priority == 0
        assert headers["document_job"]["document_name"] == "Protected document"
        assert kwargs["schema_name"] == "invoice"
        assert kwargs["extraction_mode"] == "single"
        assert kwargs["mask_phi"]
        return process_document_task.apply(kwargs=kwargs, task_id=task_id, headers=headers)

    backend = MagicMock()
    with (
        patch("tempfile.gettempdir", return_value=str(tmp_path)),
        patch("src.storage.result_store._result_store", store),
        patch("src.queue.is_redis_available", return_value=True),
        patch("src.queue.task_history.celery_app", Mock(backend=backend)),
        patch("src.queue.process_document_task.apply_async", side_effect=publish),
        patch("src.queue.tasks._update_task_state"),
        patch("src.queue.tasks.remember_task_completion"),
        patch("src.pipeline.document_job.run_with_deadline", return_value=extracted) as run,
        patch("src.pipeline.document_job.write_requested_exports", return_value={}),
    ):
        response = client.post(
            "/api/v1/documents/upload",
            files={
                "file": (
                    f"Private Invoice{suffix}",
                    b"%PDF-1.4" if suffix == ".pdf" else X12_845,
                    "application/pdf" if suffix == ".pdf" else "application/edi-x12",
                )
            },
            data={"schema_name": "invoice", "extraction_mode": "single", "priority": "high", "mask_phi": "true"},
        )
        assert response.status_code == 200
        assert run.call_args.kwargs["protect_phi"]
        assert not Path(run.call_args.kwargs["pdf_path"]).exists()
        documents = client.get("/api/v1/documents").json()
        assert documents[0]["document_name"] == "Protected document"
        download = client.get("/api/v1/documents/extract_upload_roundtrip/export?format=json")
        assert download.status_code == 200 and "42" in download.text
        assert client.post("/api/v1/documents/extract_upload_roundtrip/reprocess").status_code == 409
