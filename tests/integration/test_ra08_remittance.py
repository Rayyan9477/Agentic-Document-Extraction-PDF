from pathlib import Path

import pymupdf
import pytest

from scripts.inspect_era_pdf import inspect_pdf
from src.export.era_testing import create_run, export_test_draft
from src.pipeline.era_eob import PRESETS, SCAN_STANDARD_FIELDS, project_eob_draft
from src.pipeline.era_scan import evaluate_remittance_scan


_SOURCE = Path(__file__).resolve().parents[2] / "data" / "Testing" / "scanned_pdf" / "RA08_fax_degraded.pdf"


@pytest.mark.skipif(not _SOURCE.is_file(), reason="Synthetic RA08 scan is not installed")
def test_fax_ocr_recovers_amounts_and_provider_label_and_exports_a_verified_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr("src.export.era_testing.APPROVED_ROOT", tmp_path.resolve())
    raw = _SOURCE.read_bytes()
    stages = {}
    report = evaluate_remittance_scan(raw, _SOURCE.name, use_vision=False, audit=stages)
    claim, = report["claims"]
    assert [claim[key] for key in ("charges", "allowed_amount", "adjusted", "paid", "patient_share")] == [
        "282.50", "182.00", "100.50", "0.00", "182.00",
    ]
    details = claim["details"]
    assert details["provider_id"][0] == "TEST-P0008"
    assert details["claim_status_label"] == details["payment_method"][0] == "No payment"
    first, second = details["service_lines"]
    assert first["adjusted"][0] == "34.00" and second["adjusted"][0] == "66.50"
    assert first["evidence"]["adjusted"]["evidence"][0]["method"] == "ocr_crop"
    assert details["evidence"]["charges"]["origin"] == "extracted"
    assert all(item["status"] == "passed" for item in claim["financial_validation"] + report["transaction"]["validation"])

    fields = [*PRESETS["standard"]["fields"], *SCAN_STANDARD_FIELDS]
    masked = project_eob_draft(report, fields, hide_identifiers=True)
    stages["initial"] = project_eob_draft(stages["initial"], fields, hide_identifiers=True)
    index = export_test_draft(tmp_path, create_run(tmp_path), raw, masked, stages=stages)
    pdf = tmp_path / index["pdf"][0]
    inspection = inspect_pdf(pdf, masked["claims"][0])
    assert inspection == {"pages": 1, "service_rows_checked": 2, "issues": []}
    with pymupdf.open(pdf) as rendered:
        text = rendered[0].get_text()
    assert "$282.50" in text and "$34.00" in text
    assert "Avery Quinn" not in text and "TEST-P0008" not in text
    for key in ("json", "validation", "initial", "secondary"):
        recorded = (tmp_path / index[key]).read_text(encoding="utf-8")
        assert '"raw"' not in recorded and "TEST-P0008" not in recorded and "Avery Quinn" not in recorded
