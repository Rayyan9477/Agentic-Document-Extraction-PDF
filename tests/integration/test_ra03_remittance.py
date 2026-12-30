"""Verify reported service codes against scanned and native remittance layouts."""

import os
import re
from pathlib import Path
from unittest.mock import Mock, patch

import pymupdf
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes.era_eob import UserResponse, get_current_user, router
from src.pipeline.era_scan import evaluate_remittance_scan


_DATASET = Path(__file__).resolve().parents[2] / "data" / "Testing"


@pytest.mark.parametrize(("filename", "expected"), [
    ("RA02.pdf", [[], [], ["N115"]]),
    ("RA04.pdf", [[], [], []]),
    ("RA07.pdf", [["N115"], [], []]),
])
def test_native_remittance_layouts_use_line_remarks_and_skip_legend(filename, expected):
    path = _DATASET / "clean_pdf" / filename
    if not path.is_file():
        pytest.skip("Synthetic remittance dataset is unavailable")
    report = evaluate_remittance_scan(path.read_bytes(), path.name, use_vision=False)
    lines = [line for claim in report["claims"] for line in claim["details"]["service_lines"]]
    assert [[remark for remark, _ in line["remarks"]] for line in lines] == expected
    assert all(check["status"] == "passed" for claim in report["claims"] for check in claim["financial_validation"])


@pytest.mark.skipif(os.environ.get("RUN_RA03_LIVE") != "1", reason="Requires the synthetic scan and a running LM Studio vision model")
def test_ra03_fax_download_preserves_service_finances_and_places_reported_codes_on_each_row():
    path = _DATASET / "scanned_pdf" / "RA03_fax_degraded.pdf"
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_current_user] = lambda: UserResponse(
        user_id="ra03-regression", username="synthetic", email="synthetic@example.com", roles=[], permissions=["phi:view"],
    )
    redis = Mock()
    with (
        TestClient(app) as client,
        patch("src.api.routes.era_eob.celery_app", Mock(backend=Mock(client=redis))),
        patch("src.api.routes.era_eob.protect_document", return_value=False),
    ):
        response = client.post("/era-eob/draft", files={"file": (path.name, path.read_bytes(), "application/pdf")})
        assert response.status_code == 200
        draft = response.json()
        claim, = draft["claims"]
        assert claim["status_label"] == "Denied" and draft["download_masks_identifiers"]
        fields = {field["id"]: field["entries"] for field in claim["fields"]}
        keys = ("charges", "allowed_amount", "adjusted", "paid", "patient_share")
        assert [fields[key][0]["value"] for key in keys] == ["$342.50", "$0.00", "$342.50", "$0.00", "$0.00"]
        assert all(check["status"] == "passed" for check in claim["financial_validation"])
        assert len(draft["transaction"]["validation"]) == 3
        assert all(check["status"] == "passed" for check in draft["transaction"]["validation"])
        assert fields["remarks"] == []
        assert [column["id"] for column in claim["service_table"]["columns"]][-2:] == ["adjustments", "remarks"]
        expected_rows = [("99203", "$155.00"), ("36415", "$187.50")]
        for row, (procedure, charge) in zip(claim["service_table"]["rows"], expected_rows, strict=True):
            keys = ("procedure", "charges", "allowed", "adjusted", "paid", "patient_share", "adjustments", "remarks")
            assert [row[key][0]["value"] for key in keys] == [procedure, charge, "$0.00", charge, "$0.00", "$0.00", "CO-50", "N115"]
            assert len(row["adjustments"]) == len(row["remarks"]) == 1
            assert row["remarks"][0]["evidence"][0]["page"] == 1
        first, second = claim["service_table"]["rows"]
        assert first["adjustments"][0]["evidence"][0]["method"] == "ocr_crop"
        assert first["remarks"][0]["evidence"][0]["bbox"][1] < second["remarks"][0]["evidence"][0]["bbox"][1]

        redis.get.return_value = redis.set.call_args.args[1]
        downloaded = client.get(f"/era-eob/scans/{draft['draft_id']}/download")
        assert downloaded.status_code == 200
        with pymupdf.open(stream=downloaded.content, filetype="pdf") as pdf:
            assert len(pdf) == 1
            text = pdf[0].get_text()
        assert "Riley Thorne" not in text and "Hidden by privacy settings" in text
        assert "Draft only. Not a bill." in text and "$342.50" in text
        table = text.split("Service lines\n", 1)[1]
        markers = list(re.finditer(r"(?m)^(99203|36415)\n", table))
        assert [marker[1] for marker in markers] == [procedure for procedure, _ in expected_rows]
        for index, (marker, (_, charge)) in enumerate(zip(markers, expected_rows, strict=True)):
            end = markers[index + 1].start() if index + 1 < len(markers) else len(table)
            service_text = table[marker.end():end]
            assert re.findall(r"\$[\d,]+\.\d{2}", service_text) == [charge, "$0.00", charge, "$0.00", "$0.00"]
            assert service_text.count("CO-50") == service_text.count("N115") == 1
        if output_dir := os.environ.get("RA03_OUTPUT_DIR"):
            output = Path(output_dir)
            output.mkdir(parents=True, exist_ok=True)
            (output / "RA03-corrected-claim-1.pdf").write_bytes(downloaded.content)
