"""Live regression for the synthetic degraded RA01 PDF and both downloaded drafts."""

import os
import re
from pathlib import Path
from unicodedata import normalize
from unittest.mock import Mock, patch

import pymupdf
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes.era_eob import UserResponse, get_current_user, router


def _assert_pdf_service_rows(text, lines):
    table = text.split("Service lines\n", 1)[1]
    markers = list(re.finditer(r"(?m)^(\d{5})\n", table))
    assert [row[1] for row in markers] == [line[0] for line in lines]
    for index, (marker, line) in enumerate(zip(markers, lines, strict=True)):
        tail = markers[index + 1].start() if index + 1 < len(markers) else len(table)
        row_text = table[marker.end():tail]
        assert re.findall(r"\$[\d,]+\.\d{2}", row_text) == list(line[1:-1])
        assert all(code in row_text for code in line[-1])


@pytest.mark.skipif(os.environ.get("RUN_RA01_LIVE") != "1", reason="Requires the synthetic fixture and a running LM Studio vision model")
@pytest.mark.parametrize(("directory", "suffix", "media_type"), [("scanned_pdf", "pdf", "application/pdf"), ("scan_images", "png", "image/png")])
def test_ra01_hard_scan_and_both_downloads(directory, suffix, media_type):
    path = Path(__file__).resolve().parents[2] / "data" / "Testing" / directory / f"RA01_hard_scan.{suffix}"
    app = FastAPI()
    app.include_router(router)
    user = UserResponse(
        user_id="ra01-regression", username="synthetic", email="synthetic@example.com", roles=[],
        permissions=["phi:view", "document:export", "phi:export"],
    )
    app.dependency_overrides[get_current_user] = lambda: user
    redis = Mock()
    with (
        TestClient(app) as client,
        patch("src.api.routes.era_eob.celery_app", Mock(backend=Mock(client=redis))),
        patch("src.api.routes.era_eob.protect_document", return_value=False),
    ):
        response = client.post("/era-eob/draft", files={"file": (path.name, path.read_bytes(), media_type)})
        assert response.status_code == 200
        draft = response.json()
        assert draft["outcome"] == "needs_review" and not draft["can_finalize"]
        totals = draft["transaction"]["calculated_claim_totals"]
        assert {key: amount["value"] for key, amount in totals.items()} == {
            "charges": "437.50", "allowed_amount": "258.00", "paid": "216.00", "adjusted": "179.50", "patient_share": "42.00",
        }
        assert all(amount["origin"] == "calculated" for amount in totals.values())
        assert {check["rule"]: check["status"] for check in draft["transaction"]["validation"]} == {
            "transaction_charges_vs_claims": "passed", "transaction_paid_vs_claims": "passed",
            "transaction_patient_share_vs_claims": "passed",
        }
        assert len(draft["claims"]) == 2
        expected = [
            ("Morgan Vale", "TST-26001-01", ["$282.50", "$173.00", "$109.50", "$148.00", "$25.00"], [
                ("99214", "$187.50", "$112.00", "$75.50", "$112.00", "$0.00", ["CO-45"]),
                ("80053", "$95.00", "$61.00", "$34.00", "$36.00", "$25.00", ["CO-45", "PR-3"]),
            ]),
            ("Jordan Fenwick", "TST-26001-02", ["$155.00", "$85.00", "$70.00", "$68.00", "$17.00"], [
                ("80053", "$155.00", "$85.00", "$70.00", "$68.00", "$17.00", ["CO-45", "PR-2"]),
            ]),
        ]
        redis.get.return_value = redis.set.call_args.args[1]
        for number, (claim, (patient, reference, money, lines)) in enumerate(zip(draft["claims"], expected, strict=True), 1):
            fields = {field["id"]: field["entries"] for field in claim["fields"]}
            assert fields["patient_name"][0]["value"] == patient
            assert fields["reference"][0]["value"] == reference
            assert fields["payer"][0]["value"] == "Juniper Harbor Health Plan"
            assert fields["payee"][0]["value"] == "Willow Creek Family Clinic"
            assert fields["payment_method"][0]["value"] == "EFT"
            assert fields["remarks"] == []
            assert "remarks" not in {column["id"] for column in claim["service_table"]["columns"]}
            if number == 1:
                assert fields["copay"][0]["value"] == "$25.00"
                assert fields["copay"][0]["origin"] == "calculated"
                assert any("PR-3" in entry["raw"] for entry in fields["copay"][0]["evidence"])
            if suffix == "pdf" or number == 1:
                assert claim["status_label"] == "Processed"
            assert [fields[key][0]["value"] for key in ("charges", "allowed_amount", "adjusted", "paid", "patient_share")] == money
            assert fields["patient_share"][0]["evidence"][0]["method"] == "ocr"
            assert all(check["status"] == "passed" for check in claim["financial_validation"])
            for row, expected_line in zip(claim["service_table"]["rows"], lines, strict=True):
                assert tuple(row[key][0]["value"] for key in ("procedure", "charges", "allowed", "adjusted", "paid", "patient_share")) == expected_line[:-1]
                assert [entry["value"] for entry in row["adjustments"]] == expected_line[-1]

            pdf = client.get(f"/era-eob/scans/{draft['draft_id']}/download?claim_number={number}")
            assert pdf.status_code == 200
            with pymupdf.open(stream=pdf.content, filetype="pdf") as document:
                text = "\n".join(page.get_text() for page in document)
                assert len(document) == 1
            assert patient in text and reference in text and "Draft only. Not a bill." in text
            assert all(value in text for value in money)
            _assert_pdf_service_rows(text, lines)
            assert "EFT" in text
            if number == 1:
                assert "Copayment $25.00 Classified from printed patient responsibility and PR-3." in " ".join(normalize("NFKC", text).split())
            assert expected[2 - number][0] not in text and expected[2 - number][1] not in text
            assert "$134.50" not in text
            permissions = user.permissions
            user.permissions = ["phi:view"]
            masked = client.get(f"/era-eob/scans/{draft['draft_id']}/download?claim_number={number}")
            user.permissions = permissions
            assert masked.status_code == 200
            with pymupdf.open(stream=masked.content, filetype="pdf") as document:
                masked_text = document[0].get_text()
                assert len(document) == 1
            assert patient not in masked_text and reference not in masked_text and "Hidden by privacy settings" in masked_text
            assert all(value in masked_text for value in money) and "EFT" in masked_text
            _assert_pdf_service_rows(masked_text, lines)
            if number == 1:
                assert "Copayment $25.00 Classified from printed patient responsibility and PR-3." in " ".join(normalize("NFKC", masked_text).split())
            output_dir = os.environ.get("RA01_OUTPUT_DIR")
            if output_dir and suffix == "pdf":
                output = Path(output_dir)
                output.mkdir(parents=True, exist_ok=True)
                (output / f"RA01-corrected-claim-{number}.pdf").write_bytes(masked.content)
