import json
from dataclasses import replace
from io import BytesIO
from unittest.mock import Mock, patch

import numpy as np
import pymupdf
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from src.api.routes.era_eob import UserResponse, get_current_user, router
from src.export.era_eob import render_eob_html, render_eob_pdf
from src.pipeline.era_scan import (
    MAX_SCAN_PAGES,
    ScanInputError,
    _crop_candidates,
    evaluate_remittance_scan,
)
from src.pipeline.remittance_layout import parse_page
from src.pipeline.remittance_report import assemble_report
from src.validation.remittance import Evidence, read_amount, reconcile_claim, reconcile_transaction


def _image(format_name: str = "PNG") -> bytes:
    output = BytesIO()
    Image.new("RGB", (32, 48), "white").save(output, format=format_name)
    return output.getvalue()


def _pdf(pages: int = 1, *, claim: bool = False) -> bytes:
    with pymupdf.open() as document:
        for _ in range(pages):
            sheet = document.new_page()
            if claim:
                lines = ["Patient: Example Patient", "Claim reference: SCAN-01", "Claim status: Denied",
                         "Currency: USD", "Provider charges: $130.00", "Plan paid: $0.00", "Patient responsibility: $25.00"]
                for row, text in enumerate(lines, 1):
                    sheet.insert_text((45, 45 + 18 * row), text)
        return document.tobytes()


def _cell(text, x, y, page=1):
    return Evidence(text, page, (x, y, x + len(text) * 5, y + 10), "pdf_text")


def _table(headers, values, page=1):
    positions = (30, 110, 175, 257, 342, 420, 530, 605)
    return [_cell(text, x, y, page) for y, row in [(90, headers), *[(105 + i * 16, row) for i, row in enumerate(values)]]
            for x, text in zip(positions, row, strict=True) if text]


def test_financial_checks_use_explicit_pr_and_never_infer_it_from_the_residual():
    header = ("DOS", "HCPCS", "Billed", "Allowed", "Write-off", "PAT RESP", "Benefit Paid", "Group/Reason")
    lines = [
        ("2026-12-04", "99214", "150.00", "100.00", "50.00", "20.00", "80.00", "CO-45 / PR-3 20.00"),
        ("Claim total", "", "150.00", "100.00", "50.00", "20.00", "80.00", ""),
    ]
    cells = [_cell("Patient: Example", 30, 30), _cell("Claim: ABC-01", 300, 30), *_table(header, lines)]
    report = assemble_report([parse_page(cells, 1)], [{"code": "verify_scan_against_source"}])
    claim = report["claims"][0]
    assert claim["patient_share"] == "20.00"
    assert claim["details"]["copay"][0] == "20.00"
    assert claim["details"]["evidence"]["copay"]["origin"] == "calculated"
    assert all(check["status"] == "passed" for check in claim["financial_validation"])
    assert any(check["rule"] == "service_patient_vs_pr_adjustments" for check in claim["financial_validation"])
    assert {item["group"]: item["amount"] for item in claim["details"]["service_lines"][0]["adjustments"]} == {"CO": None, "PR": "20.00"}

    del cells[next(i for i, cell in enumerate(cells) if cell.text == "20.00" and cell.box[1] == 121)]
    report = assemble_report([parse_page(cells, 1)], [{"code": "verify_scan_against_source"}])
    assert report["claims"][0]["patient_share"] is None
    assert "copay" not in report["claims"][0]["details"]
    assert any(check["requires_review"] for check in report["claims"][0]["financial_validation"])


def test_conflicting_claim_and_secondary_or_reversal_are_not_passing_checks():
    def amount(value):
        return read_amount(Evidence(value, 1, None, "ocr"))

    claim = {"fields": {}, "amounts": {"charges": amount("130.00"), "allowed_amount": amount("80.00"),
              "paid": amount("55.00"), "patient_share": amount("75.00"), "adjusted": amount("50.00")},
              "lines": [], "codes": ["CO-45"]}
    checks = reconcile_claim(claim)
    check = next(item for item in checks if item["status"] == "failed")
    assert (check["actual"], check["expected"], check["discrepancy"]) == ("80.00", "130.00", "-50.00")
    assert check["severity"] == "critical" and check["requires_review"]
    assert check["source_evidence"]
    for status in ("Processed as secondary", "22", "Reversal of previous payment"):
        claim["fields"]["claim_status"] = Evidence(status, 1, None, "ocr")
        assert [check["status"] for check in reconcile_claim(claim)] == ["incomplete"]
    totals, tx_checks = reconcile_transaction({"paid": amount("45.00")}, [claim], complete=True,
                                              provider_adjustments=[amount("-10.00")])
    assert tx_checks[0]["status"] == "passed"
    assert totals["paid"].public()["origin"] == "calculated"
    assert read_amount(Evidence("13450", 1, None, "ocr")) is None


def test_distinct_patients_with_repeated_reference_are_kept_separate():
    def page(number, person, paid):
        return parse_page([_cell(f"Patient: {person}", 30, 30, number),
                           _cell("Claim: DUPLICATE", 300, 30, number),
                           _cell(f"Paid: {paid}", 30, 60, number)], number)

    report = assemble_report([page(1, "Patient A", "10.00"), page(2, "Patient B", "40.00")],
                             [{"code": "verify_scan_against_source"}])
    assert [claim["paid"] for claim in report["claims"]] == ["10.00", "40.00"]
    assert any(issue["code"] == "repeated_scan_claim_reference" for issue in report["issues"])
    with pytest.raises(ScanInputError, match="unlocked PDF"):
        evaluate_remittance_scan(_pdf(MAX_SCAN_PAGES + 1), "too-long.pdf")


def test_repeated_table_headers_and_evidenced_continuation_keep_source_pages():
    header = ("Date of Service", "Procedure Code", "Charges", "Approved Amount", "Adjustment", "PR", "Plan Paid", "Reason Code")
    row = ("2026-11-07", "99214", "150.00", "100.00", "50.00", "20.00", "80.00", "CO-45 / PR-3")
    total = ("Claim Total", "", "300.00", "200.00", "100.00", "40.00", "160.00", "")
    page1 = parse_page([_cell("Patient: Same patient", 30, 30), _cell("Claim: SAME-01", 350, 30), *_table(header, [row])], 1)
    page2 = parse_page([_cell("Patient: Same patient", 30, 30, 2), _cell("Claim: SAME-01", 350, 30, 2),
                        *_table(header, [row, total], 2)], 2)
    report = assemble_report([page1, page2], [{"code": "verify_scan_against_source"}])
    claim, = report["claims"]
    assert claim["paid"] == "160.00"
    assert [line["source"] for line in claim["details"]["service_lines"]] == ["Page 1", "Page 2"]
    assert all(check["status"] == "passed" for check in claim["financial_validation"])


def test_aligned_repeated_headings_recover_printed_amounts_and_transaction_checks():
    header = ("DOS", "CPT", "Billed", "Allowed", "Adjustment", "PAT RESP", "Paid", "Group/Reason")
    damaged = ("DOS", "CPT", "BLLEO", "Allowed", "Adjustment", "PAT RESP", "ovd", "Group/Reason")
    line = ("2026-11-07", "99214", "140.00", "110.00", "30.00", "16.00", "94.00", "CO-45 / PR-3")
    total = ("Claim total", "", *line[2:-1], "")
    second = [_cell("Claim: B-22", 30, 210)]
    second.extend(replace(cell, box=(cell.box[0], cell.box[1] + 150, cell.box[2], cell.box[3] + 150))
                  for cell in _table(header, [line, total]))
    root = [_cell("Payment method EFT", 30, 18), _cell("TOTAL BILLED", 30, 32), _cell("PLAN PAID", 210, 32),
            _cell("$280.00", 30, 44), _cell("$188.00", 210, 44), _cell("Claim: A-11", 30, 65), *_table(damaged, [line, total])]
    partial = parse_page(root, 1)["claims"][0]
    assert not {"charges", "paid"} & partial["amounts"].keys()

    parsed = parse_page([*root, *second], 1)
    report = assemble_report([parsed], [{"code": "verify_scan_against_source"}, {"code": "scan_page_model_failed", "page": 1}])
    claim = report["claims"][0]
    money = ("140.00", "110.00", "30.00", "94.00", "16.00")
    keys = ("charges", "allowed_amount", "adjusted", "paid", "patient_share")
    assert tuple(claim[key] for key in keys) == money
    assert tuple(str(parsed["claims"][0]["lines"][0]["amounts"][key].value) for key in keys) == money
    assert claim["details"]["payment_method"] == ("EFT", "Page 1")
    assert claim["details"]["copay"][0] == "16.00"
    assert [result["status"] for result in report["transaction"]["validation"]] == ["passed", "passed"]


def test_reported_patient_amount_is_not_allocated_between_multiple_unpriced_pr_codes():
    header = ("DOS", "CPT", "Billed", "Allowed", "Adjustment", "PAT RESP", "Paid", "Group/Reason")
    line = ("2026-11-07", "99214", "140.00", "110.00", "30.00", "16.00", "94.00", "CO-45 / PR-2 / PR-3")
    raw = [_cell("Claim: A-11", 30, 65), *_table(header, [line, ("Claim total", "", *line[2:-1], "")])]
    report = assemble_report([parse_page(raw, 1)], [])
    claim, = report["claims"]
    assert claim["patient_share"] == "16.00"
    assert not {"copay", "coinsurance"} & claim["details"].keys()


def test_unreadable_patient_share_is_not_a_vision_refinement_target():
    header = ("DOS", "CPT", "Billed", "Allowed", "Adjustment", "PAT RESP", "Paid", "Group/Reason")
    lines = [("2026-11-07", "99214", "150.00", "100.00", "50.00", "2000", "80.00", "CO-45 / PR-3")]
    cells = [_cell("Patient: Same patient", 30, 30), _cell("Claim: SAME-01", 350, 30), *_table(header, lines)]
    parsed = parse_page(cells, 1)
    line = parsed["claims"][0]["lines"][0]
    assert "patient_share" in line["raw_amounts"] and "patient_share" not in line["amounts"]
    assert all(target.field != "patient_share" for target in _crop_candidates(parsed, np.zeros((400, 800), dtype=np.uint8)))


def test_remark_continuations_are_scoped_to_the_adjacent_service():
    header = ("DOS", "CPT", "Billed", "Allowed", "Adjustment", "PAT RESP", "Paid", "Group/Reason")
    line = ("2026-11-07", "99214", "140.00", "110.00", "30.00", "16.00", "94.00", "CO-45 / PR-3")
    second = (*line[:1], "80053", *line[2:])
    cells = [
        _cell("Claim: REMARKS-01", 30, 65),
        *_table(header, [line, ("Remark. N101", "", "", "", "", "", "", ""), second,
                         ("Remark:", "", "", "", "", "", "", ""),
                         ("", "", "", "", "", "", "", "N130"),
                         ("Unrelated note", "", "", "", "", "", "", ""),
                         ("Remark: N777", "", "", "", "", "", "", "")]),
        _cell("MA18", 72, 153),
        _cell("Adjustment and remark legend", 30, 240),
        _cell("Remark: N999", 30, 256),
    ]
    claim, = parse_page(cells, 1)["claims"]
    assert [[code for code, _ in service["remarks"]] for service in claim["lines"]] == [["N101"], ["MA18", "N130"]]
    assert not claim["remarks"]


def test_dedicated_remark_column_stays_separate_from_adjustments():
    header = ("DOS", "CPT", "Billed", "Allowed", "Adjustment", "PAT RESP", "Paid", "Group/Reason")
    line = ("2026-11-07", "99214", "140.00", "110.00", "30.00", "16.00", "94.00", "CO-45 / PR-3")
    cells = [_cell("Claim: CODES-01", 30, 65), *_table(header, [line]),
             _cell("RARC", 720, 90), _cell("M20, N115", 720, 105)]
    claim, = parse_page(cells, 1)["claims"]
    service, = claim["lines"]
    assert service["codes"] == ["CO-45", "PR-3"]
    assert [code for code, _ in service["remarks"]] == ["M20", "N115"]


@pytest.mark.parametrize(("name", "kind"), [
    ("scan.pdf", "PDF"), ("scan.png", "PNG"), ("scan.jpeg", "JPEG"), ("scan", "PNG"), ("scan.pdf", "JPEG"),
])
@patch("src.pipeline.era_scan.image_spans", return_value=[])
def test_upload_routes_pdf_and_images_to_local_ocr(ocr, name, kind):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_current_user] = lambda: UserResponse(
        user_id="viewer", username="viewer", email="viewer@example.com", roles=[], permissions=[],
    )
    with TestClient(app) as client:
        raw = _pdf() if kind == "PDF" else _image(kind)
        response = client.post("/era-eob/draft", files={"file": (name, raw, "application/octet-stream")})
        assert response.status_code == 200
        assert response.json()["source_kind"] == "scan"
    assert ocr.called


def test_scan_download_uses_saved_claim_and_rechecks_permissions():
    app = FastAPI()
    app.include_router(router)
    user = UserResponse(user_id="owner", username="owner", email="own@example.com", roles=[],
                        permissions=["phi:view", "document:export", "phi:export"])
    app.dependency_overrides[get_current_user] = lambda: user
    redis = Mock()
    with (
        TestClient(app) as client,
        patch("src.api.routes.era_eob.celery_app", Mock(backend=Mock(client=redis))),
        patch("src.api.routes.era_eob.protect_document", return_value=False),
        patch("src.pipeline.era_scan.image_spans") as ocr,
    ):
        response = client.post("/era-eob/draft", files={"file": ("scan.pdf", _pdf(claim=True), "application/pdf")})
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-store"
        draft = response.json()
        assert draft["source_kind"] == "scan" and draft["can_download"] and not draft["can_finalize"]
        path = f"/era-eob/scans/{draft['draft_id']}/download"
        snapshot = redis.set.call_args.args[1]
        redis.get.return_value = snapshot
        assert "base64" not in snapshot
        assert "Example Patient" not in json.dumps(json.loads(snapshot)["masked"])

        full = client.get(path + "?download=html")
        assert full.status_code == 200 and "Example Patient" in full.text and "Page 1" in full.text
        user.permissions = ["phi:view"]
        masked = client.get(path)
        assert masked.status_code == 200
        with pymupdf.open(stream=masked.content, filetype="pdf") as document:
            content = "".join(page.get_text() for page in document)
        assert "Example Patient" not in content and "25.00" in content
        user.user_id = "someone-else"
        assert client.get(path).status_code == 404
        ocr.assert_not_called()


def test_pdf_repeats_table_headers_without_stranding_the_last_row():
    entries = [[{"value": f"LINE-{index:02d}", "source": "Page 1"}] for index in range(15)]
    claim = {"number": 1, "issues": [], "fields": [], "financial_validation": [],
             "service_table": {"columns": [{"id": "procedure", "label": "Procedure"}],
                               "rows": [{"procedure": entry} for entry in entries]}}
    html = render_eob_html(claim, [], False, paginate=True)
    with pymupdf.open(stream=render_eob_pdf(html, 1), filetype="pdf") as document:
        tables = [page.get_text() for page in document if "LINE-" in page.get_text()]
    assert len(tables) == 3
    assert all("Procedure" in table and table.count("LINE-") >= 2 for table in tables)
    assert sum(table.count("LINE-") for table in tables) == len(entries)
