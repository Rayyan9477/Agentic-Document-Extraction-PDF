import hashlib
import json
from pathlib import Path
from unicodedata import normalize
from unittest.mock import Mock, patch

import pymupdf
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes.auth import UserResponse, get_current_user, get_rbac_manager
from src.api.routes.era_eob import router
from src.export.era_eob import render_eob_html, render_eob_pdf
from src.export.era_testing import testing_root as resolve_testing_root
from src.pipeline.era_eob import PRESETS, build_eob_draft, resolve_instructions, select_fields
from src.security.rbac import Role, User


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "era835"
PAID = (FIXTURES / "paid.835").read_text(encoding="utf-8")


def test_testing_export_is_opt_in_and_saves_all_claims_without_identifiers(tmp_path, monkeypatch):
    monkeypatch.setattr("src.export.era_testing.APPROVED_ROOT", tmp_path.resolve())
    monkeypatch.delenv("ERA_TESTING_ROOT", raising=False)
    monkeypatch.delenv("ERA_TESTING_EXPORT", raising=False)
    monkeypatch.setattr("src.api.routes.era_eob.protect_document", lambda *_: False)
    with pytest.raises(ValueError, match="outside the approved"):
        resolve_testing_root(tmp_path / ".." / "other-directory")
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_current_user] = lambda: UserResponse(
        user_id="example", username="example", email="example@example.com", roles=[],
        permissions=["phi:view", "document:export", "phi:export"],
    )
    content = PAID.replace("SE*6", "CLP*SECOND-CLAIM*4*90*0*0~\nCAS*CO*96*90~\nSE*8")
    files = {"file": ("private-filename.835", content)}
    with TestClient(app) as client:
        assert client.post("/era-eob/draft", files=files).status_code == 200
        assert not (tmp_path / "outputs").exists()
        monkeypatch.setenv("ERA_TESTING_EXPORT", "1")
        for _ in range(2):
            assert len(client.post("/era-eob/draft", files=files).json()["claims"]) == 2
        manual = client.post("/era-eob/draft?download=pdf&mask_phi=false", files=files)
        assert manual.status_code == 200
    manifests = sorted((tmp_path / "outputs").glob("*/json/*.json"))
    assert len(manifests) == 2
    for path in manifests:
        encoded = path.read_text(encoding="utf-8")
        assert all(value not in encoded for value in ("SYNTHETIC-001", "SECOND-CLAIM", "private-filename"))
        index = json.loads(encoded)["artifacts"]
        assert index["source_sha256"] == hashlib.sha256(content.encode()).hexdigest()
        assert len(index["pdf"]) == 2 and (tmp_path / index["validation"]).exists()
        for number, pdf_file in enumerate(index["pdf"], 1):
            with pymupdf.open(tmp_path / pdf_file) as pdf:
                text = " ".join(page.get_text() for page in pdf)
            assert f"Claim {number}" in text and "Hidden by privacy settings" in text
            assert "SYNTHETIC-001" not in text and "SECOND-CLAIM" not in text


def test_field_instructions_handle_phrases_and_exclusions():
    fields, unresolved = select_fields("instructions", "", [], "Show payer paid and deductible, but do not include patient name.")
    assert fields == ["paid", "deductible"]
    assert not unresolved

    fields, unresolved = select_fields("instructions", "", [], "Show plan paid and appeal deadline.")
    assert fields == ["paid"]
    assert unresolved
    assert resolve_instructions("Show plan paid and appeal deadline.") == (["paid"], ["appeal deadline"])
    assert resolve_instructions("Appeal deadline") == ([], ["Appeal deadline"])


def test_draft_uses_explicit_amounts_and_source_segments():
    content = PAID.replace("CAS*CO*45*50~", "SVC*HC:11111*200*120~\nCAS*CO*45*50~").replace(
        "SE*6", "AMT*B6*150~\nLQ*HE*N115~\nSE*9",
    )
    result = build_eob_draft(content, ["paid", "allowed_amount", "deductible", "copay", "remarks"], hide_identifiers=False)
    assert result["outcome"] == "passed"
    rows = {row["id"]: row["entries"] for row in result["claims"][0]["fields"]}
    assert rows["paid"] == [{"value": "$120.00", "source": "CLP04@5"}]
    assert rows["allowed_amount"] == [{"value": "$150.00 · Service line 1", "source": "AMT02@9"}]
    assert rows["deductible"] == [{"value": "$30.00", "source": "CAS@8"}]
    assert rows["copay"] == []
    assert rows["remarks"] == [{"value": "N115", "source": "LQ02@10", "explanation": "The decision used a Local Coverage Determination."}]
    assert build_eob_draft(PAID, ["allowed_amount"], hide_identifiers=False)["claims"][0]["fields"][0]["entries"] == []


def test_currency_comes_from_each_835_transaction():
    cad = PAID.replace("CLP*", "CUR*PR*CAD~\nCLP*").replace("SE*6", "SE*7")
    first_transaction = cad[cad.index("ST*835"):cad.index("GE*")]
    both = PAID.replace("GE*1", first_transaction.replace("0001", "0002") + "GE*2")
    result = build_eob_draft(both, ["paid"], hide_identifiers=False)
    assert result["outcome"] == "passed"
    usd, canadian = result["claims"]
    assert usd["currency"] == {"code": "USD", "source": "X12 835 default"}
    assert usd["fields"][0]["entries"][0]["value"] == "$120.00"
    assert canadian["currency"]["code"] == "CAD"
    assert canadian["fields"][0]["entries"][0]["value"] == "CA$120.00"

    ambiguous = cad.replace("CUR*PR*CAD~", "CUR*PR*CAD~\nCUR*PR*EUR~").replace("SE*7", "SE*8")
    review = build_eob_draft(ambiguous, ["paid"], hide_identifiers=False)
    assert review["outcome"] == "needs_review"
    assert review["claims"][0]["currency"]["code"] is None
    assert review["claims"][0]["fields"][0]["entries"][0]["value"] == "120.00"


def test_patient_name_leads_the_draft_only_when_selected_and_visible():
    named = PAID.replace("CAS*CO", "NM1*QC*1*EXAMPLE*PAT~\nCAS*CO").replace("SE*6", "SE*7")
    draft = build_eob_draft(named, ["charges", "patient_name"], hide_identifiers=False)
    html = render_eob_html(draft["claims"][0], [], False)
    assert html.index("Patient and claim details") < html.index("PAT EXAMPLE") < html.index("Payment summary")
    without_name = build_eob_draft(named, ["charges"], hide_identifiers=False)
    assert "PAT EXAMPLE" not in render_eob_html(without_name["claims"][0], [], False)
    masked = build_eob_draft(named, ["charges", "patient_name"], hide_identifiers=True)
    assert "PAT EXAMPLE" not in render_eob_html(masked["claims"][0], [], False)


def test_invalid_835_cannot_generate_a_draft_and_unbalanced_claim_is_flagged():
    invalid = build_eob_draft(PAID.replace("ST*835", "ST*845"), ["paid"], hide_identifiers=False)
    assert invalid["outcome"] == "invalid"
    assert invalid["claims"] == []
    review = build_eob_draft(PAID.replace("*120*30~", "*120*80~"), ["patient_share"], hide_identifiers=False)
    assert review["claims"][0]["outcome"] == "needs_review"


def test_subscriber_correction_flags_a_balanced_claim_without_exposing_the_identity():
    submitted = PAID.replace("CAS*CO", "NM1*IL*1*ORIGINAL*EXAMPLE****MI*ORIGINAL-ID~\nCAS*CO").replace("SE*6", "SE*7")
    assert build_eob_draft(submitted, ["paid"], hide_identifiers=True)["outcome"] == "passed"

    corrected = submitted.replace("CAS*CO", "NM1*74*1*CORRECTED*EXAMPLE****C*CORRECTED-ID~\nCAS*CO").replace("SE*7", "SE*8")
    result = build_eob_draft(corrected, ["paid", "patient_share"], hide_identifiers=True)
    assert result["outcome"] == "needs_review"
    claim = result["claims"][0]
    assert claim["status_label"] == "Processed as primary"
    assert claim["issues"] == [{"code": "patient_or_subscriber_correction_reported", "segment": 7}]
    assert claim["fields"][0]["entries"][0]["value"] == "$120.00"
    html = render_eob_html(claim, [], False)
    assert "The payer reported corrected patient or subscriber information." in html
    assert "CORRECTED-ID" not in html


def test_reported_zero_is_distinct_from_a_missing_or_hidden_field():
    denied = PAID.replace("BPR*I*120", "BPR*I*0").replace("*1*200*120*30", "*4*200*0*0").replace(
        "CAS*CO*45*50~\nCAS*PR*1*30", "CAS*CO*96*200",
    ).replace("SE*6", "SE*5")
    result = build_eob_draft(denied, ["patient_share", "allowed_amount", "reference"], hide_identifiers=True)
    assert result["outcome"] == "passed"
    fields = {row["id"]: row for row in result["claims"][0]["fields"]}
    assert fields["patient_share"]["entries"] == [{"value": "$0.00", "source": "CLP05@5"}]
    assert not fields["allowed_amount"]["hidden"] and fields["allowed_amount"]["entries"] == []
    assert fields["reference"]["hidden"] and fields["reference"]["entries"] == []


def test_pdf_tables_preserve_rows_across_pages():
    entries = [{"value": f"DEMO-LINE-{number:03d}", "source": f"SVC@{number + 1}"} for number in range(75)]
    claim = {
        "number": 3,
        "issues": [],
        "fields": [],
        "service_table": {
            "columns": [{"id": "procedure", "label": "Procedure"}],
            "rows": [{"procedure": [entry]} for entry in entries],
        },
    }
    html = render_eob_html(claim, [], False)
    with pymupdf.open(stream=render_eob_pdf(html, 3), filetype="pdf") as document:
        pages = [page.get_text() for page in document]
    assert len(pages) > 1
    assert "Procedure" in pages[0]
    assert "Explanation of benefits - Claim 3" in pages[-1]
    assert all(f"Page {index} of {len(pages)}" in page for index, page in enumerate(pages, 1))
    extracted = "".join(pages)
    assert all(extracted.count(entry["value"]) == 1 for entry in entries)


def test_secondary_draft_keeps_each_service_and_code_explanation_separate():
    content = (FIXTURES / "secondary_payment.835").read_text(encoding="utf-8")
    draft = build_eob_draft(content, PRESETS["standard"]["fields"], hide_identifiers=False)
    assert draft["outcome"] == "passed"
    claim = draft["claims"][0]
    assert claim["status_label"] == "Processed as secondary"
    first, second = claim["service_table"]["rows"]
    assert first["procedure"][0]["value"] == "HC:99213"
    assert first["date"][0]["value"] == "2025-12-29"
    assert first["allowed"][0]["value"] == "$25.00"
    assert first["adjustments"][0]["value"] == "OA-23 · $75.00"
    assert "earlier payer" in first["adjustments"][0]["explanation"]
    assert second["paid"][0]["value"] == "$0.00"
    assert second["allowed"] == []
    html = render_eob_html(claim, [], False)
    assert '<th scope="col">Service date</th>' in html
    assert "N130" in html and "benefit documents" in html

    masked = build_eob_draft(content, PRESETS["standard"]["fields"], hide_identifiers=True)
    assert "2025-12-29" not in render_eob_html(masked["claims"][0], [], False)
    selected = build_eob_draft(content, ["service_lines"], hide_identifiers=False)
    assert [column["id"] for column in selected["claims"][0]["service_table"]["columns"]] == ["procedure", "charges", "paid"]


def test_unmapped_remark_preserves_the_actual_code_and_missing_amount():
    content = (FIXTURES / "missing_amounts.835").read_text(encoding="utf-8")
    claim = build_eob_draft(content, ["remarks", "patient_share"], hide_identifiers=False)["claims"][0]
    remark, patient = (field["entries"] for field in claim["fields"])
    assert remark[0]["value"] == "N999"
    assert "Unmapped" in remark[0]["explanation"]
    assert patient == []


def test_signed_in_viewer_can_preview_own_upload_with_auth_middleware_disabled():
    app = FastAPI()
    app.include_router(router)
    viewer = User("test-user", "test-user", "test@example.com", "", roles={Role.VIEWER})
    rbac = Mock()
    rbac.tokens.validate_token.return_value = Mock(token_type="access", username=viewer.username)
    rbac.users.get_user_by_username.return_value = viewer
    app.dependency_overrides[get_rbac_manager] = lambda: rbac

    headers = {"Authorization": "Bearer synthetic"}
    with (
        TestClient(app) as client,
        patch("src.api.routes.era_eob.protect_document", return_value=False) as protection,
    ):
        assert client.get("/era-eob/options").status_code == 401
        assert client.post("/era-eob/draft", files={"file": ("synthetic.835", PAID)}).status_code == 401
        assert client.get("/era-eob/options", headers=headers).status_code == 200
        interpretation = client.post(
            "/era-eob/interpret", json={"instructions": "Show plan paid and appeal deadline."}, headers=headers,
        )
        assert interpretation.json() == {"fields": ["paid"], "unresolved": ["appeal deadline"]}
        response = client.post(
            "/era-eob/draft",
            files={"file": ("synthetic.835", PAID)},
            data={"mode": "fields", "fields": ["reference", "paid"]},
            headers=headers,
        )
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-store"
        assert response.json()["claims"][0]["fields"][1]["entries"][0]["value"] == "$120.00"
        assert response.json()["can_download"]
        assert response.json()["download_masks_identifiers"]
        assert response.json()["download_masking_requirement"] == "export_permissions"
        assert "SYNTHETIC-001" in response.text
        viewer_download = client.post(
            "/era-eob/draft?download=html&mask_phi=false", files={"file": ("synthetic.835", PAID)}, headers=headers,
        )
        assert viewer_download.status_code == 200
        assert "SYNTHETIC-001" not in viewer_download.text

        viewer.roles = {Role.API_USER}  # Export permission without access to PHI.
        masked = client.post("/era-eob/draft", files={"file": ("synthetic.835", PAID)}, headers=headers)
        assert masked.status_code == 200
        assert "SYNTHETIC-001" not in masked.text
        assert masked.json()["claims"][0]["fields"][0]["hidden"]
        assert masked.json()["can_download"]

        html = client.post("/era-eob/draft?download=html", files={"file": ("synthetic.835", PAID)}, headers=headers)
        assert html.status_code == 200
        assert "Field not found in the ERA" in html.text

        # A reviewed draft retains both the reconciliation note and the reported figure.
        unmatched = PAID.replace("*120*30~", "*120*80~")
        pdf = client.post("/era-eob/draft?download=pdf", files={"file": ("synthetic.835", unmatched)}, headers=headers)
        assert pdf.status_code == 200
        assert pdf.headers["content-type"] == "application/pdf"
        assert pdf.headers["content-disposition"] == 'attachment; filename="eob-draft-claim-1.pdf"'
        assert pdf.headers["cache-control"] == "no-store"
        with pymupdf.open(stream=pdf.content, filetype="pdf") as document:
            text = normalize("NFKC", " ".join(word[4] for page in document for word in page.get_text("words")))
        assert "Draft only. Not a bill." in text
        assert "Needs review" in text
        assert "Reported patient responsibility differs from the PR adjustments." in text
        assert "$80.00 CLP05@5" in text
        assert "Field not found in the ERA" in text
        assert "SYNTHETIC-001" not in text

        viewer.roles = {Role.ANALYST}
        full_html = client.post(
            "/era-eob/draft?download=html&mask_phi=false", files={"file": ("synthetic.835", PAID)}, headers=headers,
        )
        assert full_html.status_code == 200
        assert "SYNTHETIC-001" in full_html.text

        masked_html = client.post(
            "/era-eob/draft?download=html&mask_phi=true", files={"file": ("synthetic.835", PAID)}, headers=headers,
        )
        assert masked_html.status_code == 200 and "SYNTHETIC-001" not in masked_html.text
        assert "$120.00" in masked_html.text

        protection.return_value = True
        protected_preview = client.post("/era-eob/draft", files={"file": ("synthetic.835", PAID)}, headers=headers)
        assert protected_preview.status_code == 200
        assert protected_preview.json()["download_masking_requirement"] == "server_policy"
        forced_mask = client.post(
            "/era-eob/draft?download=html&mask_phi=false", files={"file": ("synthetic.835", PAID)}, headers=headers,
        )
        assert forced_mask.status_code == 200 and "SYNTHETIC-001" not in forced_mask.text
        protection.return_value = False

        second = PAID.replace("SE*6", "CLP*SECOND-CLAIM*4*90*0*0~\nCAS*CO*96*90~\nSE*8")
        second_pdf = client.post(
            "/era-eob/draft?download=pdf&claim_number=2", files={"file": ("synthetic.835", second)}, headers=headers,
        )
        assert second_pdf.status_code == 200
        with pymupdf.open(stream=second_pdf.content, filetype="pdf") as document:
            second_text = "".join(page.get_text() for page in document)
        assert "SECOND-CLAIM" in second_text
        assert "SYNTHETIC-001" not in second_text

        bad_claim = client.post("/era-eob/draft?download=pdf&claim_number=2", files={"file": ("synthetic.835", PAID)}, headers=headers)
        assert bad_claim.status_code == 404
