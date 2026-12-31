from unittest.mock import Mock, patch

import numpy as np

from src.pipeline.remittance_layout import parse_page
from src.pipeline.remittance_second_pass import (
    RegionReading,
    RegionResponse,
    SecondarySettings,
    SecondaryTrace,
    _payer_title,
    reread_page,
)
from src.validation.remittance import Evidence, recover_claim_subtotal


def _cell(text, x, y, *, confidence=.98):
    return Evidence(text, 1, (x, y, x + len(text) * 5, y + 10), "ocr", confidence)


def _prepare():
    return np.full((400, 900), 255, dtype=np.uint8), np.array([[.5, 0, 0], [0, .5, 0]])


def _table(values, top):
    cols = (30, 100, 180, 270, 355, 445, 545, 640)
    labels = ("DOS", "CPT", "Billed", "Allowed", "ADJ", "PAT RESP", "PAID", "Group/Reason")
    return [_cell(text, x, y) for y, row in [(top, labels), (top + 18, values)] for x, text in zip(cols, row, strict=True) if text]


def test_payer_title_requires_evidence_of_word_boundaries():
    assert _payer_title("CIVIC HILLMUTUAL") == "CIVIC HILL MUTUAL"
    assert _payer_title("CivicHillBenefitServices") == "Civic Hill Benefit Services"
    assert _payer_title("CIVICHILLMUTUAL") is None


def test_explicit_damaged_labels_stay_in_their_claim_and_audit_omits_ids():
    cells = [_cell("Claim: EX-01", 20, 30), _cell("Slatus: PROCESSED", 170, 30), _cell("Member: MEMBER-202", 330, 47),
             *_table(("2026-11-01", "85025", "80.00", "50.00", "30.00", "0.00", "50.00", "CO-45"), 60),
             _cell("Claim: EX-02", 20, 140), _cell("Member.MEMBER-501", 140, 157), _cell("Status: NO PAYMENT", 340, 157),
             *_table(("2026-11-02", "81001", "50.00", "0.00", "50.00", "0.00", "0.00", "CO-96"), 180),
             _cell("Adjustment/remark legend", 30, 225), _cell("Remark: N101", 30, 240)]
    page = parse_page(cells, 1)
    trace = SecondaryTrace()
    with patch("src.pipeline.remittance_second_pass.recognize_crop", side_effect=AssertionError("unexpected OCR")):
        reread_page(page, _prepare, SecondarySettings(mode="targeted"), trace)
    first, second = page["claims"]
    assert first["fields"]["claim_status"].text == "PROCESSED"
    assert first["fields"]["member_id"].text == "MEMBER-202"
    assert second["fields"]["member_id"].text == "MEMBER-501"
    assert first["fields"]["claim_status"].original_box[0] == 340
    assert not any(claim["lines"][0]["remarks"] for claim in (first, second))
    assert all("value" not in event for event in trace.events)


def test_explicit_zero_recovery_requires_source_agreement_and_preserves_existing_amounts():
    page = parse_page([_cell("Claim: EX-01", 20, 30),
                       *_table(("2026-11-01", "85025", "80.00", "0.00", "80.00", "0:00", "0.00", "CO-45"), 60)], 1)
    line, = page["claims"][0]["lines"]
    assert "patient_share" not in line["amounts"]
    paid = line["amounts"]["paid"]
    with patch("src.pipeline.remittance_second_pass.recognize_crop", return_value=["0.00", "8.00"]):
        reread_page(page, _prepare, SecondarySettings(mode="targeted"), SecondaryTrace())
    assert "patient_share" not in line["amounts"]
    with patch("src.pipeline.remittance_second_pass.recognize_crop", return_value=["0.00", "0.00"]):
        reread_page(page, _prepare, SecondarySettings(mode="targeted"), SecondaryTrace())
    assert str(line["amounts"]["patient_share"].value) == "0.00"
    assert line["amounts"]["patient_share"].public()["origin"] == "recovered"
    assert line["amounts"]["paid"] is paid


def test_model_cannot_fill_a_field_without_an_agreeing_source_reading():
    page = parse_page([_cell("Claim: EX-01", 20, 30),
                       *_table(("2026-11-01", "85025", "80.00", "0.00", "80:00", "0.00", "0.00", "CO-45"), 60)], 1)
    line, = page["claims"][0]["lines"]
    reading = RegionReading(region=1, field="adjusted", raw="81.00", value="81.00", reliability="clear", abstention=None)
    vision = Mock(return_value=RegionResponse(readings=[reading]))
    settings = SecondarySettings(mode="targeted", regions=1, vision_calls=1)
    with patch("src.pipeline.remittance_second_pass.recognize_crop", return_value=["80.00"]):
        reread_page(page, _prepare, settings, SecondaryTrace(), vision)
        assert "adjusted" not in line["amounts"]
        assert "claim 1, service 1" in vision.call_args.args[0].prompt
        vision.return_value = RegionResponse(readings=[reading.model_copy(update={"raw": "80.00", "value": "80.00"})])
        reread_page(page, _prepare, settings, SecondaryTrace(), vision)
    assert str(line["amounts"]["adjusted"].value) == "80.00"


def test_allowed_subtotal_requires_independent_document_total_and_primary_scope():
    cells = [_cell("Total Allowed", 30, 10), _cell("$50.00", 30, 26), _cell("Claim: EX-01", 20, 50),
             *_table(("2026-11-01", "85025", "80.00", "50.00", "30.00", "0.00", "50.00", "CO-45"), 68),
             _cell("Claim total", 30, 108), _cell("80.00", 180, 108), _cell("50:00", 270, 108),
             _cell("30.00", 355, 108), _cell("0.00", 445, 108), _cell("50.00", 545, 108)]
    parsed = parse_page(cells, 1)
    claim, = parsed["claims"]
    recover_claim_subtotal([claim], {}, "allowed_amount", complete=True)
    assert "allowed_amount" not in claim["amounts"]
    claim["fields"]["claim_status"] = _cell("Processed as secondary", 400, 50)
    recover_claim_subtotal([claim], parsed["totals"], "allowed_amount", complete=True)
    assert "allowed_amount" not in claim["amounts"]
    del claim["fields"]["claim_status"]
    recover_claim_subtotal([claim], parsed["totals"], "allowed_amount", complete=True)
    amount = claim["amounts"]["allowed_amount"]
    assert str(amount.value) == "50.00" and amount.calculated and len(amount.evidence) == 2
