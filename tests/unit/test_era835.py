import json
from pathlib import Path

import pytest

from src.validation.era835 import evaluate_835


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "era835"
PAID = (FIXTURES / "paid.835").read_text(encoding="utf-8")


def test_report_matches_expected_eob_fields():
    expected = json.loads((FIXTURES / "paid.expected.json").read_text(encoding="utf-8"))
    assert evaluate_835(PAID) == expected


@pytest.mark.parametrize(
    ("original", "replacement", "outcome", "code"),
    [
        ("*120*30~", "*120*80~", "needs_review", "patient_share_differs_from_pr_adjustments"),
        ("*120*30~", "*120*~", "needs_review", "reported_patient_share_missing"),
        ("CLP*SYNTHETIC-001*1", "CLP*SYNTHETIC-001*22", "needs_review", "reversal_or_negative_amount"),
        ("SE*6*0001", "SE*5*0001", "invalid", "transaction_control_mismatch"),
        ("ST*835", "ST*845", "invalid", "invalid_transaction_boundary_or_type"),
        ("BPR*I*120", "BPR*I*115", "needs_review", "remittance_payment_does_not_reconcile"),
    ],
)
def test_unsafe_records_are_flagged(original, replacement, outcome, code):
    report = evaluate_835(PAID.replace(original, replacement))
    assert report["outcome"] == outcome
    issues = report["issues"] + [issue for claim in report["claims"] for issue in claim["issues"]]
    assert code in {issue["code"] for issue in issues}


def test_provider_adjustment_balances_remittance_without_changing_patient_share():
    report = evaluate_835(PAID.replace("BPR*I*120", "BPR*I*115").replace(
        "SE*6", "PLB*PROVIDER*20260101*WO:EXAMPLE*5~\nSE*7",
    ))
    assert report["outcome"] == "passed"
    assert report["claims"][0]["patient_share"] == "30"


def test_denial_keeps_explicit_zero_patient_share():
    body = "BPR*I*0~CLP*DENIAL*4*200*0*0~CAS*CO*96*200~SE*5"
    start, end = PAID.index("BPR"), PAID.index("SE*6") + len("SE*6")
    report = evaluate_835(PAID[:start] + body + PAID[end:])
    assert report["outcome"] == "passed"
    assert report["claims"][0]["patient_share"] == "0"


def test_service_and_claim_adjustments_are_counted_once():
    content = PAID.replace(
        "CAS*CO*45*50~\nCAS*PR*1*30~\nSE*6",
        "SVC*HC:11111*200*120~\nCAS*CO*45*50~\nCAS*PR*1*30~\nSE*7",
    )
    assert evaluate_835(content)["outcome"] == "passed"
    duplicated = content.replace("SVC*HC:11111", "CAS*PR*1*30~\nSVC*HC:11111").replace("SE*7", "SE*8")
    assert evaluate_835(duplicated)["outcome"] == "needs_review"


@pytest.mark.parametrize(
    ("fixture", "outcome", "amounts", "expected_issues"),
    [
        ("reversal_and_correction", "needs_review", [("-120", None), ("130", "20")], {"reversal_or_negative_amount"}),
        ("secondary_payment", "passed", [("20", "10")], set()),
        ("provider_adjustments", "passed", [("120", "30")], set()),
        ("missing_amounts", "needs_review", [("120", None)], {"reported_patient_share_missing"}),
    ],
)
def test_realistic_remittance_fixtures(fixture, outcome, amounts, expected_issues):
    report = evaluate_835((FIXTURES / f"{fixture}.835").read_text(encoding="utf-8"))
    assert report["outcome"] == outcome
    assert [(claim["paid"], claim["patient_share"]) for claim in report["claims"]] == amounts
    issues = report["issues"] + [issue for claim in report["claims"] for issue in claim["issues"]]
    assert {issue["code"] for issue in issues} == expected_issues
