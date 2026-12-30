"""Deterministic checks for a draft EOB derived from an X12 835."""

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

from src.preprocessing.x12 import parse_x12_segments


def _money(value: str) -> Decimal:
    try:
        if re.fullmatch(r"-?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)", value):
            amount = Decimal(value)
            if amount == amount.quantize(Decimal("0.01")):
                return amount
    except InvalidOperation:
        pass
    raise ValueError("An amount is missing or is not a finite decimal amount in cents.")


@dataclass
class _Amounts:
    segment: int
    charge: Decimal
    paid: Decimal
    adjustments: list[tuple[str, str, Decimal, int]] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def adjustment_total(self, group: str | None = None) -> Decimal:
        return sum((amount for code, _, amount, _ in self.adjustments if group is None or group == code), Decimal(0))


@dataclass
class _Claim(_Amounts):
    reference: str = ""
    payer_reference: str = ""
    status_code: str = ""
    patient: Decimal | None = None
    correction_segment: int | None = None
    lines: list[_Amounts] = field(default_factory=list)
    invalid: list[dict[str, Any]] = field(default_factory=list)


def _issue(code: str, segment: int) -> dict[str, Any]:
    return {"code": code, "segment": segment}


def _adjustments(segment: list[str], position: int) -> list[tuple[str, str, Decimal, int]]:
    if len(segment) < 4 or len(segment) % 3 == 0 or not segment[1]:
        raise ValueError("Invalid CAS adjustment structure.")
    pairs = [segment[i:i + 3] for i in range(2, len(segment), 3)]
    if any(any(parts) and (len(parts) < 2 or not parts[0]) for parts in pairs):
        raise ValueError("Invalid CAS adjustment pair.")
    return [(segment[1], parts[0], _money(parts[1]), position) for parts in pairs if any(parts)]


def _check_claim(claim: _Claim, include_eob_details: bool) -> dict[str, Any]:
    review = []
    levels = [claim, *claim.lines]
    all_adjustments = sum((level.adjustment_total() for level in levels), Decimal(0))
    patient_adjustments = sum((level.adjustment_total("PR") for level in levels), Decimal(0))
    if claim.status_code == "22" or any(level.charge < 0 or level.paid < 0 for level in levels):
        review.append(_issue("reversal_or_negative_amount", claim.segment))
    if claim.correction_segment is not None:
        review.append(_issue("patient_or_subscriber_correction_reported", claim.correction_segment))
    if any(group not in {"CO", "CR", "OA", "PI", "PR"} for level in levels for group, *_ in level.adjustments):
        review.append(_issue("unknown_adjustment_group", claim.segment))
    if claim.charge != claim.paid + all_adjustments:
        review.append(_issue("claim_charge_does_not_reconcile", claim.segment))
    if claim.lines and sum((line.paid for line in claim.lines), Decimal(0)) != claim.paid:
        review.append(_issue("service_payments_differ_from_claim", claim.segment))
    for line in claim.lines:
        if line.charge != line.paid + line.adjustment_total():
            review.append(_issue("service_charge_does_not_reconcile", line.segment))
    if claim.status_code == "22":
        if claim.patient is not None:
            review.append(_issue("patient_share_reported_on_reversal", claim.segment))
    elif claim.patient is None and patient_adjustments != 0:
        review.append(_issue("reported_patient_share_missing", claim.segment))
    elif claim.patient is not None and claim.patient != patient_adjustments:
        review.append(_issue("patient_share_differs_from_pr_adjustments", claim.segment))
    outcome = "invalid" if claim.invalid else "needs_review" if review else "passed"
    report = {
        "reference": claim.reference,
        "outcome": outcome,
        "charges": str(claim.charge),
        "paid": str(claim.paid),
        "allowed_amount": None,
        "patient_share": str(claim.patient) if claim.patient is not None else None,
        "sources": {"charges": f"CLP03@{claim.segment}", "paid": f"CLP04@{claim.segment}",
                    "patient_share": f"CLP05@{claim.segment}"},
        "issues": claim.invalid + review,
    }
    if include_eob_details:
        report["details"] = {
            **claim.details,
            "adjustments": _reported_adjustments(claim),
            "service_lines": [
                {**line.details, "segment": line.segment, "charges": str(line.charge),
                 "paid": str(line.paid), "adjustments": _reported_adjustments(line)}
                for line in claim.lines
            ],
        }
    return report


def _has_repeated_claim_reference(claims: list[_Claim]) -> bool:
    by_reference: dict[str, list[_Claim]] = defaultdict(list)
    for claim in claims:
        by_reference[claim.reference].append(claim)
    for matching in by_reference.values():
        if len(matching) == 1:
            continue
        if len(matching) == 2:
            reversal, correction = matching
            if (reversal.status_code == "22" and correction.status_code != "22"
                    and reversal.payer_reference and reversal.payer_reference == correction.payer_reference):
                continue
        return True
    return False


def _reported_adjustments(level: _Amounts) -> list[dict[str, str]]:
    return [
        {"group": group, "reason": reason, "amount": str(amount), "source": f"CAS@{position}"}
        for group, reason, amount, position in level.adjustments
    ]


def _capture_eob_field(level: _Amounts, segment: list[str], position: int) -> None:
    tag, *elements = segment
    if tag == "NM1" and isinstance(level, _Claim) and elements[:1] == ["QC"]:
        name = " ".join(value for value in elements[3:5] + elements[2:3] if value)
        if name:
            level.details["patient_name"] = (name, f"NM103-05@{position}")
    elif tag == "DTM" and len(elements) >= 2 and elements[0] in {"150", "151", "232", "233", "472"}:
        if re.fullmatch(r"[0-9]{8}", elements[1]):
            try:
                day = date.fromisoformat(elements[1]).isoformat()
            except ValueError:
                return
            level.details.setdefault("service_dates", {}).setdefault(elements[0], (day, f"DTM02@{position}"))
    elif tag == "AMT" and not isinstance(level, _Claim) and elements[:1] == ["B6"]:
        if "allowed_amount" in level.details:
            raise ValueError("Repeated service allowed amount.")
        level.details["allowed_amount"] = (str(_money(elements[1])), f"AMT02@{position}")
    elif tag == "LQ" and not isinstance(level, _Claim) and elements[:1] == ["HE"] and len(elements) >= 2:
        level.details.setdefault("remarks", []).append((elements[1], f"LQ02@{position}"))
    elif tag == "MOA" and isinstance(level, _Claim):
        level.details.setdefault("remarks", []).extend(
            (code, f"MOA{index:02d}@{position}") for index, code in enumerate(elements[2:7], 3) if code
        )


def evaluate_835(content: str, *, include_eob_details: bool = False) -> dict[str, Any]:
    """Check envelope and claim balances. Segment positions are one-based."""
    issues = []
    review = []
    claims: list[_Claim] = []
    claim = None
    level = None
    transaction = None
    group = None
    groups = transactions = 0
    payment = None
    provider_adjustments = Decimal(0)
    first_claim = 0
    parties: dict[str, tuple[str, str]] = {}
    group_version = ""
    currency: tuple[str | None, str | None] = (None, None)
    currency_seen = False
    try:
        segments = parse_x12_segments(content)
        if segments[-1][0] != "IEA" or segments[-1][2] != segments[0][13]:
            raise ValueError("Interchange control numbers do not match.")
        for position, segment in enumerate(segments[1:-1], 2):
            tag = segment[0]
            if tag == "GS" and group is None and transaction is None:
                group, transactions = segment[6], 0
                group_version = segment[8] if len(segment) > 8 else ""
            elif tag == "ST" and group is not None and transaction is None and segment[1] == "835":
                transaction, claim, level = (position, segment[2]), None, None
                payment, provider_adjustments, first_claim = None, Decimal(0), len(claims)
                parties = {}
                currency = ("USD", "X12 835 default") if group_version in {"005010", "005010X221", "005010X221A1"} else (None, None)
                currency_seen = False
            elif tag == "SE" and transaction is not None:
                if segment[2] != transaction[1] or int(segment[1]) != position - transaction[0] + 1:
                    issues.append(_issue("transaction_control_mismatch", position))
                transaction_claims = claims[first_claim:]
                if include_eob_details:
                    for item in transaction_claims:
                        item.details["currency"] = currency
                if _has_repeated_claim_reference(transaction_claims):
                    review.append(_issue("repeated_claim_reference", position))
                paid = sum((item.paid for item in transaction_claims), Decimal(0))
                if payment is None or payment != paid - provider_adjustments:
                    review.append(_issue("remittance_payment_does_not_reconcile", position))
                transaction = claim = level = None
                transactions += 1
            elif tag == "GE" and group is not None and transaction is None:
                if segment[2] != group or int(segment[1]) != transactions:
                    issues.append(_issue("group_control_mismatch", position))
                group = None
                groups += 1
            elif tag in {"ISA", "GS", "ST", "SE", "GE", "IEA"} or transaction is None:
                issues.append(_issue("invalid_transaction_boundary_or_type", position))
            elif include_eob_details and tag == "CUR":
                if not currency_seen and claim is None and len(segment) >= 3 and segment[1] == "PR" and re.fullmatch(r"[A-Z]{3}", segment[2]):
                    currency = (segment[2], f"CUR02@{position}")
                else:
                    currency = (None, None)
                    review.append(_issue("invalid_or_repeated_currency", position))
                currency_seen = True
            elif include_eob_details and tag == "N1" and claim is None and len(segment) >= 3:
                if segment[1] in {"PR", "PE"} and segment[2]:
                    parties.setdefault({"PR": "payer", "PE": "payee"}[segment[1]], (segment[2], f"N102@{position}"))
            elif tag == "LX":
                claim = level = None
            elif tag == "NM1" and claim is not None and level is claim and segment[1:2] == ["74"]:
                claim.correction_segment = claim.correction_segment or position
            elif tag == "CLP":
                claim = level = None
                try:
                    if not segment[1] or not segment[2]:
                        raise ValueError("Missing claim reference or status.")
                    claim = _Claim(
                        position, _money(segment[3]), _money(segment[4]), reference=segment[1],
                        payer_reference=segment[7] if len(segment) > 7 else "",
                        status_code=segment[2], patient=_money(segment[5]) if segment[5:6] and segment[5] else None,
                    )
                    claims.append(claim)
                    level = claim
                    if include_eob_details:
                        claim.details.update(parties)
                        claim.details["reference"] = (claim.reference, f"CLP01@{position}")
                        claim.details["claim_status"] = (claim.status_code, f"CLP02@{position}")
                        if claim.payer_reference:
                            claim.details["payer_claim_reference"] = (claim.payer_reference, f"CLP07@{position}")
                except (ValueError, IndexError):
                    issues.append(_issue("invalid_claim_amount_or_structure", position))
            elif tag in {"BPR", "PLB"}:
                try:
                    if tag == "BPR":
                        if payment is not None:
                            raise ValueError("Repeated BPR.")
                        payment = _money(segment[2])
                    else:
                        if len(segment) < 5 or len(segment) % 2 == 0:
                            raise ValueError("Invalid PLB adjustment pairs.")
                        provider_adjustments += sum((_money(value) for value in segment[4::2]), Decimal(0))
                except (ValueError, IndexError):
                    issues.append(_issue("invalid_remittance_payment_or_adjustment", position))
            elif tag in {"SVC", "CAS"}:
                if claim is None or level is None:
                    issues.append(_issue("adjustment_or_service_without_claim", position))
                    continue
                try:
                    if tag == "SVC":
                        level = _Amounts(position, _money(segment[2]), _money(segment[3]))
                        if include_eob_details:
                            level.details["procedure"] = segment[1]
                        claim.lines.append(level)
                    else:
                        level.adjustments.extend(_adjustments(segment, position))
                except (ValueError, IndexError):
                    claim.invalid.append(_issue("invalid_service_or_adjustment", position))
            elif include_eob_details and level is not None:
                try:
                    _capture_eob_field(level, segment, position)
                except (ValueError, IndexError):
                    claim.invalid.append(_issue("invalid_eob_source_field", position))
        if group is not None or transaction is not None or groups != int(segments[-1][1]):
            issues.append(_issue("unclosed_or_mismatched_envelope", len(segments)))
    except (ValueError, IndexError):
        issues.append(_issue("invalid_x12_envelope", 1))

    rendered = [_check_claim(item, include_eob_details) for item in claims]
    if issues or any(item["outcome"] == "invalid" for item in rendered):
        outcome = "invalid"
    elif review or not rendered or any(item["outcome"] == "needs_review" for item in rendered):
        outcome = "needs_review"
    else:
        outcome = "passed"
    return {"outcome": outcome, "claims": rendered, "issues": issues + review}
