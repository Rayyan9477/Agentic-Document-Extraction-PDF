"""Evidence and financial reconciliation for paper remittances."""

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any


MONEY_FIELDS = ("charges", "allowed_amount", "adjusted", "paid", "patient_share")
_MONEY = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d{1,15})\.\d{2}")
_EXCEPTION_STATUS = re.compile(r"\b(?:revers\w*|correct\w*|secondary|tertiary|prior payer|coordination)\b", re.I)
_PATIENT_COST_CODES = {"PR-1": "deductible", "PR-2": "coinsurance", "PR-3": "copay"}


@dataclass(frozen=True)
class Evidence:
    text: str
    page: int
    box: tuple[float, float, float, float] | None
    method: str
    reliability: float | None = None
    raw_text: str | None = None
    original_box: tuple[float, float, float, float] | None = None

    @property
    def source(self) -> str:
        return f"Page {self.page}"

    @property
    def origin(self) -> str:
        return "recovered" if self.method == "ocr_second_pass" else "extracted"

    def public(self) -> dict[str, Any]:
        return {"raw": self.raw_text or self.text, "page": self.page, "bbox": self.original_box or self.box, "method": self.method,
                "reliability": self.reliability, "coordinate_space": "pdf_points" if self.method == "pdf_text" else "raster_pixels"}


@dataclass(frozen=True)
class Amount:
    value: Decimal
    evidence: tuple[Evidence, ...]
    calculated: bool = False

    def public(self) -> dict[str, Any]:
        return {"value": str(self.value), "origin": "calculated" if self.calculated else self.evidence[0].origin,
                "evidence": [item.public() for item in self.evidence]}


def read_amount(evidence: Evidence) -> Amount | None:
    """Require a visible decimal separator and exact cents for scanned amounts."""
    raw = evidence.text.strip().replace("\u2212", "-")
    if evidence.method.startswith("ocr") and raw.endswith(".") and raw.count(".") == 2:
        # Ignore a trailing scan speck only if the remaining value has exact printed cents.
        raw = raw[:-1]
    negative = raw.startswith("(") and raw.endswith(")")
    if negative:
        raw = raw[1:-1].strip()
    raw = re.sub(r"^(?P<sign>[+-]?)\s*(?:US\$|CA\$|AU\$|[$€£¥]|[A-Z]{3}\s+)\s*", r"\g<sign>", raw)
    if not _MONEY.fullmatch(raw) or (negative and raw.startswith(('-', '+'))):
        return None
    value = Decimal(raw.replace(",", ""))
    return Amount(-value if negative else value, (evidence,))


def _sum_amounts(values: list[Amount | None]) -> Amount | None:
    if not values or any(value is None for value in values):
        return None
    present = [value for value in values if value is not None]
    return Amount(sum((value.value for value in present), Decimal(0)),
                  tuple(item for value in present for item in value.evidence), calculated=True)


def _check(rule: str, actual: Amount | None, expected: Amount | None, *, severity: str = "critical") -> dict[str, Any]:
    difference = actual.value - expected.value if actual is not None and expected is not None else None
    passed = difference == 0
    return {
        "rule": rule, "status": "passed" if passed else "incomplete" if difference is None else "failed",
        "actual": str(actual.value) if actual is not None else None,
        "expected": str(expected.value) if expected is not None else None,
        "discrepancy": str(difference) if difference is not None else None,
        "severity": "info" if passed else "warning" if difference is None else severity,
        "source_evidence": [item.public() for amount in (actual, expected) if amount is not None for item in amount.evidence],
        "requires_review": not passed,
    }


def _has_financial_exception(claim: dict[str, Any]) -> bool:
    status = claim["fields"].get("claim_status")
    levels = [claim, *claim["lines"]]
    return bool(status and (_EXCEPTION_STATUS.search(status.text) or status.text in {"2", "3", "20", "21", "22"})) or any(
        amount.value < 0 for item in levels for amount in item["amounts"].values()
    ) or any(code in {"CO-23", "PR-23"} or code.startswith(("CR-", "OA-", "PI-")) for item in levels for code in item["codes"])


def recover_claim_subtotal(claims: list[dict[str, Any]], reported: dict[str, Amount], field: str, *, complete: bool) -> None:
    """Recover a printed subtotal using direct itemized amounts and a separate printed transaction total."""
    if field not in {"charges", "allowed_amount"}:
        raise ValueError("Only billed and allowed subtotals support this recovery.")
    transaction = reported.get(field)
    if not complete or transaction is None or transaction.calculated:
        return
    if any(claim["problem_cells"] or field in claim.get("reread_conflicts", ()) or _has_financial_exception(claim)
           or (field == "allowed_amount" and claim["codes"]) for claim in claims):
        return
    missing = [claim for claim in claims if field not in claim["amounts"]]
    if len(missing) != 1 or field not in missing[0].get("raw_amounts", {}):
        return
    claim = missing[0]
    amounts = [line["amounts"].get(field) for line in claim["lines"]]
    other = [item["amounts"][field] for item in claims if item is not claim]
    if any(amount is None or amount.calculated for amount in [*amounts, *other]):
        return
    subtotal, aggregate = _sum_amounts(amounts), _sum_amounts([*amounts, *other])
    if subtotal is not None and aggregate is not None and aggregate.value == transaction.value:
        claim["amounts"][field] = Amount(subtotal.value, (*subtotal.evidence, *transaction.evidence), calculated=True)


def classify_patient_costs(claim: dict[str, Any]) -> dict[str, Amount]:
    """Classify printed line responsibility when it fully reconciles and has one evidenced PR reason."""
    if not claim["closed"] or claim["problem_cells"] or _has_financial_exception(claim) or any(code.startswith("PR-") for code in claim["codes"]):
        return {}
    patient = claim["amounts"].get("patient_share")
    line_amounts = [line["amounts"].get("patient_share") for line in claim["lines"]]
    total = _sum_amounts(line_amounts)
    if patient is None or total is None or total.value != patient.value:
        return {}
    classes: dict[str, list[Amount]] = {}
    for line, amount in zip(claim["lines"], line_amounts, strict=True):
        if amount is None or not amount.value:
            continue
        codes = {code for code in line["codes"] if code.startswith("PR-")}
        if len(codes) != 1 or not codes <= _PATIENT_COST_CODES.keys():
            return {}
        code = next(iter(codes))
        pr_items = [item["amount"] for item in line.get("itemized_adjustments", []) if item["code"].startswith("PR-")]
        if pr_items and sum(item.value for item in pr_items) != amount.value:
            return {}
        witnesses = tuple(cell for cell in line["code_cells"] if re.search(rf"(?<![A-Z])PR[ -]*{code[-1]}(?![A-Z0-9])", cell.text, re.I))
        if not witnesses:
            return {}
        classes.setdefault(_PATIENT_COST_CODES[code], []).append(Amount(amount.value, (*amount.evidence, *witnesses)))
    return {key: amount for key, parts in classes.items() if (amount := _sum_amounts(parts)) is not None}


def reconcile_claim(claim: dict[str, Any]) -> list[dict[str, Any]]:
    totals = claim["amounts"]
    lines = claim["lines"]
    levels = [("claim", totals, claim), *(("service", line["amounts"], line) for line in lines)]
    if _has_financial_exception(claim):
        return [_check("exception_requires_review", None, None)]

    results = []
    for level, amounts, item in levels:
        allowed, paid, patient = (amounts.get(key) for key in ("allowed_amount", "paid", "patient_share"))
        billed, adjusted = (amounts.get(key) for key in ("charges", "adjusted"))
        if allowed is not None or paid is not None or patient is not None:
            results.append(_check(f"{level}_allowed_vs_paid_and_patient", allowed, _sum_amounts([paid, patient])))
        if adjusted is not None:
            # The paper ADJ column is an undifferentiated adjustment until its relationship is corroborated.
            results.append(_check(f"{level}_billed_vs_allowed_and_adjusted", billed, _sum_amounts([allowed, adjusted])))
        pr_codes = {code for code in item["codes"] if code.startswith("PR-")}
        pr_items = [adjustment for adjustment in item.get("itemized_adjustments", []) if adjustment["code"].startswith("PR-")]
        if pr_codes and pr_codes == {adjustment["code"] for adjustment in pr_items}:
            results.append(_check(f"{level}_patient_vs_pr_adjustments", patient, _sum_amounts([adjustment["amount"] for adjustment in pr_items])))
        elif pr_codes and (patient is None or patient.value == 0):
            results.append(_check(f"{level}_patient_adjustment_unresolved", patient, None))
    if lines:
        for field in MONEY_FIELDS:
            actual = totals.get(field)
            parts = [line["amounts"].get(field) for line in lines]
            if claim.get("itemized_adjustments") and field in {"paid", "allowed_amount", "adjusted", "patient_share"}:
                results.append(_check(f"claim_{field}_with_claim_adjustments", actual, None))
                continue
            if actual is not None or any(part is not None for part in parts):
                results.append(_check(f"claim_{field}_vs_services", actual, _sum_amounts(parts)))
    return results


def reconcile_transaction(
    reported: dict[str, Amount], claims: list[dict[str, Any]], *, complete: bool, provider_adjustments: list[Amount] | None = None,
    payment_impact_unclear: bool = False,
) -> tuple[dict[str, Amount], list[dict[str, Any]]]:
    """Compare printed transaction amounts and derive a separate claim aggregate only when complete."""
    results = []
    aggregate = {}
    for key in MONEY_FIELDS:
        calculated = _sum_amounts([claim["amounts"].get(key) for claim in claims]) if complete else None
        if calculated is not None:
            aggregate[key] = calculated
        if key in reported:
            expected = calculated
            if key == "paid" and payment_impact_unclear:
                expected = None
            elif key == "paid" and provider_adjustments:
                # Paper provider adjustments must have explicit signed impact on payment before reaching this function.
                expected = _sum_amounts([calculated, *provider_adjustments])
            results.append(_check(f"transaction_{key}_vs_claims", reported[key], expected))
    return aggregate, results
