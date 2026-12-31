"""Convert spatially grounded paper remittance results into the existing EOB report."""

import re
from dataclasses import replace
from typing import Any

from src.pipeline.era_codes import CODE_MAP_VERSION, explain_provider_adjustment
from src.pipeline.remittance_layout import adjustment_codes
from src.validation.remittance import (
    MONEY_FIELDS,
    Amount,
    Evidence,
    classify_patient_costs,
    reconcile_claim,
    reconcile_transaction,
    recover_claim_subtotal,
)


_STATUS_CODES = {"denied": "4", "claim denied": "4", "processed as primary": "1", "processed as secondary": "2",
                 "processed as tertiary": "3", "reversal of previous payment": "22"}
_STATUS_LABELS = {"NOPAYMENT": "No payment", "PROCESSED": "Processed", "DENIED": "Denied", "CLAIMDENIED": "Denied",
                  "PROCESSEDASPRIMARY": "Processed as primary", "PROCESSEDASSECONDARY": "Processed as secondary",
                  "PROCESSEDASTERTIARY": "Processed as tertiary", "REVERSALOFPREVIOUSPAYMENT": "Reversal of previous payment"}
_PAYMENT_METHODS = {"NOPAYMENT": "No payment", "CHECK": "Check", "CHEQUE": "Check", "ACH": "ACH", "EFT": "EFT",
                    "ELECTRONICFUNDSTRANSFER": "EFT", "AUTOMATEDCLEARINGHOUSE": "ACH"}


def _standardize(evidence: Evidence, vocabulary: dict[str, str]) -> Evidence:
    key = re.sub(r"[^A-Z0-9]", "", evidence.text.upper())
    return replace(evidence, text=vocabulary.get(key, evidence.text), raw_text=evidence.raw_text or evidence.text)


def _field(evidence: Evidence) -> tuple[str, str]:
    return evidence.text, evidence.source


def _money(amount: Amount) -> tuple[str, str]:
    return str(amount.value), ", ".join(dict.fromkeys(item.source for item in amount.evidence))


def _amount_fields(fields: dict[str, Evidence], amounts: dict[str, Amount]) -> dict[str, Any]:
    return {**{key: {"value": field.text, "origin": field.origin, "evidence": [field.public()]} for key, field in fields.items()},
            **{key: amount.public() for key, amount in amounts.items()}}


def _code_entries(level: dict[str, Any], page: int) -> list[dict[str, Any]]:
    entries = []
    for code in level["codes"]:
        group, reason = code.split("-", 1)
        itemized = [value["amount"] for value in level.get("itemized_adjustments", []) if value["code"] == code]
        if itemized:
            entries.extend({"group": group, "reason": reason, "amount": str(amount.value), "source": _money(amount)[1],
                            "evidence": [evidence.public() for evidence in amount.evidence]} for amount in itemized)
        else:
            # The separate ADJ column must never be allocated to codes with no printed amounts.
            cells = level.get("code_cells", [])
            matching = [evidence for evidence in cells if code in adjustment_codes(evidence.text)]
            entries.append({"group": group, "reason": reason, "amount": None, "source": f"Page {page}",
                            "evidence": [evidence.public() for evidence in (matching or cells)],
                            "origin": "recovered" if matching and all(evidence.origin == "recovered" for evidence in matching) else "extracted"})
    return entries


def _render_claim(claim: dict[str, Any], document_fields: dict[str, Evidence], symbol: str | None) -> dict[str, Any]:
    page = claim["page"]
    fields = claim["fields"]
    amounts = claim["amounts"]
    breakdown = classify_patient_costs(claim)
    checks = reconcile_claim(claim)
    source = f"Page {page}"
    status = fields["claim_status"].text if "claim_status" in fields else ""
    status_code = status if status in {"1", "2", "3", "4", "19", "20", "21", "22", "23", "25"} else _STATUS_CODES.get(status.casefold(), "")
    currency = document_fields.get("currency")
    remittance_fields = {key: value for key, value in document_fields.items() if key != "currency"}
    if "payment_method" in remittance_fields:
        remittance_fields["payment_method"] = _standardize(remittance_fields["payment_method"], _PAYMENT_METHODS)
    evidence_fields = {**remittance_fields, **fields}
    details: dict[str, Any] = {
        **{key: _field(value) for key, value in evidence_fields.items()},
        **{key: _money(value) for key, value in {**breakdown, **amounts}.items()},
        "page": page, "claim_status": (status_code, source), "claim_status_label": status if not status.isdigit() else "",
        "currency": _field(currency) if currency and re.fullmatch(r"[A-Z]{3}", currency.text) else (None, None),
        "currency_symbol": symbol,
        "remarks": [(code, evidence.source) for code, evidence in claim["remarks"]],
        "adjustments": _code_entries(claim, page), "service_lines": [],
        "evidence": _amount_fields(evidence_fields, {**breakdown, **amounts}),
        "missing_reasons": dict.fromkeys(claim.get("unreadable", []), "unreadable"),
        "source_method": next(iter(fields.values())).method if fields else None,
    }
    for line in claim["lines"]:
        cells = line["fields"]
        values = line["amounts"]
        reported = {key: _money(amount) for key, amount in values.items()}
        details["service_lines"].append({
            "source": next(iter(cells.values())).source if cells else source,
            "procedure": cells["procedure"].text if "procedure" in cells else None,
            "charges": reported.get("charges", (None,))[0], "paid": reported.get("paid", (None,))[0],
            "allowed_amount": reported.get("allowed_amount"), "adjusted": reported.get("adjusted"),
            "patient_share": reported.get("patient_share"), "service_dates": {"service": _field(cells["service_dates"])} if "service_dates" in cells else {},
            "units": _field(cells["units"]) if "units" in cells else None,
            "modifiers": _field(cells["modifiers"]) if "modifiers" in cells else None,
            "adjustments": _code_entries(line, (line["code_cells"][0].page if line["code_cells"] else page)),
            "remarks": [(code, item.source) for code, item in line["remarks"]],
            "remark_evidence": {code: item.public() for code, item in line["remarks"]},
            "remarks_unreadable": bool(line["remark_cells"] and not line["remarks"]),
            "evidence": _amount_fields(cells, values),
            "unreadable": list(line["raw_amounts"].keys() - values.keys()),
        })
    issues = [{"code": "missing_scan_amount", "page": page, "field": name.replace("_", " ")}
              for name in ("charges", "paid", "patient_share") if name not in amounts]
    if claim["problem_cells"]:
        issues.append({"code": "ambiguous_scan_cells", "page": page})
    if claim.get("reread_conflicts"):
        issues.append({"code": "scan_reread_conflict", "page": page})
    if any(result["requires_review"] for result in checks):
        issues.append({"code": "scan_financial_review", "page": page})
    return {"outcome": "needs_review", "details": details, "issues": issues, "financial_validation": checks,
            "sources": {key: _money(amounts[key])[1] if key in amounts else source for key in MONEY_FIELDS},
            **{key: str(amounts[key].value) if key in amounts else None for key in MONEY_FIELDS}}


def assemble_report(pages: list[dict[str, Any]], issues: list[dict[str, Any]], *, extended_recovery: bool = False) -> dict[str, Any]:
    fields = {}
    conflicting_fields = set()
    totals = {}
    claims = []
    provider_adjustments = []
    for page in pages:
        provider_adjustments.extend(page.get("provider_adjustments", []))
        for key, evidence in page["fields"].items():
            if key in fields and fields[key].text.casefold() != evidence.text.casefold():
                conflicting_fields.add(key)
            else:
                fields.setdefault(key, evidence)
        for key, amount in page["totals"].items():
            if key not in totals:
                totals[key] = amount
            elif amount.value != totals[key].value:
                issues.append({"code": "conflicting_scan_totals", "page": amount.evidence[0].page})
        for claim in page["claims"]:
            claim["document_fields"] = page["fields"]
            if status := claim["fields"].get("claim_status"):
                claim["fields"]["claim_status"] = _standardize(status, _STATUS_LABELS)
            prior = claims[-1] if claims else None
            reference = claim["fields"].get("reference")
            if not reference:
                issues.append({"code": "scan_claim_without_reference", "page": claim["page"]})
                continue
            previous = prior["fields"].get("reference") if prior else None
            same_reference = previous and reference.text == previous.text
            common_identity = {key for key in ("patient_name", "member_id") if prior and key in prior["fields"] and key in claim["fields"]}
            if (same_reference and common_identity and prior["page"] != claim["page"] and not prior["closed"] and not prior["amounts"]
                    and all(prior["fields"][key].text.casefold() == claim["fields"][key].text.casefold() for key in common_identity)):
                prior["lines"].extend(claim["lines"])
                prior["fields"] = {**claim["fields"], **prior["fields"]}
                prior["amounts"].update(claim["amounts"])
                prior["problem_cells"].extend(claim["problem_cells"])
                prior["closed"] = claim["closed"]
            else:
                if any(reference.text == item["fields"]["reference"].text for item in claims):
                    issues.append({"code": "repeated_scan_claim_reference", "page": claim["page"]})
                claims.append(claim)
    if conflicting_fields:
        issues.append({"code": "conflicting_remittance_metadata"})
    coverage_issues = {"scan_page_without_claims", "scan_page_ocr_failed", "scan_claim_without_reference",
                       "repeated_scan_claim_reference", "conflicting_scan_totals", "conflicting_remittance_metadata"}
    complete = not any(issue["code"] in coverage_issues for issue in issues) and all(claim["closed"] for claim in claims)
    recover_claim_subtotal(claims, totals, "charges", complete=complete)
    if extended_recovery:
        recover_claim_subtotal(claims, totals, "allowed_amount", complete=complete)
    known_impacts = [item["amount"] for item in provider_adjustments if item["payment_impact"]]
    claim_totals, transaction_checks = reconcile_transaction(totals, claims, complete=complete, provider_adjustments=known_impacts,
                                                            payment_impact_unclear=len(known_impacts) != len(provider_adjustments))
    if any(check["requires_review"] for check in transaction_checks):
        issues.append({"code": "scan_transaction_financial_review"})
    symbol = next((symbol for symbol in ("$", "€", "£", "¥") if any(symbol in e.text for value in totals.values() for e in value.evidence)), None)
    return {
        "outcome": "needs_review" if claims else "invalid",
        "claims": [_render_claim(claim, {**{key: value for key, value in fields.items() if key not in conflicting_fields},
                                        **claim["document_fields"]}, symbol) for claim in claims],
        "issues": [*issues, *([] if claims else [{"code": "no_scan_claims_found"}])],
        "transaction": {"reported": {key: value.public() for key, value in totals.items()},
                        "calculated_claim_totals": {key: value.public() for key, value in claim_totals.items()},
                        "provider_adjustments": [{"code": item["code"], "explanation": explain_provider_adjustment(item["code"]),
                                                  "amount": item["amount"].public() if item["amount"] else None,
                                                  "payment_impact_confirmed": item["payment_impact"]} for item in provider_adjustments],
                        "code_map_version": CODE_MAP_VERSION,
                        "validation": transaction_checks},
    }
