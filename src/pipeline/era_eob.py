"""Build a claim-by-claim draft from the checked 835 and a constrained field selection."""

import re
from decimal import Decimal
from typing import Any

from src.pipeline.era_codes import explain_adjustment, explain_remark
from src.validation.era835 import evaluate_835


FIELDS = {
    "reference": ("Claim reference", "claim number|claim id|claim reference|patient control number"),
    "payer_claim_reference": ("Payer claim reference", "payer claim number|payer claim id|payer claim reference"),
    "claim_status": ("Claim status", "claim status|status code"),
    "payer": ("Health plan", "health plan|insurance company|insurer name|payer name|payer"),
    "payee": ("Payee", "payee|payee name"),
    "patient_name": ("Patient name", "patient name|member name"),
    "service_dates": ("Service dates", "service dates?|dates? of service|visit dates?"),
    "charges": ("Provider charges", "provider charges|billed amounts?|billed charges|charges"),
    "allowed_amount": ("Reported allowed amounts", "reported allowed amounts?|allowed amounts?|allowed charges"),
    "paid": ("Plan paid", "plan paid|insurance paid|insurer paid|payer paid|what (?:the )?(?:plan|insurance|payer) paid|(?:how much )?(?:the )?(?:plan|insurance|payer) covered|payments?|paid amounts?|paid"),
    "patient_share": ("Reported patient responsibility", "reported patient responsibility|patient responsibility|patient share|patient balance|what (?:i|the patient) owe[s]?|out.of.pocket"),
    "deductible": ("Reported deductible", "reported deductible|deductibles?"),
    "coinsurance": ("Reported coinsurance", "reported coinsurance|co.?insurance"),
    "copay": ("Reported copay", "reported copay|co.?pay(?:ments?)?"),
    "service_lines": ("Service lines", "service lines?|line items?|procedure codes?|services"),
    "adjustments": ("Adjustments and reason codes", "adjustments(?: and reason codes)?|adjustment codes?|reason codes?|carcs?|contractual adjustments"),
    "remarks": ("Remark codes", "remark codes?|remarks?|rarcs?"),
    "adjusted": ("Reported adjustments", "reported adjustments|adjustment amounts?|write[ -]?offs?"),
    "member_id": ("Member identifier", "member (?:id|identifier|number)|subscriber id"),
    "provider_id": ("Provider identifier", "provider (?:id|identifier|number)|npi"),
    "remittance_date": ("Remittance date", "remittance date|payment date"),
    "payment_trace": ("Payment reference", "payment (?:reference|trace)|trace number|check number"),
    "payment_method": ("Payment method", "payment method|payment type"),
}
SCAN_STANDARD_FIELDS = ("member_id", "provider_id", "remittance_date", "payment_trace", "payment_method", "adjusted")

PRESETS = {
    "standard": {"label": "Standard draft", "fields": [
        "patient_name", "reference", "payer_claim_reference", "payer", "payee", "service_dates", "claim_status",
        "charges", "allowed_amount", "paid", "patient_share", "deductible", "coinsurance", "copay",
        "service_lines", "adjustments", "remarks",
    ]},
    "costs": {"label": "Patient cost summary", "fields": [
        "reference", "payer", "charges", "allowed_amount", "paid", "patient_share", "deductible", "coinsurance", "copay",
    ]},
    "adjustments": {"label": "Payment and adjustments", "fields": [
        "reference", "payer_claim_reference", "claim_status", "paid", "service_lines", "adjustments", "remarks",
    ]},
}

_SPECIFIC_FIRST = ("payer_claim_reference", "paid", "adjustments")
_FIELD_PATTERNS = re.compile(
    r"\b(?:" + "|".join(f"(?P<{key}>{FIELDS[key][1]})" for key in dict.fromkeys((*_SPECIFIC_FIRST, *FIELDS))) + r")\b",
    re.IGNORECASE,
)
_CLAIM_STATUSES = {
    "1": "Processed as primary", "2": "Processed as secondary", "3": "Processed as tertiary", "4": "Denied",
    "19": "Primary, forwarded to another payer", "20": "Secondary, forwarded to another payer",
    "21": "Tertiary, forwarded to another payer", "22": "Reversal of previous payment",
    "23": "Forwarded without adjudication", "25": "Predetermination only",
}
_COST_CODES = {"deductible": "1", "coinsurance": "2", "copay": "3"}
_IDENTIFIERS = {"reference", "payer_claim_reference", "patient_name", "payee", "service_dates", "member_id", "provider_id", "payment_trace"}
_PAYMENT_FIELDS = {"charges", "allowed_amount", "paid", "patient_share", "adjusted", *_COST_CODES}
_SERVICE_FIELDS = {"service_lines", "adjustments", "remarks"}
_CURRENCY_SYMBOLS = {"USD": "$", "CAD": "CA$", "AUD": "A$", "NZD": "NZ$", "EUR": "€", "GBP": "£", "JPY": "¥"}


def select_fields(mode: str, preset: str, fields: list[str], instructions: str) -> tuple[list[str], bool]:
    """Interpret additive and exclusion requests using field names and their common aliases."""
    if mode == "preset":
        if preset not in PRESETS:
            raise ValueError("Select a valid EOB preset.")
        return list(PRESETS[preset]["fields"]), False
    if mode == "fields":
        if not fields or any(key not in FIELDS for key in fields):
            raise ValueError("Select at least one supported EOB field.")
        return list(dict.fromkeys(fields)), False

    selected, unresolved = resolve_instructions(instructions)
    if not selected:
        raise ValueError('No fields selected. Try "show deductible, plan paid, and patient responsibility", or choose fields directly.')
    return selected, bool(unresolved)


def resolve_instructions(instructions: str) -> tuple[list[str], list[str]]:
    """Return matching fields and the clauses the user needs to review."""
    include: list[str] = []
    exclude: list[str] = []
    target = include
    unresolved = []
    for original in re.split(r"[,;.!\n]+|\b(?:and|but|also)\b", instructions, flags=re.IGNORECASE):
        original = original.strip()
        if not original:
            continue
        clause = original.lower()
        action = re.match(r"(?:please\s+)?(do not (?:show|include)|don't (?:show|include)|leave out|exclude|omit|without|not|hide|show|include|add|only)\b", clause)
        if action:
            target = include if action[1] in {"show", "include", "add", "only"} else exclude
            clause = clause[action.end():]
        for match in _FIELD_PATTERNS.finditer(clause):
            if match.lastgroup is not None:
                target.append(match.lastgroup)
        remaining = _FIELD_PATTERNS.sub(" ", clause)
        if re.sub(r"\b(?:please|only|the|a|an|my|me|of|in|on|from|to|with|for|this|era|eob|draft)\b|\s+", "", remaining):
            unresolved.append(original)
    defaults = PRESETS["standard"]["fields"] if exclude else []
    selected = [key for key in dict.fromkeys(include or defaults) if key not in exclude]
    return selected, unresolved


def _format_amount(value: str, currency: str | None) -> str:
    amount = Decimal(value)
    prefix = currency if currency in {"$", "€", "£", "¥"} else _CURRENCY_SYMBOLS.get(currency, f"{currency} ") if currency else ""
    return f"{'-' if amount < 0 else ''}{prefix}{abs(amount):,.2f}"


def _entry(value: str, source: str, explanation: str | None = None) -> dict[str, Any]:
    entry = {"value": value, "source": source}
    if explanation is not None:
        entry["explanation"] = explanation
    return entry


def _adjustment_entries(levels: list[dict[str, Any]], currency: str | None) -> list[dict[str, Any]]:
    entries = []
    for level in levels:
        for item in level["adjustments"]:
            code = "-".join(filter(None, (item["group"], item["reason"]))) or "Adjustment"
            value = f"{code} · {_format_amount(item['amount'], currency)}" if item["amount"] is not None else code
            entry = _entry(value, item["source"], explain_adjustment(item["reason"], item["group"]) if item["reason"] else None)
            if "evidence" in item:
                entry.update(origin=item.get("origin", "extracted"), evidence=item["evidence"], validation_status="review")
            entries.append(entry)
    return entries


def _add_evidence(entries: list[dict[str, Any]], evidence: dict[str, Any] | None) -> list[dict[str, Any]]:
    if evidence and len(entries) == 1:
        entries[0].update(origin=evidence["origin"], evidence=evidence["evidence"], validation_status="review")
    return entries


def _remark_entries(level: dict[str, Any]) -> list[dict[str, Any]]:
    entries = []
    for code, source in level.get("remarks", []):
        entry = _entry(code, source, explain_remark(code))
        evidence = level.get("remark_evidence", {}).get(code)
        if evidence:
            entry.update(evidence=[evidence], origin="recovered" if evidence["method"] == "ocr_second_pass" else "extracted",
                         validation_status="review")
        entries.append(entry)
    return entries


def _service_table(lines: list[dict[str, Any]], selected: list[str], currency: str | None, hide_identifiers: bool) -> dict[str, Any] | None:
    if "service_lines" not in selected or not lines:
        return None
    columns = [("procedure", "Procedure"), ("charges", "Billed"), ("paid", "Plan paid")]
    if "service_dates" in selected:
        columns.insert(1, ("date", "Service date"))
    if "allowed_amount" in selected:
        columns.insert(-1, ("allowed", "Allowed"))
    scanned = any("evidence" in line for line in lines)
    if scanned and "adjusted" in selected:
        columns.insert(-1, ("adjusted", "Adjusted"))
    if scanned and "patient_share" in selected:
        columns.append(("patient_share", "Patient responsibility"))
    for key, label in (("units", "Units"), ("modifiers", "Modifiers")):
        if scanned and any(line.get(key) for line in lines):
            columns.insert(1, (key, label))
    if "adjustments" in selected:
        columns.append(("adjustments", "Adjustment codes" if scanned else "Adjustments"))
    show_line_remarks = scanned and "remarks" in selected and any(line.get("remarks") or line.get("remarks_unreadable") for line in lines)
    if show_line_remarks:
        columns.append(("remarks", "Remark codes"))
    rows = []
    for line in lines:
        row = {}
        for key, element in (("procedure", "SVC01"), ("charges", "SVC02"), ("paid", "SVC03")):
            value = line[key]
            source = line.get("source") or f"{element}@{line['segment']}"
            row[key] = [_entry(value if key == "procedure" else _format_amount(value, currency), source)] if value else []
        if "service_dates" in selected:
            row["date"] = ([_entry("Hidden by privacy settings", "")] if hide_identifiers
                           else [_entry(day, source) for day, source in line.get("service_dates", {}).values()])
        if "allowed_amount" in selected:
            reported = line.get("allowed_amount")
            row["allowed"] = [_entry(_format_amount(reported[0], currency), reported[1])] if reported else []
        if "adjustments" in selected:
            row["adjustments"] = _adjustment_entries([line], currency)
        if show_line_remarks:
            row["remarks"] = _remark_entries(line)
            if not row["remarks"] and line.get("remarks_unreadable"):
                row["remarks"] = [_entry("Unreadable in scan", line["source"])]
        for key in ("adjusted", "patient_share", "modifiers", "units"):
            if any(column == key for column, _ in columns):
                value = line.get(key)
                row[key] = [_entry(_format_amount(value[0], currency) if key in _PAYMENT_FIELDS else value[0], value[1])] if value else []
        if scanned:
            for key, entries in row.items():
                if hide_identifiers and key == "date":
                    continue
                field = {"date": "service_dates", "allowed": "allowed_amount"}.get(key, key)
                _add_evidence(entries, line["evidence"].get(field))
                if not entries and field in line["unreadable"]:
                    row[key] = [_entry("Unreadable in scan", line["source"])]
        rows.append(row)
    return {"columns": [{"id": key, "label": label} for key, label in columns], "rows": rows}


def _rows(claim: dict[str, Any], key: str) -> list[tuple[str, str]]:
    details = claim["details"]
    service_lines = details["service_lines"]
    currency = details["currency"][0] or details.get("currency_symbol")
    if key in {"charges", "paid", "patient_share", "adjusted"}:
        return [(_format_amount(claim[key], currency), claim["sources"][key])] if claim.get(key) is not None else []
    if key == "claim_status":
        code, source = details[key]
        if details.get("claim_status_label"):
            return [(details["claim_status_label"], source)]
        label = _CLAIM_STATUSES.get(code)
        return [(f"{label} ({code})" if label else f"Status code {code}", source)] if code else []
    if key == "service_lines":
        return [
            (f"{line['procedure']} · Billed {_format_amount(line['charges'], currency)} · Plan paid {_format_amount(line['paid'], currency)}",
             f"SVC01-03@{line['segment']}")
            for line in service_lines
        ]
    if key == "allowed_amount":
        reported = details.get(key)
        return ([(_format_amount(reported[0], currency), reported[1])] if reported else []) + [
            (f"{_format_amount(line[key][0], currency)} · Service line {index}", line[key][1])
            for index, line in enumerate(service_lines, 1) if line.get(key)
        ]
    if key == "service_dates":
        return [day for level in [details, *service_lines] for day in level.get(key, {}).values()]
    if key in _COST_CODES:
        if key in details:
            value, source = details[key]
            return [(_format_amount(value, currency), source)]
        if "page" in details:
            return []
        adjustments = [item for level in [details, *service_lines] for item in level["adjustments"]]
        entries = [item for item in adjustments if item["group"] == "PR" and item["reason"] == _COST_CODES[key]]
        if any(item["amount"] is None for item in entries):
            return []
        return [(_format_amount(str(sum(Decimal(item["amount"]) for item in entries)), currency),
                 ", ".join(dict.fromkeys(item["source"] for item in entries)))] if entries else []
    return [details[key]] if key in details else []


def _draft_entries(claim: dict[str, Any], key: str, tabulated_services: bool) -> list[dict[str, Any]]:
    details = claim["details"]
    levels = [details, *details["service_lines"]]
    currency = details["currency"][0] or details.get("currency_symbol")
    if key == "remarks":
        if "page" in details:
            claim_entries = _remark_entries(details)
            if tabulated_services:
                return claim_entries
            for index, line in enumerate(details["service_lines"], 1):
                for entry in _remark_entries(line):
                    entry["source"] = f"{entry['source']} · Service line {index}"
                    claim_entries.append(entry)
            return claim_entries
        return [entry for level in levels for entry in _remark_entries(level)]
    if key == "adjustments":
        return _adjustment_entries([details] if tabulated_services else levels, currency)
    if key == "service_dates" and tabulated_services:
        return [_entry(day, source) for day, source in details.get(key, {}).values()]
    if key == "allowed_amount" and tabulated_services:
        reported = details.get(key)
        return [_entry(_format_amount(reported[0], currency), reported[1])] if reported else []
    if key == "service_lines" and tabulated_services and "page" in details:
        return []
    return [_entry(value, source) for value, source in _rows(claim, key)]


def build_eob_draft(content: str, selected: list[str], *, hide_identifiers: bool) -> dict[str, Any]:
    return project_eob_draft(evaluate_835(content, include_eob_details=True), selected, hide_identifiers=hide_identifiers)


def project_eob_draft(report: dict[str, Any], selected: list[str], *, hide_identifiers: bool) -> dict[str, Any]:
    claim_issues = [issue for claim in report["claims"] for issue in claim["issues"]]
    if report["outcome"] == "invalid":
        return {"outcome": "invalid", "issues": report["issues"] + claim_issues, "claims": []}
    claims = []
    show_currency = bool(_PAYMENT_FIELDS.intersection(selected) or {"service_lines", "adjustments"}.intersection(selected))
    for number, claim in enumerate(report["claims"], 1):
        details = claim["details"]
        code, source = details["currency"]
        service_table = _service_table(details["service_lines"], selected, code or details.get("currency_symbol"), hide_identifiers)
        rows = []
        for key in sorted(selected, key=lambda key: key != "patient_name"):
            hidden = hide_identifiers and key in _IDENTIFIERS
            entries = [] if hidden else _draft_entries(claim, key, service_table is not None)
            if not hidden:
                _add_evidence(entries, details.get("evidence", {}).get(key))
            section = "payments" if key in _PAYMENT_FIELDS else "services" if key in _SERVICE_FIELDS else "claim"
            label = FIELDS[key][0]
            if key in _COST_CODES and entries and entries[0].get("origin") == "calculated":
                label = "Copayment" if key == "copay" else label.removeprefix("Reported ").capitalize()
                entries[0]["explanation"] = f"Classified from printed patient responsibility and PR-{_COST_CODES[key]}."
            row = {"id": key, "label": label, "section": section, "hidden": hidden, "entries": entries}
            if "page" in details and not entries and not hidden:
                default_reason = "not_reported" if details["source_method"] == "pdf_text" else "not_located_or_unreadable"
                row["missing_reason"] = details["missing_reasons"].get(key, default_reason)
            rows.append(row)
        status = details["claim_status"][0]
        status_label = details.get("claim_status_label") or _CLAIM_STATUSES.get(status)
        claims.append({"number": number, "status_code": status,
                       "status_label": status_label or (f"Status code {status}" if status else "Field not found"),
                       "outcome": claim["outcome"], "issues": claim["issues"], "fields": rows, "service_table": service_table,
                       "currency": {"code": code, "source": source} if show_currency else None})
        if "financial_validation" in claim:
            claims[-1]["financial_validation"] = claim["financial_validation"]
    return {"outcome": report["outcome"], "issues": report["issues"], "claims": claims,
            **({"transaction": report["transaction"], "can_finalize": False} if "transaction" in report else {})}
