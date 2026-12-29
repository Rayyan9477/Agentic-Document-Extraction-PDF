"""Build a claim-by-claim draft from the checked 835 and a constrained field selection."""

import re
from decimal import Decimal
from typing import Any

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
}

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
_CLAIM_STATUSES = {"1": "Processed as primary", "2": "Processed as secondary", "3": "Processed as tertiary",
                   "4": "Denied", "22": "Reversal of previous payment"}
_COST_CODES = {"deductible": "1", "coinsurance": "2", "copay": "3"}
_IDENTIFIERS = {"reference", "payer_claim_reference", "patient_name", "payee", "service_dates"}
_PAYMENT_FIELDS = {"charges", "allowed_amount", "paid", "patient_share", *_COST_CODES}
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

    include, exclude = [], []
    target = include
    unresolved = False
    for clause in re.split(r"[,;.!\n]+|\b(?:and|but|also)\b", instructions.lower()):
        clause = clause.strip()
        if not clause:
            continue
        action = re.match(r"(?:please\s+)?(do not (?:show|include)|don't (?:show|include)|leave out|exclude|omit|without|not|hide|show|include|add|only)\b", clause)
        if action:
            target = include if action[1] in {"show", "include", "add", "only"} else exclude
            clause = clause[action.end():]
        for match in _FIELD_PATTERNS.finditer(clause):
            if match.lastgroup is not None:
                target.append(match.lastgroup)
        remaining = _FIELD_PATTERNS.sub(" ", clause)
        if re.sub(r"\b(?:please|only|the|a|an|my|me|of|in|on|from|to|with|for|this|era|eob|draft)\b|\s+", "", remaining):
            unresolved = True
    if not include and not exclude:
        raise ValueError('No supported fields found. Try "show deductible, plan paid, and patient responsibility", or choose fields directly.')
    selected = [key for key in dict.fromkeys(include or PRESETS["standard"]["fields"]) if key not in exclude]
    if not selected:
        raise ValueError("The instructions exclude every selected field.")
    return selected, unresolved


def _format_amount(value: str, currency: str | None) -> str:
    amount = Decimal(value)
    prefix = _CURRENCY_SYMBOLS.get(currency, f"{currency} ") if currency else ""
    return f"{'-' if amount < 0 else ''}{prefix}{abs(amount):,.2f}"


def _rows(claim: dict[str, Any], key: str) -> list[tuple[str, str]]:
    details = claim["details"]
    service_lines = details["service_lines"]
    currency = details["currency"][0]
    if key in {"charges", "paid", "patient_share"}:
        return [(_format_amount(claim[key], currency), claim["sources"][key])] if claim[key] is not None else []
    if key == "claim_status":
        code, source = details[key]
        label = _CLAIM_STATUSES.get(code)
        return [(f"{label} ({code})" if label else f"Status code {code}", source)]
    if key == "service_lines":
        return [
            (f"{line['procedure']} · Billed {_format_amount(line['charges'], currency)} · Plan paid {_format_amount(line['paid'], currency)}",
             f"SVC01-03@{line['segment']}")
            for line in service_lines
        ]
    if key == "allowed_amount":
        return [(f"{_format_amount(line[key][0], currency)} · Service line {index}", line[key][1])
                for index, line in enumerate(service_lines, 1) if key in line]
    if key == "service_dates":
        return [day for level in [details, *service_lines] for day in level.get(key, {}).values()]
    if key == "remarks":
        return [remark for level in [details, *service_lines] for remark in level.get(key, [])]
    if key == "adjustments" or key in _COST_CODES:
        adjustments = [item for level in [details, *service_lines] for item in level["adjustments"]]
        if key == "adjustments":
            return [(f"{item['group']}-{item['reason']} · {_format_amount(item['amount'], currency)}", item["source"]) for item in adjustments]
        entries = [item for item in adjustments if item["group"] == "PR" and item["reason"] == _COST_CODES[key]]
        return [(_format_amount(str(sum(Decimal(item["amount"]) for item in entries)), currency),
                 ", ".join(dict.fromkeys(item["source"] for item in entries)))] if entries else []
    return [details[key]] if key in details else []


def build_eob_draft(content: str, selected: list[str], *, hide_identifiers: bool) -> dict[str, Any]:
    report = evaluate_835(content, include_eob_details=True)
    claim_issues = [issue for claim in report["claims"] for issue in claim["issues"]]
    if report["outcome"] == "invalid":
        return {"outcome": "invalid", "issues": report["issues"] + claim_issues, "claims": []}
    claims = []
    show_currency = bool(_PAYMENT_FIELDS.intersection(selected) or {"service_lines", "adjustments"}.intersection(selected))
    for number, claim in enumerate(report["claims"], 1):
        rows = []
        for key in sorted(selected, key=lambda key: key != "patient_name"):
            hidden = hide_identifiers and key in _IDENTIFIERS
            entries = [] if hidden else _rows(claim, key)
            section = "payments" if key in _PAYMENT_FIELDS else "services" if key in _SERVICE_FIELDS else "claim"
            rows.append({"id": key, "label": FIELDS[key][0], "section": section, "hidden": hidden,
                         "entries": [{"value": value, "source": source} for value, source in entries]})
        code, source = claim["details"]["currency"]
        claims.append({"number": number, "outcome": claim["outcome"], "issues": claim["issues"], "fields": rows,
                       "currency": {"code": code, "source": source} if show_currency else None})
    return {"outcome": report["outcome"], "issues": report["issues"], "claims": claims}
