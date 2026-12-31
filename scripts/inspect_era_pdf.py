"""Read the rendered EOB and check field and row placement against its projection."""

import re
from unicodedata import normalize

import pymupdf


_AMOUNTS = re.compile(r"(?<![\w.])[+\u2212-]?\s*(?:(?:[A-Z]{3}\s+)?[A-Z]{0,2}[$€£¥]\s*)?\d[\d,]*\.\d{2}(?!\d)")
_MONEY_COLUMNS = {"charges", "allowed", "adjusted", "paid", "patient_share"}


def _space(text: str) -> str:
    return " ".join(normalize("NFKC", text).split())


def _amounts(text: str) -> list[str]:
    return ["".join(item.replace("\u2212", "-").split()) for item in _AMOUNTS.findall(text)]


def inspect_pdf(path, claim: dict) -> dict:
    issues = []
    with pymupdf.open(path) as document:
        pages = [normalize("NFKC", page.get_text()) for page in document]
    if not pages or any(f"Page {index} of {len(pages)}" not in page or "Draft only. Not a bill." not in page
                        for index, page in enumerate(pages, 1)):
        issues.append({"check": "page_footer"})
    text = "\n".join(pages)
    flattened = _space(text)
    if f"Claim {claim['number']}" not in flattened:
        issues.append({"check": "claim_header"})
    table = claim.get("service_table")
    skip = {"service_lines"} | ({"adjustments", "remarks", "service_dates", "allowed_amount"} if table else set())
    for field in claim["fields"]:
        if table and field["id"] == "service_lines":
            continue
        if not field["entries"] and not field["hidden"]:
            continue
        if field["id"] in skip and not field["entries"]:
            continue
        values = ["Hidden by privacy settings"] if field["hidden"] else [entry["value"] for entry in field["entries"]]
        for value in values:
            if _space(f"{field['label']} {value}") not in flattened:
                issues.append({"check": "claim_field", "field": field["id"]})
                break
    if not table:
        return {"pages": len(pages), "service_rows_checked": 0, "issues": issues}

    sections = re.split(r"(?m)^Service lines(?: continued)?\s*$", text)[1:]
    service_text = "\n".join(section.split("\nAdjustments and remarks\n", 1)[0].split("\nFields ", 1)[0]
                             for section in sections)
    if not sections or any("Procedure" not in section for section in sections):
        issues.append({"check": "service_table_header"})
    cursor = 0
    markers = []
    for index, row in enumerate(table["rows"], 1):
        procedures = row["procedure"]
        procedure = procedures[0]["value"] if procedures else ""
        hit = re.search(rf"(?m)^\s*{re.escape(procedure)}\s*$", service_text[cursor:]) if procedure else None
        if hit is None:
            issues.append({"check": "service_row_missing_or_unidentified", "row": index})
            continue
        markers.append((index, cursor + hit.start(), cursor + hit.end()))
        cursor += hit.end()
    for offset, (index, _, start) in enumerate(markers):
        end = markers[offset + 1][1] if offset + 1 < len(markers) else len(service_text)
        actual = service_text[start:end]
        row = table["rows"][index - 1]
        expected = [entry["value"] for column in table["columns"] if column["id"] in _MONEY_COLUMNS
                    for entry in row[column["id"]]]
        adjustments = row.get("adjustments", [])
        first_code = adjustments[0]["value"].split(" · ", 1)[0] if adjustments else None
        monetary_text = actual.split(first_code, 1)[0] if first_code else actual
        if _amounts(monetary_text) != _amounts(" ".join(expected)):
            issues.append({"check": "service_amounts_or_order", "row": index})
        for field in ("remarks", "adjustments"):
            for entry in row.get(field, []):
                code = entry["value"].split(" · ", 1)[0]
                if not re.search(rf"(?<!\w){re.escape(code)}(?!\w)", _space(actual)):
                    issues.append({"check": "service_code", "field": field, "row": index})
    return {"pages": len(pages), "service_rows_checked": len(markers), "issues": issues}
