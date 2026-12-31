"""Associate remittance values with printed labels, table columns and claim boundaries."""

import re
from dataclasses import replace
from difflib import SequenceMatcher
from itertools import pairwise
from statistics import median
from typing import Any

from src.validation.remittance import MONEY_FIELDS, Evidence, read_amount


_HEADERS = {
    "service_date": ("DOS", "Service Date", "Date of Service"),
    "procedure": ("CPT", "HCPCS", "CPT HCPCS", "Procedure", "Procedure Code"),
    "units": ("Units", "Qty", "Quantity"),
    "modifiers": ("Modifier", "Modifiers", "Mod"),
    "charges": ("Billed", "Charges", "Submitted Amount", "Billed Amount", "Provider Charges", "Submitted Charges", "Charge Amt"),
    "allowed_amount": ("Allowed", "Approved Amount", "Allowed Amount", "Approved", "Eligible Amount", "Allowed Amt"),
    "adjusted": ("ADJ", "Adjustment", "Adjustments", "Write-off", "Adjustment Amount", "Contractual Adjustment", "Adj Amt"),
    "patient_share": ("PAT RESP", "PR", "Patient Responsibility", "Patient Resp", "Member Responsibility", "Member Owes"),
    "paid": ("Paid", "Plan Paid", "Benefit Paid", "Amount Paid", "Insurance Payment", "Paid Amt", "Payer Paid"),
    "codes": ("Reason Code", "Group Reason", "Adjustment Code", "CARC", "Reason Codes"),
    "remarks": ("Remark Code", "Remark Codes", "RARC"),
}
_LABELS = {
    "patient_name": r"(?:patient(?:\s*name)?|member\s*name)",
    "member_id": r"(?:member(?:\s*(?:id|identifier|number))?|subscriber\s*(?:id|number)|medicare\s*id)",
    "reference": r"(?:cla[i1l]m(?:\s*(?:id|number|reference|no\.?))?|patient\s*control\s*number)",
    "payer_claim_reference": r"payer\s*claim\s*(?:reference|id|number|no\.?)",
    "claim_status": r"(?:claim\s*)?(?:status|st[ait]*t?us|stts)",
    "payer": r"(?:payer(?:\s*name)?|health\s*plan|insurer)",
    "payee": r"(?:payee(?:\s*name)?|billing\s*provider|provider\s*name)",
    "provider_id": r"(?:prov[iIl]der[\s.\-]*(?:id|identifier|number|no\.?)|npi)",
    "remittance_date": r"(?:remittance\s*date|payment\s*date)",
    "payment_trace": r"(?:trace(?:\s*[/]\s*re[ft]erence|\s*(?:reference|number|id))?|check\s*number|eft\s*trace)",
    "payment_method": r"(?:payment\s*method|payment\s*type)",
    "currency": r"currency(?:\s*code)?",
}
_LABEL_PATTERNS = {name: re.compile(rf"^\s*(?:{pattern})\s*:\s*(\S.*)$", re.I) for name, pattern in _LABELS.items()}
_REMARK = re.compile(r"(?<![A-Z0-9])(?:MA|M|N)\d{1,4}(?![A-Z0-9])", re.I)
_REMARK_LABEL = re.compile(r"^(?:remarks?(?:\s*codes?)?|rarcs?)\s*(?:[.:]\s*|\s+|$)(.*)$", re.I)
_REMARK_LIST = re.compile(r"(?:MA|M|N)\d{1,4}(?:[\s,;/]+(?:MA|M|N)\d{1,4})*", re.I)
_CODE = re.compile(r"(?<![A-Z0-9])(CO|CR|OA|PI|PR)[ -]*([A-Z]?\d{1,3})(?![A-Z0-9])", re.I)
_CPT = re.compile(r"(?:[A-Z]\d{4}|\d{4}[A-Z0-9])(?:[- :][A-Z0-9]{2})*")
_DATE = re.compile(r"(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})")
_PLAN_TITLE = re.compile(r"\b(?:health\s*plan|insurance|benefits?|mutual|assurance)(?:\s+services)?$", re.I)
_PROVIDER_ADJ = re.compile(r"^provider(?:[ -]level)?\s*adjustment\s*(\(payment impact\))?\s*:\s*([A-Z0-9]{2})\s+(.+)$", re.I)
_TRANSACTION_HEADERS = {"TOTALBILLED": "charges", "TOTALCHARGES": "charges", "PLANPAID": "paid", "PAYMENTTOTAL": "paid",
                        "PATIENTRESP": "patient_share", "PATIENTRESPONSIBILITY": "patient_share",
                        "TOTALALLOWED": "allowed_amount", "TOTALADJUSTMENTS": "adjusted"}
_CLAIM_TOTALS = {"CLAIMTOTAL", "CLAIMTOTALS", "TOTALFORCLAIM", "CLAIMSUBTOTAL"}


def _key(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


_EXACT_HEADERS = {_key(alias): name for name, aliases in _HEADERS.items() for alias in aliases}


def _one_edit(first: str, second: str) -> bool:
    if len(first) == len(second):
        return sum(a != b for a, b in zip(first, second, strict=True)) == 1
    if len(first) > len(second):
        first, second = second, first
    return len(second) - len(first) == 1 and any(second[:i] + second[i + 1:] == first for i in range(len(second)))


def _header(text: str) -> str | None:
    key = _key(text)
    if key in _EXACT_HEADERS:
        return _EXACT_HEADERS[key]
    fuzzy = {name for alias, name in _EXACT_HEADERS.items() if len(key) >= 3 and _one_edit(key, alias)}
    return next(iter(fuzzy)) if len(fuzzy) == 1 else None


def _middle(cell: Evidence) -> float:
    assert cell.box is not None
    return (cell.box[1] + cell.box[3]) / 2


def _x(cell: Evidence, *, right: bool = False) -> float:
    assert cell.box is not None
    return cell.box[2] if right else cell.box[0]


def rows_from_cells(cells: list[Evidence]) -> list[list[Evidence]]:
    valid = [cell for cell in cells if cell.box is not None]
    rows: list[list[Evidence]] = []
    if not valid:
        return rows
    close = median(cell.box[3] - cell.box[1] for cell in valid if cell.box is not None) * 0.54
    for cell in sorted(valid, key=_middle):
        if not rows or abs(_middle(cell) - median(map(_middle, rows[-1]))) > close:
            rows.append([cell])
        else:
            rows[-1].append(cell)
    return [sorted(row, key=_x) for row in rows]


def _metadata(row: list[Evidence]) -> dict[str, Evidence]:
    fields = {}
    for cell in row:
        for name, pattern in _LABEL_PATTERNS.items():
            match = pattern.fullmatch(cell.text)
            if match:
                fields[name] = replace(cell, text=match[1].strip(), raw_text=cell.raw_text or cell.text)
                break
    return fields


def _metadata_from_document(rows: list[list[Evidence]]) -> tuple[dict[str, Evidence], dict[str, Any]]:
    fields = {}
    totals = {}
    for index, row in enumerate(rows):
        current = _metadata(row)
        if {"reference", "patient_name"} & current.keys():
            break
        following = rows[index + 1] if index + 1 < len(rows) else []
        following = [] if {"reference", "patient_name"} & _metadata(following).keys() else following
        fields.update({key: value for key, value in current.items() if key not in fields})
        for cell in row:
            key = _key(cell.text)
            if key.startswith("PAYEEBILLINGPROVIDER") and "payee" not in fields and following:
                candidate = min(following, key=lambda item: abs(_x(cell) - _x(item)))
                if ":" not in candidate.text and not read_amount(candidate):
                    fields["payee"] = candidate
            if index < 4 and _PLAN_TITLE.search(cell.text) and "payer" not in fields:
                fields["payer"] = cell
            if "payment_method" not in fields:
                method = re.fullmatch(r"([A-Z]{5,8})\s*method\s*[:.]?\s*(EFT|ACH|CHECK|NO\s+PAYMENT)", cell.text, re.I)
                if method and SequenceMatcher(None, method[1].upper(), "PAYMENT").ratio() >= 0.71:
                    fields["payment_method"] = replace(cell, text=method[2], raw_text=cell.text)
            heading = _TRANSACTION_HEADERS.get(key)
            if not heading and key.endswith("BILLED") and 4 <= len(key[:-6]) <= 6:
                # The amount and the BILLED label were read. Allow damage to the TOTAL prefix only in the summary area.
                if SequenceMatcher(None, key[:-6], "TOTAL").ratio() >= 0.66:
                    heading = "charges"
            if heading:
                amounts = [item for item in following if read_amount(item)]
                if amounts:
                    amount = min(amounts, key=lambda item: abs(_x(cell) - _x(item)))
                    if abs(_x(cell) - _x(amount)) <= max(18, (_x(cell, right=True) - _x(cell)) * 0.6):
                        totals[heading] = read_amount(amount)
            printed = re.match(r"^payment\s*total\s*:\s*(\$?[\d,]+\.\d{2})\b", cell.text, re.I)
            if printed:
                amount = read_amount(replace(cell, text=printed[1], raw_text=cell.text))
                if amount:
                    totals["paid"] = amount
    return fields, totals


def _new_claim(fields: dict[str, Evidence], page: int) -> dict[str, Any]:
    return {"fields": fields, "amounts": {}, "lines": [], "codes": [], "remarks": [], "page": page,
            "closed": False, "problem_cells": [], "layout_detected": False, "header_rows": []}


def _row_values(row: list[Evidence], columns: dict[str, Evidence]) -> tuple[dict[str, Evidence], list[str]]:
    values = {}
    problems = []
    numeric = {key: header for key, header in columns.items() if key in MONEY_FIELDS}
    for cell in row:
        if re.fullmatch(r"[()$€£¥+\u2212\-\d,.: ]+", cell.text) and (read_amount(cell) or len(cell.text) >= 4) and numeric:
            key, header = min(numeric.items(), key=lambda item: abs(_x(item[1], right=True) - _x(cell, right=True)))
            # Date/units/procedure values cannot enter financial columns.
            if _x(cell, right=True) < min(_x(mark) for mark in numeric.values()) - 4:
                continue
            if abs(_x(cell, right=True) - _x(header, right=True)) > max(15, _x(header, right=True) - _x(header)):
                continue
            if key in values:
                problems.append(key)
            values[key] = cell
    for key in problems:
        values.pop(key, None)
    return values, problems


def _in_column(cell: Evidence, key: str, columns: dict[str, Evidence]) -> bool:
    label = columns.get(key)
    if label is None:
        return False
    left = _x(label)
    next_heading = min((_x(other) for other in columns.values() if _x(other) > left), default=float("inf"))
    return left - 14 <= _x(cell) < next_heading - 6


def remark_codes(text: str) -> list[str]:
    label = _REMARK_LABEL.fullmatch(text.strip())
    values = label[1].strip() if label else text.strip()
    if not _REMARK_LIST.fullmatch(values):
        return []
    return list(dict.fromkeys(code.upper() for code in _REMARK.findall(values)))


def damaged_remark_label(text: str) -> str | None:
    """Locate a likely remark continuation without using its value to select the service."""
    match = re.fullmatch(r"([A-Za-z]{4,7}?)(?:[.:\s]+|(?=[MN]))(\S.*)", text.strip(), re.I)
    if match and any(_one_edit(_key(match[1]), label) for label in ("REMARK", "REMARKS")):
        return match[2]
    return None


def _remark_cells(row: list[Evidence], columns: dict[str, Evidence]) -> list[Evidence]:
    cells = []
    for index, cell in enumerate(row):
        label = _REMARK_LABEL.fullmatch(cell.text.strip())
        if label and not label[1] and index + 1 < len(row):
            following = row[index + 1]
            if _x(following) - _x(cell, right=True) <= 18 and re.fullmatch(r"[A-Za-z][A-Za-z0-9' /,;]{1,20}", following.text):
                x0, y0, _, y1 = cell.box
                _, next_y0, x1, next_y1 = following.box
                union = (x0, min(y0, next_y0), x1, max(y1, next_y1))
                a, b = cell.original_box, following.original_box
                original = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])) if a and b else None
                cells.append(replace(cell, text=f"{cell.text} {following.text}", box=union, original_box=original))
                continue
        codes = remark_codes(cell.text)
        in_remark_column = _in_column(cell, "remarks", columns)
        looks_like_remark = re.fullmatch(r"(?:MA|M|N)[0-9ILO']{1,4}", cell.text, re.I)
        if label or (in_remark_column and (codes or looks_like_remark)) or (codes and _in_column(cell, "codes", columns)):
            cells.append(cell)
    return cells


def _record_remarks(line: dict[str, Any], cells: list[Evidence]) -> None:
    for cell in cells:
        if cell not in line["remark_cells"]:
            line["remark_cells"].append(cell)
        known = {code for code, _ in line["remarks"]}
        line["remarks"].extend((code, cell) for code in remark_codes(cell.text) if code not in known)


def _adjustment_region(row: list[Evidence], columns: dict[str, Evidence]) -> Evidence | None:
    heading = columns.get("codes")
    if heading is None or heading.method == "pdf_text":
        return None
    left, right = _x(heading), _x(heading, right=True)
    next_heading = min((_x(cell) for cell in columns.values() if _x(cell) > left), default=float("inf"))
    top = median(cell.box[1] for cell in row)
    bottom = median(cell.box[3] for cell in row)
    inset = (bottom - top) / 4
    return Evidence("", heading.page, (left - inset, top - 1, min(right + inset, next_heading - 6), bottom + 1), "ocr_crop")


def _service(row: list[Evidence], columns: dict[str, Evidence], amounts: dict[str, Evidence]) -> dict[str, Any] | None:
    if not amounts:
        return None
    dates = [cell for cell in row if _DATE.fullmatch(cell.text)]
    heading = columns.get("procedure")
    if heading:
        choices = [cell for cell in row if abs(_x(cell) - _x(heading)) <= max(12, _x(heading, right=True) - _x(heading))]
    else:
        choices = [cell for cell in row if dates and _x(dates[0], right=True) < _x(cell)
                   and _x(cell, right=True) < min(_x(anchor) for anchor in amounts.values()) and valid_procedure(cell.text, "")]
        if len(choices) != 1:
            choices = []
    if not choices and not dates:
        return None
    fields = {}
    if choices and valid_procedure(choices[0].text, heading.text if heading else ""):
        cell = choices[0]
        fields["procedure"] = replace(cell, text=cell.text.rstrip("."), raw_text=cell.text)
    if dates:
        fields["service_dates"] = dates[0]
    for key in ("units", "modifiers"):
        if key in columns:
            matching = [cell for cell in row if abs(_x(cell) - _x(columns[key])) < 12]
            if matching:
                fields[key] = matching[0]
    shared_code_column = [cell for cell in row if _in_column(cell, "codes", columns)]
    code_cells = [cell for cell in shared_code_column if not remark_codes(cell.text) and not _REMARK_LABEL.match(cell.text)]
    codes = list(dict.fromkeys(code for cell in code_cells for code in adjustment_codes(cell.text)))
    line = {"fields": fields, "amounts": {key: value for key, cell in amounts.items() if (value := read_amount(cell)) is not None},
            "raw_amounts": amounts, "codes": codes, "code_cells": code_cells, "remarks": [], "remark_cells": [],
            "row_cells": row, "columns": columns, "remark_candidates": [],
            "itemized_adjustments": _itemized_adjustments(code_cells),
            "code_region": None if shared_code_column else _adjustment_region(row, columns),
            "procedure_cell": choices[0] if choices else None, "procedure_heading": heading.text if heading else ""}
    _record_remarks(line, _remark_cells(row, columns))
    return line


def valid_procedure(text: str, heading: str) -> bool:
    code = text.upper().rstrip(".")
    return bool(_CPT.fullmatch(code)) and (_key(heading) != "CPT" or code[0].isdigit())


def adjustment_codes(text: str) -> list[str]:
    return list(dict.fromkeys(f"{match[1].upper()}-{match[2].upper()}" for match in _CODE.finditer(text)))


def _itemized_adjustments(cells: list[Evidence]) -> list[dict[str, Any]]:
    adjustments = []
    for cell in cells:
        for component in cell.text.split("/"):
            code = _CODE.search(component)
            if not code:
                continue
            raw_amount = component[code.end():].strip().lstrip(":=").strip()
            amount = read_amount(replace(cell, text=raw_amount, raw_text=cell.text))
            if amount:
                adjustments.append({"code": f"{code[1].upper()}-{code[2].upper()}", "amount": amount})
    return adjustments


def _table_headings(row: list[Evidence]) -> dict[str, Evidence]:
    headers = {key: cell for cell in row if (key := _header(cell.text)) is not None}
    monetary = len(headers.keys() & set(MONEY_FIELDS))
    if ("procedure" in headers and monetary >= 2) or ("service_date" in headers and monetary >= 3):
        return headers
    return {}


def _complete_headings(headers: dict[str, Evidence], candidates: list[dict[str, Evidence]]) -> dict[str, Evidence]:
    """Reuse verified headings only from repeated, geometrically aligned tables on this page."""
    completed = dict(headers)
    spans = sorted(_x(cell) for cell in headers.values())
    tolerance = min(right - left for left, right in pairwise(spans)) / 5
    for other in candidates:
        shared = headers.keys() & other.keys()
        if len(shared) < 4 or len(shared & set(MONEY_FIELDS)) < 2:
            continue
        offsets = [_x(headers[key]) - _x(other[key]) for key in shared]
        offset = median(offsets)
        if abs(offset) > tolerance or any(abs(value - offset) > tolerance for value in offsets):
            continue
        for key in (other.keys() & {*MONEY_FIELDS, "codes"}) - completed.keys():
            cell = other[key]
            assert cell.box is not None
            if any(abs(_x(heading) - _x(cell) - offset) < tolerance for heading in completed.values()):
                continue
            x0, y0, x1, y1 = cell.box
            completed[key] = replace(cell, box=(x0 + offset, y0, x1 + offset, y1))
    return completed


def parse_page(cells: list[Evidence], page: int, *, alternate_cells: list[Evidence] | None = None) -> dict[str, Any]:
    rows = rows_from_cells(cells)
    remittance, transaction = _metadata_from_document(rows)
    alternate_rows = rows_from_cells(alternate_cells or [])
    if alternate_rows:
        extra_fields, extra_totals = _metadata_from_document(alternate_rows)
        remittance = {**extra_fields, **remittance}
        transaction = {**extra_totals, **transaction}
    row_headings = [_table_headings(row) for row in rows]
    candidates = [header for header in [*row_headings, *map(_table_headings, alternate_rows)] if header]
    provider_adjustments = []
    for cell in cells:
        match = _PROVIDER_ADJ.fullmatch(cell.text)
        if match:
            amount = read_amount(replace(cell, text=match[3], raw_text=cell.text))
            provider_adjustments.append({"code": match[2].upper(), "amount": amount, "source": cell,
                                         "payment_impact": bool(match[1] and amount and match[3].startswith(("+", "-", "(")))})
    claims = []
    document_rows = []
    current = None
    columns = {}
    active_line = None
    previous_bottom = 0.0
    for row, headers in zip(rows, row_headings, strict=True):
        labels = _metadata(row)
        identity = labels.keys() & {"patient_name", "reference", "payer_claim_reference"}
        if identity:
            active_line = None
            if current is None or current["closed"] or any(key in current["fields"] for key in identity):
                current = _new_claim({}, page)
                claims.append(current)
                columns = {}
        if current is None:
            if not claims:
                document_rows.append(row)
            continue
        if identity or labels.keys() & {"member_id", "claim_status"}:
            current["fields"].update(labels)
        if any(_key(cell.text).endswith("LEGEND") for cell in row):
            current = None
            active_line = None
            continue
        if headers:
            columns = _complete_headings(headers, candidates)
            current["layout_detected"] = True
            active_line = None
            continue
        if current["closed"]:
            continue
        if not columns:
            current["header_rows"].append(row)
        values, problems = _row_values(row, columns)
        is_total = any(_key(cell.text) in _CLAIM_TOTALS for cell in row) or (
            len(values) >= 2 and any(_one_edit(_key(cell.text), "CLAIMTOTAL") for cell in row[:1])
        )
        current["problem_cells"].extend(problems)
        if is_total:
            current["amounts"].update({key: value for key, cell in values.items() if (value := read_amount(cell)) is not None})
            current["raw_amounts"] = values
            current["row_cells"], current["columns"] = row, columns
            current["unreadable"] = sorted(values.keys() - current["amounts"].keys())
            current["closed"] = True
            active_line = None
        elif values and (line := _service(row, columns, values)) is not None:
            current["lines"].append(line)
            active_line = line
            previous_bottom = median(cell.box[3] for cell in row)
        elif not values and active_line is not None and (notes := _remark_cells(row, columns)):
            first = notes[0]
            if -5 <= first.box[1] - previous_bottom <= (first.box[3] - first.box[1]) * 1.4:
                _record_remarks(active_line, notes)
                previous_bottom = median(cell.box[3] for cell in notes)
            else:
                active_line = None
        elif values == {} and any(re.match(r"^claim\s*adjustments?\s*:", cell.text, re.I) for cell in row):
            active_line = None
            claim_cells = [cell for cell in row if re.match(r"^claim\s*adjustments?\s*:", cell.text, re.I)]
            current.setdefault("code_cells", []).extend(claim_cells)
            current.setdefault("itemized_adjustments", []).extend(_itemized_adjustments(claim_cells))
            current["codes"] = list(dict.fromkeys([*current["codes"], *(code for cell in claim_cells for code in adjustment_codes(cell.text))]))
        elif not values and active_line is not None and len(row) == 1 and damaged_remark_label(row[0].text):
            cell = row[0]
            if -5 <= cell.box[1] - previous_bottom <= (cell.box[3] - cell.box[1]) * 1.4:
                active_line["remark_candidates"].append(cell)
            active_line = None
        elif not columns:
            active_line = None
            for cell in row:
                label, separator, raw = cell.text.partition(":")
                key = _EXACT_HEADERS.get(_key(label))
                if separator and key in MONEY_FIELDS:
                    amount = read_amount(replace(cell, text=raw.strip(), raw_text=cell.text))
                    if amount:
                        current["amounts"][key] = amount
                if re.match(r"^(?:claim\s*)?adjustment\s*(?:code|group)", cell.text, re.I):
                    current["codes"].extend(code for code in adjustment_codes(cell.text) if code not in current["codes"])
                    current.setdefault("code_cells", []).append(cell)
        else:
            active_line = None
    return {"fields": remittance, "totals": transaction, "claims": claims, "cells": cells,
            "provider_adjustments": provider_adjustments, "document_rows": document_rows}
