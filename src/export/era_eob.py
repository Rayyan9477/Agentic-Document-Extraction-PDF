"""Render a checked claim draft for download without storing a file."""

from html import escape
from io import BytesIO
from typing import Any

import pymupdf


ISSUE_LABELS = {
    "invalid_x12_envelope": "The X12 envelope could not be read.",
    "invalid_transaction_boundary_or_type": "Expected an X12 835 transaction.",
    "repeated_claim_reference": "A claim reference appears more than once in the transaction.",
    "remittance_payment_does_not_reconcile": "The remittance payment does not reconcile with claim payments and provider adjustments.",
    "reversal_or_negative_amount": "The claim is a reversal or contains a negative amount.",
    "claim_charge_does_not_reconcile": "Claim charges do not reconcile with payment and adjustments.",
    "service_payments_differ_from_claim": "Service payments do not add up to the claim payment.",
    "service_charge_does_not_reconcile": "Service charges do not reconcile with payment and adjustments.",
    "reported_patient_share_missing": "The ERA does not report patient responsibility.",
    "patient_share_reported_on_reversal": "The reversal reports a patient responsibility amount. Review the original and corrected claims.",
    "patient_share_differs_from_pr_adjustments": "Reported patient responsibility differs from the PR adjustments.",
    "invalid_or_repeated_currency": "The ERA has an invalid or repeated currency segment. Amounts are shown without a currency symbol.",
    "patient_or_subscriber_correction_reported": "The payer reported corrected patient or subscriber information. Verify it before using this draft.",
    "verify_scan_against_source": "Review the draft against the original scan. Calculated amounts are labeled.",
    "scan_page_model_failed": "LM Studio could not reliably read this page. Review the source for omitted claims or fields.",
    "scan_claim_without_context": "An extracted entry had no claim reference, patient name, or service details. Check the source page.",
    "scan_claim_without_reference": "An entry had no verifiable claim reference. Check the source page before using the draft.",
    "scan_page_ocr_failed": "The page could not be read. Check the source for omitted claims or fields.",
    "scan_page_without_claims": "No claim boundary could be identified on this page.",
    "ambiguous_scan_cells": "Some table cells had conflicting reads or column assignments.",
    "scan_reread_conflict": "A focused reread found conflicting evidence. Verify the affected fields against the source.",
    "conflicting_scan_totals": "The document shows different transaction totals on different pages.",
    "conflicting_remittance_metadata": "Some remittance details differ between source pages. Review each claim in context.",
    "scan_financial_review": "Some amount checks need review. Compare the figures against the source.",
    "scan_transaction_financial_review": "The transaction totals need review before the remittance can be reconciled.",
    "repeated_scan_claim_reference": "This claim reference appears more than once. Compare the source pages before using the separate drafts.",
    "no_scan_claims_found": "No remittance claims could be read from the scan.",
    "incomplete_scan_adjustment_code": "An adjustment code could not be read in full. Verify it against the scan.",
}


def issue_message(issue: dict[str, Any]) -> str:
    code = issue["code"]
    if code == "unreadable_scan_amount":
        label = f"Could not read the {issue['field']} as a monetary amount."
    elif code == "missing_scan_amount":
        label = f"The {issue['field']} was not found. Some amount checks could not run."
    else:
        label = ISSUE_LABELS.get(code, code.replace("_", " "))
    if "page" in issue:
        return f"{label} (page {issue['page']})"
    if "segment" in issue:
        return f"{label} (segment {issue['segment']})"
    return label


_DRAFT_CSS = """
body { font: 9.5pt sans-serif; color: #172638; line-height: 1.3; }
h1 { font-size: 24pt; line-height: 1.13; color: #112842; margin: 0 0 7pt; }
h2 { font-size: 12pt; color: #112842; margin: 15pt 0 4pt; break-after: avoid; page-break-after: avoid; }
p { margin: 0; }
.draft { color: #664316; font-weight: bold; }
.claim-status { padding: 7pt 9pt; margin: 11pt 0 0; background: #e8f0f8; color: #112842; }
.status-review { background: #fff0d9; color: #664316; }
.review-list { margin: 0; padding: 6pt 8pt 6pt 25pt; background: #fff6e6; color: #533719; }
table { border-collapse: collapse; width: 100%; table-layout: fixed; }
th { background: #173451; color: #ffffff; text-align: left; padding: 5pt 7pt; }
td { border-bottom: 1px solid #d7e2ed; padding: 4pt 7pt; vertical-align: top; }
tr { break-inside: avoid; page-break-inside: avoid; }
.even td { background: #f1f6fb; }
.field { width: 32%; }
.value { width: 48%; overflow-wrap: anywhere; }
.source { width: 20%; overflow-wrap: anywhere; }
td.source, .missing { color: #425671; font-size: 9pt; }
.entry-note { color: #425671; font-size: 8pt; }
.service-table td { padding: 4pt; }
.scan { font-size: 8.5pt; line-height: 1.16; }
.scan h2 { margin: 8pt 0 3pt; }
.scan th, .scan td { padding: 2pt 5pt; }
.scan .service-table { font-size: 8pt; }
.scan .service-table .entry-note { font-size: 7pt; }
.scan .missing-fields { color: #425671; margin-top: 8pt; }
"""

def _entry_note(entry: dict[str, Any]) -> str:
    note = entry.get("explanation") or ("Calculated from source amounts" if entry.get("origin") == "calculated" else "")
    if entry.get("origin") == "recovered":
        note = f"{note} Recovered from source region.".strip()
    return f'<br><span class="entry-note">{escape(note)}</span>' if note else ""


def _field_table(title: str, fields: list[dict[str, Any]]) -> str:
    if not fields:
        return ""
    rows = []
    for field in fields:
        label = escape(field["label"])
        missing = "Hidden by privacy settings" if field["hidden"] else "Field not found in the ERA"
        for entry in field["entries"] or [{"value": missing, "source": ""}]:
            source = entry["source"]
            stripe = ' class="even"' if len(rows) % 2 else ""
            value_style = "value" if source else "value missing"
            rows.append(
                f'<tr{stripe}><td class="field">{label}</td><td class="{value_style}">{escape(entry["value"])}{_entry_note(entry)}</td>'
                f'<td class="source">{escape(source)}</td></tr>'
            )
    return (f"<h2>{title}</h2><table><thead><tr>"
            '<th class="field" scope="col">Field</th><th class="value" scope="col">Reported value</th>'
            '<th class="source" scope="col">ERA source</th></tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table>")


def _service_table(table: dict[str, Any], *, continued: bool = False) -> str:
    columns = table["columns"]
    header = "".join(f'<th scope="col">{escape(column["label"])}</th>' for column in columns)
    missing = '<span class="missing">Field not found</span>'
    rows = []
    for index, service in enumerate(table["rows"]):
        cells = []
        for column in columns:
            entries = service[column["id"]]
            detail = "".join(
                f'<p>{escape(entry["value"])}{_entry_note(entry)}'
                + (f'<br><span class="entry-note">{escape(entry["source"])}</span>' if entry["source"] else "")
                + "</p>"
                for entry in entries
            )
            cells.append(f"<td>{detail or missing}</td>")
        stripe = ' class="even"' if index % 2 else ""
        rows.append(f"<tr{stripe}>{''.join(cells)}</tr>")
    title = "Service lines continued" if continued else "Service lines"
    return f'<h2>{title}</h2><table class="service-table"><thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def render_eob_html(claim: dict[str, Any], file_issues: list[dict[str, Any]], unresolved: bool, *, paginate: bool = False) -> str:
    notes = [issue_message(issue) for issue in [*file_issues, *claim["issues"]]]
    scanned = "financial_validation" in claim
    failed = [check for check in claim.get("financial_validation", []) if check["status"] == "failed"]
    notes.extend(f"{check['rule'].replace('_', ' ').capitalize()}. Reported {check['actual']}, expected {check['expected']}, "
                 f"difference {check['discrepancy']}." for check in failed[:5])
    if len(failed) > 5:
        notes.append("Additional discrepancies appear in the review screen.")
    if unresolved:
        notes.append("Some field instructions could not be applied.")
    review = ""
    if notes:
        review = '<h2>Review notes</h2><ul class="review-list">' + "".join(f"<li>{escape(note)}</li>" for note in notes) + "</ul>"
    status = "Needs review" if notes else "ERA checks passed"
    status_style = "claim-status status-review" if notes else "claim-status"
    number = claim["number"]
    fields = claim["fields"]
    service_table = claim.get("service_table")
    if service_table:
        tabulated_fields = {"adjustments", "service_dates", "allowed_amount"}
        if any(column["id"] == "remarks" for column in service_table["columns"]):
            tabulated_fields.add("remarks")
        fields = [field for field in fields if field["id"] != "service_lines"
                  and (field["id"] not in tabulated_fields or field["entries"])]
    missing = ""
    if scanned:
        labels = {"not_reported": "Not reported in the source", "unreadable": "Located but unreadable",
                  "not_located_or_unreadable": "Could not verify in the scan"}
        groups: dict[str, list[str]] = {}
        for field in fields:
            if not field["entries"] and not field["hidden"]:
                reason = labels.get(field.get("missing_reason", ""), "Could not verify in the scan")
                groups.setdefault(reason, []).append(escape(field["label"]))
        fields = [field for field in fields if field["entries"] or field["hidden"]]
        missing = "".join(f'<p class="missing-fields">{reason}: {", ".join(names)}.</p>' for reason, names in groups.items())
    currency = claim.get("currency")
    currency_label = ""
    if currency:
        if currency["code"]:
            currency_label = f" &nbsp;·&nbsp; Currency: {escape(currency['code'])} ({escape(currency['source'])})"
        else:
            currency_label = " &nbsp;·&nbsp; Currency not confirmed"
    heading = _field_table("Patient and claim details", [field for field in fields if field["section"] == "claim"])
    payment = _field_table("Payment summary", [field for field in fields if field["section"] == "payments"])
    additional = _field_table("Adjustments and remarks" if service_table else "Services and adjustments",
                              [field for field in fields if field["section"] == "services"])
    tables = _service_table(service_table) if service_table else ""
    if paginate and service_table and len(service_table["rows"]) > 7:
        rows = service_table["rows"]
        chunks = [rows[offset:offset + 7] for offset in range(0, len(rows), 7)]
        if len(chunks[-1]) == 1:
            chunks[-1].insert(0, chunks[-2].pop())
        tables = "".join("<!-- eob-page -->" + _service_table({**service_table, "rows": chunk}, continued=index > 0)
                         for index, chunk in enumerate(chunks))
        sections = payment + additional + missing + tables
    else:
        sections = payment + tables + additional + missing

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>EOB draft - Claim {number}</title>
<style>{_DRAFT_CSS}
@media screen {{ body {{ max-width: 52rem; margin: 2rem auto; padding: 0 1rem; }} }}
</style></head><body class="{'scan' if scanned else ''}">
<h1>Explanation of benefits draft</h1><p class="draft">Draft only. Not a bill.</p>
<p class="{status_style}"><strong>Claim {number}</strong> &nbsp;·&nbsp; {status}{currency_label}</p>
{heading}{review}{sections}</body></html>"""


def render_claim_pdf(claim: dict[str, Any], issues: list[dict[str, Any]], unresolved: bool = False) -> bytes:
    return render_eob_pdf(render_eob_html(claim, issues, unresolved, paginate=True), claim["number"])


def render_eob_pdf(html: str, claim_number: int) -> bytes:
    page = pymupdf.paper_rect("letter")
    content = pymupdf.Rect(45, 43, page.width - 45, page.height - 43)
    output = BytesIO()
    writer = pymupdf.DocumentWriter(output)
    try:
        if "<!-- eob-page -->" in html:
            first, *continuations = html.removesuffix("</body></html>").split("<!-- eob-page -->")
            head = first.split("</head>", 1)[0] + "</head><body class=\"scan\">"
            sections = [first, *(head + section for section in continuations)]
        else:
            sections = [html.removesuffix("</body></html>")]
        for section in sections:
            pymupdf.Story(html=section + "</body></html>").write(writer, lambda _index, _filled: (page, content, None))
    finally:
        writer.close()
    with pymupdf.open(stream=output.getvalue(), filetype="pdf") as document:
        for index, sheet in enumerate(document, 1):
            ink = (0.07, 0.16, 0.26)
            muted = (0.26, 0.34, 0.44)
            sheet.draw_line((content.x0, 29), (content.x1, 29), color=ink, width=2)
            if index > 1:
                sheet.insert_text((content.x0, 23), f"Explanation of benefits - Claim {claim_number}", fontsize=9, color=ink)
            sheet.draw_line((content.x0, 759), (content.x1, 759), color=(0.82, 0.87, 0.92))
            sheet.insert_text((content.x0, 773), "Draft only. Not a bill.", fontsize=8, color=muted)
            page_label = f"Page {index} of {document.page_count}"
            label_width = pymupdf.get_text_length(page_label, fontsize=8)
            sheet.insert_text((content.x1 - label_width, 773), page_label, fontsize=8, color=muted)
        return document.tobytes(garbage=3, deflate=True)
