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
    "patient_share_differs_from_pr_adjustments": "Reported patient responsibility differs from the PR adjustments.",
    "invalid_or_repeated_currency": "The ERA has an invalid or repeated currency segment. Amounts are shown without a currency symbol.",
}


def issue_message(issue: dict[str, Any]) -> str:
    code, segment = issue["code"], issue["segment"]
    return f"{ISSUE_LABELS.get(code, code.replace('_', ' '))} (segment {segment})"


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
"""

def _field_table(title: str, fields: list[dict[str, Any]]) -> str:
    if not fields:
        return ""
    rows = []
    for field in fields:
        label = escape(field["label"])
        if field["entries"]:
            entries = [(entry["value"], entry["source"]) for entry in field["entries"]]
        else:
            missing = "Hidden by privacy settings" if field["hidden"] else "Field not found in the ERA"
            entries = [(missing, "")]
        for value, source in entries:
            stripe = ' class="even"' if len(rows) % 2 else ""
            value_style = "value" if source else "value missing"
            rows.append(
                f'<tr{stripe}><td class="field">{label}</td><td class="{value_style}">{escape(value)}</td>'
                f'<td class="source">{escape(source)}</td></tr>'
            )
    return (f"<h2>{title}</h2><table><thead><tr>"
            '<th class="field" scope="col">Field</th><th class="value" scope="col">Reported value</th>'
            '<th class="source" scope="col">ERA source</th></tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table>")


def render_eob_html(claim: dict[str, Any], file_issues: list[dict[str, Any]], unresolved: bool) -> str:
    notes = [issue_message(issue) for issue in [*file_issues, *claim["issues"]]]
    if unresolved:
        notes.append("Some field instructions could not be applied.")
    review = ""
    if notes:
        review = '<h2>Review notes</h2><ul class="review-list">' + "".join(f"<li>{escape(note)}</li>" for note in notes) + "</ul>"
    status = "Needs review" if notes else "ERA checks passed"
    status_style = "claim-status status-review" if notes else "claim-status"
    number = claim["number"]
    fields = claim["fields"]
    currency = claim.get("currency")
    currency_label = ""
    if currency:
        if currency["code"]:
            currency_label = f" &nbsp;·&nbsp; Currency: {escape(currency['code'])} ({escape(currency['source'])})"
        else:
            currency_label = " &nbsp;·&nbsp; Currency not confirmed"
    heading = _field_table("Patient and claim details", [field for field in fields if field["section"] == "claim"])
    sections = (
        _field_table("Payment summary", [field for field in fields if field["section"] == "payments"]),
        _field_table("Services and adjustments", [field for field in fields if field["section"] == "services"]),
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>EOB draft - Claim {number}</title>
<style>{_DRAFT_CSS}
@media screen {{ body {{ max-width: 52rem; margin: 2rem auto; padding: 0 1rem; }} }}
</style></head><body>
<h1>Explanation of benefits draft</h1><p class="draft">Draft only. Not a bill.</p>
<p class="{status_style}"><strong>Claim {number}</strong> &nbsp;·&nbsp; {status}{currency_label}</p>
{heading}{review}{''.join(sections)}</body></html>"""


def render_eob_pdf(html: str, claim_number: int) -> bytes:
    page = pymupdf.paper_rect("letter")
    content = pymupdf.Rect(45, 43, page.width - 45, page.height - 43)
    output = BytesIO()
    writer = pymupdf.DocumentWriter(output)
    try:
        pymupdf.Story(html=html).write(writer, lambda _index, _filled: (page, content, None))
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
