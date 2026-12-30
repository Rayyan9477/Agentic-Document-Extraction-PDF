# RA01 billed, paid, copayment, and EFT regression

The source is `data/Testing/scanned_pdf/RA01_hard_scan.pdf`, as requested in the follow-up. The supplied `data/Testing/eob-draft-claim-1.pdf` is the same file as the matching download. The PDF source and its supplied PNG counterpart show the same figures. The earlier successful PDF run and the failing raster run differed in OCR resolution and heading recognition.

## Pipeline trace

| Stage | Finding |
| --- | --- |
| OCR | On the raster, the Claim 1 total row contained `282.50` and `148.00` in the intended positions. The first service billed amount lacked its decimal point in that pass. The header read `BULLEO`, and the paid heading was absent. The next claim’s aligned table recognized both headings. OCR also read `Payment method EFT` without a colon. |
| Table extraction | A numeric cell needed a recognized heading above its own table. The parser ignored billed and paid cells in the first claim even with readable numeric text. The remittance label parser required a colon, which lost EFT. The crop retry could reread a malformed number only after finding its column. |
| Normalization | Unassigned money reached the report as null. The projector passed through those nulls. It rendered PR-3 as a copayment reason, but the scan path had no rule to classify the reported patient amount from an unpriced reason code. |
| Validation | Transaction billed and paid could not reconcile because Claim 1 was missing each amount. The aggregate needs an amount from every claim to compare with a printed total. An unrelated model-read warning could also suppress all transaction comparisons because the earlier code counted warnings instead of checking for missing or ambiguous claim coverage. |
| PDF | The exporter rendered unavailable service cells and collected empty claim fields into its missing-field note. The original blank cells followed the normalized data. |

The Git baseline uses explicit 835 segment fields for billed and paid. The worktree’s scan pipeline added the OCR heading requirement. The fix preserves the separate 835 path and lets paper tables reuse missing headings only from spatially aligned repeated tables on the same page. An enhanced OCR pass can provide missing label evidence without replacing primary amount cells. The vision crop can then reread an identified cell whose decimal point was unclear.

Copayment classification requires printed patient responsibility for the applicable service lines, a sole identifiable PR reason on each nonzero line, and reconciliation to the reported claim responsibility. The result retains the printed amount and code as separate source evidence. The classification never adds $25.00 to the patient’s existing $25.00 responsibility. [X12 reason codes](https://x12.org/codes/claim-adjustment-reason-codes) · [CMS remittance guidance](https://www.cms.gov/medicare/coding-billing/electronic-billing/health-care-payment-remittance-advice)

## Verified Claim 1

| Scope | Billed | Allowed | Adjustment | Paid | Patient responsibility | Codes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Claim | $282.50 | $173.00 | $109.50 | $148.00 | $25.00 | |
| CPT 99214 | $187.50 | $112.00 | $75.50 | $112.00 | $0.00 | CO-45 |
| CPT 80053 | $95.00 | $61.00 | $34.00 | $36.00 | $25.00 | CO-45, PR-3 |

Copayment is $25.00 and the payment method is EFT. The two claims sum to the printed $437.50 billed, $216.00 paid, and $42.00 patient responsibility. All three transaction comparisons pass.

Regression coverage exercises heading recovery, transaction checks despite an unrelated OCR warning, copayment evidence, and cases with multiple unpriced PR codes. The live regression runs both the PDF and the PNG and checks the API fields and each PDF service row independently. Tests also verify the masked downloads and their one-page layout. Scan table spacing was tightened slightly so the added copayment row fits with the existing service table and review note. The Claim 1 draft continues to require review and retains the prior export permissions.

The focused backend run passed 41 tests, including two live RA01 regressions. Frontend type checking and all 53 frontend tests passed.

The 32-sample rerun improved exact monetary fields from 603/660 to 613/660 and exact adjustment-code sets from 70/84 to 71/84. No sample lost an exact monetary field or adjustment-code set. The largest gains were on severe scans. Overall field F1 increased from 91.93% to 92.52%. Of 524 assessed financial comparisons, 517 reconciled and seven flagged discrepancies. Another 37 were incomplete, down from 45. Several degraded scans still omit values and remain drafts for review.
