# Paper remittance extraction and validation

RA01 was tested against `data/Testing/scanned_pdf/RA01_hard_scan.pdf`. The reference PDF has a raster page and no text layer. The old downloaded draft was compared with the raster, and the old converter was rerun on the same PDF. It reproduced $134.50 for Claim 1 and returned $87.00 for Claim 2. The printed figures are $25.00 and $17.00.

## Root causes

- The original scan path sent the entire page to a vision model and accepted claim amounts with only a page number as evidence. The two wrong patient amounts equal billed minus paid. The Python scan path did not implement that calculation. Both values came back in the model response.
- Full-page recognition missed the allowed, adjustment, and patient-responsibility columns. The old reconciliation skipped its adjustment checks when the missing adjustment list was represented as null. This left both source-inconsistent amounts without a financial warning.
- The old service table omitted the patient-responsibility and separate adjustment amount columns. Empty optional fields took up a full table row each, which pushed Claim 1’s empty remarks row onto a second page.

## Revised pipeline

- PyMuPDF supplies native text spans or renders a page for local RapidOCR. The scan copy uses edge-based deskew, orientation retries when necessary, and candidate enhancement for illumination, speckles and fax artifacts. Native spans retain PDF-point coordinates. OCR evidence has a box mapped back to the rendered raster. The source file is kept intact.
- The layout parser groups rows by vertical position and anchors money to named columns. It identifies claims before collecting service lines or claim totals. Repeated page headers can refresh the column positions. Cross-page continuation requires the same claim reference, corroborating patient or member identity, and an open first fragment. Otherwise the pages stay separate for review.
- LM Studio re-reads numbered crops from ambiguous non-patient money or reason-code cells. The request contains the small source regions and a strict response schema. The converter keeps the source evidence and rechecks the claim. Patient responsibility comes from its printed field or column and is never supplied by a model. Unreadable values remain unavailable, including figures whose decimal point cannot be read.
- Independent Decimal-based rules reconcile claim, service and transaction figures. Checks include status, expected and actual amounts, signed discrepancies, severity, source evidence and a review flag. Exception statuses and provider-level adjustments with unclear payment impact require review. A disclosed contractual write-off belongs to the provider, while a PR code assigns responsibility to the patient. [CMS payment and remittance guidance](https://www.cms.gov/medicare/coding-billing/electronic-billing/health-care-payment-remittance-advice)
- Claim PDFs include reported billed, allowed, adjusted, paid and patient amounts separately. Larger service tables repeat their header on continuation pages. Identifiers are masked during projection according to the existing permissions. Transaction aggregates remain outside per-claim exports. Scan outputs are drafts and report `can_finalize: false`.

The app uses a dated subset of code explanations. It preserves unmapped codes and leaves dollar amounts unallocated when a code has no itemized figure. Consult the maintained code lists for codes outside this subset. [CARC](https://x12.org/codes/claim-adjustment-reason-codes) · [RARC](https://x12.org/codes/remittance-advice-remark-codes) · [Provider adjustment codes](https://x12.org/codes/provider-adjustment-reason-codes)

## RA01 verification

| Scope | Billed | Allowed | Adjustments | Paid | Patient responsibility |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claim 1 | $282.50 | $173.00 | $109.50 | $148.00 | $25.00 |
| Claim 2 | $155.00 | $85.00 | $70.00 | $68.00 | $17.00 |
| Both claims | $437.50 | $258.00 | $179.50 | $216.00 | $42.00 |

The scan prints transaction billed, paid and patient figures. Total allowed and total adjusted are calculated from the two printed claim totals. The claim-level patient figures are directly extracted. The regression also checks both claim identities, payer, provider, adjudication status, every line amount, and the three sets of line codes. Each downloaded PDF was opened and checked for its corresponding claim, exclusion of the other claim’s identifying data, and a one-page layout.

| RA01 hard scan metric | Original | Revised |
| --- | ---: | ---: |
| Exact monetary fields | 10/25 | 25/25 |
| Exact adjustment-code sets | 0/3 | 3/3 |
| Field precision / recall / F1 | 89.5% / 37.0% / 52.3% | 97.8% / 97.8% / 97.8% |
| Correctly segmented claims | 2/2 | 2/2 |
| Correctly detected service rows | 3/3 | 3/3 |
| Structured financial checks passed | No structured check output | 23/23 |

The remaining exact-match miss was the space in `TEST M00101`, where the printed member ID has a hyphen. The draft preserves the OCR transcription and requires review. The baseline run took 44.08 seconds. The final benchmark recorded 38.97 seconds for RA01 hard, and an earlier isolated revised run took 18.02 seconds. Timing varies with local CPU and LM Studio load.

The local model reported 2,756 tokens for the previous full-page request and 698 for the targeted replacement on this scan. These are request token counts, including the image prompt where reported. Monetary amounts with no attributable source cell fell from 12 of 12 presented to 0 of 25 presented. This measures evidence coverage. A wrong OCR transcription can still have a source box.

### Preprocessing comparison

This comparison uses the same OCR and table parser with LM Studio disabled. Contrast and threshold enhancement are alternatives selected when basic recognition fails to establish claim and amount coverage. The comparison illustrates why enhancement is conditional.

| RA01 variant | Original raster | Deskew | Deskew and enhancement |
| --- | ---: | ---: | ---: |
| Mild skew | 6/25 | 25/25 | 25/25 |
| Fax degraded | 0/25 | 24/25 | 22/25 |
| Hard scan | 0/25 | 23/25 | 23/25 |

### Full synthetic dataset

The run covered all 32 PDF samples across eight base documents. Each base document’s clean, skewed, fax and hard variants stayed together in the supplied development or test split. All eight clean documents matched exactly on the fields measured. The evaluation excludes unprinted units and adjustment breakdowns from the exact-match denominator.

| Variant | Field precision | Field recall | Field F1 | Exact monetary fields | Exact adjustment-code sets | Mean latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 100% | 100% | 100% | 165/165 | 21/21 | 0.09 s |
| Mild skew | 94.1% | 92.6% | 93.4% | 165/165 | 21/21 | 10.65 s |
| Fax degraded | 95.4% | 86.5% | 90.8% | 149/165 | 15/21 | 19.81 s |
| Hard scan | 97.0% | 71.5% | 82.3% | 124/165 | 13/21 | 20.96 s |
| All | 96.6% | 87.7% | 91.9% | 603/660 | 70/84 | 12.88 s |

Claim segmentation found 48 of 48 claims. Service-line detection found 81 of 84 lines. Of 509 evaluated financial rules, 502 reconciled and seven failed. Another 45 rules had incomplete evidence. The local run measured latency and model tokens. It did not measure electricity or infrastructure cost.

Read the per-sample counts in `output/era-ra01-review/dataset-evaluation.json` and the preprocessing comparison in `output/era-ra01-review/preprocessing-ab.json`.

## Modified files

| Area | Files |
| --- | --- |
| Scan entry, raster processing and evidence | `src/pipeline/era_scan.py`, `src/preprocessing/remittance_ocr.py`, `src/pipeline/remittance_layout.py` |
| Normalization, validation and code interpretation | `src/pipeline/remittance_report.py`, `src/validation/remittance.py`, `src/validation/era835.py`, `src/pipeline/era_codes.py` |
| API projection, privacy and export | `src/api/routes/era_eob.py`, `src/pipeline/era_eob.py`, `src/export/era_eob.py` |
| Review UI | `frontend/src/app/era-eob/page.tsx`, `frontend/src/types/api.ts` |
| Runtime packages | `pyproject.toml`, `requirements.txt` |
| Regression and evaluation | `tests/unit/test_era_scan.py`, `tests/integration/test_ra01_remittance.py`, `frontend/src/__tests__/era-eob-review.test.tsx`, `scripts/evaluate_remittance.py` |

## Reproducing the verification

Use the existing Python 3.11 or 3.12 environment with the current dependencies and the configured LM Studio vision model. The fixed-page integration regression is explicit because it requires the synthetic workspace file and a live local model.

```powershell
venv\Scripts\python.exe -m pytest -q -o addopts='' -p no:cacheprovider tests/unit/test_era835.py tests/unit/test_era_eob.py tests/unit/test_era_scan.py
$env:RUN_RA01_LIVE = '1'
$env:RA01_OUTPUT_DIR = 'output/era-ra01-review'
venv\Scripts\python.exe -m pytest -q -o addopts='' -p no:cacheprovider tests/integration/test_ra01_remittance.py
venv\Scripts\python.exe -m scripts.evaluate_remittance --output output/era-ra01-review/dataset-evaluation.json
```

The 37 focused backend tests, the live RA01 test, and all 53 frontend tests passed. Frontend type checking and linting of the changed Python code passed. The broader unit run stopped after 193 passes at `test_auth_api.py::TestEdgeCasesAndSecurity::test_very_long_password`. Signup returned HTTP 500 when bcrypt rejected a password exceeding its 72-byte limit. The remittance changes did not touch that handler.

## Remaining limits

- The benchmark is synthetic. The layout grammar depends on recognizable claim boundaries and column labels. Some fax and severe samples still omit or misread fields. The converter does not silently fill them from the claim residual.
- Less common benefit, coordination, reversal and provider-adjustment layouts need additional fixtures. The paper checks leave unclear relationships unassessed. Existing 835 handling uses its own segment parser and reconciliation.
- A printed `$` is preserved as a symbol. The ISO currency remains unknown unless it is explicitly supported by the source. An aggregate write-off is not allocated to individual codes, and deductible, copay and coinsurance amounts are left unavailable when the source reports only the codes.
- Raw source text and local OCR confidence are evidence for review, rather than certainty about scan accuracy. LM Studio does not supply calibrated confidence scores for individual crops. The converter cannot approve a payer document or release a final EOB.
