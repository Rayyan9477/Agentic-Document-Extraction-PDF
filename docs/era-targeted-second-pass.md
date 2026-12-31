# Targeted ERA rereads

The existing scan pipeline uses PyMuPDF native text, deskewed RapidOCR, alternate page layouts when the initial page is unusable, and LM Studio for selected service cells. The saved baseline preceding this change is `data/Testing/reports/20261230T183735Z-93176eda9f8b.json`. It verified 48 generated PDFs from 32 synthetic documents and scored 621/660 monetary values. It used 13 local vision calls and reported 4,254 tokens. Mean extraction latency was 10.73 seconds per document. The local server did not report an API charge.

## Implementation

| Issue | Root cause | Implemented fix | Verification |
| --- | --- | --- | --- |
| Missing claim and remittance metadata | Punctuation, spacing, or a damaged label caused a readable value to be discarded before the previous reread. | Use claim header and remittance blocks to recover values attached to verified labels or semantically anchored names. High-confidence source text can supply a value when only the label is damaged. Lower-confidence cases need independent agreeing crop readings. | Multi-claim regression checks separate adjacent member IDs and claim statuses. |
| Missing amounts and zeros | The previous read could target an existing OCR token and selected code cells. An empty expected amount column could have no token. | Locate an expected amount by verified table headings, the current row, and neighboring boundaries. Require visible ink and multiple exact decimal readings. | Unit tests exercise explicit zero, competing OCR readings, and preservation of existing amounts. |
| Missing service codes and model disagreements | A distorted remark label or a malformed code could suppress a service candidate. | Restrict note candidates to the active service and stop at the legend. Require matching crop evidence before accepting a new model-assisted reading. Retain the initial amount or code when a different reading cannot be verified. | Fixtures cover service association, legend isolation, and model disagreement. |
| Incomplete subtotal | The source sometimes contains independently printed components and totals, with an unreadable claim-level field. | Extend subtotal recovery to allowed amounts only when direct service amounts and the separate transaction allowed total corroborate the result. Require a complete, ordinary claim scope and label the result calculated. | Unit test verifies the independent total and excludes secondary claims. |

`remittance_layout.py` retains page, claim, and service geometry. `remittance_second_pass.py` schedules regions and verifies the readings. `era_scan.py` keeps the original bounded OCR fallback for pages without usable layout, invokes the new pass only on raster evidence, and integrates the existing LM Studio client. The new prompt names a field and a numbered region. The region ID binds source page, crop coordinates, claim position, and service row on the server. The response contains field, raw text, value, reliability, and an abstention reason. Model-assisted merges require agreement with separate OCR evidence. Identifiers use local OCR. Source geometry is mapped back into the original raster coordinate space.

`remittance_report.py` and `validation/remittance.py` distinguish initial extraction, recovered source values, and deterministic subtotals. `era_eob.py` carries that provenance into the preview and PDF. `era_testing.py` stores the masked pre-reread draft, region decisions, merged draft, financial validation, and one PDF per claim. Raw OCR text and identifiers are omitted from the persisted reread diagnostics. The original X12 parser, model, and production download permission checks are separate from this work.

The initial draft includes the existing OCR and LM Studio cell refinement. An experimental attempt to enforce the new merge rules inside that earlier stage itself broke RA01, where the earlier crop reader corrects a misread allowed amount and copayment code. That variant was rejected. The targeted merge works on the completed initial draft, where it can fill evidence-backed gaps and flag disagreements without changing its existing fields. The original cell-refinement logic still has its earlier evidence limitations.

### Running the ablations

```powershell
venv\Scripts\python.exe -m scripts.benchmark_era --manifest --second-pass baseline
venv\Scripts\python.exe -m scripts.benchmark_era --manifest --second-pass preprocessing
venv\Scripts\python.exe -m scripts.benchmark_era --manifest --second-pass targeted
venv\Scripts\python.exe -m scripts.benchmark_era --manifest --second-pass recovery
```

`baseline` runs the earlier extraction. `preprocessing` applies local contrast enhancement to already located unreadable amount cells. `targeted` adds semantic and spatial candidates, bounded crop rereads, and guarded merging. `recovery` also permits the independently corroborated allowed subtotal. The benchmark checks generated PDFs and groups scores by degradation, layout, and the claim types present per document. `--compare reports/<run-id>.json` checks that the source fingerprints match before comparing results. The ground-truth file is read after extraction. The legacy fixture splits do not establish independence because related layouts have already influenced development.

The service settings are `ERA_SECOND_PASS`, `ERA_SECOND_PASSES`, `ERA_SECOND_REGIONS`, `ERA_SECOND_CONFIDENCE`, `ERA_SECOND_VISION_CALLS`, `ERA_SECOND_TIMEOUT`, `ERA_SECOND_VISION_ATTEMPTS`, and `ERA_SECOND_VISION_TOKENS`. Defaults are one pass, 20 regions per document, and an OCR threshold of 88%. The extra LM Studio stage is opt-in via `ERA_SECOND_VISION_CALLS=1`. Its defaults are a 25-second timeout, one attempt, and at most 900 completion tokens per request. The benchmark also offers a hard per-document timeout and a total call budget. It saves masked artifacts by default. The API saves automatic test artifacts when `ERA_TESTING_EXPORT=1`.

## Matched ablation

The 14-document subset covers clean, mildly skewed, fax-degraded, and hard scans. The baseline comes from the same 14 inputs in the full pre-change run. Reports retain per-document figures.

| Configuration | Precision | Recall | F1 | Exact monetary values |
| --- | ---: | ---: | ---: | ---: |
| Existing pipeline | 97.52% | 88.53% | 0.9281 | 266/280 |
| Local contrast on already located cells | 97.52% | 88.53% | 0.9281 | 266/280 |
| Targeted regions | 97.57% | 90.41% | 0.9385 | 266/280 |
| Targeted regions and deterministic recovery | 97.57% | 90.41% | 0.9385 | 266/280 |

Contrast enhancement alone recovered no additional fields. The expanded allowed-subtotal rule was exercised in unit tests, with no eligible recovery on this subset. The targeted runs used two optional local vision batches and 500 additional reported tokens. Both abstained. The correct recoveries came from local OCR evidence, so the added model stage is disabled by default.

- [Baseline](../data/Testing/reports/20261230T183735Z-93176eda9f8b.json)
- [Preprocessing subset](../data/Testing/reports/20261230T190612Z-a9e4dcdd2c63.json)
- [Targeted subset](../data/Testing/reports/20261230T190612Z-f376891fbc2f.json)

The final defaults recover fields inside an existing claim or table. A missing claim boundary, a completely lost service row, or a code with unreadable supporting glyphs can still require review. The corpus includes only the previously used synthetic document families. This limits what the regression gains say about new payer layouts. Drafts continue to require human review. The preview, PDF, masked initial JSON, secondary decisions, and validation results share the same claim isolation and permission model.

## Final 32-document regression

| Degradation | Exact fields before | Exact fields after | Exact monetary values before and after |
| --- | ---: | ---: | ---: |
| Clean | 312/312 | 312/312 | 165/165 |
| Mild skew | 292/312 | 296/312 | 165/165 |
| Fax degraded | 283/312 | 291/312 | 156/165 |
| Hard scan | 236/312 | 240/312 | 135/165 |
| All documents | 1,123/1,248 | 1,139/1,248 | 621/660 |

Precision rose from 97.15% to 97.18%, recall from 89.98% to 91.27%, and F1 from 0.9343 to 0.9413. The new pass recovered 16 of 100 initially missing values. All 16 added values matched ground truth, and every previously correct value was preserved. Exact identifier matches rose from 139/160 to 142/160. Claim segmentation stayed at 48/48, service association at 80/84, CARC sets at 73/84, and RARC sets at 11/16. No document gained a new failed financial check, and the existing corpus financial pass rate stayed at 98.70%. No monetary output lacked source evidence. All scan drafts still required human review.

The final run inspected 48 claim PDFs. The local reread stage processed 35 regions and averaged 0.26 seconds per document. Mean end-to-end extraction time rose from 10.73 to 11.05 seconds. Both runs used 13 legacy vision calls and reported 4,254 tokens. The final configuration made zero extra vision calls. The local server did not report an API charge.

All 58 focused ERA tests passed, including RA01 PDF and PNG, RA03, RA08, and masked stage export. All 55 frontend tests, type checking, and scoped lint checks passed. The workspace API was restarted with the verified defaults.

- [Final benchmark and artifact manifest](../data/Testing/reports/20261231T105946Z-0ad479626e41.json)
- [RA01 example PDF with recovered status](../data/Testing/outputs/20261231T105946Z-0ad479626e41/pdf/ffb4500919d0-4e6c6c687d-claim-1.pdf)
- [Example masked initial extraction](../data/Testing/outputs/20261231T105946Z-0ad479626e41/json/ffb4500919d0-4e6c6c687d-initial.json)
- [Example region decisions](../data/Testing/outputs/20261231T105946Z-0ad479626e41/json/ffb4500919d0-4e6c6c687d-secondary.json)
