# ERA extraction and backend evaluation

The RA08 fax scan reports $282.50 billed, $182.00 allowed, $100.50 adjusted, $0.00 paid, and $182.00 in patient responsibility. The latter is deductible. I compared the scan with the matching EOB under Downloads, which contained the same claim and service rows. The old EOB omitted the billed total, the first service adjustment, and the provider identifier. It also displayed `Nopayment` and `NOPAYMENT` for the status and method.

| Issue | Root cause | Implemented fix | Technique used | Verified result |
| --- | --- | --- | --- | --- |
| Missing service adjustment | Full-page OCR returned `34:00` and the table parser discarded it before the recovery stage. | Retain the ambiguous cell in its assigned column and reread that crop. | Accept an exact-cent result only when multiple local OCR preparations agree and none reports a different amount. | RA08 shows $34.00 on its first line. The second line still shows $66.50. |
| Missing claim subtotal | The correct digits had a spurious trailing dot. The strict decimal parser rejected the cell. | Accept a single terminal OCR mark after an otherwise exact amount. For an unreadable billed subtotal, support a separate, conservative recovery path. | Sum complete, directly read service charges only when a separately printed transaction total corroborates them and all other claim charges are known. Keep source evidence and mark the result calculated. | RA08 shows $282.50 as extracted. Separate tests cover the calculated path and rejection without a corroborating total. |
| Missing provider ID and compressed status labels | OCR inserted punctuation in the field label and omitted spaces in the status and payment method. | Recognize equivalent labels and normalize observed status and method vocabulary while retaining raw evidence. Add common header abbreviations. | Semantic labels and positional columns. | RA08 provider identifier matches ground truth. Its PDF displays “No payment” for both fields. A reordered table test covers the header aliases. |
| Missing fields and inconsistent review presentation | Scan drafts grouped different kinds of missing values and the added payment row pushed notes onto a second page. | Separate unreadable, unlocated, and not-reported fields. Tighten scan summary spacing. | Existing shared PyMuPDF renderer. | The corrected RA08 PDF fits on one page. Both service rows were inspected against the scan. |

`remittance_layout.parse_page` retains ambiguous amount cells. `era_scan._recover_unreadable_amounts` performs bounded local crop rereads while leaving readable cells in place. `remittance_report.assemble_report` recovers verified billed subtotals before reconciliation and normalizes the presentation fields. The evaluation runner can cap the number of local vision requests and records reported tokens. The existing X12 parser stays separate. See [targeted ERA rereads](era-targeted-second-pass.md) for subsequent changes.

## Running the evaluation

```powershell
# Evaluate documents placed under data\Testing\inputs.
venv\Scripts\python.exe -m scripts.benchmark_era

# Run all 32 existing fixture PDFs from clean_pdf and scanned_pdf.
venv\Scripts\python.exe -m scripts.benchmark_era --manifest --limit 32 --timeout 120 --vision-calls 4

# Run only RA08 with local OCR.
venv\Scripts\python.exe -m scripts.benchmark_era --manifest --sample RA08_fax_degraded --vision-calls 0

# Capture comparable extraction-only metrics for the existing corpus.
venv\Scripts\python.exe -m scripts.evaluate_remittance --output output/era-remittance-metrics.json
```

Put variants from the same original under `inputs/<base>/` and use `ground_truth/<base>.json`. Standalone files use their stem for the truth filename. Manifest rows can specify a separate layout and quality label and an explicit split. Keep each base document in one split. `--compare reports/<run-id>.json` includes the previous run's metrics after checking the input hashes. `--retries` defaults to zero. Vision runs are restricted to a loopback LM Studio endpoint, with a maximum of 2,400 completion tokens per call and a process timeout for each document attempt. Reports indicate when ground truth is unavailable. X12 inputs can use expected reports shaped like `tests/fixtures/era835/paid.expected.json`.

The CLI uses the production extraction and projection functions and `render_claim_pdf`, which also serves browser downloads. It opens each PDF with PyMuPDF to check its selected fields, claim header, page footers, and service-row amounts and codes in order. Ground-truth comparisons identify missing, unexpected, and incorrect fields. The evidence metric measures amounts without attached evidence. It cannot detect every misread value with an attached source crop.

### Automatic API exports

Set `ERA_TESTING_EXPORT=1` in the API process environment before startup to automatically save a run for each generated draft. The CLI always saves artifacts for its own runs. `ERA_TESTING_ROOT` or the CLI `--root` can select an approved directory under `data/Testing`. The default is the workspace `data/Testing`. Redirected output directories are rejected. The runs contain `pdf`, `json`, and `validation` subdirectories under `outputs/<run-id>`, with evaluation summaries under `reports/` and attempt summaries under `logs/`. One PDF is generated for each claim. SHA-256 content fingerprints link exports with the exact input without saving its filename or making another copy. The artifacts always use the masked draft and omit raw OCR text. Manual downloads continue to enforce the account's export permissions and masking settings.

## Regression benchmarks

| Scan quality | Exact monetary values before | Exact monetary values after | Field F1 before | Field F1 after |
| --- | ---: | ---: | ---: | ---: |
| Clean | 165/165 | 165/165 | 1.0000 | 1.0000 |
| Mild skew | 165/165 | 165/165 | 0.9338 | 0.9435 |
| Fax degraded | 149/165 | 156/165 | 0.9130 | 0.9340 |
| Hard scans | 134/165 | 135/165 | 0.8484 | 0.8505 |
| All 32 PDFs | 613/660 | 621/660 | 0.9261 | 0.9343 |

The monetary gains appeared on seven documents. Exact CARC sets held at 73/84 and exact RARC sets at 11/16. The final extraction-only pass identified 48/48 claim positions and 81/84 service positions, and passed 532 of 539 assessed financial checks. Twenty-four checks were incomplete. The corpus contains eight related layouts with scan variants and has been used in earlier work, including documents labeled `test` in the legacy manifest. These are regression results. An independent held-out layout benchmark is still needed. The hardest variants still lose some service rows and remarks, and scan drafts continue to require review. X12 reversal and secondary scenarios are covered by separate fixtures.

The full artifact run verified 48 exported PDFs across 32 documents. It recorded 13 local vision calls and 4,254 reported tokens. The average extraction time was 13.1 seconds per document, and all scan drafts were flagged for human review. No extracted monetary field in this run lacked attached evidence. Some attached readings still differ from ground truth. The RA08 OCR-only rerun had 15/15 monetary fields correct and all 14 applicable financial checks passed.

The full regression report is `data/Testing/reports/20261230T181827Z-e5b18e07a2bd.json`. The latest RA08 PDF is `data/Testing/outputs/20261230T182802Z-0191ded57a82/pdf/e613c8f96834-68ec68eed8-claim-1.pdf`. The comparable extraction-only results are in `output/era-ra08-baseline.json` and `output/era-ra08-after.json`.

All 52 focused ERA tests passed, including live RA01 and RA03 runs and the RA08 PDF regression. The broader non-slow backend suite reported 2,967 passes, 11 skips, and three failures in unchanged code. Its long-password test received an HTTP 500 from the local bcrypt limit. Two health tests disagreed with the enabled Redis configuration and the current worker-check signature.
