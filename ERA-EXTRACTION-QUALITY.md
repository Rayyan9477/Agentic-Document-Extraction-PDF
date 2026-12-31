# ERA-to-EOB extraction quality improvements

The converter now handles degraded remittance scans more reliably and gives reviewers a clearer view of where each value came from.

- **Better scan and table reading.** The converter corrects page skew, recognizes more label and column variations, and keeps amounts and codes tied to their claim and service line. This improved billed totals, adjustments, and identifiers on noisy scans.
- **Targeted rereads.** When a field is missing or unclear, the converter rereads the relevant source region. It preserves existing values when readings disagree and flags conflicts for review. In testing, the reread recovered 16 missing fields, all of which matched ground truth.
- **Safer financial checks.** The converter preserves printed zeros, distinguishes patient responsibility from contractual adjustments, and labels calculated values. It calculates a missing subtotal only when complete source amounts and a separately printed total agree.
- **Clearer reports and easier verification.** EOB drafts label recovered and calculated values. Backend testing saves masked PDFs, extraction results, and validation details together so they can be checked against the source.

## What the tests showed

On the 32-document synthetic regression set, the scan and table improvements raised exact monetary matches from **613 to 621 out of 660**. The later rereads maintained that monetary accuracy and raised field recall from **89.98% to 91.27%**, with precision holding at about **97%**. The final run checked **48 claim PDFs**.

The hardest scans can still hide entire service rows or remark codes. Drafts remain subject to human review, and the gains have yet to be verified on a separate set of unseen layouts.

[Detailed extraction and testing report](docs/era-targeted-second-pass.md)
