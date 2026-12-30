# RA03 service-code extraction

`data/Testing/scanned_pdf/RA03_fax_degraded.pdf` is the source. The prior `data/Testing/eob-draft-claim-1 (2).pdf` correctly showed its amounts but displayed only the second service line’s `CO-50` and omitted both remarks.

## Where the codes were lost

| Stage | Finding and correction |
| --- | --- |
| OCR | Page-level OCR omitted the first adjustment cell. It read the two remark lines as `Remark.Nii5` and `Remark:Ni15`. The second adjustment already read `CO-50`. |
| Table layout | The first adjustment needed its own crop at the intersection of the adjustment column and the first service row. Independent local OCR preparations agreed on the printed `CO-50` in that crop. The parser now retains adjacent, labeled remark lines for their service row, including when the code text is temporarily unreadable. |
| Remark recognition | The two attached remark crops were reread independently of amount and adjustment requests. Each crop returned `N115`. Normalization requires a syntactically valid remark code and retains the source box on the service that supplied it. |
| Association | The active service closes at a new claim, table header, claim total, unrelated intervening row, or legend. Another service or the legend supplies no fallback code. A dedicated remark column is also supported. |
| Projection and PDF | Scan drafts show remarks in their own service-table column. Claim-wide remarks are presented separately. Each service row retains its adjustment and remark codes together with explanations and source references. Masking still applies before export. |

## Verified values

| CPT | Billed | Allowed | Adjusted | Paid | Patient responsibility | Adjustment | Remark |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 99203 | $155.00 | $0.00 | $155.00 | $0.00 | $0.00 | CO-50 | N115 |
| 36415 | $187.50 | $0.00 | $187.50 | $0.00 | $0.00 | CO-50 | N115 |

The claim total remains $342.50 billed and adjusted, with $0.00 allowed, paid, and patient responsibility. The regression verifies those values independently in the structured draft and PDF, and checks that the PDF’s two service rows each contain their own codes.

Additional fixtures cover the RA01 PDF and raster scan, the paper register, professional remittance, and explanation-of-payment layouts, as well as a dedicated RARC column and an unrelated row separating a remark from its service.

The 32-sample comparison preserved every sample’s exact monetary score, with 613 of 660 monetary fields matched overall. Exact adjustment-code sets improved from 71 of 84 to 73 of 84. The run recovered 11 of 16 printed service-level remark sets, all on the correct service rows. Four of the omissions came from the hardest scan variants. The benchmark recorded the same 517 passing financial comparisons as the previous run.
