"""Evaluate printed remittance fields against the workspace's fictional fixtures."""

import argparse
import csv
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean
from time import monotonic

from src.pipeline.era_scan import evaluate_remittance_scan


_MONEY = {
    "charges": "billed_cents", "allowed_amount": "allowed_cents", "adjusted": "contractual_or_other_adjustment_cents",
    "paid": "paid_cents", "patient_share": "patient_responsibility_cents",
}
_CLAIM = {"patient_name": "patient_name", "member_id": "member_id", "claim_status": "status"}
_META = {"payer": "payer", "payee": "provider", "provider_id": "provider_id", "remittance_date": "remittance_date",
         "payment_trace": "payment_trace", "payment_method": "payment_method"}


def _text(value):
    return " ".join(value.casefold().split()) if value else None


def _cents(value):
    return int(Decimal(value) * 100) if value is not None else None


def _collect(truth, report):
    expected, actual = {}, {}
    for field, source in _META.items():
        expected["remittance", field] = _text(truth.get(source))
        first = next(iter(report["claims"]), {}).get("details", {})
        actual["remittance", field] = _text(first.get(field, (None,))[0])
    for claim in truth["claims"]:
        key = claim["claim_id"]
        expected[key, "claim"] = True
        expected.update({(key, domain): _text(claim.get(source)) for domain, source in _CLAIM.items()})
        expected.update({(key, "money", field): claim["totals"].get(source) for field, source in _MONEY.items()})
        for index, line in enumerate(claim["lines"]):
            expected[key, index, "service"] = True
            expected[key, index, "procedure"] = _text(line["procedure_code"])
            expected[key, index, "date"] = _text(line["service_date"])
            expected[key, index, "codes"] = tuple(sorted(line["adjustment_codes"]))
            expected[key, index, "remarks"] = tuple(sorted(line.get("remark_codes", []))) or None
            expected.update({(key, index, "money", field): line.get(source) for field, source in _MONEY.items()})
    occurrences = defaultdict(int)
    for position, claim in enumerate(report["claims"]):
        detail = claim["details"]
        key = detail.get("reference", (f"unidentified-{position}",))[0]
        occurrences[key] += 1
        if occurrences[key] > 1:
            key = f"{key}:duplicate-{occurrences[key]}"
        actual[key, "claim"] = True
        for domain in _CLAIM:
            value = detail.get(domain, (None,))[0] if domain != "claim_status" else detail.get("claim_status_label")
            actual[key, domain] = _text(value)
        actual.update({(key, "money", field): _cents(claim.get(field)) for field in _MONEY})
        for index, line in enumerate(detail["service_lines"]):
            actual[key, index, "service"] = True
            actual[key, index, "procedure"] = _text(line["procedure"])
            actual[key, index, "date"] = _text(next(iter(line["service_dates"].values()), (None,))[0])
            actual[key, index, "codes"] = tuple(sorted({f"{item['group']}-{item['reason']}" for item in line["adjustments"] if item["group"] and item["reason"]})) or None
            actual[key, index, "remarks"] = tuple(sorted({code for code, _ in line["remarks"]})) or None
            for field in _MONEY:
                value = line.get(field)
                actual[key, index, "money", field] = _cents(value[0] if isinstance(value, (tuple, list)) else value)
    return ({key: value for key, value in expected.items() if value is not None},
            {key: value for key, value in actual.items() if value is not None})


def _scores(pairs, filter_key=lambda _key: True):
    correct = expected = offered = 0
    for truth, actual in pairs:
        keys = {key for key in truth if filter_key(key)}
        expected += len(keys)
        offered += sum(filter_key(key) for key in actual)
        correct += sum(truth[key] == actual.get(key) for key in keys)
    precision = correct / offered if offered else 0.0
    recall = correct / expected if expected else 0.0
    return {"correct": correct, "expected": expected, "provided": offered, "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(2 * precision * recall / (precision + recall), 4) if correct else 0.0}


def _summary(rows):
    pairs = [row["pair"] for row in rows]
    validation = [check for row in rows for check in row["checks"]]
    assessed = sum(check["status"] in {"passed", "failed"} for check in validation)
    money = _scores(pairs, lambda key: "money" in key)
    unattributed = sum(row["unattributed"] for row in rows)
    return {
        "documents": len(rows), "fields": _scores(pairs, lambda key: key[-1] not in {"claim", "service", "remarks"}),
        "document_exact_matches": sum(expected == actual for expected, actual in pairs),
        "money": money, "codes": _scores(pairs, lambda key: key[-1] == "codes"),
        "remark_codes": _scores(pairs, lambda key: key[-1] == "remarks"),
        "service_detection": _scores(pairs, lambda key: key[-1] == "service"),
        "claim_segmentation": _scores(pairs, lambda key: key[-1] == "claim"),
        "checks_passed": sum(check["status"] == "passed" for check in validation), "checks_assessed": assessed,
        "checks_incomplete": len(validation) - assessed,
        "unattributed_amounts": unattributed,
        "unattributed_amount_rate": round(unattributed / money["provided"], 4) if money["provided"] else None,
        "mean_seconds": round(mean(row["seconds"] for row in rows), 2) if rows else 0.0,
    }


def _unattributed_amounts(report):
    return sum(
        1 for claim in report["claims"]
        for amounts, details in [(claim, claim["details"]), *((line, line) for line in claim["details"]["service_lines"])]
        for field in _MONEY
        if amounts.get(field) is not None and not details.get("evidence", {}).get(field, {}).get("evidence")
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/Testing"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", action="append")
    parser.add_argument("--ocr-only", action="store_true")
    parser.add_argument("--baseline", type=Path, help="Compare previously captured RA01 hard-scan report JSON")
    args = parser.parse_args()
    with (args.dataset / "manifest.csv").open(newline="", encoding="utf-8") as manifest:
        scans = list(csv.DictReader(manifest))
    samples = [{**row, "sample_id": row["base_id"] + "_clean", "degradation": "clean", "scan_pdf": row["clean_pdf"]}
               for row in {row["base_id"]: row for row in scans}.values()] + scans
    groups = defaultdict(list)
    results = {}
    for sample in samples:
        key = sample["sample_id"]
        if args.sample and key not in args.sample:
            continue
        path = args.dataset / sample["scan_pdf"]
        start = monotonic()
        report = evaluate_remittance_scan(path.read_bytes(), path.name, use_vision=not args.ocr_only)
        duration = monotonic() - start
        truth = json.loads((args.dataset / sample["ground_truth"]).read_text(encoding="utf-8"))
        item = {"pair": _collect(truth, report), "seconds": duration,
                "checks": [*report.get("transaction", {}).get("validation", []),
                           *(result for claim in report["claims"] for result in claim.get("financial_validation", []))],
                "unattributed": _unattributed_amounts(report)}
        for group in ("all", sample["degradation"], sample["split"]):
            groups[group].append(item)
        results[key] = _summary([item])
        print(key, results[key]["money"], round(duration, 2), flush=True)
    summary = {"groups": {key: _summary(rows) for key, rows in groups.items()}, "samples": results}
    if args.baseline:
        truth = json.loads((args.dataset / "ground_truth/RA01.json").read_text(encoding="utf-8"))
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        summary["previous_ra01"] = _summary([{"pair": _collect(truth, baseline), "seconds": 44.08, "checks": [],
                                             "unattributed": _unattributed_amounts(baseline)}])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
