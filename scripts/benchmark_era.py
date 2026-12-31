"""Run ERA extraction and PDF checks from local test inputs with bounded resources."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

from scripts.evaluate_remittance import _cents, _collect, _scores, _summary, _unattributed_amounts
from scripts.inspect_era_pdf import inspect_pdf
from src.config.settings import get_settings
from src.export.era_testing import create_run, export_test_draft, testing_root, within, write_json
from src.pipeline.era_eob import FIELDS, project_eob_draft
from src.pipeline.era_scan import (
    MAX_SCAN_BYTES,
    SCAN_EXTENSIONS,
    ScanVisionBudget,
    evaluate_remittance_scan,
    is_scan_upload,
)
from src.pipeline.remittance_second_pass import SECOND_PASS_MODES, SecondarySettings
from src.validation.era835 import evaluate_835


_EXTENSIONS = SCAN_EXTENSIONS | {".835", ".845", ".era", ".edi", ".x12", ".txt"}
_PIPELINE_FILES = (
    "pipeline/era_scan.py", "pipeline/remittance_layout.py", "pipeline/remittance_report.py", "pipeline/remittance_second_pass.py",
    "preprocessing/remittance_ocr.py", "validation/remittance.py", "validation/era835.py",
    "pipeline/era_eob.py", "pipeline/era_codes.py", "export/era_eob.py",
)


def _pipeline_digest() -> str:
    source = Path(__file__).resolve().parents[1] / "src"
    digest = hashlib.sha256()
    for path in _PIPELINE_FILES:
        digest.update(path.encode())
        digest.update((source / path).read_bytes())
    return digest.hexdigest()


def _samples(root: Path, manifest: bool):
    if manifest:
        with within(root, root / "manifest.csv").open(newline="", encoding="utf-8") as stream:
            variants = list(csv.DictReader(stream))
        bases = {}
        for row in variants:
            prior = bases.setdefault(row["base_id"], row)
            if prior["split"] != row["split"] or prior["ground_truth"] != row["ground_truth"]:
                raise ValueError("A source and all its variants must share one split and truth file.")
        return [*({**row, "sample_id": key + "_clean", "scan_pdf": row["clean_pdf"], "degradation": "clean"}
                  for key, row in bases.items()), *variants]
    return [{"scan_pdf": str(path.relative_to(root)), "sample_id": str(path.relative_to(root / "inputs")),
             "ground_truth": f"ground_truth/{path.relative_to(root / 'inputs').parts[0]}" if path.parent != root / "inputs"
             else f"ground_truth/{path.stem}", "degradation": "unspecified", "split": "unspecified"}
            for path in sorted((root / "inputs").rglob("*")) if path.is_file() and path.suffix.lower() in _EXTENSIONS]


def _check_counts(report: dict) -> list[dict]:
    return [*report.get("transaction", {}).get("validation", []),
            *(item for claim in report["claims"] for item in claim.get("financial_validation", []))]


def _collect_x12(truth, report):
    """Compare the fields supplied by a deterministic X12 expected-report fixture."""
    expected, actual = {}, {}
    for index, claim in enumerate(truth["claims"], 1):
        expected[index, "claim"] = claim["reference"]
        expected[index, "outcome"] = claim["outcome"]
        for field in ("charges", "paid", "allowed_amount", "patient_share"):
            if claim.get(field) is not None:
                expected[index, "money", field] = _cents(claim[field])
    for index, claim in enumerate(report["claims"], 1):
        actual[index, "claim"] = claim["reference"]
        actual[index, "outcome"] = claim["outcome"]
        for field in ("charges", "paid", "allowed_amount", "patient_share"):
            if claim.get(field) is not None:
                actual[index, "money", field] = _cents(claim[field])
    return expected, actual


def _score(root, truth_path, report, elapsed, *, scan, initial=None):
    if not truth_path or not (truth_file := within(root, root / truth_path)).is_file():
        return {"status": "human_review_required", "reason": "no_ground_truth"}
    truth = json.loads(truth_file.read_text(encoding="utf-8"))
    expected, actual = _collect(truth, report) if scan else _collect_x12(truth, report)
    checks = _check_counts(report)
    unsupported = _unattributed_amounts(report) if scan else 0
    aliases = {claim["claim_id"]: index for index, claim in enumerate(truth["claims"], 1)} if scan else {}
    differences = []
    for key in sorted(expected.keys() | actual.keys(), key=str):
        if expected.get(key) == actual.get(key):
            continue
        claim, *field = key
        # Record positions and categories without copying identifiers or source values into reports.
        differences.append({"claim": aliases.get(claim) if scan else claim, "field": field,
                            "result": "incorrect" if key in expected and key in actual else
                            "missing" if key in expected else "unexpected"})
    metrics = _summary([{"pair": (expected, actual), "checks": checks, "seconds": elapsed, "unattributed": unsupported}])
    expected_rows = {key: (value, expected.get((*key[:-1], "date"))) for key, value in expected.items()
                     if len(key) == 3 and key[-1] == "procedure"}
    actual_rows = {key: (value, actual.get((*key[:-1], "date")) if expected_rows.get(key, (None, None))[1] else None)
                   for key, value in actual.items() if len(key) == 3 and key[-1] == "procedure"}
    metrics["service_association"] = _scores([(expected_rows, actual_rows)])
    metrics["identifiers"] = _scores([(expected, actual)], lambda key: key[-1] in {"member_id", "provider_id", "payment_trace", "claim"})
    initial_values = _collect(truth, initial)[1] if initial is not None else actual
    added = {key: value for key, value in actual.items() if key not in initial_values}
    metrics["secondary_recovery"] = {
        "initial_missing": sum(key not in initial_values for key in expected), "added": len(added),
        "correct": sum(expected.get(key) == value for key, value in added.items()),
        "incorrect_monetary": sum("money" in key and expected.get(key) != value for key, value in added.items()),
        "preserved_correct_fields": sum(expected.get(key) == value == actual.get(key) for key, value in initial_values.items()),
        "changed_correct_fields": sum(expected.get(key) == value and value != actual.get(key) for key, value in initial_values.items()),
    }
    types = {str(claim.get("status", "")).strip().casefold() for claim in truth["claims"] if claim.get("status")}
    return {"status": "compared", "differences": differences, "metrics": metrics, "claim_types": sorted(types)}


def _worker(root: Path, args):
    source = within(root, root / args.source)
    with source.open("rb") as stream:
        raw = stream.read(MAX_SCAN_BYTES + 1)
    scan = is_scan_upload(source.name, raw)
    if len(raw) > (MAX_SCAN_BYTES if scan else 2 * 1024 * 1024):
        raise ValueError("Input exceeds the production upload limit.")
    budget = ScanVisionBudget(args.vision_calls)
    if scan and args.vision_calls:
        endpoint = urlsplit(str(get_settings().lm_studio.base_url))
        if endpoint.scheme not in {"http", "https"} or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Benchmark vision requests require a loopback LM Studio endpoint.")
    started = monotonic()
    stages = {} if scan else None
    report = (evaluate_remittance_scan(raw, source.name, use_vision=bool(args.vision_calls), budget=budget,
                                       secondary=SecondarySettings.from_env(args.second_pass), audit=stages) if scan
              else evaluate_835(raw.decode("utf-8-sig"), include_eob_details=True))
    elapsed = monotonic() - started
    fields = [field for field in FIELDS if scan or field != "adjusted"]
    projection = project_eob_draft(report, fields, hide_identifiers=True)
    initial = stages["initial"] if stages is not None else None
    if stages is not None:
        stages["initial"] = project_eob_draft(initial, fields, hide_identifiers=True)
    artifacts = export_test_draft(root, args.worker, raw, projection, stages=stages)
    inspections = [inspect_pdf(within(root, root / path), claim)
                   for path, claim in zip(artifacts["pdf"], projection["claims"], strict=True)]
    missing = Counter(("masked" if field["hidden"] else field.get("missing_reason", "unavailable"))
                      for claim in projection["claims"] for field in claim["fields"] if not field["entries"])
    checks = Counter(item["status"] for item in _check_counts(report))
    score = _score(root, args.truth, report, elapsed, scan=scan, initial=initial)
    write_json(root, f"outputs/{args.worker}/validation/evaluation-{args.index}.json", {
        "artifacts": artifacts, "outcome": projection["outcome"], "claim_count": len(projection["claims"]),
        "missing_fields": dict(missing), "financial_checks": dict(checks), "pdf_checks": inspections,
        "pdf_matches_projection": bool(inspections) and all(not item["issues"] for item in inspections),
        "seconds": round(elapsed, 3), "vision_calls": budget.calls, "reported_tokens": budget.reported_tokens,
        "responses_reporting_tokens": budget.responses_with_usage, "api_cost": None, "ground_truth": score,
        "secondary_regions": stages["regions"] if stages is not None else 0,
        "secondary_vision_batches": stages["vision_batches"] if stages is not None else 0,
        "secondary_vision_tokens": stages["vision_tokens"] if stages is not None else 0,
        "secondary_seconds": stages["elapsed_seconds"] if stages is not None else 0,
    })


def _aggregate(rows):
    scored = [row["ground_truth"]["metrics"] for row in rows if row.get("ground_truth", {}).get("status") == "compared"]
    successful = [row for row in rows if "error" not in row]
    groups = {}
    for metric in ("fields", "money", "identifiers", "codes", "remark_codes", "service_detection", "claim_segmentation", "service_association"):
        correct, expected, provided = (sum(row.get(metric, {}).get(key, 0) for row in scored) for key in ("correct", "expected", "provided"))
        precision = correct / provided if provided else None
        recall = correct / expected if expected else None
        groups[metric] = {"correct": correct, "expected": expected, "provided": provided, "precision": precision, "recall": recall,
                          "f1": 2 * correct / (expected + provided) if expected + provided else None}
    passed = sum(row.get("financial_checks", {}).get("passed", 0) for row in rows)
    failed = sum(row.get("financial_checks", {}).get("failed", 0) for row in rows)
    unsupported = sum(row["unattributed_amounts"] for row in scored)
    money_provided = groups["money"]["provided"]
    recoveries = Counter()
    for row in scored:
        recoveries.update(row.get("secondary_recovery", {}))
    incorrect = recoveries["added"] - recoveries["correct"]
    return {**groups, "documents": len(rows), "scored": len(scored),
            "document_exact_matches": sum(row["document_exact_matches"] for row in scored),
            "unsupported_amounts_without_evidence": unsupported,
            "unsupported_amounts_without_evidence_rate": unsupported / money_provided if money_provided else None,
            "pdf_verified_documents": sum(row.get("pdf_matches_projection", False) for row in rows),
            "human_review_rate": sum(row.get("outcome") != "passed" or not row.get("pdf_matches_projection") or
                                     row.get("ground_truth", {}).get("status") != "compared" for row in rows) / len(rows),
            "financial_pass_rate": passed / (passed + failed) if passed + failed else None,
            "financial_checks_incomplete": sum(row.get("financial_checks", {}).get("incomplete", 0) for row in rows),
            "secondary_recovery": {**dict(recoveries), "incorrect": incorrect,
                                   "rate": recoveries["correct"] / recoveries["initial_missing"] if recoveries["initial_missing"] else None,
                                   "incorrect_rate": incorrect / recoveries["added"] if recoveries["added"] else None},
            "mean_processing_seconds": sum(row["seconds"] for row in successful) / len(successful) if successful else None,
            "mean_secondary_seconds": sum(row.get("secondary_seconds", 0) for row in successful) / len(successful) if successful else None,
            "vision_calls": sum(row.get("vision_calls", 0) for row in rows),
            "secondary_vision_batches": sum(row.get("secondary_vision_batches", 0) for row in rows),
            "reported_tokens": sum(row.get("reported_tokens", 0) for row in rows), "api_cost": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--manifest", action="store_true", help="Use the existing fixture manifest instead of discovering inputs/")
    parser.add_argument("--sample", action="append")
    parser.add_argument("--split")
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=120, help="Hard timeout in seconds for each processing attempt")
    parser.add_argument("--retries", type=int, default=0, choices=range(3))
    parser.add_argument("--vision-calls", type=int, default=4, choices=range(9), help="Maximum local calls per attempt, 0 for OCR only")
    parser.add_argument("--compare", help="Prior report path relative to the testing root")
    parser.add_argument("--second-pass", choices=SECOND_PASS_MODES, default=SecondarySettings.from_env().mode)
    for flag in ("worker", "source", "truth", "index"):
        parser.add_argument(f"--{flag}", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.limit <= 500 or not 1 <= args.timeout <= 600:
        parser.error("Use 1 to 500 documents and a timeout of 1 to 600 seconds.")
    root = testing_root(args.root)
    if args.worker:
        _worker(root, args)
        return
    run_id = create_run(root)
    pipeline = _pipeline_digest()
    secondary_limits = SecondarySettings.from_env(args.second_pass)
    rows = []
    for sample in _samples(root, args.manifest):
        if (args.sample and sample["sample_id"] not in args.sample) or (args.split and sample["split"] != args.split):
            continue
        if len(rows) >= args.limit:
            break
        truth = sample["ground_truth"] if args.manifest else sample["ground_truth"] + ".json"
        row = {"sample": sample["sample_id"] if args.manifest else hashlib.sha256(sample["scan_pdf"].encode()).hexdigest()[:16],
               "split": sample["split"], "degradation": sample["degradation"], "layout": sample.get("layout") or "unspecified"}
        for attempt in range(args.retries + 1):
            index = f"{len(rows) + 1}-{attempt + 1}"
            cmd = [sys.executable, "-m", "scripts.benchmark_era", "--worker", run_id, "--root", str(root), "--index", index,
                   "--source", sample["scan_pdf"], "--truth", truth, "--vision-calls", str(args.vision_calls), "--second-pass", args.second_pass]
            try:
                completed = subprocess.run(cmd, timeout=args.timeout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                error = "processing_failed"
            except subprocess.TimeoutExpired:
                completed, error = None, "timeout"
            if completed and completed.returncode == 0:
                path = within(root, root / f"outputs/{run_id}/validation/evaluation-{index}.json")
                row.update(json.loads(path.read_text(encoding="utf-8")))
                break
        else:
            row["error"] = error
        row["attempts"] = attempt + 1
        rows.append(row)
        print(f"{len(rows)} documents processed", flush=True)
    grouped = defaultdict(list)
    for row in rows:
        for name in {"all", row["degradation"], row["split"], f"layout/{row['layout']}",
                     *(f"claim_type/{kind}" for kind in row.get("ground_truth", {}).get("claim_types", []))}:
            grouped[name].append(row)
    data = {"run_id": run_id, "groups": {key: _aggregate(group) for key, group in grouped.items()}, "samples": rows,
            "second_pass": args.second_pass,
            "pipeline_sha256": pipeline, "pipeline_unchanged_during_run": pipeline == _pipeline_digest(),
            "vision_model": get_settings().lm_studio.model if args.vision_calls else None,
            "limits": {"documents": args.limit, "seconds_per_attempt": args.timeout, "retries": args.retries,
                       "vision_calls_per_attempt": args.vision_calls, "max_completion_tokens_per_call": 2400,
                       "secondary_regions": secondary_limits.regions, "secondary_vision_batches": secondary_limits.vision_calls,
                       "secondary_vision_tokens_per_batch": secondary_limits.vision_tokens}}
    if args.compare:
        prior = json.loads(within(root, root / args.compare).read_text(encoding="utf-8"))
        comparable = {row["sample"]: row.get("artifacts", {}).get("source_sha256") for row in rows}
        if comparable != {row["sample"]: row.get("artifacts", {}).get("source_sha256") for row in prior["samples"]} or not all(comparable.values()):
            raise ValueError("Comparison requires identical processed input documents.")
        data["previous"] = {"run_id": prior["run_id"], "groups": prior["groups"]}
    path = write_json(root, f"reports/{run_id}.json", data)
    write_json(root, f"logs/{run_id}.json", {"samples": [{key: row[key] for key in ("sample", "attempts", "error") if key in row} for row in rows]})
    print(path)
    if not rows or any("error" in row for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
