"""Local, masked EOB artifacts for explicitly enabled testing runs."""

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from src.export.era_eob import render_claim_pdf


APPROVED_ROOT = Path(__file__).resolve().parents[2] / "data" / "Testing"
_RUN_ID = re.compile(r"\d{8}T\d{6}Z-[a-f0-9]{12}")


def within(root: Path, candidate: Path) -> Path:
    path = candidate.resolve()
    if not path.is_relative_to(root):
        raise ValueError("Path is outside the approved ERA testing directory.")
    return path


def testing_root(configured: str | Path | None = None) -> Path:
    return within(APPROVED_ROOT, Path(configured or os.getenv("ERA_TESTING_ROOT") or APPROVED_ROOT))


def _directory(root: Path, relative: str) -> Path:
    path = root / relative
    if within(root, path) != path:
        raise ValueError("Redirected ERA testing directories are not supported.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_run(root: Path) -> str:
    root = testing_root(root)
    for name in ("inputs", "ground_truth", "outputs", "reports", "logs"):
        _directory(root, name)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:12]
    # On Windows inherit the testing directory's ACL for both the API and CLI worker.
    (root / "outputs" / run_id).mkdir(mode=0o777 if os.name == "nt" else 0o700)
    return run_id


def write_json(root: Path, relative: str, value: dict) -> Path:
    path = root / relative
    if within(root, path) != path:
        raise ValueError("Redirected ERA artifact paths are not supported.")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return path


def _without_source_text(value):
    if isinstance(value, dict):
        return {key: _without_source_text(item) for key, item in value.items() if key != "raw"}
    if isinstance(value, (list, tuple)):
        return [_without_source_text(item) for item in value]
    return value


def export_test_draft(root: Path, run_id: str, raw: bytes, masked: dict, *, unresolved: bool = False,
                      stages: dict | None = None) -> dict:
    """Export an already masked EOB projection. Persist positions and methods, never raw OCR text."""
    root = testing_root(root)
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError("Invalid ERA testing run identifier.")
    stem = f"outputs/{run_id}"
    for kind in ("pdf", "json", "validation"):
        _directory(root, f"{stem}/{kind}")
    digest = hashlib.sha256(raw).hexdigest()
    document = f"{digest[:12]}-{uuid4().hex[:10]}"
    projected = _without_source_text(masked)
    files = []
    for claim in projected["claims"]:
        relative = f"{stem}/pdf/{document}-claim-{claim['number']}.pdf"
        with within(root, root / relative).open("xb") as stream:
            stream.write(render_claim_pdf(claim, projected["issues"], unresolved))
        files.append(relative)
    transaction = projected.get("transaction", {})
    validation = {"issues": projected["issues"], "transaction": transaction.get("validation", []),
                  "claims": [{"number": claim["number"], "outcome": claim["outcome"], "issues": claim["issues"],
                              "checks": claim.get("financial_validation", [])} for claim in projected["claims"]]}
    index = {"document": document, "source_sha256": digest, "pdf": files, "run_id": run_id,
             "validation": f"{stem}/validation/{document}.json", "json": f"{stem}/json/{document}.json"}
    if stages is not None:
        index["initial"] = f"{stem}/json/{document}-initial.json"
        index["secondary"] = f"{stem}/json/{document}-secondary.json"
        write_json(root, index["initial"], _without_source_text(stages["initial"]))
        write_json(root, index["secondary"], {key: _without_source_text(value) for key, value in stages.items() if key != "initial"})
    write_json(root, index["validation"], validation)
    write_json(root, index["json"], {"artifacts": index, "draft": projected})
    return index
