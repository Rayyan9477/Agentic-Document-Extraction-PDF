"""Print a deterministic 835 validation report and optionally compare it to a fixture."""

import argparse
import json
import sys
from pathlib import Path

from src.validation.era835 import evaluate_835


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="X12 835 file")
    parser.add_argument("--expect", type=Path, help="Expected JSON report for a fixture")
    args = parser.parse_args()
    try:
        report = evaluate_835(args.source.read_bytes().decode("utf-8-sig"))
        print(json.dumps(report, indent=2))
        if args.expect:
            if report != json.loads(args.expect.read_text(encoding="utf-8")):
                print("Report differs from the expected fixture.", file=sys.stderr)
                return 1
            return 0
        return int(report["outcome"] != "passed")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
