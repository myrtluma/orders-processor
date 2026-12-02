"""Sync evaluation/optimization summaries and optional Colab reports to MLflow."""

import argparse
import os
from pathlib import Path
import time
from app.mlops.tracking import collect_reports, gliner_reports, Tracker

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
    )
    parser.add_argument("--gliner-reports", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Import new completed reports every 30 seconds",
    )
    args = parser.parse_args()
    tracker = None if args.dry_run else Tracker(args.tracking_uri)
    processed = set()
    while True:
        reports = list(collect_reports(args.results))
        if args.gliner_reports:
            reports.extend(gliner_reports(args.gliner_reports))
        for report in reports:
            if report.identity in processed:
                continue
            if args.dry_run:
                status, run_id = "DRY RUN", ""
            else:
                status, run_id = tracker.log(report)
            score = report.metrics.get(
                "normalized.entity_micro.f1", report.metrics.get("entities.f1")
            )
            print(
                f"{status} {report.experiment} {report.name}: F1={score} {run_id}",
                flush=True,
            )
            processed.add(report.identity)
        print(f"Reports processed: {len(processed)}", flush=True)
        if not args.watch:
            break
        time.sleep(30)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
