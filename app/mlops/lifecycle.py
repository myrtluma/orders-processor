"""Connect persisted observations/reviews to aggregate Prometheus monitoring."""

import json
from pathlib import Path
import yaml

from app.mlops.feedback import FeedbackStore, reviewed_metrics
from app.mlops.drift import compare, profile, select_baseline
from app.mlops.versions import ROOT, describe_pipeline


def settings(path=None):
    return yaml.safe_load(
        Path(path or ROOT / "configs/mlops.yaml").read_text(encoding="utf-8")
    )["mlops"]


class Lifecycle:
    def __init__(self, path, config=None):
        self.store = FeedbackStore(path)
        self.config = config or settings()
        self.active = {}

    def register(self, kind, name, pipeline):
        identity = describe_pipeline(kind, name, pipeline)
        self.active[identity["version"]] = identity
        return identity

    def capture(self, identity, messages, result):
        self.store.capture(identity, messages, result)

    def report(self, identities=None):
        opts = self.config["drift"]
        path = ROOT / opts["baseline_path"]
        baselines = (
            json.loads(path.read_text(encoding="utf-8"))["baselines"]
            if path.is_file()
            else []
        )
        output = []
        for identity in (
            identities if identities is not None else self.store.identities()
        ):
            version = identity["version"]
            latest = self.store.latest(version=version, window=opts["window_contexts"])
            reference, baseline_status = select_baseline(baselines, identity)
            shifts = (
                compare(
                    reference["profile"],
                    profile(r["features"] for r in latest),
                    threshold=opts["threshold"],
                    minimum=opts["minimum_current"],
                    min_reference=opts["minimum_reference"],
                )
                if reference
                else {}
            )
            reviewed = self.store.latest(version=version, reviewed=True)
            quality = reviewed_metrics(reviewed) if reviewed else None
            f1 = (quality or {}).get("normalized", {}).get("entity_micro", {}).get("f1")
            baseline_f1 = reference.get("entity_f1") if reference else None
            enough_reviewed = (
                len(reviewed) >= self.config["feedback"]["minimum_reviewed"]
            )
            quality_signal = (
                enough_reviewed
                and f1 is not None
                and baseline_f1 is not None
                and baseline_f1 - f1
                >= self.config["feedback"].get("quality_drop", 0.05)
            )
            drift_signal = any(v["status"] == "drift" for v in shifts.values())
            training_labels = sum(r["expected_raw"] is not None for r in reviewed)
            output.append(
                {
                    "identity": identity,
                    "window_examples": len(latest),
                    "baseline_status": baseline_status,
                    "drift": shifts,
                    "reviewed_examples": len(reviewed),
                    "quality": quality,
                    "pending_examples": self.store.pending_count(version),
                    "reviewed_sample_is_selected": True,
                    "reference_entity_f1": baseline_f1,
                    "drift_signal": drift_signal,
                    "quality_signal": quality_signal,
                    "reviewed_raw_labels": training_labels,
                    "recommendation": (
                        "consider_retraining"
                        if (quality_signal or drift_signal)
                        and training_labels
                        >= self.config["feedback"]["minimum_training_examples"]
                        else (
                            "collect_and_review"
                            if quality_signal or drift_signal or not enough_reviewed
                            else "continue_monitoring"
                        )
                    ),
                }
            )
        return output

    def refresh(self, monitor):
        for r in self.report(list(self.active.values())):
            i = r["identity"]
            labels = (i["kind"], i["extractor"], i["mode"], i["version"])
            monitor.lifecycle_window.labels(*labels).set(r["window_examples"])
            monitor.lifecycle_baseline.labels(*labels).set(
                int(r["baseline_status"] != "missing_baseline")
            )
            monitor.lifecycle_pending.labels(*labels).set(r["pending_examples"])
            monitor.lifecycle_reviewed.labels(*labels).set(r["reviewed_examples"])
            monitor.lifecycle_review_ready.labels(*labels).set(
                int(
                    r["reviewed_examples"]
                    >= self.config["feedback"]["minimum_reviewed"]
                )
            )
            for feature, value in r["drift"].items():
                f = (*labels, feature)
                ready = value["distance"] is not None
                monitor.drift_ready.labels(*f).set(int(ready))
                monitor.drift_distance.labels(*f).set(
                    value["distance"] if ready else float("nan")
                )
                monitor.drift_alert.labels(*f).set(int(value["status"] == "drift"))
            # Never publish inferred quality as ground truth. Reviewed quality is
            # explicitly marked as a selected sample, not the whole stream.
            f1 = (
                (r["quality"] or {})
                .get("normalized", {})
                .get("entity_micro", {})
                .get("f1")
            )
            if f1 is not None:
                monitor.publish_reviewed_quality(
                    kind=i["kind"],
                    extractor=i["extractor"],
                    mode=i["mode"],
                    split="reviewed_live",
                    f1=f1,
                    examples=r["reviewed_examples"],
                )
                monitor.lifecycle_f1.labels(*labels).set(f1)
