"""Reuse the baseline entity counts. DSPy needs a score per example."""

import json
from scripts.evaluate_extraction import Metrics, align, values


def score_example(expected, predicted, failed=False):
    m = Metrics()
    m.add(expected, predicted, failed=failed)
    result = m.report()
    f1 = result["entity_micro"]["f1"]
    if failed:
        return 0.0, result
    # Correct negatives have no entities; wrong negatives must score zero.
    if not expected or not predicted:
        return float(not expected and not predicted), result
    return f1 or 0.0, result


def metric(gold, pred, trace=None):
    return score_example(gold.normalized_orders, pred.normalized_orders, pred.failed)[0]


def feedback_metric(gold, pred, trace=None, pred_name=None, pred_trace=None, **kwargs):
    import dspy

    score, report = score_example(
        gold.normalized_orders, pred.normalized_orders, pred.failed
    )
    differences = []
    for expected, actual in align(gold.normalized_orders, pred.normalized_orders):
        a, b = values(expected), values(actual)
        for field in a:
            missing, extra = list((a[field] - b[field]).elements()), list(
                (b[field] - a[field]).elements()
            )
            if missing or extra:
                differences.append({"field": field, "missing": missing, "extra": extra})
    feedback = json.dumps(
        {
            "failed": pred.failed,
            "expected_order_count": len(gold.normalized_orders),
            "actual_order_count": len(pred.normalized_orders),
            "differences": differences,
        },
        ensure_ascii=False,
    )
    return dspy.Prediction(score=score, feedback=feedback)
