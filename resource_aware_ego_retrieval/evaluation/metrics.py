from collections import defaultdict

import numpy as np

THRESHOLDS = (0.3, 0.5, 0.7)


def _array(values):
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=np.float64)


def _intervals(values, name, allow_empty=True):
    intervals = _array(values)
    if intervals.size == 0 and allow_empty:
        return np.empty((0, 2), dtype=np.float64)
    if intervals.ndim != 2 or intervals.shape[1] != 2 or not len(intervals):
        raise ValueError(f"{name} must have shape [N,2] with at least one interval")
    if not np.isfinite(intervals).all() or np.any(intervals[:, 0] < 0) or np.any(intervals[:, 1] <= intervals[:, 0]):
        raise ValueError(f"{name} must contain finite positive-duration nonnegative intervals")
    return intervals


def temporal_iou(first, second):
    first, second = _intervals(first, "first"), _intervals(second, "second")
    intersection = np.maximum(0.0, np.minimum(first[:, None, 1], second[None, :, 1])
                              - np.maximum(first[:, None, 0], second[None, :, 0]))
    union = (first[:, 1] - first[:, 0])[:, None] + (second[:, 1] - second[:, 0])[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def ranked_predictions(intervals, scores, nms_threshold=None, max_predictions=100):
    intervals = _intervals(intervals, "predictions")
    scores = _array(scores)
    if scores.shape != (len(intervals),) or not np.isfinite(scores).all():
        raise ValueError("Scores must be a finite vector matching predictions")
    if not isinstance(max_predictions, (int, np.integer)) or max_predictions <= 0:
        raise ValueError("max_predictions must be a positive integer")
    if nms_threshold is not None and not 0 <= nms_threshold <= 1:
        raise ValueError("nms_threshold must be in [0,1]")
    order = np.lexsort((np.arange(len(intervals)), intervals[:, 1], intervals[:, 0], -scores))
    if nms_threshold is None:
        indices = order[:max_predictions]
        return intervals[indices], scores[indices], indices
    starts, ends = intervals[:, 0], intervals[:, 1]
    widths = ends - starts
    kept = []
    while order.size and len(kept) < max_predictions:
        chosen = int(order[0])
        kept.append(chosen)
        remaining = order[1:]
        if not remaining.size:
            break
        overlap = np.maximum(0.0, np.minimum(ends[chosen], ends[remaining])
                             - np.maximum(starts[chosen], starts[remaining]))
        union = widths[chosen] + widths[remaining] - overlap
        iou = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
        order = remaining[iou <= nms_threshold]
    indices = np.asarray(kept, dtype=np.int64)
    return intervals[indices], scores[indices], indices


def _average_precision(overlaps, threshold):
    count, target_count = overlaps.shape
    matched = np.zeros(target_count, dtype=bool)
    true_positive = np.zeros(count, dtype=np.float64)
    for index in range(count):
        available = np.flatnonzero(~matched)
        if len(available):
            target = available[np.argmax(overlaps[index, available])]
            if overlaps[index, target] >= threshold:
                matched[target] = True
                true_positive[index] = 1.0
    if not count:
        return 0.0
    recall = np.cumsum(true_positive) / target_count
    precision = np.cumsum(true_positive) / np.arange(1, count + 1)
    recall = np.r_[0.0, recall, 1.0]
    precision = np.r_[0.0, precision, 0.0]
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    changes = np.flatnonzero(recall[1:] != recall[:-1])
    return float(np.sum((recall[changes + 1] - recall[changes]) * precision[changes + 1]))


def evaluate_episode(predicted_intervals, scores, target_intervals, thresholds=THRESHOLDS,
                     nms_threshold=None, max_predictions=100) -> dict:
    targets = _intervals(target_intervals, "targets", allow_empty=False)
    targets = targets[np.lexsort((np.arange(len(targets)), targets[:, 1], targets[:, 0]))]
    thresholds = tuple(float(value) for value in thresholds)
    if not thresholds or len(set(thresholds)) != len(thresholds) or any(not 0 < value <= 1 for value in thresholds):
        raise ValueError("Thresholds must be distinct values in (0,1]")
    intervals, _, _ = ranked_predictions(predicted_intervals, scores, nms_threshold, max_predictions)
    overlaps = temporal_iou(intervals, targets)
    result = {"num_targets": len(targets), "num_predictions": len(intervals)}
    for threshold in thresholds:
        suffix = f"{threshold:g}"
        result[f"AP@{suffix}"] = _average_precision(overlaps, threshold)
        for top_k in (1, 5):
            result[f"R{top_k}@{suffix}"] = float(bool(np.any(overlaps[:top_k] >= threshold)))
    result["mAP"] = float(np.mean([result[f"AP@{value:g}"] for value in thresholds]))
    return result


def _aggregate(rows, metric_keys):
    take_rows = defaultdict(list)
    participant_takes = defaultdict(list)
    take_people = {}
    for row in rows:
        uid, person = row["take_uid"], row["participant_uid"]
        if uid in take_people and take_people[uid] != person:
            raise ValueError(f"Take {uid} belongs to multiple participants")
        take_people[uid] = person
        take_rows[uid].append(row)
    take_means = {}
    for uid, group in take_rows.items():
        take_means[uid] = {key: float(np.mean([row[key] for row in group])) for key in metric_keys}
        participant_takes[take_people[uid]].append(take_means[uid])
    people_means = [{key: float(np.mean([take[key] for take in group])) for key in metric_keys}
                    for group in participant_takes.values()]
    return {"participant_macro": {key: float(np.mean([person[key] for person in people_means])) for key in metric_keys},
            "take_macro": {key: float(np.mean([take[key] for take in take_means.values()])) for key in metric_keys},
            "query_macro": {key: float(np.mean([row[key] for row in rows])) for key in metric_keys},
            "num_queries": len(rows), "num_takes": len(take_rows), "num_participants": len(participant_takes)}


def summarize_rows(rows, metric_keys=None) -> dict:
    rows = list(rows)
    if not rows:
        raise ValueError("Cannot aggregate zero episodes")
    if metric_keys is None:
        metric_keys = [key for key in rows[0] if key == "mAP" or key.startswith(("AP@", "R1@", "R5@"))]
    metric_keys = tuple(metric_keys)
    if not metric_keys:
        raise ValueError("No metric columns supplied")
    for row in rows:
        if not {"take_uid", "participant_uid", "domain"} <= row.keys():
            raise ValueError("Rows require take_uid, participant_uid and domain")
        if any(key not in row or not np.isfinite(row[key]) for key in metric_keys):
            raise ValueError("Missing or non-finite metric values")
    result = _aggregate(rows, metric_keys)
    result["per_domain"] = {domain: _aggregate([row for row in rows if row["domain"] == domain], metric_keys)
                            for domain in sorted({row["domain"] for row in rows})}
    result["domain_balanced"] = {key: float(np.mean([group["participant_macro"][key]
                                                     for group in result["per_domain"].values()])) for key in metric_keys}
    return result


def budget_auc(budgets, values, max_budget=0.5) -> float:
    budgets, values = _array(budgets), _array(values)
    if budgets.ndim != 1 or values.shape != budgets.shape or not len(budgets):
        raise ValueError("Budgets and values must be matching vectors")
    if not np.isfinite(budgets).all() or not np.isfinite(values).all() or np.any(budgets < 0):
        raise ValueError("Budgets/values must be finite, and budgets nonnegative")
    if not np.isfinite(max_budget) or max_budget <= 0 or len(set(budgets.tolist())) != len(budgets):
        raise ValueError("Budget caps must be unique and maximum positive")
    order = np.argsort(budgets)
    budgets, values = budgets[order], values[order]
    selected = budgets <= max_budget + 1e-12
    budgets, values = budgets[selected], values[selected]
    if len(budgets) < 2 or not np.isclose(budgets[0], 0, rtol=0, atol=1e-12) or not np.isclose(budgets[-1], max_budget, rtol=0, atol=1e-12):
        raise ValueError("Budget curve must include exact 0 and max_budget endpoints")
    return float(np.sum(np.diff(budgets) * (values[:-1] + values[1:]) / 2) / max_budget)
