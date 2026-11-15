"""Transparent multi-criteria model selection.

The ranking never looks at the test set. Every number in the explanation is
taken from measured results of the experiment.
"""
from __future__ import annotations

import math

from .evaluation import METRIC_INFO, higher_is_better
from .utils import to_jsonable

CRITERIA = {
    # key: (label, source field in run["benchmark"], unit)
    "training_speed": ("Training speed", "train_time_s", "s"),
    "inference_speed": ("Inference speed", "single_latency_median_ms", "ms"),
    "memory": ("Memory efficiency", "memory_increase_mb", "MB"),
    "model_size": ("Model size", "model_size_mb", "MB"),
}

FORMULA = (
    "score(m) = Σ_c w_c · n_c(m), with weights w_c normalised to sum to 1.\n"
    "performance: n(m) = (p(m) − p_min) / (p_max − p_min) for higher-is-better metrics, "
    "(p_max − p(m)) / (p_max − p_min) for lower-is-better metrics, where p is the primary metric.\n"
    "cost criteria (training time s, median single-prediction latency ms, training memory increase MB, "
    "model size MB): n(m) = 1 − (ln(1+x(m)) − ln(1+x_min)) / (ln(1+x_max) − ln(1+x_min)).\n"
    "min / max are taken over the eligible models of this experiment; if all values are equal, n = 1. "
    "Scores are relative to this experiment only."
)


def primary_score(run: dict, metric: str, basis: str) -> tuple[float | None, float | None]:
    """Return ``(value, std)`` of the primary metric for ranking."""
    if basis == "cv":
        entry = (run.get("cv") or {}).get("metrics", {}).get(metric)
        if entry and entry.get("mean") is not None:
            return entry["mean"], entry.get("std")
    value = (run.get("validation") or {}).get(metric)
    return value, None


def _minmax(values: list[float], invert: bool) -> list[float]:
    lo, hi = min(values), max(values)
    if math.isclose(lo, hi, rel_tol=1e-12, abs_tol=1e-12):
        return [1.0] * len(values)
    return [((hi - v) if invert else (v - lo)) / (hi - lo) for v in values]


def _fmt(value, digits=4):
    return "n/a" if value is None else f"{value:.{digits}f}"


def rank_models(runs: list[dict], metric: str, selection: dict) -> dict:
    """Rank successful runs and build an explanation from measured results."""
    basis = selection.get("basis", "cv")
    hib = higher_is_better(metric)
    label = METRIC_INFO[metric][0]
    raw_weights = {"performance": 0.0, **{k: 0.0 for k in CRITERIA}, **(selection.get("weights") or {})}
    total_w = sum(raw_weights.values()) or 1.0
    weights = {k: v / total_w for k, v in raw_weights.items()}
    min_score = selection.get("min_primary_score")

    excluded, eligible = [], []
    for run in runs:
        if run.get("status") != "completed":
            excluded.append({"run_id": run["run_id"], "name": run["name"],
                             "reason": f"training {run.get('status')}: {run.get('error') or 'no result'}"})
            continue
        value, std = primary_score(run, metric, basis)
        if value is None:
            excluded.append({"run_id": run["run_id"], "name": run["name"],
                             "reason": f"{label} could not be computed for this model"})
            continue
        if min_score is not None and ((hib and value < min_score) or (not hib and value > min_score)):
            excluded.append({"run_id": run["run_id"], "name": run["name"],
                             "reason": f"{label} {_fmt(value)} does not meet the minimum quality requirement "
                                       f"({'>=' if hib else '<='} {min_score})"})
            continue
        eligible.append({"run": run, "primary": value, "primary_std": std})

    result = {"primary_metric": metric, "primary_metric_label": label, "higher_is_better": hib, "basis": basis,
              "weights": weights, "min_primary_score": min_score, "formula": FORMULA,
              "excluded": excluded, "ranking": [], "selected_run_id": None, "explanation": None}
    if not eligible:
        result["explanation"] = {"summary": "No model met the requirements, so no model was selected.",
                                 "why_selected": [], "why_others_ranked_lower": [], "trade_offs": [],
                                 "faster_or_smaller_alternatives": [], "meaningful_difference": None,
                                 "disclaimer": ""}
        return result

    norm = {"performance": _minmax([e["primary"] for e in eligible], invert=not hib)}
    for key, (_, field, _) in CRITERIA.items():
        vals = [math.log1p(max(float(e["run"]["benchmark"].get(field) or 0.0), 0.0)) for e in eligible]
        norm[key] = _minmax(vals, invert=True)

    rows = []
    for i, e in enumerate(eligible):
        run, bench = e["run"], e["run"]["benchmark"]
        normalized = {k: round(norm[k][i], 4) for k in norm}
        rows.append({
            "run_id": run["run_id"], "name": run["name"], "algorithm": run["algorithm"], "tuned": run.get("tuned", False),
            "primary_score": e["primary"], "primary_std": e["primary_std"],
            "validation_score": (run.get("validation") or {}).get(metric),
            "raw": {"train_time_s": bench.get("train_time_s"),
                    "single_latency_median_ms": bench.get("single_latency_median_ms"),
                    "memory_increase_mb": bench.get("memory_increase_mb"),
                    "model_size_mb": bench.get("model_size_mb")},
            "normalized": normalized,
            "contributions": {k: round(weights[k] * normalized[k], 4) for k in normalized},
            "score": round(sum(weights[k] * normalized[k] for k in normalized), 6),
        })
    # Ties on the weighted score are broken by the primary metric.
    rows.sort(key=lambda r: (-r["score"], -r["primary_score"] if hib else r["primary_score"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    result["ranking"] = rows
    result["selected_run_id"] = rows[0]["run_id"]
    result["explanation"] = _explain(rows, metric, label, hib, basis, weights)
    return to_jsonable(result)


def _explain(rows: list[dict], metric: str, label: str, hib: bool, basis: str, weights: dict) -> dict:
    best = rows[0]
    basis_txt = "cross-validation" if basis == "cv" else "validation"
    by_primary = sorted(rows, key=lambda r: -r["primary_score"] if hib else r["primary_score"])
    primary_rank = by_primary.index(best) + 1
    n = len(rows)
    std_txt = f" ± {best['primary_std']:.4f}" if best.get("primary_std") is not None else ""
    only_perf = weights["performance"] >= 0.999
    active = [f"{k.replace('_', ' ')} {w:.0%}" for k, w in weights.items() if w > 0]

    def rank_of(field, row):
        ordered = sorted(rows, key=lambda r: (r["raw"][field] is None, r["raw"][field] or 0))
        return ordered.index(row) + 1

    lat_rank = rank_of("single_latency_median_ms", best)
    size_rank = rank_of("model_size_mb", best)
    time_rank = rank_of("train_time_s", best)
    mem_rank = rank_of("memory_increase_mb", best)

    if only_perf:
        summary = (f"{best['name']} was selected because it achieved the strongest {basis_txt} {label} "
                   f"({best['primary_score']:.4f}{std_txt}) among {n} eligible models.")
    else:
        summary = (f"{best['name']} was selected because it has the highest weighted score ({best['score']:.3f}) "
                   f"under the configured priorities ({', '.join(active)}). Its {basis_txt} {label} is "
                   f"{best['primary_score']:.4f}{std_txt} (rank {primary_rank} of {n} on that metric).")
    why = [
        f"{basis_txt.capitalize()} {label}: {best['primary_score']:.4f}{std_txt} "
        f"({'higher' if hib else 'lower'} is better; rank {primary_rank}/{n}).",
        f"Validation {label}: {_fmt(best['validation_score'])}.",
        f"Median single-prediction latency {_fmt(best['raw']['single_latency_median_ms'], 3)} ms (rank {lat_rank}/{n}), "
        f"training time {_fmt(best['raw']['train_time_s'], 3)} s (rank {time_rank}/{n}).",
        f"Training memory increase {_fmt(best['raw']['memory_increase_mb'], 2)} MB (rank {mem_rank}/{n}), "
        f"serialised size {_fmt(best['raw']['model_size_mb'], 3)} MB (rank {size_rank}/{n}).",
    ]

    others = []
    for row in rows[1:]:
        gap = (best["primary_score"] - row["primary_score"]) if hib else (row["primary_score"] - best["primary_score"])
        if gap > 0:
            perf_txt = f"{label} worse by {abs(gap):.4f} ({row['primary_score']:.4f})"
        elif gap < 0:
            perf_txt = f"{label} better by {abs(gap):.4f} ({row['primary_score']:.4f})"
        else:
            perf_txt = f"same {label} ({row['primary_score']:.4f})"
        reason = f"{row['name']} (rank {row['rank']}, score {row['score']:.3f}): {perf_txt}"
        if not only_perf:
            weakest = min((k for k in row["normalized"] if weights[k] > 0), key=lambda k: row["normalized"][k])
            reason += f"; weakest weighted criterion: {weakest.replace('_', ' ')} (normalised {row['normalized'][weakest]:.2f})"
        others.append(reason + ".")

    alternatives, trade_offs = [], []
    for field, noun, unit in (("single_latency_median_ms", "faster at prediction", "ms"),
                              ("model_size_mb", "smaller on disk", "MB"),
                              ("train_time_s", "faster to train", "s")):
        cands = [r for r in rows if r["raw"][field] is not None]
        if not cands or best["raw"][field] is None:
            continue
        leader = min(cands, key=lambda r: r["raw"][field])
        # Differences below 10% are within measurement noise and are not reported as an advantage.
        if leader is not best and leader["raw"][field] < 0.9 * best["raw"][field]:
            gap = (best["primary_score"] - leader["primary_score"]) if hib else (leader["primary_score"] - best["primary_score"])
            alternatives.append(
                f"{leader['name']} is {noun} ({leader['raw'][field]:.3f} {unit} vs {best['raw'][field]:.3f} {unit}) "
                f"with {label} {leader['primary_score']:.4f} ({'worse' if gap > 0 else 'better or equal'} by {abs(gap):.4f}).")
        else:
            trade_offs.append(f"No eligible model is clearly (>10%) {noun} than {best['name']}.")
    if primary_rank > 1:
        top = by_primary[0]
        trade_offs.append(f"{top['name']} has a better {label} ({top['primary_score']:.4f}) but a lower weighted score "
                          f"({top['score']:.3f}) because of its resource costs.")
    if not alternatives:
        alternatives.append("No other eligible model is clearly faster or smaller.")

    meaningful = None
    if len(rows) > 1:
        rival = next(r for r in by_primary if r is not best)
        gap = abs(best["primary_score"] - rival["primary_score"])
        stds = [s for s in (best.get("primary_std"), rival.get("primary_std")) if s is not None]
        if stds:
            noise = max(stds)
            is_meaningful = gap > noise
            text = (f"The {label} gap to {rival['name']} is {gap:.4f}; the fold-to-fold standard deviation is up to "
                    f"{noise:.4f}. " + ("The gap exceeds that variation, so it is likely a real difference on this dataset."
                                        if is_meaningful else
                                        "The gap is within that variation, so the two models are practically "
                                        "equivalent on this metric; cost, simplicity or interpretability can decide."))
        else:
            is_meaningful = None
            text = (f"The {label} gap to {rival['name']} is {gap:.4f}. Without cross-validation variance the "
                    "significance of this gap cannot be judged from a single validation split.")
        meaningful = {"compared_with": rival["name"], "gap": gap, "is_meaningful": is_meaningful, "text": text}

    return {
        "summary": summary, "why_selected": why, "why_others_ranked_lower": others,
        "trade_offs": trade_offs, "faster_or_smaller_alternatives": alternatives,
        "meaningful_difference": meaningful,
        "disclaimer": ("This choice holds for this dataset, this split, these settings and this hardware. No "
                       "algorithm is universally best, and the test set was not used to make the choice."),
    }
