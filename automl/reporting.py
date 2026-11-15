"""Markdown benchmark report generated from measured experiment results."""
from __future__ import annotations

from .evaluation import METRIC_INFO

CLS_COLS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
REG_COLS = ["mae", "rmse", "r2", "median_ae"]


def _f(value, digits=4):
    return "n/a" if value is None else f"{value:.{digits}f}"


def build_report(result: dict, title: str = "AutoML benchmark report") -> str:
    pt, metric = result["problem_type"], result["primary_metric"]
    cols = CLS_COLS if pt == "classification" else REG_COLS
    env, split, sel = result["environment"], result["split"], result["selection"]
    lines = [f"# {title}", "",
             f"- Problem type: **{pt}**" + (f" ({result['task']})" if result.get("task") else ""),
             f"- Target: `{result['target']}`"
             + (f" - positive class: `{result['positive_class']}`" if result.get("positive_class") else ""),
             f"- Primary metric: **{METRIC_INFO[metric][0]}** "
             f"({'higher' if METRIC_INFO[metric][1] else 'lower'} is better), ranking basis: {sel['basis']}",
             f"- Rows: {split['n_train']} train / {split['n_validation']} validation / {split['n_test']} test "
             f"({split['strategy']} split); cross-validation: {split['cv']}",
             f"- Features: {len(result['features'])}; excluded columns: {result['excluded_columns'] or 'none'}",
             f"- Total duration: {result['duration_s']} s", ""]
    if result["notes"]:
        lines += ["## Data notes", ""] + [f"- {n}" for n in result["notes"]] + [""]

    lines += ["## Validation metrics and measured costs", "",
              "| Rank | Model | CV " + METRIC_INFO[metric][0] + " | " + " | ".join(METRIC_INFO[c][0] for c in cols)
              + " | Train time (s) | Latency median (ms) | RAM increase (MB) | Model size (MB) |",
              "|" + "---|" * (len(cols) + 7)]
    done = sorted((r for r in result["runs"] if r["status"] == "completed"), key=lambda r: r.get("rank") or 999)
    for r in done:
        cv = r["cv"]["metrics"].get(metric, {})
        cv_txt = f"{_f(cv.get('mean'))} ± {_f(cv.get('std'))}"
        b = r["benchmark"]
        mark = " **(selected)**" if r["run_id"] == sel["selected_run_id"] else ""
        lines.append(f"| {r.get('rank', '-')} | {r['name']}{mark} | {cv_txt} | "
                     + " | ".join(_f(r["validation"].get(c)) for c in cols)
                     + f" | {_f(b['train_time_s'], 3)} | {_f(b['single_latency_median_ms'], 3)} | "
                       f"{_f(b['memory_increase_mb'], 2)} | {_f(b['model_size_mb'], 3)} |")
    lines.append("")
    not_done = [r for r in result["runs"] if r["status"] != "completed"]
    if not_done:
        lines += ["## Failed or skipped models", ""] + [f"- **{r['name']}** ({r['status']}): {r['error']}" for r in not_done] + [""]
    if sel["excluded"]:
        lines += ["## Excluded from ranking", ""] + [f"- {e['name']}: {e['reason']}" for e in sel["excluded"]] + [""]

    exp = sel.get("explanation") or {}
    lines += ["## Model selection", "", exp.get("summary", ""), "", "Weights: "
              + ", ".join(f"{k} {v:.0%}" for k, v in sel["weights"].items()), "", "```", sel["formula"], "```", ""]
    for heading, key in (("Why it was selected", "why_selected"), ("Why other models ranked lower", "why_others_ranked_lower"),
                         ("Trade-offs", "trade_offs"), ("Faster or smaller alternatives", "faster_or_smaller_alternatives")):
        if exp.get(key):
            lines += [f"### {heading}", ""] + [f"- {t}" for t in exp[key]] + [""]
    if exp.get("meaningful_difference"):
        lines += ["### Is the difference meaningful?", "", exp["meaningful_difference"]["text"], ""]
    if exp.get("disclaimer"):
        lines += [f"> {exp['disclaimer']}", ""]

    lines += ["## Environment", "",
              f"- CPU: {env['cpu']} ({env['cpu_physical_cores']} physical / {env['cpu_logical_cores']} logical cores)",
              f"- RAM: {env['ram_total_gb']} GB total, {env['ram_available_gb']} GB available",
              f"- OS: {env['operating_system']}; Python {env['python_version']}; scikit-learn {env['scikit_learn_version']}",
              f"- Dataset file: {_f((result['dataset'].get('file_size_bytes') or 0) / 1048576, 3)} MB on disk; "
              f"DataFrame memory: {_f(result['dataset'].get('dataframe_memory_mb'), 3)} MB", "",
              f"> {env['disclaimer']}", "",
              "Metric directions: " + "; ".join(f"{METRIC_INFO[c][0]} - {'higher' if METRIC_INFO[c][1] else 'lower'} is better"
                                                 for c in cols), ""]
    return "\n".join(lines)
