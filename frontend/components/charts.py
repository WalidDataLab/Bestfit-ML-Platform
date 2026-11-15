"""Plotly figures used across pages."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

BASE, HIGHLIGHT, MUTED = "#8fb3d1", "#1f5f99", "#b8bfc7"
LAYOUT = dict(margin=dict(l=10, r=20, t=50, b=10), template="plotly_white", height=380,
              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")


def model_bar(df: pd.DataFrame, column: str, title: str, unit: str = "", selected: str | None = None,
              higher_is_better: bool | None = None, error: str | None = None) -> go.Figure:
    """Horizontal bar per model, best at the top, selected model highlighted."""
    data = df[["Model", column] + ([error] if error else [])].dropna(subset=[column])
    ascending = True if higher_is_better is None else higher_is_better
    data = data.sort_values(column, ascending=ascending)
    colors = [HIGHLIGHT if name == selected else BASE for name in data["Model"]]
    fig = go.Figure(go.Bar(
        x=data[column], y=data["Model"], orientation="h", marker_color=colors,
        error_x=dict(type="data", array=data[error], color="#555", thickness=1) if error else None,
        hovertemplate="%{y}<br>%{x:.4g} " + unit + "<extra></extra>"))
    direction = "" if higher_is_better is None else (" (higher is better)" if higher_is_better else " (lower is better)")
    fig.update_layout(title=title + direction, xaxis_title=f"{column}{f' [{unit}]' if unit else ''}", **LAYOUT)
    fig.update_layout(height=max(280, 60 + 34 * len(data)))
    return fig


def roc_chart(runs: list[dict], selected_id: str | None) -> go.Figure:
    fig = go.Figure()
    for run in runs:
        for curve in (run.get("details", {}).get("curves") or {}).get("roc", []):
            is_sel = run["run_id"] == selected_id
            label = run["name"] + (f" · class {curve['class']}" if len(run["details"]["curves"]["roc"]) > 1 else "")
            fig.add_trace(go.Scatter(x=curve["fpr"], y=curve["tpr"], mode="lines",
                                     name=f"{label} (AUC {curve['auc']:.3f})",
                                     line=dict(width=3 if is_sel else 1.5)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="chance", line=dict(dash="dash", color=MUTED)))
    fig.update_layout(title="ROC curves (validation set)", xaxis_title="False positive rate",
                      yaxis_title="True positive rate", **LAYOUT)
    fig.update_layout(height=480)
    return fig


def pr_chart(runs: list[dict], selected_id: str | None) -> go.Figure:
    fig = go.Figure()
    baseline = None
    for run in runs:
        for curve in (run.get("details", {}).get("curves") or {}).get("pr", []):
            is_sel = run["run_id"] == selected_id
            label = run["name"] + (f" · class {curve['class']}" if len(run["details"]["curves"]["pr"]) > 1 else "")
            fig.add_trace(go.Scatter(x=curve["recall"], y=curve["precision"], mode="lines",
                                     name=f"{label} (AP {curve['average_precision']:.3f})",
                                     line=dict(width=3 if is_sel else 1.5)))
            baseline = curve.get("baseline") if len(run["details"]["curves"]["pr"]) == 1 else None
    if baseline is not None:
        fig.add_hline(y=baseline, line_dash="dash", line_color=MUTED, annotation_text=f"prevalence {baseline:.2f}")
    fig.update_layout(title="Precision-recall curves (validation set)", xaxis_title="Recall",
                      yaxis_title="Precision", **LAYOUT)
    fig.update_layout(height=480)
    return fig


def confusion_chart(cm: dict, title: str = "Confusion matrix") -> go.Figure:
    labels = [str(l) for l in cm["labels"]]
    fig = go.Figure(go.Heatmap(z=cm["matrix"], x=labels, y=labels, colorscale="Blues", showscale=False,
                               text=cm["matrix"], texttemplate="%{text}",
                               hovertemplate="actual %{y}<br>predicted %{x}<br>%{z} rows<extra></extra>"))
    fig.update_layout(title=title, xaxis_title="Predicted", yaxis_title="Actual", **LAYOUT)
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(type="category")
    return fig


def actual_vs_predicted(points: dict, name: str) -> go.Figure:
    lo, hi = min(points["actual"] + points["predicted"]), max(points["actual"] + points["predicted"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=points["actual"], y=points["predicted"], mode="markers", name="rows",
                             marker=dict(color=HIGHLIGHT, opacity=0.5, size=6)))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="perfect", line=dict(dash="dash", color=MUTED)))
    fig.update_layout(title=f"Actual vs predicted - {name}", xaxis_title="Actual", yaxis_title="Predicted", **LAYOUT)
    return fig


def residual_plot(points: dict, name: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=points["predicted"], y=points["residual"], mode="markers",
                               marker=dict(color=HIGHLIGHT, opacity=0.5, size=6)))
    fig.add_hline(y=0, line_dash="dash", line_color=MUTED)
    fig.update_layout(title=f"Residuals (actual − predicted) - {name}", xaxis_title="Predicted",
                      yaxis_title="Residual", **LAYOUT)
    return fig


def simple_bar(x, y, title: str, x_title: str = "", y_title: str = "", horizontal: bool = False) -> go.Figure:
    fig = go.Figure(go.Bar(x=y if horizontal else x, y=x if horizontal else y,
                           orientation="h" if horizontal else "v", marker_color=BASE))
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title=y_title, **LAYOUT)
    if horizontal:
        fig.update_yaxes(autorange="reversed", type="category")
        fig.update_layout(height=max(280, 60 + 26 * len(x)))
    else:
        fig.update_xaxes(type="category")
    return fig


def histogram_from_bins(hist: dict, title: str) -> go.Figure:
    edges = hist["bin_edges"]
    centers = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])]
    fig = go.Figure(go.Bar(x=centers, y=hist["counts"], marker_color=BASE, width=[b - a for a, b in zip(edges[:-1], edges[1:])]))
    fig.update_layout(title=title, xaxis_title="Target value", yaxis_title="Rows", bargap=0.02, **LAYOUT)
    return fig


def correlation_heatmap(corr: dict) -> go.Figure:
    fig = px.imshow(pd.DataFrame(corr["matrix"], index=corr["columns"], columns=corr["columns"]),
                    color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(title="Pearson correlation between numeric columns", **LAYOUT)
    fig.update_layout(height=max(420, 26 * len(corr["columns"]) + 120))
    return fig


def importance_bar(features: list[dict], title: str, x_title: str) -> go.Figure:
    data = pd.DataFrame(features)
    colors = [HIGHLIGHT if v >= 0 else "#c0504d" for v in data["importance"]]
    fig = go.Figure(go.Bar(
        x=data["importance"], y=data["feature"], orientation="h", marker_color=colors,
        error_x=dict(type="data", array=data["std"], color="#555", thickness=1) if "std" in data else None))
    fig.update_layout(title=title, xaxis_title=x_title, **LAYOUT)
    fig.update_layout(height=max(300, 60 + 24 * len(data)))
    fig.update_yaxes(autorange="reversed", type="category")
    return fig


def cost_curve(cost: dict) -> go.Figure:
    rows = pd.DataFrame(cost["threshold_curve"])
    fig = go.Figure(go.Scatter(x=rows["threshold"], y=rows["total_cost"], mode="lines", line=dict(color=HIGHLIGHT)))
    best = cost["optimal_threshold"]
    fig.add_vline(x=best["threshold"], line_dash="dash", line_color=MUTED,
                  annotation_text=f"lowest cost at {best['threshold']:.2f}")
    fig.update_layout(title="Total misclassification cost by decision threshold (validation set)",
                      xaxis_title="Probability threshold for the positive class", yaxis_title="Total cost", **LAYOUT)
    return fig


def calibration_chart(cal: dict, name: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cal["mean_predicted"], y=cal["fraction_positive"], mode="lines+markers",
                             name=name, line=dict(color=HIGHLIGHT)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfectly calibrated",
                             line=dict(dash="dash", color=MUTED)))
    fig.update_layout(title=f"Calibration - {name} (validation set)", xaxis_title="Mean predicted probability",
                      yaxis_title="Observed positive rate", **LAYOUT)
    return fig
