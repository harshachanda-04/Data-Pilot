"""Generate a self-contained, interactive HTML/CSS/JS dashboard from a real trained experiment."""

from __future__ import annotations

import html
import json
import math
from typing import Any

from app.ml.task_detection import LOWER_IS_BETTER_METRICS
from app.schemas.experiment import ExperimentResponse, OperationEvent


def _safe_json(obj: Any) -> str:
    """Serialize JSON safely for inline <script> tags without allowing script breakouts."""
    return (
        json.dumps(obj, default=str)
        .replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _fmt_num(val: float | None, digits: int = 4) -> str:
    if val is None or math.isnan(val) or math.isinf(val):
        return "—"
    if abs(val) >= 100:
        return f"{val:,.1f}"
    return f"{val:.{digits}f}"


def _build_insights(exp: ExperimentResponse) -> dict[str, Any]:
    """Compute honest, deterministic, plain-English takeaways strictly from recorded metrics."""
    metric = exp.primary_metric
    lower_better = metric in LOWER_IS_BETTER_METRICS
    winner = next((m for m in exp.models if m.selected), None)
    baseline = next((m for m in exp.models if m.is_baseline and m.status == "completed"), None)

    cv_val = winner.validation_metrics[metric].value if winner and metric in winner.validation_metrics else None
    cv_std = winner.validation_metrics[metric].std if winner and metric in winner.validation_metrics else None
    hd_val = winner.holdout_metrics[metric].value if winner and metric in winner.holdout_metrics else None
    base_val = baseline.validation_metrics[metric].value if baseline and metric in baseline.validation_metrics else None

    lift: float | None = None
    lift_label = "No reference baseline"
    if cv_val is not None and base_val is not None:
        raw_delta = (base_val - cv_val) if lower_better else (cv_val - base_val)
        lift = round(raw_delta, 4)
        direction = "lower error" if lower_better else "higher score"
        lift_label = (
            f"+{abs(lift):.4f} {direction} vs dummy baseline"
            if lift >= 0
            else f"{lift:.4f} vs dummy baseline"
        )

    gap: float | None = None
    gap_status = "Unavailable"
    gap_tone = "neutral"
    if cv_val is not None and hd_val is not None:
        gap = abs(cv_val - hd_val)
        rel = gap / max(abs(cv_val), 1e-6)
        if rel <= 0.08 or (not lower_better and gap <= 0.04):
            gap_status = "Stable generalization"
            gap_tone = "good"
        elif rel <= 0.18 or (not lower_better and gap <= 0.10):
            gap_status = "Moderate CV–holdout gap"
            gap_tone = "warn"
        else:
            gap_status = "Large gap — review overfitting"
            gap_tone = "bad"

    takeaways: list[dict[str, str]] = []
    if winner and cv_val is not None:
        if hd_val is not None:
            takeaways.append(
                {
                    "title": f"{winner.display_name} performed best on cross-validation",
                    "body": (
                        f"It scored {_fmt_num(cv_val)} (±{_fmt_num(cv_std, 3)}) across CV folds on {metric} "
                        f"and {_fmt_num(hd_val)} on the untouched {exp.holdout_row_count}-row holdout set ({gap_status.lower()})."
                    ),
                    "tone": gap_tone if gap_tone != "neutral" else "info",
                }
            )
    if lift is not None and baseline is not None:
        takeaways.append(
            {
                "title": "Value added over naive guessing",
                "body": (
                    f"Compared with {baseline.display_name} ({_fmt_num(base_val)}), the selected model achieved "
                    f"{lift_label}."
                ),
                "tone": "good" if lift > 0 else "warn",
            }
        )
    if exp.feature_importances:
        top_feats = exp.feature_importances[:3]
        names = ", ".join(f.feature for f in top_feats)
        takeaways.append(
            {
                "title": f"Strongest drivers: {names}",
                "body": (
                    f"Permutation testing on holdout rows showed shuffling '{top_feats[0].feature}' "
                    f"caused the largest average drop ({abs(top_feats[0].importance):.4f})."
                ),
                "tone": "info",
            }
        )
    if exp.confusion_matrix and len(exp.confusion_matrix.labels) == 2:
        m = exp.confusion_matrix.matrix
        labels = exp.confusion_matrix.labels
        tn, fp = m[0][0], m[0][1]
        fn, tp = m[1][0], m[1][1]
        total = max(tn + fp + fn + tp, 1)
        correct = tn + tp
        takeaways.append(
            {
                "title": f"Got {correct} of {total} holdout predictions right ({correct / total * 100:.1f}%)",
                "body": (
                    f"For '{labels[1]}': caught {tp} true cases, missed {fn}, and raised {fp} false alarms. "
                    f"Correctly cleared {tn} '{labels[0]}' cases."
                ),
                "tone": "good" if correct / total >= 0.75 else "warn",
            }
        )
    elif exp.regression_diagnostic and exp.regression_diagnostic.residuals:
        abs_err = sorted(abs(r) for r in exp.regression_diagnostic.residuals)
        n = len(abs_err)
        med = abs_err[n // 2]
        p90 = abs_err[min(n - 1, int(n * 0.9))]
        rmse = winner.holdout_metrics.get("rmse").value if winner and winner.holdout_metrics.get("rmse") else None
        within_rmse = (
            sum(1 for e in abs_err if e <= rmse) / n * 100.0 if rmse is not None else None
        )
        extra = f" {within_rmse:.0f}% of predictions fall within ±1 RMSE." if within_rmse is not None else ""
        takeaways.append(
            {
                "title": f"Typical prediction error is {_fmt_num(med, 2)}",
                "body": f"Half of holdout errors are below {_fmt_num(med, 2)}, and 90% are below {_fmt_num(p90, 2)}.{extra}",
                "tone": "info",
            }
        )

    return {
        "winner_name": winner.display_name if winner else "None",
        "cv_val": cv_val,
        "cv_std": cv_std,
        "hd_val": hd_val,
        "base_val": base_val,
        "lift": lift,
        "lift_label": lift_label,
        "gap": gap,
        "gap_status": gap_status,
        "gap_tone": gap_tone,
        "lower_better": lower_better,
        "takeaways": takeaways,
    }


def build_training_dashboard_html(
    exp: ExperimentResponse,
    events: list[OperationEvent],
) -> str:
    """Render a complete, offline-safe, interactive training dashboard HTML page."""
    insights = _build_insights(exp)
    completed_count = sum(1 for m in exp.models if m.status == "completed")
    failed_count = sum(1 for m in exp.models if m.status == "failed")
    total_time_s = exp.elapsed_ms / 1000.0

    # Prepare structured payload for interactive client-side JS
    models_payload = []
    for m in exp.models:
        cv_p = m.validation_metrics.get(exp.primary_metric)
        hd_p = m.holdout_metrics.get(exp.primary_metric)
        models_payload.append(
            {
                "key": m.model_key,
                "name": m.display_name,
                "baseline": m.is_baseline,
                "selected": m.selected,
                "status": m.status,
                "cv": cv_p.value if cv_p else None,
                "std": cv_p.std if cv_p else None,
                "holdout": hd_p.value if hd_p else None,
                "ms": round(m.fit_duration_ms, 1),
                "failure": m.failure_reason,
                "val_metrics": {
                    k: {"value": v.value, "std": v.std, "reason": v.unavailable_reason}
                    for k, v in m.validation_metrics.items()
                },
                "hold_metrics": {
                    k: {"value": v.value, "reason": v.unavailable_reason}
                    for k, v in m.holdout_metrics.items()
                },
                "params": m.parameters,
            }
        )

    payload = {
        "experiment_id": exp.experiment_id,
        "dataset": exp.dataset_filename,
        "target": exp.config.target_column,
        "task": exp.config.task_type,
        "metric": exp.primary_metric,
        "lower_better": insights["lower_better"],
        "cv_val": insights["cv_val"],
        "hd_val": insights["hd_val"],
        "base_val": insights["base_val"],
        "validation": exp.validation_strategy or f"{exp.config.cv_folds}-fold CV",
        "seed": exp.config.random_seed,
        "models": models_payload,
        "confusion_matrix": exp.confusion_matrix.model_dump() if exp.confusion_matrix else None,
        "regression_diagnostic": exp.regression_diagnostic.model_dump() if exp.regression_diagnostic else None,
        "feature_importances": [f.model_dump() for f in exp.feature_importances[:10]],
        "events": [
            {
                "seq": e.sequence,
                "title": e.title,
                "status": e.status,
                "explanation": e.rendered_explanation,
                "ms": round(e.duration_ms, 1),
            }
            for e in events
        ],
    }

    takeaways_html = "".join(
        f"""
        <article class="takeaway tone-{html.escape(t['tone'])}">
          <div class="takeaway-dot"></div>
          <div>
            <h3>{html.escape(t['title'])}</h3>
            <p>{html.escape(t['body'])}</p>
          </div>
        </article>"""
        for t in insights["takeaways"]
    )

    tone_class = {"good": "ok", "warn": "warn", "bad": "err", "neutral": "muted"}[insights["gap_tone"]]
    escaped_title = html.escape(f"{exp.dataset_filename} → {exp.config.target_column}")
    escaped_winner = html.escape(insights["winner_name"])
    escaped_metric = html.escape(exp.primary_metric.upper())
    escaped_val = html.escape(exp.validation_strategy or f"{exp.config.cv_folds}-fold CV")
    escaped_lift = html.escape(insights["lift_label"])
    escaped_gap_status = html.escape(insights["gap_status"])
    gap_str = _fmt_num(insights["gap"], 4) if insights["gap"] is not None else "—"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DataPilot AI — Training Dashboard ({html.escape(exp.experiment_id)})</title>
<style>
  :root {{
    --bg: #0c0d10;
    --card: #14161b;
    --card-2: #191c22;
    --border: #252a34;
    --border-strong: #343b48;
    --text: #f3f4f6;
    --muted: #9ca3af;
    --dim: #6b7280;
    --blue: #3b82f6;
    --blue-soft: rgba(59, 130, 246, 0.14);
    --green: #10b981;
    --green-soft: rgba(16, 185, 129, 0.13);
    --amber: #f59e0b;
    --amber-soft: rgba(245, 158, 11, 0.13);
    --red: #ef4444;
    --red-soft: rgba(239, 68, 68, 0.13);
    --sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
    padding: 20px;
  }}
  .shell {{ max-width: 1280px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }}

  /* Header */
  .hero {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 16px;
    padding: 20px 22px; background: var(--card); border: 1px solid var(--border); border-radius: 10px;
  }}
  .eyebrow {{
    font-family: var(--mono); font-size: 11px; color: var(--blue); text-transform: uppercase; letter-spacing: 0.08em;
    display: flex; align-items: center; gap: 8px; margin-bottom: 6px;
  }}
  .dot-live {{ width: 7px; height: 7px; border-radius: 50%; background: var(--green); display: inline-block; }}
  h1 {{ margin: 0; font-size: 22px; font-weight: 650; letter-spacing: -0.02em; }}
  .sub {{ margin: 4px 0 0; font-size: 12.5px; color: var(--muted); font-family: var(--mono); }}
  .meta-pills {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .pill {{
    font-family: var(--mono); font-size: 11.5px; padding: 5px 10px; border-radius: 6px;
    background: var(--card-2); border: 1px solid var(--border); color: var(--text);
  }}
  .pill.ok {{ background: var(--green-soft); border-color: rgba(16,185,129,.35); color: var(--green); }}
  .pill.warn {{ background: var(--amber-soft); border-color: rgba(245,158,11,.35); color: var(--amber); }}
  .pill.err {{ background: var(--red-soft); border-color: rgba(239,68,68,.35); color: var(--red); }}

  /* KPI Grid */
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 15px 16px;
    transition: border-color 140ms ease, transform 140ms ease;
  }}
  .kpi:hover {{ border-color: var(--border-strong); transform: translateY(-1px); }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--dim); font-weight: 600; }}
  .kpi-value {{
    font-size: 24px; font-weight: 650; letter-spacing: -0.025em; margin-top: 4px;
    font-variant-numeric: tabular-nums;
  }}
  .kpi-value.blue {{ color: var(--blue); }}
  .kpi-value.ok {{ color: var(--green); }}
  .kpi-value.warn {{ color: var(--amber); }}
  .kpi-value.err {{ color: var(--red); }}
  .kpi-sub {{ font-size: 12px; color: var(--muted); margin-top: 3px; font-variant-numeric: tabular-nums; }}

  /* Takeaways */
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px 20px;
  }}
  .card-head {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 14px;
  }}
  .card-title {{ margin: 0; font-size: 15px; font-weight: 600; letter-spacing: -0.01em; }}
  .card-sub {{ font-size: 12px; color: var(--muted); margin: 2px 0 0; }}
  .takeaways {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; }}
  .takeaway {{
    display: flex; gap: 10px; padding: 12px 14px; border-radius: 8px;
    background: var(--card-2); border: 1px solid var(--border);
  }}
  .takeaway-dot {{ width: 8px; height: 8px; border-radius: 50%; margin-top: 6px; flex-shrink: 0; background: var(--blue); }}
  .takeaway.tone-good .takeaway-dot {{ background: var(--green); }}
  .takeaway.tone-warn .takeaway-dot {{ background: var(--amber); }}
  .takeaway.tone-bad .takeaway-dot {{ background: var(--red); }}
  .takeaway h3 {{ margin: 0; font-size: 13px; font-weight: 600; color: var(--text); }}
  .takeaway p {{ margin: 3px 0 0; font-size: 12.2px; color: var(--muted); line-height: 1.45; }}

  /* 2-col grid */
  .grid-2 {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; }}
  @media (max-width: 900px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}

  /* Toggle buttons */
  .seg {{
    display: inline-flex; background: var(--card-2); border: 1px solid var(--border); border-radius: 6px; padding: 2px;
  }}
  .seg button {{
    background: transparent; border: none; color: var(--muted); font-size: 12px; font-weight: 500;
    padding: 5px 10px; border-radius: 4px; cursor: pointer; font-family: var(--sans);
  }}
  .seg button.active {{ background: var(--card); color: var(--text); box-shadow: 0 1px 2px rgba(0,0,0,.3); }}

  /* Model bars */
  .model-list {{ display: flex; flex-direction: column; gap: 8px; }}
  .mrow {{
    padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border); background: var(--card-2);
    cursor: pointer; transition: border-color 120ms ease, background 120ms ease;
  }}
  .mrow:hover {{ border-color: var(--border-strong); }}
  .mrow.selected {{ border-color: rgba(59,130,246,.55); background: rgba(59,130,246,.07); }}
  .mrow-top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }}
  .mname {{ font-weight: 600; font-size: 13px; display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .mtag {{
    font-family: var(--mono); font-size: 10px; padding: 1px 6px; border-radius: 4px;
    background: var(--card); border: 1px solid var(--border); color: var(--muted);
  }}
  .mtag.best {{ background: var(--blue-soft); border-color: rgba(59,130,246,.4); color: var(--blue); }}
  .mscore {{ font-family: var(--mono); font-size: 12.5px; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .bar-track {{ height: 8px; background: #0e1116; border-radius: 99px; overflow: hidden; }}
  .bar-fill {{
    height: 100%; border-radius: 99px; width: 0; transition: width 650ms cubic-bezier(.22,1,.36,1);
    background: #525866;
  }}
  .mrow.selected .bar-fill {{ background: var(--blue); }}
  .mfoot {{ display: flex; justify-content: space-between; margin-top: 5px; font-size: 11.5px; color: var(--dim); font-family: var(--mono); }}

  /* Inspector */
  .detail-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 8px; margin-top: 10px; }}
  .dbox {{ background: var(--card-2); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; }}
  .dbox .dl {{ font-size: 10.5px; color: var(--dim); text-transform: uppercase; letter-spacing: .04em; }}
  .dbox .dv {{ font-family: var(--mono); font-size: 14px; font-weight: 600; margin-top: 2px; }}

  /* Confusion Matrix */
  .cm-grid {{ display: grid; gap: 6px; margin-top: 8px; }}
  .cm-cell {{
    border-radius: 8px; padding: 14px 10px; text-align: center; border: 1px solid var(--border);
    transition: transform 120ms ease;
  }}
  .cm-cell:hover {{ transform: scale(1.02); }}
  .cm-count {{ font-family: var(--mono); font-size: 22px; font-weight: 700; font-variant-numeric: tabular-nums; }}
  .cm-pct {{ font-size: 11.5px; color: var(--muted); margin-top: 2px; }}
  .cm-lbl {{ font-size: 11px; color: var(--dim); margin-top: 4px; }}
  .cm-hdr {{ font-size: 11px; font-family: var(--mono); color: var(--muted); text-align: center; align-self: center; padding: 4px; }}

  /* Feature importance */
  .fi-row {{ display: grid; grid-template-columns: 150px 1fr 70px; align-items: center; gap: 10px; margin-bottom: 9px; }}
  .fi-name {{ font-family: var(--mono); font-size: 12px; color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .fi-val {{ font-family: var(--mono); font-size: 11.5px; color: var(--muted); text-align: right; font-variant-numeric: tabular-nums; }}

  /* Gauge */
  .gauge-row {{ display: flex; flex-direction: column; gap: 10px; margin-top: 8px; }}
  .g-item {{ display: flex; flex-direction: column; gap: 4px; }}
  .g-top {{ display: flex; justify-content: space-between; font-size: 12px; font-family: var(--mono); }}

  /* Timeline */
  .timeline {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 8px; }}
  .ev {{
    padding: 10px 12px; border-radius: 7px; border: 1px solid var(--border); background: var(--card-2);
    font-size: 12px;
  }}
  .ev strong {{ display: flex; justify-content: space-between; gap: 6px; margin-bottom: 3px; font-size: 12.5px; }}
  .ev p {{ margin: 0; color: var(--muted); }}
  .note {{
    font-size: 12px; color: var(--muted); border-top: 1px solid var(--border); padding-top: 12px;
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px;
  }}
  svg {{ display: block; width: 100%; height: auto; }}
  .scatter-tip {{
    position: fixed; pointer-events: none; background: #09090b; border: 1px solid var(--border-strong);
    color: var(--text); font-family: var(--mono); font-size: 11.5px; padding: 6px 9px; border-radius: 6px;
    opacity: 0; transition: opacity 100ms ease; z-index: 20;
  }}
</style>
</head>
<body>
<div class="shell">
  <header class="hero">
    <div>
      <div class="eyebrow"><span class="dot-live"></span> Training Dashboard · Experiment {html.escape(exp.experiment_id)}</div>
      <h1>{escaped_title}</h1>
      <p class="sub">{escaped_val} · seed {exp.config.random_seed} · target={html.escape(exp.config.target_column)} ({html.escape(exp.config.task_type)})</p>
    </div>
    <div class="meta-pills">
      <span class="pill">Best CV: {escaped_winner}</span>
      <span class="pill {tone_class}">{escaped_gap_status}</span>
    </div>
  </header>

  <section class="kpis">
    <div class="kpi">
      <div class="kpi-label">Best CV {escaped_metric}</div>
      <div class="kpi-value blue">{_fmt_num(insights["cv_val"])}</div>
      <div class="kpi-sub">± {_fmt_num(insights["cv_std"], 3)} across folds</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Holdout {escaped_metric}</div>
      <div class="kpi-value">{_fmt_num(insights["hd_val"])}</div>
      <div class="kpi-sub">{exp.holdout_row_count or 0} untouched test rows</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">CV vs Holdout Gap</div>
      <div class="kpi-value {tone_class}">{gap_str}</div>
      <div class="kpi-sub">{escaped_gap_status}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Baseline Lift</div>
      <div class="kpi-value {"ok" if (insights["lift"] or 0) > 0 else "warn"}">{"+" if (insights["lift"] or 0) > 0 else ""}{_fmt_num(insights["lift"], 4)}</div>
      <div class="kpi-sub">{escaped_lift}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Models Compared</div>
      <div class="kpi-value">{completed_count} / {len(exp.models)}</div>
      <div class="kpi-sub">{failed_count} failed · {total_time_s:.1f}s total</div>
    </div>
  </section>

  <section class="card">
    <div class="card-head">
      <div>
        <h2 class="card-title">Plain-English Key Takeaways</h2>
        <p class="card-sub">Automatically computed from actual CV, holdout, baseline, and permutation importance numbers.</p>
      </div>
    </div>
    <div class="takeaways">{takeaways_html}</div>
  </section>

  <section class="grid-2">
    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Model Comparison Leaderboard</h2>
          <p class="card-sub">Click any model to inspect every recorded metric and hyperparameter.</p>
        </div>
        <div class="seg" role="tablist" aria-label="Sort models">
          <button id="sort-score" class="active" type="button">By score</button>
          <button id="sort-speed" type="button">By speed</button>
        </div>
      </div>
      <div id="model-list" class="model-list"></div>
    </div>

    <div style="display:flex;flex-direction:column;gap:16px;">
      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">CV vs Holdout Comparison</h2>
            <p class="card-sub">Close bars mean the model generalizes reliably to unseen rows.</p>
          </div>
        </div>
        <div id="gauge-box" class="gauge-row"></div>
      </div>

      <div class="card" id="inspector-card">
        <div class="card-head" style="margin-bottom:6px;">
          <div>
            <h2 class="card-title" id="insp-title">Selected model details</h2>
            <p class="card-sub" id="insp-sub">Cross-validation and holdout metrics</p>
          </div>
        </div>
        <div id="insp-metrics" class="detail-grid"></div>
      </div>
    </div>
  </section>

  <section class="grid-2">
    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title" id="diag-title">Holdout Error Breakdown</h2>
          <p class="card-sub" id="diag-sub">Evaluated once on the untouched holdout set.</p>
        </div>
      </div>
      <div id="diag-box"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Top Feature Drivers</h2>
          <p class="card-sub">Permutation importance on holdout rows — bigger bar means stronger influence.</p>
        </div>
      </div>
      <div id="fi-box"></div>
    </div>
  </section>

  <section class="card">
    <div class="card-head">
      <div>
        <h2 class="card-title">Recorded Pipeline Journey</h2>
        <p class="card-sub">Every transformation and modeling event actually executed during this experiment.</p>
      </div>
    </div>
    <div id="timeline-box" class="timeline"></div>
    <div class="note">
      <span>Honest evaluation: selection used cross-validation scores only; holdout scores were not used to pick the winner.</span>
      <span class="pill">SHA-256: {html.escape(exp.dataset_fingerprint[:14])}…</span>
    </div>
  </section>
</div>

<div id="tip" class="scatter-tip"></div>

<script>
const DATA = {_safe_json(payload)};

function esc(s) {{
  return String(s ?? '').replace(/[&<>"']/g, ch => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[ch]));
}}
function fmt(v, d = 4) {{
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return Math.abs(v) >= 100 ? Number(v).toLocaleString(undefined, {{maximumFractionDigits: 1}}) : Number(v).toFixed(d);
}}

let sortMode = 'score';
let activeKey = (DATA.models.find(m => m.selected) || DATA.models[0] || {{}}).key;

function sortModels(list) {{
  const copy = [...list];
  if (sortMode === 'speed') {{
    return copy.sort((a, b) => (a.ms || 1e12) - (b.ms || 1e12));
  }}
  return copy.sort((a, b) => {{
    if (a.cv === null && b.cv === null) return 0;
    if (a.cv === null) return 1;
    if (b.cv === null) return -1;
    return DATA.lower_better ? a.cv - b.cv : b.cv - a.cv;
  }});
}}

function barWidth(m, sorted) {{
  const vals = sorted.filter(x => x.cv !== null).map(x => x.cv);
  if (!vals.length || m.cv === null) return 0;
  const max = Math.max(...vals);
  const min = Math.min(...vals);
  if (DATA.lower_better) {{
    if (max === min) return 90;
    return Math.max(12, Math.round((1 - (m.cv - min) / (max - min)) * 88 + 12));
  }}
  const denom = Math.max(max, 0.0001);
  return Math.max(8, Math.round((Math.max(0, m.cv) / denom) * 100));
}}

function renderInspector(m) {{
  const titleEl = document.getElementById('insp-title');
  const subEl = document.getElementById('insp-sub');
  const box = document.getElementById('insp-metrics');
  if (!m) return;
  titleEl.textContent = m.name + (m.selected ? ' (selected)' : '');
  subEl.textContent = m.status === 'completed' ? `Fit + CV time: ${{fmt(m.ms, 0)}} ms` : `Status: ${{m.status}}`;
  if (m.failure) {{
    box.innerHTML = `<div class="dbox" style="grid-column:1/-1;color:var(--red)">${{esc(m.failure)}}</div>`;
    return;
  }}
  const cells = [];
  for (const [k, obj] of Object.entries(m.val_metrics || {{}})) {{
    cells.push(`<div class="dbox"><div class="dl">CV ${{esc(k)}}</div><div class="dv">${{fmt(obj.value)}}</div></div>`);
  }}
  if (m.selected) {{
    for (const [k, obj] of Object.entries(m.hold_metrics || {{}})) {{
      cells.push(`<div class="dbox" style="border-color:rgba(59,130,246,.4)"><div class="dl">Holdout ${{esc(k)}}</div><div class="dv" style="color:var(--blue)">${{fmt(obj.value)}}</div></div>`);
    }}
  }}
  box.innerHTML = cells.join('');
}}

function renderModels() {{
  const el = document.getElementById('model-list');
  const sorted = sortModels(DATA.models);
  el.innerHTML = sorted.map(m => {{
    const w = barWidth(m, sorted);
    const isActive = m.key === activeKey;
    return `
      <div class="mrow ${{m.selected ? 'selected' : ''}}" data-key="${{esc(m.key)}}" style="${{isActive ? 'outline:1px solid var(--blue);' : ''}}">
        <div class="mrow-top">
          <div class="mname">
            <span>${{esc(m.name)}}</span>
            ${{m.selected ? '<span class="mtag best">best CV</span>' : ''}}
            ${{m.baseline ? '<span class="mtag">baseline</span>' : ''}}
            ${{m.status !== 'completed' ? `<span class="mtag">${{esc(m.status)}}</span>` : ''}}
          </div>
          <div class="mscore">${{m.cv !== null ? fmt(m.cv) : 'n/a'}}${{m.std !== null ? ` ± ${{fmt(m.std, 3)}}` : ''}}</div>
        </div>
        <div class="bar-track"><div class="bar-fill" data-target="${{w}}"></div></div>
        <div class="mfoot">
          <span>${{m.selected && m.holdout !== null ? `holdout ${{esc(DATA.metric)}}: ${{fmt(m.holdout)}}` : (DATA.lower_better ? 'lower is better' : 'higher is better')}}</span>
          <span>${{m.ms > 0 ? `${{(m.ms / 1000).toFixed(2)}}s` : '—'}}</span>
        </div>
      </div>`;
  }}).join('');
  requestAnimationFrame(() => {{
    el.querySelectorAll('.bar-fill').forEach(b => {{
      b.style.width = b.dataset.target + '%';
    }});
  }});
  el.querySelectorAll('.mrow').forEach(row => {{
    row.addEventListener('click', () => {{
      activeKey = row.dataset.key;
      renderInspector(DATA.models.find(x => x.key === activeKey));
      renderModels();
    }});
  }});
}}

function renderGauge() {{
  const box = document.getElementById('gauge-box');
  const items = [
    {{ label: `CV ${{DATA.metric.toUpperCase()}}`, value: DATA.cv_val, color: '#3b82f6' }},
    {{ label: `Holdout ${{DATA.metric.toUpperCase()}}`, value: DATA.hd_val, color: '#10b981' }},
    {{ label: `Dummy Baseline`, value: DATA.base_val, color: '#6b7280' }},
  ].filter(i => i.value !== null && i.value !== undefined);
  const maxV = Math.max(...items.map(i => Math.abs(i.value)), 0.0001);
  box.innerHTML = items.map(i => {{
    const pct = Math.max(6, Math.round((Math.abs(i.value) / maxV) * 100));
    return `
      <div class="g-item">
        <div class="g-top"><span>${{esc(i.label)}}</span><span>${{fmt(i.value)}}</span></div>
        <div class="bar-track" style="height:10px;"><div class="bar-fill" data-target="${{pct}}" style="background:${{i.color}};"></div></div>
      </div>`;
  }}).join('');
  requestAnimationFrame(() => {{
    box.querySelectorAll('.bar-fill').forEach(b => {{ b.style.width = b.dataset.target + '%'; }});
  }});
}}

function renderDiagnostic() {{
  const box = document.getElementById('diag-box');
  const tip = document.getElementById('tip');
  if (DATA.confusion_matrix) {{
    document.getElementById('diag-title').textContent = 'Holdout Confusion Matrix';
    document.getElementById('diag-sub').textContent = 'Diagonal cells are correct predictions; off-diagonal cells are errors.';
    const cm = DATA.confusion_matrix;
    const total = cm.matrix.flat().reduce((a, b) => a + b, 0) || 1;
    const maxC = Math.max(...cm.matrix.flat(), 1);
    const cols = cm.labels.length + 1;
    let htmlStr = `<div class="cm-grid" style="grid-template-columns:90px repeat(${{cm.labels.length}}, 1fr);">`;
    htmlStr += `<div class="cm-hdr"></div>`;
    cm.labels.forEach(l => {{ htmlStr += `<div class="cm-hdr">Pred: ${{esc(l)}}</div>`; }});
    cm.matrix.forEach((row, i) => {{
      htmlStr += `<div class="cm-hdr" style="text-align:right;padding-right:8px;">True: ${{esc(cm.labels[i])}}</div>`;
      row.forEach((v, j) => {{
        const isDiag = i === j;
        const alpha = (0.12 + 0.55 * (v / maxC)).toFixed(2);
        const bg = isDiag ? `rgba(16,185,129,${{alpha}})` : `rgba(239,68,68,${{v === 0 ? 0.05 : alpha}})`;
        const role = isDiag ? 'Correct' : (cm.labels.length === 2 ? (i === 0 ? 'False alarm' : 'Missed case') : 'Misclassified');
        htmlStr += `<div class="cm-cell" style="background:${{bg}};">
          <div class="cm-count">${{v}}</div>
          <div class="cm-pct">${{(v / total * 100).toFixed(1)}}%</div>
          <div class="cm-lbl">${{role}}</div>
        </div>`;
      }});
    }});
    htmlStr += `</div>`;
    box.innerHTML = htmlStr;
    return;
  }}

  if (DATA.regression_diagnostic) {{
    document.getElementById('diag-title').textContent = 'Actual vs Predicted (Holdout)';
    document.getElementById('diag-sub').textContent = 'Points closer to the dashed line are more accurate predictions.';
    const rd = DATA.regression_diagnostic;
    const all = [...rd.actual, ...rd.predicted];
    const minV = Math.min(...all), maxV = Math.max(...all);
    const pad = (maxV - minV) * 0.06 || 1;
    const lo = minV - pad, hi = maxV + pad;
    const W = 520, H = 300, M = 42;
    const sx = v => M + ((v - lo) / (hi - lo)) * (W - M * 2);
    const sy = v => H - M - ((v - lo) / (hi - lo)) * (H - M * 2);
    const pts = rd.actual.map((a, i) => {{
      const p = rd.predicted[i];
      const r = rd.residuals[i];
      return `<circle cx="${{sx(a).toFixed(1)}}" cy="${{sy(p).toFixed(1)}}" r="4" fill="#3b82f6" fill-opacity="0.72"
        data-info="Actual: ${{fmt(a, 1)}} | Pred: ${{fmt(p, 1)}} | Err: ${{fmt(r, 1)}}" />`;
    }}).join('');
    box.innerHTML = `
      <svg viewBox="0 0 ${{W}} ${{H}}" aria-label="Actual versus predicted scatter plot">
        <line x1="${{M}}" y1="${{H-M}}" x2="${{W-M}}" y2="${{H-M}}" stroke="#343b48" />
        <line x1="${{M}}" y1="${{M}}" x2="${{M}}" y2="${{H-M}}" stroke="#343b48" />
        <line x1="${{sx(lo)}}" y1="${{sy(lo)}}" x2="${{sx(hi)}}" y2="${{sy(hi)}}" stroke="#9ca3af" stroke-dasharray="5 4" />
        ${{pts}}
        <text x="${{W/2}}" y="${{H-10}}" fill="#9ca3af" font-size="11" text-anchor="middle">Actual</text>
        <text x="14" y="${{H/2}}" fill="#9ca3af" font-size="11" text-anchor="middle" transform="rotate(-90 14 ${{H/2}})">Predicted</text>
      </svg>`;
    box.querySelectorAll('circle').forEach(c => {{
      c.addEventListener('mouseenter', e => {{
        tip.textContent = c.dataset.info;
        tip.style.opacity = '1';
      }});
      c.addEventListener('mousemove', e => {{
        tip.style.left = (e.clientX + 12) + 'px';
        tip.style.top = (e.clientY + 12) + 'px';
      }});
      c.addEventListener('mouseleave', () => {{ tip.style.opacity = '0'; }});
    }});
    return;
  }}
  box.innerHTML = `<p style="color:var(--muted);">No holdout diagnostics recorded.</p>`;
}}

function renderImportances() {{
  const box = document.getElementById('fi-box');
  if (!DATA.feature_importances.length) {{
    box.innerHTML = `<p style="color:var(--muted);">Feature importance is unavailable for this dataset size.</p>`;
    return;
  }}
  const maxImp = Math.max(...DATA.feature_importances.map(f => Math.abs(f.importance)), 0.0001);
  box.innerHTML = DATA.feature_importances.map(f => {{
    const pct = Math.max(4, Math.round((Math.abs(f.importance) / maxImp) * 100));
    return `
      <div class="fi-row">
        <div class="fi-name" title="${{esc(f.feature)}}">${{esc(f.feature)}}</div>
        <div class="bar-track" style="height:9px;"><div class="bar-fill" data-target="${{pct}}" style="background:#3b82f6;"></div></div>
        <div class="fi-val">${{fmt(f.importance, 4)}}</div>
      </div>`;
  }}).join('');
  requestAnimationFrame(() => {{
    box.querySelectorAll('.bar-fill').forEach(b => {{ b.style.width = b.dataset.target + '%'; }});
  }});
}}

function renderTimeline() {{
  const box = document.getElementById('timeline-box');
  box.innerHTML = DATA.events.map(e => `
    <div class="ev">
      <strong><span>#${{e.seq}} ${{esc(e.title)}}</span><span class="mtag">${{esc(e.status)}}</span></strong>
      <p>${{esc(e.explanation)}}</p>
    </div>`).join('');
}}

document.getElementById('sort-score').addEventListener('click', (e) => {{
  sortMode = 'score';
  e.target.classList.add('active');
  document.getElementById('sort-speed').classList.remove('active');
  renderModels();
}});
document.getElementById('sort-speed').addEventListener('click', (e) => {{
  sortMode = 'speed';
  e.target.classList.add('active');
  document.getElementById('sort-score').classList.remove('active');
  renderModels();
}});

renderModels();
renderInspector(DATA.models.find(m => m.key === activeKey));
renderGauge();
renderDiagnostic();
renderImportances();
renderTimeline();
</script>
</body>
</html>"""
