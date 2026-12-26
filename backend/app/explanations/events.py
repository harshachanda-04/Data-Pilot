from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
import uuid

from app.explanations.templates import render_event_explanation
from app.schemas.experiment import EventStatus, OperationEvent


def make_event(
    *,
    experiment_id: str,
    sequence: int,
    operation_key: str,
    title: str,
    status: EventStatus,
    reason: str,
    explanation_key: str | None = None,
    columns: list[str] | None = None,
    input_summary: dict[str, Any] | None = None,
    parameters: dict[str, Any] | None = None,
    output_summary: dict[str, Any] | None = None,
    duration_ms: float = 0.0,
    warnings: list[str] | None = None,
) -> OperationEvent:
    key = explanation_key or operation_key
    in_sum = input_summary or {}
    params = parameters or {}
    out_sum = output_summary or {}
    cols = list(columns or [])
    warn_list = list(warnings or [])
    rendered = render_event_explanation(
        explanation_key=key,
        title=title,
        status=status,
        columns=cols,
        input_summary=in_sum,
        parameters=params,
        output_summary=out_sum,
        reason=reason,
        warnings=warn_list,
    )
    return OperationEvent(
        event_id=uuid.uuid4().hex[:12],
        experiment_id=experiment_id,
        sequence=sequence,
        operation_key=operation_key,
        title=title,
        status=status,
        columns=cols,
        input_summary=in_sum,
        parameters=params,
        output_summary=out_sum,
        reason=reason,
        explanation_key=key,
        rendered_explanation=rendered,
        started_at=datetime.now(timezone.utc).isoformat(),
        duration_ms=round(duration_ms, 2),
        warnings=warn_list,
    )
