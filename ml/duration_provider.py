"""Optional backend plug-in wrapper implementing Section 09 Step 6 env-flag rule.

DURATION_SOURCE=static    (DEFAULT — transparent deterministic task_duration_configs math)
DURATION_SOURCE=ml_smoke  (Optional — loads exported ML artifacts read-only and stamps badge)

predict_duration() itself keeps the exact 14-key Section 05 contract; this wrapper adds
backend-facing fields ("duration_source", "ui_badge") for a FastAPI service to return.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from feature_spec import CONFIG_PRIOR_FEATURE, baseline_minutes_for
from predict_smoke_test import DEFAULT_ARTIFACTS_DIR, predict_duration

UI_ML_BADGE = "Synthetic ML Smoke Test — Demo Only"
UI_STATIC_BADGE = "Static task_duration_configs (transparent math)"


def estimate_duration(
    payload: dict[str, Any],
    duration_source: str | None = None,
    artifacts_dir: str | Path | None = None,
) -> dict[str, Any]:
    requested = (duration_source if duration_source is not None else os.environ.get("DURATION_SOURCE", "static")).strip().lower()
    item_type = payload.get("item_type") if isinstance(payload, dict) else None
    stage = payload.get("stage") if isinstance(payload, dict) else None
    dept_code = payload.get("dept_code") if isinstance(payload, dict) else None
    config_prior = payload.get(CONFIG_PRIOR_FEATURE) if isinstance(payload, dict) else None
    baseline = round(float(baseline_minutes_for(item_type, stage, config_prior)), 1)

    if requested == "ml_smoke":
        out = dict(predict_duration(payload, Path(artifacts_dir) if artifacts_dir else DEFAULT_ARTIFACTS_DIR))
        out["duration_source"] = "ml_smoke"
        out["ui_badge"] = UI_ML_BADGE if not out["fallback_used"] else "Static config fallback (ML unavailable/unseen)"
        return out

    # Default static path (also safe fallback for unrecognized flag values).
    return {
        "item_type": str(item_type) if item_type is not None else "unknown",
        "stage": str(stage) if stage is not None else "unknown",
        "dept_code": str(dept_code) if dept_code is not None else "unknown",
        "predicted_duration_min": max(1.0, baseline),
        "p10_min": max(1.0, baseline),
        "p50_min": max(1.0, baseline),
        "p90_min": max(1.0, baseline),
        "baseline_config_min": max(1.0, baseline),
        "model_name": "static_task_duration_configs",
        "model_version": "static",
        "source_label": "static_task_duration_configs",
        "is_synthetic_smoke_test": False,
        "fallback_used": False,
        "warning": "Deterministic static duration from task_duration_configs; not an ML estimate.",
        "duration_source": "static",
        "ui_badge": UI_STATIC_BADGE,
    }
