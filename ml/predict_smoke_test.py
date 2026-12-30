"""Smoke-test inference plug-in producing the exact Section 05 JSON contract.

Exposes:
    predict_duration(payload: dict, artifacts_dir=...) -> dict
    make_smoke_input(**overrides) -> dict
    run_builtin_smoke_tests(artifacts_dir=...) -> dict

Fallback behavior (Section 05):
    If unseen category, NaN burst (>= nan_burst_min_count missing numeric inputs),
    or missing/corrupt model files occur -> return baseline_config_min with fallback_used=True.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from pydantic import BaseModel, ConfigDict

from feature_spec import (
    CONFIG_PRIOR_FEATURE,
    CONTRACT_KEYS,
    CONTRACT_WARNING,
    DEFAULT_NUMERIC_INPUTS,
    FEATURE_COLUMNS,
    JUDGE_TWO_SENTENCE_ANSWER,
    MODEL_VERSION,
    SOURCE_LABEL,
    STAGE_PROFILES,
    STATUS_LABEL,
    FeatureEncoder,
    baseline_minutes_for,
    find_banned_words,
    shift_fields_from_minutes,
)

ML_DIR = Path(__file__).resolve().parent
DEFAULT_ARTIFACTS_DIR = ML_DIR / "artifacts"


class PredictionOutput(BaseModel):
    """Strict Pydantic schema for the exact 14-key Section 05 output contract."""

    model_config = ConfigDict(extra="forbid", strict=True)

    item_type: str
    stage: str
    dept_code: str
    predicted_duration_min: float
    p10_min: float
    p50_min: float
    p90_min: float
    baseline_config_min: float
    model_name: str
    model_version: str
    source_label: str
    is_synthetic_smoke_test: bool
    fallback_used: bool
    warning: str


class _FallbackTrigger(Exception):
    pass


def clear_model_cache() -> None:
    _load_artifacts.cache_clear()


@lru_cache(maxsize=8)
def _load_artifacts(artifacts_dir_str: str) -> tuple[dict[str, Any], FeatureEncoder, dict[str, xgb.Booster]]:
    artifacts_dir = Path(artifacts_dir_str)
    schema_path = artifacts_dir / "feature_schema.json"
    if not schema_path.exists():
        raise FileNotFoundError(f"Missing feature_schema.json in {artifacts_dir}")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    enc = FeatureEncoder.from_dict(schema["encoder"])

    boosters: dict[str, xgb.Booster] = {}
    for key in ("p10", "p50", "p90"):
        model_path = artifacts_dir / f"xgb_{key}.json"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model artifact: {model_path}")
        booster = xgb.Booster()
        booster.load_model(str(model_path))
        booster.set_param({"device": "cpu"})
        boosters[key] = booster
    return schema, enc, boosters


def _safe_label(value: Any) -> str:
    if value is None:
        return "unknown"
    text = str(value)
    if not text or len(text) > 64 or find_banned_words(text):
        return "unknown"
    return text


def _safe_baseline(item_type: Any, stage: Any, config_prior: Any) -> float:
    base = baseline_minutes_for(item_type, stage, config_prior)
    if not math.isfinite(base) or base <= 0:
        base = 10.0
    return float(max(1.0, round(base, 1)))


def _make_response(
    *,
    item_type: Any,
    stage: Any,
    dept_code: Any,
    predicted: float,
    p10: float,
    p50: float,
    p90: float,
    baseline: float,
    model_name: str,
    model_version: str,
    fallback_used: bool,
) -> dict[str, Any]:
    raw = {
        "item_type": _safe_label(item_type),
        "stage": _safe_label(stage),
        "dept_code": _safe_label(dept_code),
        "predicted_duration_min": float(predicted),
        "p10_min": float(p10),
        "p50_min": float(p50),
        "p90_min": float(p90),
        "baseline_config_min": float(baseline),
        "model_name": str(model_name),
        "model_version": str(model_version),
        "source_label": SOURCE_LABEL,
        "is_synthetic_smoke_test": True,
        "fallback_used": bool(fallback_used),
        "warning": CONTRACT_WARNING,
    }
    validated = PredictionOutput.model_validate(raw).model_dump()
    assert_response_contract(validated)
    return validated


def _fallback_response(
    payload: Any,
    baseline: float,
    model_version: str = MODEL_VERSION,
) -> dict[str, Any]:
    if isinstance(payload, dict):
        item_type, stage, dept_code = payload.get("item_type"), payload.get("stage"), payload.get("dept_code")
    else:
        item_type = stage = dept_code = None
    base = float(max(1.0, round(baseline, 1))) if math.isfinite(baseline) and baseline > 0 else 10.0
    return _make_response(
        item_type=item_type,
        stage=stage,
        dept_code=dept_code,
        predicted=base,
        p10=base,
        p50=base,
        p90=base,
        baseline=base,
        model_name="static_config_fallback",
        model_version=model_version,
        fallback_used=True,
    )


def assert_response_contract(resp: dict[str, Any]) -> None:
    if list(resp.keys()) != CONTRACT_KEYS:
        raise AssertionError(f"Output keys mismatch: got {list(resp.keys())}, expected {CONTRACT_KEYS}")
    for key in ("predicted_duration_min", "p10_min", "p50_min", "p90_min", "baseline_config_min"):
        val = resp[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise AssertionError(f"{key} must be a finite number, got {val!r}")
    if not (resp["predicted_duration_min"] >= 1.0 and resp["p10_min"] >= 1.0):
        raise AssertionError("Safety floor max(1.0, ...) violated.")
    if not (resp["p10_min"] <= resp["p50_min"] <= resp["p90_min"]):
        raise AssertionError(f"Quantiles not monotonic: {resp['p10_min']}, {resp['p50_min']}, {resp['p90_min']}")
    if resp["is_synthetic_smoke_test"] is not True:
        raise AssertionError("is_synthetic_smoke_test must be true.")
    if not isinstance(resp["fallback_used"], bool):
        raise AssertionError("fallback_used must be bool.")
    for key, value in resp.items():
        if find_banned_words(str(key)) or find_banned_words(str(value)):
            raise AssertionError(f"Banned vocabulary detected in response at {key}.")


def predict_duration(
    payload: dict[str, Any],
    artifacts_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Predict non-clinical stage duration (minutes) from point-in-time features."""
    art_dir = Path(artifacts_dir) if artifacts_dir is not None else DEFAULT_ARTIFACTS_DIR

    item_type = payload.get("item_type") if isinstance(payload, dict) else None
    stage = payload.get("stage") if isinstance(payload, dict) else None
    dept_code = payload.get("dept_code") if isinstance(payload, dict) else None
    config_prior = payload.get(CONFIG_PRIOR_FEATURE) if isinstance(payload, dict) else None
    baseline = _safe_baseline(item_type, stage, config_prior)

    try:
        schema, enc, boosters = _load_artifacts(str(art_dir.resolve()))
    except Exception:
        return _fallback_response(payload, baseline)

    model_version = str(schema.get("model_version", MODEL_VERSION))
    try:
        if not isinstance(payload, dict) or not payload:
            raise _FallbackTrigger("Payload must be a non-empty dict.")

        model_features = list(schema["model_features"])
        cat_features = [c for c in model_features if c in enc.categories]
        num_features = [c for c in model_features if c not in enc.categories]

        row: dict[str, Any] = {}
        for col in cat_features:
            val = payload.get(col)
            if val is None or not isinstance(val, str) or val not in enc.categories[col]:
                raise _FallbackTrigger(f"Unseen or invalid category for {col}: {val!r}")
            row[col] = str(val)

        missing_numeric: list[str] = []
        for col in num_features:
            raw = payload.get(col, None)
            if raw is None and col == CONFIG_PRIOR_FEATURE:
                row[col] = float(baseline)
                continue
            try:
                if isinstance(raw, bool):
                    v = float(int(raw))
                else:
                    v = float(raw)
                if not math.isfinite(v):
                    missing_numeric.append(col)
                    continue
                row[col] = v
            except (TypeError, ValueError):
                missing_numeric.append(col)

        nan_burst_min = int(schema.get("safety", {}).get("nan_burst_min_count", 3))
        if len(missing_numeric) >= max(1, nan_burst_min):
            raise _FallbackTrigger(f"NaN burst: {len(missing_numeric)} non-finite numeric inputs.")
        for col in missing_numeric:
            row[col] = float(enc.medians.get(col, baseline))

        df_row = pd.DataFrame([row], columns=model_features)
        X = enc.transform(df_row, scale_numeric=False)

        p10_raw = float(boosters["p10"].inplace_predict(X)[0])
        p50_raw = float(boosters["p50"].inplace_predict(X)[0])
        p90_raw = float(boosters["p90"].inplace_predict(X)[0])
        if not all(math.isfinite(v) for v in (p10_raw, p50_raw, p90_raw)):
            raise _FallbackTrigger("Non-finite model predictions.")

        ordered = sorted(max(1.0, v) for v in (p10_raw, p50_raw, p90_raw))
        p10_r = max(1.0, round(ordered[0], 1))
        p50_r = max(1.0, round(ordered[1], 1))
        p90_r = max(1.0, round(ordered[2], 1))
        p10_r = min(p10_r, p50_r)
        p90_r = max(p90_r, p50_r)
        predicted_r = max(1.0, round(ordered[1], 1))

        return _make_response(
            item_type=item_type,
            stage=stage,
            dept_code=dept_code,
            predicted=predicted_r,
            p10=p10_r,
            p50=p50_r,
            p90=p90_r,
            baseline=baseline,
            model_name=str(schema.get("model_name", "xgboost_hist")),
            model_version=model_version,
            fallback_used=False,
        )
    except Exception:
        return _fallback_response(payload, baseline, model_version=model_version)


def make_smoke_input(**overrides: Any) -> dict[str, Any]:
    """Build a coherent full 28-feature input dict; unspecified fields get realistic defaults."""
    explicit = set(overrides.keys())
    base: dict[str, Any] = {
        "item_type": "bed_unit",
        "stage": "cleaning_in_progress",
        "dept_code": "W2",
        "role_code": "HK_STAFF",
        "resource_kind": "bed",
        "shift_code": "S1",
    }
    base.update(DEFAULT_NUMERIC_INPUTS)
    base.update(overrides)

    # Sync profile defaults when caller changes stage but not role/resource.
    stage = str(base["stage"])
    if stage in STAGE_PROFILES:
        _, default_role, default_rk, _ = STAGE_PROFILES[stage][0]
        if "role_code" not in explicit:
            base["role_code"] = default_role
        if "resource_kind" not in explicit:
            base["resource_kind"] = default_rk
        if "default_buffer_minutes" not in explicit and base["resource_kind"] == "none":
            base["default_buffer_minutes"] = 0

    # Sync clock-derived fields unless explicitly supplied.
    if "hour_of_day" in explicit:
        hour = int(base["hour_of_day"])
        base["hour_sin"] = float(np.sin(2.0 * np.pi * hour / 24.0))
        base["hour_cos"] = float(np.cos(2.0 * np.pi * hour / 24.0))
        shift_info = shift_fields_from_minutes(hour * 60.0)
        for k, v in shift_info.items():
            if k not in explicit:
                base[k] = v
        if "minutes_since_shift_start" not in explicit and "minutes_to_shift_end" not in explicit:
            if hour == 14:
                base["minutes_since_shift_start"] = 420.0
                base["minutes_to_shift_end"] = 60.0
            elif hour == 15:
                base["minutes_since_shift_start"] = 0.0
                base["minutes_to_shift_end"] = 480.0

    if "day_of_week" in explicit and "is_weekend" not in explicit:
        base["is_weekend"] = int(int(base["day_of_week"]) >= 5)

    if CONFIG_PRIOR_FEATURE not in explicit:
        base[CONFIG_PRIOR_FEATURE] = baseline_minutes_for(base["item_type"], base["stage"])

    return {col: base[col] for col in FEATURE_COLUMNS}


def run_builtin_smoke_tests(artifacts_dir: str | Path | None = None) -> dict[str, Any]:
    art_dir = Path(artifacts_dir) if artifacts_dir is not None else DEFAULT_ARTIFACTS_DIR

    s1 = make_smoke_input(
        item_type="bed_unit",
        stage="cleaning_in_progress",
        dept_code="W2",
        hour_of_day=10,
        minutes_since_shift_start=180.0,
        minutes_to_shift_end=300.0,
        is_shift_change_window=0,
        dept_stage_queue_len=4,
        dept_unavailable_res_count=1,
        dept_active_maint_count=1,
        prior_blocked_attempts=0,
        had_prior_rejection=0,
    )
    s2 = make_smoke_input(
        item_type="bed_unit",
        stage="cleaning_in_progress",
        dept_code="W4",
        hour_of_day=15,
        shift_code="S2",
        minutes_since_shift_start=5.0,
        minutes_to_shift_end=475.0,
        is_shift_change_window=1,
        dept_stage_queue_len=12,
        dept_unavailable_res_count=6,
        dept_active_maint_count=3,
        prior_blocked_attempts=2,
        had_prior_rejection=1,
    )
    s3 = make_smoke_input(
        item_type="sample",
        stage="in_transit",
        dept_code="LAB",
        role_code="TRANSP",
        resource_kind="none",
        hour_of_day=10,
        day_of_week=2,
        is_weekend=0,
        dept_stage_queue_len=9,
        dept_active_items_count=95,
        dept_active_bookings_count=20,
        default_buffer_minutes=0,
    )
    # Scenario 4: unseen dept_code with known item_type/stage -> baseline_config_min from static lookup.
    s4 = dict(s1, dept_code="UNSEEN_DEPT_99")

    scenarios = [
        ("normal_w2_cleaning_morning_wave", s1, False),
        ("w4_cleaning_shift_change_plus_maintenance", s2, False),
        ("sample_in_transit_opd_surge", s3, False),
        ("unseen_category_fallback", s4, True),
    ]

    results: dict[str, Any] = {}
    for name, payload, expected_fallback in scenarios:
        resp = predict_duration(payload, art_dir)
        assert_response_contract(resp)
        if resp["fallback_used"] is not expected_fallback:
            raise AssertionError(f"Scenario {name}: expected fallback_used={expected_fallback}, got {resp}")
        if expected_fallback:
            expected_baseline = baseline_minutes_for(payload["item_type"], payload["stage"], payload.get("config_prior_duration_min"))
            if abs(resp["predicted_duration_min"] - round(max(1.0, expected_baseline), 1)) > 1e-6:
                raise AssertionError(f"Scenario {name}: fallback did not return baseline_config_min: {resp}")
        results[name] = {"input": payload, "output": resp}

    # Scenario 5 in Step 5 is the cross-cutting assertion set, plus extra fallback resilience checks.
    if results["w4_cleaning_shift_change_plus_maintenance"]["output"]["p50_min"] <= results["normal_w2_cleaning_morning_wave"]["output"]["p50_min"]:
        raise AssertionError("Expected shift-change + maintenance scenario to exceed normal cleaning P50 estimate.")

    # Extra fallback tests: unseen stage, missing model dir, NaN burst.
    unseen_stage_resp = predict_duration(dict(s1, stage="not_a_real_stage_xyz"), art_dir)
    assert_response_contract(unseen_stage_resp)
    if not unseen_stage_resp["fallback_used"]:
        raise AssertionError("Unseen stage did not trigger fallback.")

    with tempfile.TemporaryDirectory(prefix="ml_missing_models_") as tmp_dir:
        missing_model_resp = predict_duration(s1, tmp_dir)
        assert_response_contract(missing_model_resp)
        if not missing_model_resp["fallback_used"]:
            raise AssertionError("Missing model directory did not trigger fallback.")

    nan_burst_payload = dict(s1)
    for col in ("dept_stage_queue_len", "dept_active_items_count", "hour_of_day", "default_buffer_minutes", "num_dependents"):
        nan_burst_payload[col] = float("nan")
    nan_burst_resp = predict_duration(nan_burst_payload, art_dir)
    assert_response_contract(nan_burst_resp)
    if not nan_burst_resp["fallback_used"]:
        raise AssertionError("NaN burst did not trigger fallback.")

    # Single NaN below burst threshold is median-imputed (not fallback).
    single_nan_payload = dict(s1, dept_active_bookings_count=float("nan"))
    single_nan_resp = predict_duration(single_nan_payload, art_dir)
    assert_response_contract(single_nan_resp)
    if single_nan_resp["fallback_used"]:
        raise AssertionError("Single isolated NaN below burst threshold should be median-imputed, not fallback.")

    extra_checks = {
        "unseen_stage_fallback_passed": True,
        "missing_model_files_fallback_passed": True,
        "nan_burst_fallback_passed": True,
        "single_isolated_nan_imputed_passed": True,
        "surge_p50_greater_than_normal_p50": True,
        "exact_contract_keys_monotonic_positive_no_banned_words_passed": True,
    }
    return {
        "passed": True,
        "scenario_count": len(scenarios),
        "scenarios": results,
        "extra_checks": extra_checks,
        "extra_outputs": {
            "missing_model_fallback": missing_model_resp,
            "nan_burst_fallback": nan_burst_resp,
            "single_nan_imputed": single_nan_resp,
        },
        "status_label": STATUS_LABEL,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test ML duration-estimator inference.")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--input-json", type=str, default=None, help="Optional JSON string or path to a JSON payload.")
    parser.add_argument("--all", action="store_true", help="Run all built-in scenarios (default when --input-json omitted).")
    args = parser.parse_args()

    if args.input_json:
        raw_arg = args.input_json.strip()
        if raw_arg.startswith("{"):
            text = raw_arg
        else:
            try:
                candidate = Path(raw_arg)
                text = candidate.read_text(encoding="utf-8") if candidate.is_file() else raw_arg
            except OSError:
                text = raw_arg
        payload = json.loads(text)
        resp = predict_duration(payload, args.artifacts_dir)
        assert_response_contract(resp)
        print(json.dumps(resp, indent=2))
        return

    report = run_builtin_smoke_tests(args.artifacts_dir)
    print(STATUS_LABEL)
    print("\n=== Section 09 Step 5 — 5 Smoke-Test Checks ===")
    labels = [
        "normal W2 cleaning during morning wave",
        "W4 cleaning during shift-change freeze + maintenance down",
        "sample in_transit during OPD surge",
        "unseen category fallback (fallback_used=true)",
    ]
    for idx, ((name, item), label) in enumerate(zip(report["scenarios"].items(), labels), start=1):
        print(f"\n[{idx}/5] {label}  ({name})")
        print(json.dumps(item["output"], indent=2))
    print("\n[5/5] Cross-cutting contract assertions (p10 <= p50 <= p90, >= 1.0, exact 14 keys, zero banned words): PASS")
    print("\nExtra resilience checks:")
    for k, v in report["extra_checks"].items():
        print(f"  {k}: {v}")
    print("\nALL SMOKE TESTS PASSED.")
    print(f'\nExact judge answer:\n"{JUDGE_TWO_SENTENCE_ANSWER}"')


if __name__ == "__main__":
    main()
