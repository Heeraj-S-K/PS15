"""Shared constants, feature schema, encoder, and safety checks for the offline ML module.

Pipeline test only (synthetic smoke test) — not for hospital accuracy claims or clinical use.
All features are operational, non-clinical, and knowable at stage_start_time.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

MODEL_VERSION = "0.1.0-smoke"
SEED = 42

STATUS_LABEL = (
    "PIPELINE TEST ONLY (SYNTHETIC SMOKE TEST) — "
    "NOT USED FOR LIVE ACCURACY CLAIMS OR CLINICAL DECISIONS."
)
CONTRACT_WARNING = (
    "Pipeline smoke test trained on synthetic data only. "
    "Do NOT use for real hospital accuracy claims or clinical decisions."
)
PLOT_BANNER = "Synthetic Pipeline Smoke Test — Demo Data Only"
DATASET_TYPE = "synthetic_smoke_test_only"
SOURCE_LABEL = "ml_synthetic_smoke_test"

TARGET_COLUMN = "actual_stage_duration_min"
STAGE_START_COL = "stage_start_time"

# Verbatim two-sentence answer from ML-details.txt Section 10.
JUDGE_TWO_SENTENCE_ANSWER = (
    "Our live platform intentionally uses transparent math on explicit synthetic "
    "durations rather than claiming unvalidated ML accuracy. Separately, we built "
    "an offline XGBoost pipeline smoke test against the exact same 16-table schema "
    "to prove that real `item_history_log` timestamps can plug in as a non-clinical "
    "duration estimator once a hospital collects real historical data."
)

# Section 04 lists 27 numbered items; item 7 defines TWO columns (hour_sin, hour_cos),
# so the exact feature-name list contains 28 columns (27 when config_prior is excluded).
CATEGORICAL_FEATURES: list[str] = [
    "item_type",
    "stage",
    "dept_code",
    "role_code",
    "resource_kind",
    "shift_code",
]

NUMERIC_FEATURES: list[str] = [
    "hour_of_day",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
    "minutes_since_shift_start",
    "minutes_to_shift_end",
    "is_shift_change_window",
    "dept_active_items_count",
    "dept_stage_queue_len",
    "dept_unavailable_res_count",
    "dept_active_bookings_count",
    "dept_active_maint_count",
    "dept_open_escalations_now",
    "default_buffer_minutes",
    "num_open_predecessors",
    "num_dependents",
    "prior_handover_count",
    "had_prior_rejection",
    "prior_blocked_attempts",
    "elapsed_since_created_min",
    "config_prior_duration_min",
]

FEATURE_COLUMNS: list[str] = [
    "item_type",
    "stage",
    "dept_code",
    "role_code",
    "resource_kind",
    "hour_of_day",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
    "shift_code",
    "minutes_since_shift_start",
    "minutes_to_shift_end",
    "is_shift_change_window",
    "dept_active_items_count",
    "dept_stage_queue_len",
    "dept_unavailable_res_count",
    "dept_active_bookings_count",
    "dept_active_maint_count",
    "dept_open_escalations_now",
    "default_buffer_minutes",
    "num_open_predecessors",
    "num_dependents",
    "prior_handover_count",
    "had_prior_rejection",
    "prior_blocked_attempts",
    "elapsed_since_created_min",
    "config_prior_duration_min",
]

assert len(FEATURE_COLUMNS) == 28
assert set(FEATURE_COLUMNS) == set(CATEGORICAL_FEATURES) | set(NUMERIC_FEATURES)
assert len(CATEGORICAL_FEATURES) + len(NUMERIC_FEATURES) == len(FEATURE_COLUMNS)

CONFIG_PRIOR_FEATURE = "config_prior_duration_min"

ITEM_TYPES: list[str] = [
    "appointment",
    "equipment",
    "sample",
    "queue_token",
    "handoff",
    "bed_unit",
]
DEPT_CODES: list[str] = ["W1", "W2", "W3", "W4", "LAB", "HK", "BIOMED", "ADM"]
ROLE_CODES: list[str] = [
    "NURSE",
    "HK_STAFF",
    "TRANSP",
    "BIOMED",
    "DEPT_LEAD",
    "SHIFT_SUPV",
    "OPS_ADMIN",
]
RESOURCE_KINDS: list[str] = ["bed", "equipment", "room", "desk", "none"]
SHIFT_CODES: list[str] = ["S1", "S2", "S3"]

CATEGORY_DOMAINS: dict[str, list[str]] = {
    "item_type": ITEM_TYPES,
    "dept_code": DEPT_CODES,
    "role_code": ROLE_CODES,
    "resource_kind": RESOURCE_KINDS,
    "shift_code": SHIFT_CODES,
}

# Base median durations in minutes — Section 06 item 2 (task_duration_configs).
STAGE_CONFIG: dict[str, dict[str, float]] = {
    "bed_unit": {
        "admin_discharge_initiated": 15.0,
        "housekeeping_requested": 5.0,
        "cleaning_in_progress": 20.0,
        "cleaned_pending_check": 8.0,
    },
    "sample": {
        "collected": 4.0,
        "pickup_requested": 6.0,
        "picked_up": 5.0,
        "in_transit": 12.0,
    },
    "handoff": {
        "pending_ack": 5.0,
        "accepted": 3.0,
        "in_progress": 12.0,
    },
    "equipment": {
        "reserved": 8.0,
        "returning": 10.0,
        "cleaning_buffer": 10.0,
        "under_maintenance": 65.0,
    },
    "queue_token": {
        "waiting": 18.0,
        "called": 3.0,
        "in_service": 14.0,
    },
    "appointment": {
        "scheduled_arrival_gap": 10.0,
        "arrived": 6.0,
        "checked_in": 5.0,
    },
}

STATIC_DURATION_CONFIG: dict[tuple[str, str], float] = {
    (item_type, stage): float(minutes)
    for item_type, stages in STAGE_CONFIG.items()
    for stage, minutes in stages.items()
}

ALL_STAGES: list[str] = sorted({stage for _, stage in STATIC_DURATION_CONFIG})

CATEGORY_DOMAINS["stage"] = ALL_STAGES

# Plausible (dept_code, role_code, resource_kind, weight) profiles per stage.
STAGE_PROFILES: dict[str, list[tuple[str, str, str, float]]] = {
    "admin_discharge_initiated": [
        ("W1", "OPS_ADMIN", "bed", 0.2),
        ("W2", "OPS_ADMIN", "bed", 0.2),
        ("W3", "OPS_ADMIN", "bed", 0.2),
        ("W4", "OPS_ADMIN", "bed", 0.2),
        ("ADM", "OPS_ADMIN", "bed", 0.15),
        ("ADM", "DEPT_LEAD", "bed", 0.05),
    ],
    "housekeeping_requested": [
        ("W1", "NURSE", "bed", 0.2),
        ("W2", "NURSE", "bed", 0.2),
        ("W3", "NURSE", "bed", 0.2),
        ("W4", "NURSE", "bed", 0.2),
        ("HK", "OPS_ADMIN", "bed", 0.2),
    ],
    "cleaning_in_progress": [
        ("HK", "HK_STAFF", "bed", 0.4),
        ("W1", "HK_STAFF", "bed", 0.15),
        ("W2", "HK_STAFF", "bed", 0.15),
        ("W3", "HK_STAFF", "bed", 0.15),
        ("W4", "HK_STAFF", "bed", 0.15),
    ],
    "cleaned_pending_check": [
        ("W1", "NURSE", "bed", 0.2),
        ("W2", "NURSE", "bed", 0.2),
        ("W3", "SHIFT_SUPV", "bed", 0.15),
        ("W4", "SHIFT_SUPV", "bed", 0.15),
        ("HK", "HK_STAFF", "bed", 0.3),
    ],
    "collected": [
        ("W1", "NURSE", "none", 0.25),
        ("W2", "NURSE", "none", 0.25),
        ("W3", "NURSE", "none", 0.25),
        ("W4", "NURSE", "none", 0.25),
    ],
    "pickup_requested": [
        ("W1", "NURSE", "none", 0.25),
        ("W2", "NURSE", "none", 0.25),
        ("W3", "NURSE", "none", 0.25),
        ("W4", "NURSE", "none", 0.25),
    ],
    "picked_up": [
        ("W1", "TRANSP", "none", 0.22),
        ("W2", "TRANSP", "none", 0.22),
        ("W3", "TRANSP", "none", 0.22),
        ("W4", "TRANSP", "none", 0.22),
        ("LAB", "TRANSP", "none", 0.12),
    ],
    "in_transit": [
        ("LAB", "TRANSP", "none", 0.4),
        ("W1", "TRANSP", "none", 0.15),
        ("W2", "TRANSP", "none", 0.15),
        ("W3", "TRANSP", "none", 0.15),
        ("W4", "TRANSP", "none", 0.15),
    ],
    "pending_ack": [
        ("W1", "SHIFT_SUPV", "none", 0.2),
        ("W2", "NURSE", "none", 0.2),
        ("W3", "HK_STAFF", "none", 0.15),
        ("W4", "TRANSP", "none", 0.15),
        ("LAB", "BIOMED", "none", 0.1),
        ("BIOMED", "BIOMED", "equipment", 0.2),
    ],
    "accepted": [
        ("W1", "DEPT_LEAD", "none", 0.25),
        ("W2", "SHIFT_SUPV", "none", 0.25),
        ("W3", "DEPT_LEAD", "none", 0.25),
        ("W4", "SHIFT_SUPV", "none", 0.25),
    ],
    "in_progress": [
        ("W1", "NURSE", "none", 0.2),
        ("W2", "HK_STAFF", "none", 0.2),
        ("W3", "TRANSP", "none", 0.15),
        ("W4", "NURSE", "none", 0.15),
        ("HK", "HK_STAFF", "none", 0.15),
        ("ADM", "OPS_ADMIN", "none", 0.15),
    ],
    "reserved": [
        ("W1", "BIOMED", "equipment", 0.25),
        ("W2", "NURSE", "equipment", 0.25),
        ("W3", "BIOMED", "equipment", 0.25),
        ("BIOMED", "BIOMED", "equipment", 0.25),
    ],
    "returning": [
        ("W1", "TRANSP", "equipment", 0.25),
        ("W2", "TRANSP", "equipment", 0.25),
        ("W4", "BIOMED", "equipment", 0.2),
        ("BIOMED", "BIOMED", "equipment", 0.3),
    ],
    "cleaning_buffer": [
        ("BIOMED", "BIOMED", "equipment", 0.6),
        ("HK", "HK_STAFF", "equipment", 0.4),
    ],
    "under_maintenance": [
        ("BIOMED", "BIOMED", "equipment", 0.75),
        ("W1", "BIOMED", "equipment", 0.0625),
        ("W2", "BIOMED", "equipment", 0.0625),
        ("W3", "BIOMED", "equipment", 0.0625),
        ("W4", "BIOMED", "equipment", 0.0625),
    ],
    "waiting": [
        ("W1", "OPS_ADMIN", "desk", 0.2),
        ("W2", "OPS_ADMIN", "desk", 0.2),
        ("W3", "OPS_ADMIN", "desk", 0.15),
        ("W4", "OPS_ADMIN", "room", 0.15),
        ("ADM", "OPS_ADMIN", "desk", 0.3),
    ],
    "called": [
        ("W1", "OPS_ADMIN", "desk", 0.25),
        ("W2", "NURSE", "desk", 0.25),
        ("W3", "OPS_ADMIN", "desk", 0.25),
        ("ADM", "OPS_ADMIN", "desk", 0.25),
    ],
    "in_service": [
        ("W1", "NURSE", "room", 0.25),
        ("W2", "NURSE", "room", 0.25),
        ("W3", "OPS_ADMIN", "desk", 0.25),
        ("ADM", "NURSE", "room", 0.25),
    ],
    "scheduled_arrival_gap": [
        ("W1", "OPS_ADMIN", "room", 0.25),
        ("W2", "OPS_ADMIN", "room", 0.25),
        ("W3", "OPS_ADMIN", "room", 0.25),
        ("ADM", "OPS_ADMIN", "room", 0.25),
    ],
    "arrived": [
        ("W1", "OPS_ADMIN", "none", 0.25),
        ("W2", "NURSE", "room", 0.25),
        ("W3", "OPS_ADMIN", "none", 0.25),
        ("W4", "OPS_ADMIN", "room", 0.25),
    ],
    "checked_in": [
        ("W1", "OPS_ADMIN", "desk", 0.25),
        ("W2", "NURSE", "room", 0.25),
        ("W3", "OPS_ADMIN", "desk", 0.25),
        ("ADM", "OPS_ADMIN", "room", 0.25),
    ],
}

ITEM_TYPE_STAGE_MAP: dict[str, dict[str, float]] = STAGE_CONFIG

# Forbidden input columns (Section 04 strict list + ID columns).
FORBIDDEN_FEATURE_NAMES: set[str] = {
    "opaque_id",
    "item_id",
    "actor_id",
    "handover_id",
    "event_id",
    "outbox_id",
    "department_id",
    "shift_id",
    "resource_id",
    "current_owner_id",
    "recipient_actor_id",
    "stage_end_time",
    "exit_stage_ts",
    "exit_ts",
    "enter_stage_ts",
    "updated_at",
    "due_time",
    "validation_result",
    "reversal_of_event_id",
    "acked_at",
    "reject_reason",
    "is_terminal",
    "reason",
    "hold_reason",
    "summary_text",
    "payload_json",
    "endpoint_action",
}

BANNED_VOCABULARY: list[str] = [
    "critical",
    "emergency",
    "high_risk",
    "urgent_patient",
    "triage",
    "diagnosis",
    "symptom",
    "cardiac",
    "medically_fit",
    "clinically_cleared",
    "abnormal_result",
    "treatment",
]

EMAIL_REGEX = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_10DIGIT_REGEX = re.compile(r"(?<!\d)\d{10}(?!\d)")

CONTRACT_KEYS: list[str] = [
    "item_type",
    "stage",
    "dept_code",
    "predicted_duration_min",
    "p10_min",
    "p50_min",
    "p90_min",
    "baseline_config_min",
    "model_name",
    "model_version",
    "source_label",
    "is_synthetic_smoke_test",
    "fallback_used",
    "warning",
]

DEFAULT_NUMERIC_INPUTS: dict[str, float] = {
    "hour_of_day": 10,
    "hour_sin": math.sin(2 * math.pi * 10 / 24),
    "hour_cos": math.cos(2 * math.pi * 10 / 24),
    "day_of_week": 1,
    "is_weekend": 0,
    "minutes_since_shift_start": 180.0,
    "minutes_to_shift_end": 300.0,
    "is_shift_change_window": 0,
    "dept_active_items_count": 35,
    "dept_stage_queue_len": 4,
    "dept_unavailable_res_count": 1,
    "dept_active_bookings_count": 8,
    "dept_active_maint_count": 1,
    "dept_open_escalations_now": 1,
    "default_buffer_minutes": 10,
    "num_open_predecessors": 0,
    "num_dependents": 2,
    "prior_handover_count": 0,
    "had_prior_rejection": 0,
    "prior_blocked_attempts": 0,
    "elapsed_since_created_min": 12.0,
}


def shift_fields_from_minutes(minutes_of_day: int | float | np.ndarray) -> dict[str, Any]:
    """Compute S1/S2/S3 shift fields from minutes since local midnight (S1 07-15, S2 15-23, S3 23-07)."""
    m = np.asarray(minutes_of_day, dtype=np.float64) % 1440.0
    is_s1 = (m >= 420.0) & (m < 900.0)
    is_s2 = (m >= 900.0) & (m < 1380.0)
    shift_code = np.where(is_s1, "S1", np.where(is_s2, "S2", "S3"))

    since = np.where(is_s1, m - 420.0, np.where(is_s2, m - 900.0, np.where(m >= 1380.0, m - 1380.0, m + 60.0)))
    to_end = np.where(is_s1, 900.0 - m, np.where(is_s2, 1380.0 - m, np.where(m >= 1380.0, 1860.0 - m, 420.0 - m)))
    change_window = ((since <= 15.0) | (to_end <= 15.0)).astype(np.int64)

    def _scalar(x: Any) -> Any:
        arr = np.asarray(x)
        return arr.item() if arr.ndim == 0 else x

    return {
        "shift_code": _scalar(shift_code),
        "minutes_since_shift_start": _scalar(np.round(since, 4)),
        "minutes_to_shift_end": _scalar(np.round(to_end, 4)),
        "is_shift_change_window": _scalar(change_window),
    }


def make_time_features(ts: pd.Timestamp | str, default_minutes_offset: float = 0.0) -> dict[str, Any]:
    """Build all clock/shift features for a timestamp (used by tests and smoke-test helper)."""
    stamp = pd.Timestamp(ts)
    hour = int(stamp.hour)
    minute = float(stamp.minute) + float(stamp.second) / 60.0 + default_minutes_offset
    hour_float = hour + minute / 60.0
    dow = int(stamp.day_of_week)
    fields: dict[str, Any] = {
        "hour_of_day": hour,
        "hour_sin": float(math.sin(2.0 * math.pi * hour_float / 24.0)),
        "hour_cos": float(math.cos(2.0 * math.pi * hour_float / 24.0)),
        "day_of_week": dow,
        "is_weekend": int(dow >= 5),
    }
    fields.update(shift_fields_from_minutes(hour * 60.0 + minute))
    return fields


def baseline_minutes_for(item_type: Any, stage: Any, config_prior: Any = None) -> float:
    """Static task_duration_configs lookup with config_prior_duration_min fallback."""
    key = (str(item_type), str(stage))
    if key in STATIC_DURATION_CONFIG:
        return float(STATIC_DURATION_CONFIG[key])
    try:
        val = float(config_prior)
        if math.isfinite(val) and val > 0:
            return round(val, 1)
    except (TypeError, ValueError):
        pass
    return 10.0


def find_banned_words(text: str) -> list[str]:
    lowered = text.lower()
    found = []
    for word in BANNED_VOCABULARY:
        if word in lowered or word.replace("_", " ") in lowered:
            found.append(word)
    return found


def validate_dataset_safety(
    df: pd.DataFrame,
    *,
    min_stage_rows: int = 0,
    require_exact_columns: bool = True,
) -> dict[str, Any]:
    """Section 06 item 6 checker: PII, banned words, target sanity, exact feature columns."""
    errors: list[str] = []

    if len(df) == 0:
        errors.append("Dataset is empty.")

    missing_features = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        errors.append(f"Missing Section 04 feature columns: {missing_features}")

    forbidden_present = sorted(set(FEATURE_COLUMNS) & FORBIDDEN_FEATURE_NAMES)
    if forbidden_present:
        errors.append(f"Forbidden columns used as features: {forbidden_present}")

    if TARGET_COLUMN not in df.columns:
        errors.append(f"Missing target column {TARGET_COLUMN}.")
    if STAGE_START_COL not in df.columns:
        errors.append(f"Missing {STAGE_START_COL} column required for temporal split.")

    allowed_columns = set(FEATURE_COLUMNS) | {TARGET_COLUMN, STAGE_START_COL}
    extra_columns = sorted(set(df.columns) - allowed_columns)
    if require_exact_columns and extra_columns:
        errors.append(f"Unexpected extra columns (must match Section 04 features + target + stage_start_time): {extra_columns}")

    for col in df.columns:
        banned = find_banned_words(str(col))
        if banned:
            errors.append(f"Column '{col}' contains banned words: {banned}")

    string_cols = [
        c
        for c in df.columns
        if isinstance(c, str)
        and (
            pd.api.types.is_object_dtype(df[c])
            or isinstance(df[c].dtype, pd.StringDtype)
            or isinstance(df[c].dtype, pd.CategoricalDtype)
        )
    ]
    for col in string_cols:
        values = df[col].dropna().astype(str)
        if values.empty:
            continue
        email_hits = int(values.str.contains(EMAIL_REGEX, regex=True).sum())
        if email_hits:
            errors.append(f"Column '{col}' has {email_hits} email matches.")
        phone_hits = int(values.str.contains(PHONE_10DIGIT_REGEX, regex=True).sum())
        if phone_hits:
            errors.append(f"Column '{col}' has {phone_hits} 10-digit phone matches.")
        banned_col_hits = values[values.map(lambda v: bool(find_banned_words(v)))]
        if not banned_col_hits.empty:
            errors.append(f"Column '{col}' has {len(banned_col_hits)} banned-word values (e.g. {banned_col_hits.iloc[0]!r}).")

    if TARGET_COLUMN in df.columns:
        y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
        nan_targets = int(y.isna().sum())
        if nan_targets:
            errors.append(f"Target has {nan_targets} NaN values.")
        non_pos = int((y <= 0).sum())
        if non_pos:
            errors.append(f"Target has {non_pos} values <= 0.")
        non_finite = int((~np.isfinite(y.fillna(1.0))).sum())
        if non_finite:
            errors.append(f"Target has {non_finite} non-finite values.")
        out_of_bounds = int(((y < 0.25) | (y > 480.0)).sum())
        if out_of_bounds:
            errors.append(f"Target has {out_of_bounds} values outside [0.25, 480] min bounds.")

    present_features = [c for c in FEATURE_COLUMNS if c in df.columns]
    if present_features and int(df[present_features].isna().sum().sum()) > 0:
        errors.append("One or more feature columns contain NaN values.")

    stage_counts: dict[str, int] = {}
    if "stage" in df.columns and len(df):
        stage_counts = {str(k): int(v) for k, v in df["stage"].value_counts().items()}
        min_seen = min(stage_counts.values())
        if min_seen < min_stage_rows:
            errors.append(f"Smallest stage count {min_seen} < required minimum {min_stage_rows}.")

    if errors:
        raise AssertionError("Dataset safety validation failed:\n  - " + "\n  - ".join(errors))

    return {
        "passed": True,
        "rows_checked": int(len(df)),
        "feature_column_count": len(FEATURE_COLUMNS),
        "email_matches": 0,
        "phone_matches": 0,
        "banned_word_matches": 0,
        "nan_targets": 0,
        "min_stage_count": min(stage_counts.values()) if stage_counts else 0,
        "stage_counts": dict(sorted(stage_counts.items())),
    }


class FeatureEncoder:
    """Deterministic one-hot + median-imputed numeric encoder fitted on TRAIN rows only.

    Fully JSON-serializable via to_dict()/from_dict() so inference never unpickles custom classes.
    """

    def __init__(self, feature_columns: list[str] | None = None) -> None:
        self.feature_columns = list(feature_columns or FEATURE_COLUMNS)
        self.categorical_columns = [c for c in self.feature_columns if c in CATEGORICAL_FEATURES]
        self.numeric_columns = [c for c in self.feature_columns if c in NUMERIC_FEATURES]
        self.categories: dict[str, list[str]] = {}
        self.medians: dict[str, float] = {}
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self.output_columns: list[str] = []

    def fit(self, df: pd.DataFrame) -> "FeatureEncoder":
        output_columns: list[str] = []
        for col in self.feature_columns:
            if col in self.numeric_columns:
                values = pd.to_numeric(df[col], errors="coerce")
                median = values.median()
                med = float(median) if pd.notna(median) and math.isfinite(float(median)) else 0.0
                imputed = values.fillna(med).astype(np.float64)
                mean = float(imputed.mean())
                std = float(imputed.std(ddof=0))
                self.medians[col] = med
                self.means[col] = mean
                self.stds[col] = std if std > 1e-8 else 1.0
                output_columns.append(col)
            else:
                cats = sorted(str(v) for v in df[col].dropna().unique().tolist())
                if not cats:
                    raise ValueError(f"Categorical column {col} has no non-null training values.")
                self.categories[col] = cats
                for cat in cats:
                    output_columns.append(f"{col}={cat}")
        self.output_columns = output_columns
        return self

    def transform(self, df: pd.DataFrame, *, scale_numeric: bool = False) -> np.ndarray:
        if not self.output_columns:
            raise RuntimeError("FeatureEncoder must be fitted before transform().")
        n = len(df)
        out = np.zeros((n, len(self.output_columns)), dtype=np.float32)
        col_idx = 0
        for col in self.feature_columns:
            if col in self.numeric_columns:
                s = pd.to_numeric(df[col], errors="coerce").fillna(self.medians[col]).to_numpy(dtype=np.float64)
                s = np.nan_to_num(s, nan=self.medians[col], posinf=self.medians[col], neginf=self.medians[col])
                if scale_numeric:
                    s = (s - self.means[col]) / self.stds[col]
                out[:, col_idx] = s.astype(np.float32)
                col_idx += 1
            else:
                series = df[col]
                for cat in self.categories[col]:
                    out[:, col_idx] = (series == cat).to_numpy(dtype=np.float32)
                    col_idx += 1
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_columns": list(self.feature_columns),
            "categorical_columns": list(self.categorical_columns),
            "numeric_columns": list(self.numeric_columns),
            "categories": {k: list(v) for k, v in self.categories.items()},
            "medians": dict(self.medians),
            "means": dict(self.means),
            "stds": dict(self.stds),
            "output_columns": list(self.output_columns),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FeatureEncoder":
        enc = cls(data["feature_columns"])
        enc.categorical_columns = list(data["categorical_columns"])
        enc.numeric_columns = list(data["numeric_columns"])
        enc.categories = {k: list(v) for k, v in data["categories"].items()}
        enc.medians = {k: float(v) for k, v in data["medians"].items()}
        enc.means = {k: float(v) for k, v in data["means"].items()}
        enc.stds = {k: float(v) for k, v in data["stds"].items()}
        enc.output_columns = list(data["output_columns"])
        return enc


def temporal_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Chronological 70/15/15 split sorted strictly by stage_start_time (no random shuffle)."""
    if STAGE_START_COL not in df.columns:
        raise ValueError(f"DataFrame must contain {STAGE_START_COL} for temporal split.")
    ordered = df.sort_values(STAGE_START_COL, kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train_df = ordered.iloc[:n_train].copy()
    val_df = ordered.iloc[n_train : n_train + n_val].copy()
    test_df = ordered.iloc[n_train + n_val :].copy()

    if len(train_df) and len(val_df) and train_df[STAGE_START_COL].max() > val_df[STAGE_START_COL].min():
        raise AssertionError("Temporal split leakage: train timestamps exceed validation start.")
    if len(val_df) and len(test_df) and val_df[STAGE_START_COL].max() > test_df[STAGE_START_COL].min():
        raise AssertionError("Temporal split leakage: validation timestamps exceed test start.")

    meta = {
        "method": "chronological_sorted_stage_start_time",
        "train_frac": train_frac,
        "val_frac": val_frac,
        "test_frac": round(1.0 - train_frac - val_frac, 6),
        "total_rows": int(n),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_start": str(train_df[STAGE_START_COL].min()) if len(train_df) else None,
        "train_end": str(train_df[STAGE_START_COL].max()) if len(train_df) else None,
        "val_start": str(val_df[STAGE_START_COL].min()) if len(val_df) else None,
        "val_end": str(val_df[STAGE_START_COL].max()) if len(val_df) else None,
        "test_start": str(test_df[STAGE_START_COL].min()) if len(test_df) else None,
        "test_end": str(test_df[STAGE_START_COL].max()) if len(test_df) else None,
    }
    return train_df, val_df, test_df, meta


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    return {
        "mae_min": round(float(np.mean(np.abs(err))), 4),
        "rmse_min": round(float(np.sqrt(np.mean(err ** 2))), 4),
        "median_ae_min": round(float(np.median(np.abs(err))), 4),
    }


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))
