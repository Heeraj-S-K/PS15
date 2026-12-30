"""Generate realistic synthetic stage-duration data (Section 06) and run safety checks.

Usage:
    python generate_synthetic_data.py --rows 100000 --seed 42
    python generate_synthetic_data.py --check-only

Outputs (under ml/data/):
    synthetic_stage_events.parquet
    sample_500_rows.csv
    generation_summary.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from feature_spec import (
    ALL_STAGES,
    FEATURE_COLUMNS,
    ITEM_TYPES,
    SEED,
    STAGE_CONFIG,
    STAGE_PROFILES,
    STAGE_START_COL,
    STATIC_DURATION_CONFIG,
    STATUS_LABEL,
    TARGET_COLUMN,
    shift_fields_from_minutes,
    validate_dataset_safety,
)

ML_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ML_DIR / "data"

DEPT_MULTIPLIERS: dict[str, float] = {
    "W1": 0.95,
    "W2": 1.08,
    "W3": 1.00,
    "W4": 1.12,
    "LAB": 1.00,
    "HK": 1.05,
    "BIOMED": 1.15,
    "ADM": 0.92,
}

ITEM_TYPE_PROBS: dict[str, float] = {
    "appointment": 0.15,
    "equipment": 0.16,
    "sample": 0.20,
    "queue_token": 0.16,
    "handoff": 0.15,
    "bed_unit": 0.18,
}

HK_STAGES = {
    "housekeeping_requested",
    "cleaning_in_progress",
    "cleaned_pending_check",
}

# Monday 2026-01-05 so day_of_week 0 = Monday aligns cleanly with day offsets.
START_DATE = pd.Timestamp("2026-01-05 00:00:00")


def _default_buffer_minutes(resource_kind: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(resource_kind)
    out = np.zeros(n, dtype=np.int64)
    specs = {
        "bed": (5, 20),
        "equipment": (10, 30),
        "room": (5, 15),
        "desk": (0, 10),
    }
    for kind, (low, high) in specs.items():
        mask = resource_kind == kind
        out[mask] = rng.integers(low, high + 1, size=int(mask.sum()))
    return out


def generate_synthetic_data(rows: int = 100_000, seed: int = SEED, days: int = 45) -> pd.DataFrame:
    if rows <= 0:
        raise ValueError("rows must be positive")
    if days < 7:
        raise ValueError("days should be at least 7 for weekly patterns")

    rng = np.random.default_rng(seed)
    n = rows

    # 1. Calendar timestamps across consecutive days.
    day_offsets = rng.integers(0, days, size=n)
    minute_of_day = rng.integers(0, 1440, size=n)
    second = rng.integers(0, 60, size=n)
    stage_start_time = (
        START_DATE
        + pd.to_timedelta(day_offsets, unit="D")
        + pd.to_timedelta(minute_of_day, unit="m")
        + pd.to_timedelta(second, unit="s")
    )

    # 2. Item types and stages (uniform-ish within item type so every stage is well represented).
    item_type = rng.choice(
        ITEM_TYPES,
        size=n,
        p=[ITEM_TYPE_PROBS[it] for it in ITEM_TYPES],
    ).astype(str)

    stage = np.empty(n, dtype=object)
    config_prior = np.empty(n, dtype=np.float64)
    for it in ITEM_TYPES:
        mask = item_type == it
        stages_for_type = list(STAGE_CONFIG[it].keys())
        chosen_stages = rng.choice(stages_for_type, size=int(mask.sum()))
        stage[mask] = chosen_stages
        config_prior[mask] = [STATIC_DURATION_CONFIG[(it, s)] for s in chosen_stages]

    # 3. Coherent department / role / resource profiles per stage.
    dept_code = np.empty(n, dtype=object)
    role_code = np.empty(n, dtype=object)
    resource_kind = np.empty(n, dtype=object)
    for st, profiles in STAGE_PROFILES.items():
        mask = stage == st
        idx = np.where(mask)[0]
        weights = np.array([p[3] for p in profiles], dtype=np.float64)
        weights /= weights.sum()
        chosen = rng.choice(len(profiles), size=len(idx), p=weights)
        for profile_idx in np.unique(chosen):
            sub_idx = idx[chosen == profile_idx]
            d, r, rk, _ = profiles[int(profile_idx)]
            dept_code[sub_idx] = d
            role_code[sub_idx] = r
            resource_kind[sub_idx] = rk

    # 4. Clock, cyclic, and shift features strictly at stage_start_time.
    hour_of_day = (minute_of_day // 60).astype(np.int64)
    hour_sin = np.sin(2.0 * np.pi * hour_of_day / 24.0)
    hour_cos = np.cos(2.0 * np.pi * hour_of_day / 24.0)
    start_dow = int(START_DATE.day_of_week)
    day_of_week = ((day_offsets + start_dow) % 7).astype(np.int64)
    is_weekend = (day_of_week >= 5).astype(np.int64)
    shift_info = shift_fields_from_minutes(minute_of_day + second / 60.0)
    shift_code = np.asarray(shift_info["shift_code"]).astype(str)
    minutes_since_shift_start = np.asarray(shift_info["minutes_since_shift_start"], dtype=np.float64)
    minutes_to_shift_end = np.asarray(shift_info["minutes_to_shift_end"], dtype=np.float64)
    is_shift_change_window = np.asarray(shift_info["is_shift_change_window"], dtype=np.int64)

    # 5. Point-in-time operational load / queue / maintenance / history features.
    tod_minutes = minute_of_day + second / 60.0
    is_daytime = ((tod_minutes >= 480.0) & (tod_minutes < 1140.0)).astype(np.float64)
    is_opd_window = ((tod_minutes >= 540.0) & (tod_minutes <= 690.0)).astype(np.float64)

    dept_active_maint_count = np.clip(
        rng.poisson(0.7, size=n) + (rng.random(n) < 0.25).astype(np.int64), 0, 12
    )
    dept_unavailable_res_count = np.clip(
        rng.poisson(0.7, size=n) + dept_active_maint_count // 2, 0, 15
    )
    dept_stage_queue_len = np.clip(
        rng.poisson(2.0 + 4.5 * is_opd_window + 1.5 * is_daytime), 0, 30
    ).astype(np.int64)
    dept_active_items_count = np.clip(
        rng.poisson(22.0 + 24.0 * is_daytime + 1.8 * dept_stage_queue_len), 5, 220
    ).astype(np.int64)
    dept_active_bookings_count = np.clip(
        rng.poisson(5.0 + 8.0 * is_daytime), 0, 35
    ).astype(np.int64)
    dept_open_escalations_now = np.clip(
        rng.poisson(0.5 + 0.15 * dept_stage_queue_len), 0, 25
    ).astype(np.int64)
    default_buffer_minutes = _default_buffer_minutes(resource_kind, rng)
    num_open_predecessors = rng.binomial(4, 0.25, size=n).astype(np.int64)
    num_dependents = np.clip(rng.poisson(1.2, size=n), 0, 12).astype(np.int64)
    prior_handover_count = np.clip(
        rng.poisson(0.7 + 0.7 * (shift_code == "S3"), size=n), 0, 10
    ).astype(np.int64)
    prior_blocked_attempts = np.clip(
        rng.poisson(0.4 + 0.06 * dept_stage_queue_len, size=n), 0, 10
    ).astype(np.int64)
    had_prior_rejection = (
        rng.random(n) < (0.07 + 0.04 * np.minimum(prior_blocked_attempts, 5))
    ).astype(np.int64)
    elapsed_since_created_min = np.round(
        rng.gamma(shape=2.0, scale=0.8 * config_prior) + 0.5 * config_prior, 3
    )

    # 6. Multiplicative operational duration model (Section 06 item 3).
    mult = np.ones(n, dtype=np.float64)

    # Morning OPD wave (09:00-11:30): x1.25 queue/appointment/sample.
    morning_mask = (
        (tod_minutes >= 540.0)
        & (tod_minutes <= 690.0)
        & np.isin(item_type, ["queue_token", "appointment", "sample"])
    )
    mult[morning_mask] *= 1.25

    # Discharge cluster (10:30-13:00): x1.30 bed_unit / housekeeping.
    discharge_mask = ((tod_minutes >= 630.0) & (tod_minutes <= 780.0)) & (
        (item_type == "bed_unit") | np.isin(stage, list(HK_STAGES))
    )
    mult[discharge_mask] *= 1.30

    # Shift-change freeze (14:45-15:15, 22:45-23:15, 06:45-07:15): x1.45.
    mult[is_shift_change_window == 1] *= 1.45

    # Night shift S3 (23:00-07:00): x1.20 fewer staff on handoffs / housekeeping.
    night_mask = (shift_code == "S3") & (
        (item_type == "handoff") | (dept_code == "HK") | np.isin(stage, list(HK_STAGES))
    )
    mult[night_mask] *= 1.20

    # Weekend: x1.15 maintenance / handoffs.
    weekend_mask = (is_weekend == 1) & ((item_type == "handoff") | (stage == "under_maintenance"))
    mult[weekend_mask] *= 1.15

    # Queue congestion: +4% to +8% per waiting item in same (dept, stage) (per-stage rate in [0.04, 0.08]).
    stage_queue_rates = {
        st: float(rng.uniform(0.04, 0.08)) for st in ALL_STAGES
    }
    queue_rate_vec = np.array([stage_queue_rates[s] for s in stage], dtype=np.float64)
    mult *= 1.0 + queue_rate_vec * np.minimum(dept_stage_queue_len, 20)

    # Unavailable equipment / maintenance down: +15% to +35%.
    down_mask = (dept_unavailable_res_count >= 2) | (dept_active_maint_count >= 1)
    down_boost = np.clip(
        0.06 * dept_unavailable_res_count + 0.07 * dept_active_maint_count, 0.15, 0.35
    )
    mult[down_mask] *= 1.0 + down_boost[down_mask]

    # Prior rejection / blocked attempt: +20% to +45% rework delay.
    rework_mask = (had_prior_rejection == 1) | (prior_blocked_attempts >= 1)
    rework_boost = np.clip(
        0.15 * had_prior_rejection + 0.08 * np.minimum(prior_blocked_attempts, 4), 0.20, 0.45
    )
    mult[rework_mask] *= 1.0 + rework_boost[rework_mask]

    # Additional modest structural load effects from listed point-in-time features.
    mult *= 1.0 + 0.04 * np.minimum(num_open_predecessors, 5)
    mult *= 1.0 + 0.04 * np.minimum(prior_handover_count, 6)
    mult *= 1.0 + 0.02 * np.minimum(dept_open_escalations_now, 8)

    # Department heterogeneity (exact factors from Section 06).
    dept_mult_vec = np.array([DEPT_MULTIPLIERS[d] for d in dept_code], dtype=np.float64)
    mult *= dept_mult_vec

    # Rare long-tail operational delay: 5% probability of x1.8 to x3.2 spike.
    spike_mask = rng.random(n) < 0.05
    spike_mult = np.where(spike_mask, rng.uniform(1.8, 3.2, size=n), 1.0)

    # Random multiplicative noise LogNormal(mu=0, sigma=0.22).
    noise = rng.lognormal(mean=0.0, sigma=0.22, size=n)

    raw_duration = config_prior * mult * spike_mult * noise + 0.25 * default_buffer_minutes
    duration = np.round(np.clip(raw_duration, 0.25, 480.0), 3)

    df = pd.DataFrame(
        {
            "item_type": item_type,
            "stage": stage.astype(str),
            "dept_code": dept_code.astype(str),
            "role_code": role_code.astype(str),
            "resource_kind": resource_kind.astype(str),
            "hour_of_day": hour_of_day,
            "hour_sin": np.round(hour_sin, 6),
            "hour_cos": np.round(hour_cos, 6),
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "shift_code": shift_code,
            "minutes_since_shift_start": minutes_since_shift_start,
            "minutes_to_shift_end": minutes_to_shift_end,
            "is_shift_change_window": is_shift_change_window,
            "dept_active_items_count": dept_active_items_count,
            "dept_stage_queue_len": dept_stage_queue_len,
            "dept_unavailable_res_count": dept_unavailable_res_count,
            "dept_active_bookings_count": dept_active_bookings_count,
            "dept_active_maint_count": dept_active_maint_count,
            "dept_open_escalations_now": dept_open_escalations_now,
            "default_buffer_minutes": default_buffer_minutes,
            "num_open_predecessors": num_open_predecessors,
            "num_dependents": num_dependents,
            "prior_handover_count": prior_handover_count,
            "had_prior_rejection": had_prior_rejection,
            "prior_blocked_attempts": prior_blocked_attempts,
            "elapsed_since_created_min": elapsed_since_created_min,
            "config_prior_duration_min": config_prior,
            TARGET_COLUMN: duration,
            STAGE_START_COL: stage_start_time,
        }
    )
    # Exact Section 04 feature order first, then target, then temporal split timestamp.
    df = df[FEATURE_COLUMNS + [TARGET_COLUMN, STAGE_START_COL]]
    df = df.sort_values(STAGE_START_COL, kind="mergesort").reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic stage-duration dataset.")
    parser.add_argument("--rows", type=int, default=100_000, help="Number of stage-transition rows.")
    parser.add_argument("--seed", type=int, default=SEED, help="Reproducible RNG seed.")
    parser.add_argument("--days", type=int, default=45, help="Number of consecutive calendar days.")
    parser.add_argument("--min-stage-rows", type=int, default=None, help="Minimum rows per stage assertion.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_DIR, help="Output data directory.")
    parser.add_argument("--check-only", action="store_true", help="Only validate an existing parquet file.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = args.output_dir / "synthetic_stage_events.parquet"
    csv_path = args.output_dir / "sample_500_rows.csv"
    summary_path = args.output_dir / "generation_summary.json"

    if args.check_only:
        if not parquet_path.exists():
            raise FileNotFoundError(f"Parquet dataset not found: {parquet_path}")
        df = pd.read_parquet(parquet_path)
        min_stage = args.min_stage_rows if args.min_stage_rows is not None else min(2000, max(1, len(df) // 50))
        report = validate_dataset_safety(df, min_stage_rows=min_stage)
        print(json.dumps(report, indent=2))
        print(STATUS_LABEL)
        return

    t0 = time.perf_counter()
    df = generate_synthetic_data(rows=args.rows, seed=args.seed, days=args.days)
    min_stage = args.min_stage_rows if args.min_stage_rows is not None else min(2000, max(1, args.rows // 50))
    report = validate_dataset_safety(df, min_stage_rows=min_stage)

    df.to_parquet(parquet_path, index=False, engine="pyarrow", compression="snappy")
    sample_n = min(500, len(df))
    sample = df.sample(n=sample_n, random_state=args.seed).sort_values(STAGE_START_COL).reset_index(drop=True)
    sample.to_csv(csv_path, index=False)

    item_counts = {str(k): int(v) for k, v in df["item_type"].value_counts().sort_index().items()}
    summary = {
        "dataset_type": "synthetic_smoke_test_only",
        "banner": "Synthetic Pipeline Smoke Test",
        "status_label": STATUS_LABEL,
        "seed": args.seed,
        "days": args.days,
        "rows": int(len(df)),
        "start_time": str(df[STAGE_START_COL].min()),
        "end_time": str(df[STAGE_START_COL].max()),
        "target_min_minutes": float(df[TARGET_COLUMN].min()),
        "target_median_minutes": float(df[TARGET_COLUMN].median()),
        "target_mean_minutes": float(df[TARGET_COLUMN].mean()),
        "target_max_minutes": float(df[TARGET_COLUMN].max()),
        "item_type_counts": item_counts,
        "generation_seconds": round(time.perf_counter() - t0, 3),
        "safety_check": report,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote {len(df):,} rows to {parquet_path}")
    print(f"Wrote {sample_n} sample rows to {csv_path}")
    print("\nItem type counts:")
    for k, v in item_counts.items():
        print(f"  {k:15s}: {v:,}")
    print("\nStage counts per item_type (every stage >= minimum):")
    group_counts = df.groupby(["item_type", "stage"], observed=True).size()
    for it in sorted(item_counts):
        pairs = [(str(st), int(cnt)) for (i_t, st), cnt in group_counts.items() if i_t == it]
        pairs.sort(key=lambda p: p[0])
        rendered = ", ".join(f"{st}={cnt:,}" for st, cnt in pairs)
        print(f"  {it:12s}: {rendered}")
    print(f"\nEvery stage >= {min_stage} rows: min stage count = {report['min_stage_count']:,} (across {len(report['stage_counts'])} stages)")
    print("PII / banned-word / target / column safety checks: PASSED")
    print(f"Target minutes: min={summary['target_min_minutes']:.2f}, median={summary['target_median_minutes']:.2f}, mean={summary['target_mean_minutes']:.2f}, max={summary['target_max_minutes']:.2f}")
    print(f"\n{STATUS_LABEL}")


if __name__ == "__main__":
    main()
