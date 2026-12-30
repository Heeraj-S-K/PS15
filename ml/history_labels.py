"""Derive stage-duration targets from item_history_log-style audit rows.

Implements Section 02 / Section 05 rules:
  - Keep validation_result == 'accepted' only.
  - Exclude accepted events targeted by a later validation_result == 'reversed' row
    via reversal_of_event_id.
  - Sort surviving events per item_id by occurred_at.
  - For consecutive valid events: enter_stage_ts = row[i].occurred_at,
    exit_stage_ts = row[i+1].occurred_at, stage = row[i].to_status,
    actual_stage_duration_min = (exit_stage_ts - enter_stage_ts) in minutes.
  - Flag values outside [0.25, 480] minutes in is_outlier instead of silently dropping tails.
"""

from __future__ import annotations

import pandas as pd

from feature_spec import TARGET_COLUMN

REQUIRED_HISTORY_COLUMNS = {
    "event_id",
    "item_id",
    "occurred_at",
    "to_status",
    "validation_result",
    "reversal_of_event_id",
}


def compute_stage_durations_from_history(events: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_HISTORY_COLUMNS - set(events.columns)
    if missing:
        raise ValueError(f"item_history_log extract missing required columns: {sorted(missing)}")

    out_cols = [
        "item_id",
        "stage",
        "enter_stage_ts",
        "exit_stage_ts",
        TARGET_COLUMN,
        "is_outlier",
    ]
    if events.empty:
        return pd.DataFrame(columns=out_cols)

    df = events.copy()
    df["occurred_at"] = pd.to_datetime(df["occurred_at"], utc=True)

    # Exclude events targeted by a strictly LATER validation_result == 'reversed' row.
    by_event = df.set_index(df["event_id"].astype(str))
    later_reversals: set[str] = set()
    rev_rows = df[df["validation_result"] == "reversed"]
    for rev in rev_rows.itertuples(index=False):
        if rev.reversal_of_event_id is None or pd.isna(rev.reversal_of_event_id):
            continue
        target_id = str(rev.reversal_of_event_id)
        if target_id in by_event.index:
            target_ts = pd.Timestamp(by_event.loc[target_id, "occurred_at"])
            if pd.Timestamp(rev.occurred_at) > target_ts:
                later_reversals.add(target_id)
    excluded_ids = later_reversals

    accepted = df[
        (df["validation_result"] == "accepted")
        & (~df["event_id"].astype(str).isin(excluded_ids))
    ].copy()

    accepted = accepted.sort_values(["item_id", "occurred_at", "event_id"], kind="mergesort")
    records: list[dict] = []
    for item_id, group in accepted.groupby("item_id", sort=False):
        rows = group.to_dict(orient="records")
        for i in range(len(rows) - 1):
            enter_row = rows[i]
            exit_row = rows[i + 1]
            enter_ts = enter_row["occurred_at"]
            exit_ts = exit_row["occurred_at"]
            duration_min = (exit_ts - enter_ts).total_seconds() / 60.0
            records.append(
                {
                    "item_id": item_id,
                    "stage": enter_row["to_status"],
                    "enter_stage_ts": enter_ts,
                    "exit_stage_ts": exit_ts,
                    TARGET_COLUMN: duration_min,
                    "is_outlier": bool(duration_min < 0.25 or duration_min > 480.0),
                }
            )

    return pd.DataFrame.from_records(records, columns=out_cols)
