-- real_log_feature_extraction.sql
-- Reference PostgreSQL 16 query for future REAL hospital logs (after 3-6 months of accumulation).
-- Status: REFERENCE SQL ONLY — not executed here (this repository has no live PostgreSQL instance).
-- Pipeline label: PIPELINE TEST ONLY (SYNTHETIC SMOKE TEST) — NOT FOR LIVE ACCURACY CLAIMS.
--
-- Output columns (in exact order):
--   first 28 columns = Section 04 feature list (item_type ... config_prior_duration_min)
--   then             = actual_stage_duration_min (target y), stage_start_time (metadata for time split)
--
-- Point-in-time anti-leakage design:
--   * Stage is taken from the entry history row (h.to_status), NEVER tracked_items.current_status
--     (current_status is a snapshot that reflects later workflow progress).
--   * Role is taken from the entry event's actor / actor_role_snapshot, NOT current_owner_id.
--   * All history, handover, booking, and queue subqueries are restricted to < stage_start_time
--     (or overlapping stage_start_time with created_at <= stage_start_time).
--   * Target y uses accepted events only, excluding events targeted by a later 'reversed' row.
--   * Exit timestamp (next_occurred_at) is used ONLY to compute target y, never as a feature.
--   * Where a table stores only a mutable snapshot (resources.availability_state, tracked_items.is_terminal),
--     conservative guards/proxies and explicit comments are given; validate against real audit coverage.
--
-- Adjust AT TIME ZONE 'UTC' below to the hospital's local timezone (e.g. 'Asia/Kolkata').

WITH reversed_event_ids AS (
    SELECT DISTINCT reversal_of_event_id AS event_id
    FROM item_history_log
    WHERE validation_result = 'reversed'
      AND reversal_of_event_id IS NOT NULL
),
valid_events AS (
    SELECT
        h.event_id,
        h.item_id,
        h.occurred_at,
        h.from_status,
        h.to_status,
        h.actor_id,
        h.actor_role_snapshot,
        LEAD(h.occurred_at) OVER (
            PARTITION BY h.item_id ORDER BY h.occurred_at, h.event_id
        ) AS next_occurred_at
    FROM item_history_log h
    WHERE h.validation_result = 'accepted'
      AND NOT EXISTS (
          SELECT 1 FROM reversed_event_ids r WHERE r.event_id = h.event_id
      )
),
completed_visits AS (
    SELECT
        ti.item_id,
        ti.item_type,
        ti.department_id,
        ti.created_at AS item_created_at,
        v.to_status AS stage,
        v.occurred_at AS enter_ts,
        v.next_occurred_at AS exit_ts,
        v.actor_id AS entry_actor_id,
        v.actor_role_snapshot AS entry_role_snapshot,
        EXTRACT(EPOCH FROM (v.next_occurred_at - v.occurred_at)) / 60.0 AS actual_stage_duration_min
    FROM valid_events v
    JOIN tracked_items ti ON ti.item_id = v.item_id
    WHERE v.next_occurred_at IS NOT NULL
      AND v.next_occurred_at > v.occurred_at
      -- Flag out corrupted intervals (<0.25 min or >480 min); keep valid slow operational tails.
      AND (v.next_occurred_at - v.occurred_at) >= INTERVAL '0.25 minutes'
      AND (v.next_occurred_at - v.occurred_at) <= INTERVAL '480 minutes'
),
terminal_stages AS (
    -- Reference terminal statuses; align with your workflow_transitions / item_type config if customized.
    SELECT DISTINCT item_type, unnest(ARRAY['ready_for_admission', 'completed', 'closed', 'delivered', 'reported', 'cancelled']) AS stage
    FROM tracked_items
),
raw_features AS (
    SELECT
        cv.item_type,
        cv.stage,
        d.dept_code,
        COALESCE(r.role_code, cv.entry_role_snapshot) AS role_code,
        COALESCE(res.resource_kind, 'none') AS resource_kind,

        EXTRACT(HOUR FROM clk.local_ts)::int AS hour_of_day,
        SIN(2.0 * pi() * EXTRACT(HOUR FROM clk.local_ts) / 24.0)::float8 AS hour_sin,
        COS(2.0 * pi() * EXTRACT(HOUR FROM clk.local_ts) / 24.0)::float8 AS hour_cos,
        (EXTRACT(ISODOW FROM clk.local_ts)::int - 1) AS day_of_week,
        CASE WHEN EXTRACT(ISODOW FROM clk.local_ts) >= 6 THEN 1 ELSE 0 END AS is_weekend,

        COALESCE(sh.shift_code, 'S1') AS shift_code,
        COALESCE(EXTRACT(EPOCH FROM (cv.enter_ts - sh.start_at)) / 60.0, 0.0)::float8 AS minutes_since_shift_start,
        COALESCE(EXTRACT(EPOCH FROM (sh.end_at - cv.enter_ts)) / 60.0, 480.0)::float8 AS minutes_to_shift_end,
        CASE
            WHEN COALESCE(EXTRACT(EPOCH FROM (cv.enter_ts - sh.start_at)) / 60.0, 0.0) <= 15.0
              OR COALESCE(EXTRACT(EPOCH FROM (sh.end_at - cv.enter_ts)) / 60.0, 480.0) <= 15.0
            THEN 1 ELSE 0
        END AS is_shift_change_window,

        -- Open items in same dept that existed at enter_ts and were not yet terminal before enter_ts.
        (
            SELECT COUNT(*)::int
            FROM tracked_items ti_open
            WHERE ti_open.department_id = cv.department_id
              AND ti_open.created_at < cv.enter_ts
              AND NOT EXISTS (
                  SELECT 1
                  FROM item_history_log hd
                  WHERE hd.item_id = ti_open.item_id
                    AND hd.occurred_at < cv.enter_ts
                    AND hd.validation_result = 'accepted'
                    AND hd.to_status IN (
                        SELECT ts.stage FROM terminal_stages ts WHERE ts.item_type = ti_open.item_type
                    )
              )
        ) AS dept_active_items_count,

        -- Items whose latest accepted transition strictly before enter_ts placed them in same (dept, stage).
        (
            SELECT COUNT(*)::int
            FROM (
                SELECT DISTINCT ON (h2.item_id) h2.item_id, h2.to_status
                FROM item_history_log h2
                JOIN tracked_items ti2 ON ti2.item_id = h2.item_id
                WHERE ti2.department_id = cv.department_id
                  AND h2.occurred_at < cv.enter_ts
                  AND h2.validation_result = 'accepted'
                  AND NOT EXISTS (
                      SELECT 1 FROM reversed_event_ids r2 WHERE r2.event_id = h2.event_id
                  )
                ORDER BY h2.item_id, h2.occurred_at DESC, h2.event_id DESC
            ) latest_prior
            WHERE latest_prior.to_status = cv.stage
        ) AS dept_stage_queue_len,

        -- Snapshot caveat: availability_state must have been last updated at or before enter_ts.
        (
            SELECT COUNT(*)::int
            FROM resources ru
            WHERE ru.home_department_id = cv.department_id
              AND ru.availability_state IN ('unavailable', 'under_maintenance')
              AND ru.updated_at <= cv.enter_ts
        ) AS dept_unavailable_res_count,

        -- Confirmed bookings created at or before enter_ts and overlapping enter_ts (with buffer).
        (
            SELECT COUNT(*)::int
            FROM resource_reservations rr
            WHERE rr.requested_by_dept_id = cv.department_id
              AND rr.reservation_kind = 'booking'
              AND rr.status = 'confirmed'
              AND rr.created_at <= cv.enter_ts
              AND rr.slot_start <= cv.enter_ts
              AND rr.effective_end >= cv.enter_ts
        ) AS dept_active_bookings_count,

        (
            SELECT COUNT(*)::int
            FROM resource_reservations rm
            WHERE rm.requested_by_dept_id = cv.department_id
              AND rm.reservation_kind = 'maintenance'
              AND rm.status = 'confirmed'
              AND rm.created_at <= cv.enter_ts
              AND rm.slot_start <= cv.enter_ts
              AND rm.effective_end >= cv.enter_ts
        ) AS dept_active_maint_count,

        -- Windowed point-in-time proxy (prior 120 min escalations) so current is_read snapshot never leaks.
        (
            SELECT COUNT(*)::int
            FROM notifications n
            JOIN tracked_items ti_n ON ti_n.item_id = n.item_id
            WHERE ti_n.department_id = cv.department_id
              AND n.message_type IN ('escalation_l1', 'escalation_l2')
              AND n.created_at < cv.enter_ts
              AND n.created_at >= cv.enter_ts - INTERVAL '120 minutes'
        ) AS dept_open_escalations_now,

        COALESCE(res.default_buffer_minutes, 0) AS default_buffer_minutes,

        -- Mandatory predecessors not completed before enter_ts.
        (
            SELECT COUNT(*)::int
            FROM item_dependencies dep
            WHERE dep.successor_id = cv.item_id
              AND dep.is_mandatory = TRUE
              AND dep.created_at <= cv.enter_ts
              AND NOT EXISTS (
                  SELECT 1
                  FROM item_history_log hp
                  WHERE hp.item_id = dep.predecessor_id
                    AND hp.occurred_at < cv.enter_ts
                    AND hp.validation_result = 'accepted'
                    AND hp.to_status IN (
                        SELECT ts.stage FROM terminal_stages ts WHERE ts.item_type = cv.item_type
                    )
              )
        ) AS num_open_predecessors,

        (
            SELECT COUNT(*)::int
            FROM item_dependencies dep_out
            WHERE dep_out.predecessor_id = cv.item_id
              AND dep_out.created_at <= cv.enter_ts
        ) AS num_dependents,

        -- Prior handovers strictly before enter_ts (never current-stage handover outcomes).
        (
            SELECT COUNT(DISTINCT hho.handover_id)::int
            FROM shift_handovers hho
            JOIN shift_handover_items shi ON shi.handover_id = hho.handover_id
            WHERE shi.item_id = cv.item_id
              AND hho.created_at < cv.enter_ts
        ) AS prior_handover_count,

        (
            SELECT CASE WHEN EXISTS (
                SELECT 1
                FROM shift_handovers hhr
                JOIN shift_handover_items shir ON shir.handover_id = hhr.handover_id
                WHERE shir.item_id = cv.item_id
                  AND shir.item_ack_state = 'rejected'
                  AND hhr.created_at < cv.enter_ts
            ) THEN 1 ELSE 0 END
        ) AS had_prior_rejection,

        (
            SELECT COUNT(*)::int
            FROM item_history_log hb
            WHERE hb.item_id = cv.item_id
              AND hb.validation_result = 'blocked'
              AND hb.occurred_at < cv.enter_ts
        ) AS prior_blocked_attempts,

        (EXTRACT(EPOCH FROM (cv.enter_ts - cv.item_created_at)) / 60.0)::float8 AS elapsed_since_created_min,
        COALESCE(tdc.expected_duration_min, 10.0)::float8 AS config_prior_duration_min,

        cv.actual_stage_duration_min,
        cv.enter_ts AS stage_start_time
    FROM completed_visits cv
    LEFT JOIN departments d ON d.department_id = cv.department_id
    LEFT JOIN actors a ON a.actor_id = cv.entry_actor_id
    LEFT JOIN roles r ON r.role_id = a.role_id
    LEFT JOIN resources res ON res.item_id = cv.item_id
    LEFT JOIN task_duration_configs tdc
      ON tdc.item_type = cv.item_type
     AND tdc.stage = cv.stage
     AND tdc.updated_at <= cv.enter_ts
    CROSS JOIN LATERAL (
        SELECT (cv.enter_ts AT TIME ZONE 'UTC') AS local_ts
    ) clk
    LEFT JOIN LATERAL (
        SELECT s.shift_code, s.start_at, s.end_at
        FROM shifts s
        WHERE (s.department_id = cv.department_id OR s.department_id IS NULL)
          AND cv.enter_ts >= s.start_at
          AND cv.enter_ts < s.end_at
        ORDER BY (s.department_id IS NULL), s.start_at DESC
        LIMIT 1
    ) sh ON TRUE
)
SELECT *
FROM raw_features
WHERE role_code IS NOT NULL
  AND dept_code IS NOT NULL
ORDER BY stage_start_time;
