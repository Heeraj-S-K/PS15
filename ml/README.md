# Offline Non-Clinical Duration Estimator — Synthetic Pipeline Smoke Test

> **PIPELINE TEST ONLY (SYNTHETIC SMOKE TEST) — NOT USED FOR LIVE ACCURACY CLAIMS OR CLINICAL DECISIONS.**
>
> Every plot, JSON report, and result below is labeled **Synthetic Pipeline Smoke Test**. All numbers come from synthetic rows generated in code (`seed=42`), not from a real hospital. Nothing here may be cited as real-world hospital accuracy.

## 1. Purpose & Non-Negotiable Boundaries

This folder is the standalone offline ML module described in `ML-details.txt`. It proves one engineering point for TechSprint #15:

- The live platform computes durations with **transparent, deterministic math** from `task_duration_configs` (`expected_duration_min`).
- Separately, this offline pipeline proves that point-in-time operational features (matching the 16-table schema, especially `item_history_log`) can train and serve a non-clinical stage-duration plug-in (minutes only, plus P10/P50/P90 uncertainty) once a hospital accumulates 3–6 months of real logs.

Strict boundaries:
- Predicts **non-clinical operational stage duration in minutes only** (bed cleaning, sample logistics, queue tokens, equipment buffers, handoffs, appointment gaps).
- Never predicts any clinical outcome, clinical state, urgency, or patient attribute. Zero PII columns exist anywhere in the dataset.
- Completely decoupled: the live FastAPI/React app runs identically even if `ml/` is deleted.
- Everything lives under `ml/`. No root files or documents outside `ml/` are modified.

### Exact 2-sentence answer if a judge asks about ML

> "Our live platform intentionally uses transparent math on explicit synthetic durations rather than claiming unvalidated ML accuracy. Separately, we built an offline XGBoost pipeline smoke test against the exact same 16-table schema to prove that real `item_history_log` timestamps can plug in as a non-clinical duration estimator once a hospital collects real historical data."

---

## 2. Folder Layout

```text
ml/
├── requirements-ml.txt                  # Exact 10 packages from ML-details.txt Section 07
├── feature_spec.py                      # 28 features, domains, static config, encoder, time split, safety checks
├── history_labels.py                    # Target y from item_history_log (accepted, non-reversed consecutive events)
├── generate_synthetic_data.py           # 100k realistic rows + zero-PII / banned-word / NaN checker
├── train.py                             # Train/Val chronological training on RTX 3050 CUDA (CPU fallback)
├── evaluate.py                          # Held-out Test metrics (touched once), ablation, latency, SHAP
├── predict_smoke_test.py                # Exact 14-key Section 05 JSON contract + 5 smoke-test checks
├── duration_provider.py                 # DURATION_SOURCE env-flag wrapper (default "static")
├── run_all.py                           # One-command generate -> train -> evaluate -> smoke test
├── tests/
│   └── test_pipeline.py                 # 16 stdlib unittest tests (no extra test framework needed)
├── sql/
│   └── real_log_feature_extraction.sql  # Reference PostgreSQL point-in-time query for future REAL logs (not run here)
├── data/
│   ├── synthetic_stage_events.parquet   # 100,000 rows (gitignored)
│   ├── sample_500_rows.csv              # 500-row CSV for Excel inspection
│   └── generation_summary.json          # Seed, counts per item_type/stage, safety-check report
└── artifacts/
    ├── xgb_p10.json                     # Native XGBoost JSON booster (P10 quantile, CPU-portable)
    ├── xgb_p50.json                     # Native XGBoost JSON booster (primary point estimate)
    ├── xgb_p90.json                     # Native XGBoost JSON booster (P90 quantile)
    ├── xgb_p50_ablation_with_config_prior.json
    ├── xgb_p50_ablation_without_config_prior.json
    ├── lgbm_p50.joblib                  # LightGBM CPU baseline
    ├── ridge_baseline.joblib            # Ridge linear baseline
    ├── feature_schema.json              # Encoder vocab/medians, feature order, split bounds, model metadata
    ├── metrics.json                     # All required metrics + "dataset_type": "synthetic_smoke_test_only"
    ├── shap_summary.png                 # Labeled SHAP bar + beeswarm figure (500 Test rows)
    └── shap_top_drivers.json            # Top-3 source & encoded drivers + demo-row drivers
```

`ml/.gitignore` excludes `.venv/`, Python caches, and `data/*.parquet`. `metrics.json`, `feature_schema.json`, and `shap_summary.png` are intentionally **not** ignored so they can be committed as specified in Section 10. Nothing is committed automatically by the scripts.

---

## 3. Setup (Python 3.11 or 3.12 Recommended)

All packages have pre-built wheels for Windows and Linux on Python 3.11/3.12. Use a clean virtual environment inside `ml/.venv`. Run XGBoost on CUDA (`device="cuda"`) and LightGBM on CPU.

### Linux (with `uv` or standard `venv`)

From the repository root:

```bash
# Option A: uv (fast)
uv venv --python 3.12 ml/.venv
uv pip install --python ml/.venv/bin/python -r ml/requirements-ml.txt

# Option B: standard venv + pip
python3.12 -m venv ml/.venv
ml/.venv/bin/python -m pip install --upgrade pip
ml/.venv/bin/pip install -r ml/requirements-ml.txt
```

### Windows (PowerShell, plain local install — no Docker)

```powershell
py -3.12 -m venv ml\.venv
ml\.venv\Scripts\python.exe -m pip install --upgrade pip
ml\.venv\Scripts\python.exe -m pip install -r ml\requirements-ml.txt
```

### Verify GPU visibility (optional — CPU fallback is automatic)

```bash
nvidia-smi
ml/.venv/bin/python -c "import xgboost as xgb; print(xgb.__version__)"
```

`train.py` runs a tiny CUDA probe fit before training. If CUDA is unavailable (or `--no-gpu` is passed), it trains on CPU automatically and records `"model_name": "xgboost_hist_cpu"` in `feature_schema.json` and inference outputs. On this RTX 3050 Laptop GPU machine, full training took ~15 seconds.

**Portability of saved models:** XGBoost models are exported as native `.json` boosters sliced to `best_iteration + 1` and loaded on CPU via `xgb.Booster` + `inplace_predict`. Artifacts trained with `device="cuda"` therefore load and run identically on a CPU-only Windows laptop with no GPU warnings.

---

## 4. Running the Pipeline

All commands below assume the repository root as working directory (paths inside scripts also resolve relative to `ml/`). On Windows PowerShell, replace `ml/.venv/bin/python` with `ml\.venv\Scripts\python.exe`.

### One-command full pipeline

```bash
ml/.venv/bin/python ml/run_all.py
```

### Step-by-step

```bash
# Step 1 — Generate 100,000 synthetic rows (prints per-item_type and per-stage counts, runs safety checker)
ml/.venv/bin/python ml/generate_synthetic_data.py --rows 100000 --seed 42

# Re-run ONLY the safety checker on existing parquet (or CSV):
ml/.venv/bin/python ml/generate_synthetic_data.py --check-only

# Quick 10k-row debugging run (smaller models, fast iteration)
ml/.venv/bin/python ml/train.py --rows 10000
ml/.venv/bin/python ml/evaluate.py   # Note: evaluate expects matching split rows from full data unless retrained

# Full training on RTX 3050 CUDA (~15 s)
ml/.venv/bin/python ml/train.py

# Force CPU training (if no NVIDIA GPU is present)
ml/.venv/bin/python ml/train.py --no-gpu

# Step 4 — Held-out Test metrics, ablation, latency, SHAP, embedded contract smoke checks
ml/.venv/bin/python ml/evaluate.py

# Step 5 — Run the 5 Section 09 smoke-test checks and print the exact JSON contracts
ml/.venv/bin/python ml/predict_smoke_test.py

# Predict on your own JSON payload (full JSON string >255 chars supported, or path to a .json file).
# Note: predict_duration expects a full feature vector — omitted numeric keys count as missing inputs
# and >=3 missing numerics trigger safe fallback by design. Prefer make_smoke_input(...) in Python
# (see below) which fills all defaults automatically, or dump make_smoke_input() to a .json file:
ml/.venv/bin/python -c "import sys,json; sys.path.insert(0,'ml'); from predict_smoke_test import make_smoke_input; json.dump(make_smoke_input(item_type='bed_unit',stage='cleaning_in_progress',dept_code='W2',hour_of_day=10), open('my_input.json','w'), indent=2)"
ml/.venv/bin/python ml/predict_smoke_test.py --input-json my_input.json

# Unit tests (16 tests: generator safety, PII/ban rejection, label reversal logic, split, encoder, CLI contract, fallbacks)
ml/.venv/bin/python -m unittest discover -s ml/tests -v
```

### Calling from Python

```python
import sys
sys.path.insert(0, "ml")  # or "ml" absolute path

from predict_smoke_test import make_smoke_input, predict_duration

payload = make_smoke_input(
    item_type="bed_unit",
    stage="cleaning_in_progress",
    dept_code="W2",
    hour_of_day=10,          # hour_sin, hour_cos and shift fields auto-sync
)
result = predict_duration(payload)
```

`make_smoke_input(**overrides)` fills realistic defaults, syncs clock-derived fields (`hour_sin`, `hour_cos`, `shift_code`, shift minutes) when `hour_of_day` is overridden, and defaults `config_prior_duration_min` from `task_duration_configs`. It is the recommended way to try custom inputs because `predict_duration` enforces a strict NaN-burst guard: any numeric feature whose value is missing/`None`/`NaN` counts toward the burst threshold (**>= 3 missing numerics triggers fallback with `fallback_used: true`**), while **1–2** missing numerics are median-imputed from train medians. All 6 categorical features must be present and in-vocabulary or fallback fires immediately.

---

## 5. Features, Target, and Anti-Leakage Design

### Features (Section 04)

Section 04 has 27 numbered rows; item 7 defines two columns (`hour_sin` and `hour_cos`), so the exact feature matrix is **28 columns** (**27** when `config_prior_duration_min` is ablated):
- **6 categorical**: `item_type`, `stage`, `dept_code`, `role_code`, `resource_kind`, `shift_code` — deterministic one-hot encoded via `FeatureEncoder` fit on Train only. The encoder serializes to pure JSON inside `feature_schema.json` (`categories` per feature + train `medians` per numeric feature), so inference never unpickles custom classes and never sees test categories at fit time.
- **22 numeric**: clock/cyclic time (`hour_of_day`, `hour_sin`, `hour_cos`, `day_of_week`, `is_weekend`, `shift_code` timing features), point-in-time department load counts, resource buffer, predecessor/dependent counts, prior handover/rejection/blocked counts strictly before `stage_start_time`, `elapsed_since_created_min`, and `config_prior_duration_min`.
- Dataset columns: the 28 features (in exact Section 04 order) + `actual_stage_duration_min` (target `y`) + `stage_start_time` (metadata used only for sorting/splitting, never fed to a model) = 30 columns.

### Forbidden features (never in dataset or model)

- Any ID or hash (`item_id`, `actor_id`, `event_id`, `handover_id`, `outbox_id`, `opaque_id`, etc.).
- Future timestamps or anything derived from stage exit (`exit_ts`, stage end time, future `updated_at`).
- Exit-event validation fields or `reversal_of_event_id`.
- Current-stage ack/reject outcomes (`acked_at`, reject reason of the in-progress stage).
- Notifications or handovers created after `stage_start_time` (only prior counts strictly before `stage_start_time` are used).
- Audit/outbox relay columns, PII, or any clinical field.

`evaluate.py` asserts `set(schema["model_features"]) & FORBIDDEN_FEATURE_NAMES == set()`, and unit tests verify this.

### Target `y` and outliers

- `actual_stage_duration_min = (exit_stage_ts - enter_stage_ts)` in minutes from **consecutive accepted events not targeted by a later `reversed` row** in `item_history_log` for the same item (`history_labels.py:compute_stage_durations_from_history`).
- Corrupted intervals outside `[0.25, 480]` minutes are **flagged (`is_outlier=True`) separately** by `history_labels.py` — never silently dropping realistic slow tails. The synthetic generator draws right-skewed log-normal durations with multiplicative operational effects, rare long-tail spikes (5% chance of x1.8–x3.2), and department heterogeneity, then validates `0 < y <= 480` with zero NaN.
- `ml/sql/real_log_feature_extraction.sql` is a **reference-only PostgreSQL 16 query** for future real logs (point-in-time `< enter_ts` filters, entry-row `to_status` rather than current snapshot status, `LEAD` exit timestamp used only for target `y`). It was **not executed here** because this repo contains no live PostgreSQL instance — audit and validate against the real schema before running it on production data.

---

## 6. Split, Models, and Validation Selection

### Chronological 70/15/15 split (never shuffled)

Sorted strictly by `stage_start_time` (45 simulated days, 2026-01-05 to 2026-02-18):
- **Train (70,000 rows, oldest 70%)**: `2026-01-05 00:01:11` to `2026-02-05 11:46:42` — fit encoders, medians, and trees here.
- **Val (15,000 rows, middle 15%)**: `2026-02-05 11:46:47` to `2026-02-12 04:56:51` — early stopping (`early_stopping_rounds=50`) and P50 method/feature-set selection only.
- **Test (15,000 rows, newest 15%)**: `2026-02-12 04:57:05` to `2026-02-18 23:59:37` — never touched in `train.py`; evaluated **once** in `evaluate.py`. `evaluate.py` recomputes the split and asserts boundaries match `feature_schema.json`.

### Models trained

| Role | Model & parameters | Target transform |
|---|---|---|
| Baseline 0 | Static lookup (`task_duration_configs.expected_duration_min`) | None |
| Baseline 1 | LightGBM CPU (`lgbm_p50.joblib`), early stopping 50 on Val | `log1p(y)`, inverted via `expm1` |
| Baseline 2 | Ridge regression (`alpha=10.0`), standardized numeric + one-hot categorical | Raw `y` |
| Primary P50 | XGBoost `tree_method="hist"`, `device="cuda"` (fallback `cpu`), `n_estimators=1200`, `lr=0.04`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=10`, `reg_alpha=0.5`, `reg_lambda=2.0`, `early_stopping_rounds=50` | Compared `reg:squarederror` on `log1p(y)` vs `reg:absoluteerror` on raw `y` on Val |
| P10 / P90 | Same XGBoost params, `objective="reg:quantileerror"`, `quantile_alpha=0.10` / `0.90` | Raw `y` directly |

**P50 method comparison on Val (MAE, minutes):**
- WITH `config_prior_duration_min`: `log1p_squarederror` = 5.300, `raw_absoluteerror` = **5.254** (winner)
- WITHOUT `config_prior_duration_min`: `log1p_squarederror` = 5.317, `raw_absoluteerror` = **5.300** (winner)

Primary feature set selected on Val MAE only: **WITH `config_prior_duration_min`** (5.254 vs 5.300, tie-break rule favors without-prior only on exact ties). P10/P50/P90 outputs are passed through row-wise sorting and `max(1.0, ...)` so `p10 <= p50 <= p90` is guaranteed.

---

## 7. Results — Synthetic Pipeline Smoke Test Only

**These are synthetic-data numbers only. They do not measure hospital accuracy.**

### Held-out Test (15,000 newest rows)

| Metric | Static Lookup (Baseline 0) | Ridge (Baseline 2) | LightGBM (Baseline 1) | XGBoost P50 (Primary) |
|---|---:|---:|---:|---:|
| MAE (min) | 13.4345 | 6.4378 | 5.1038 | **5.0725** |
| RMSE (min) | 25.6146 | 14.3321 | **13.0078** | 13.1728 |
| Median AE (min) | 7.9400 | 3.4967 | 2.2358 | **2.1933** |

- **MAE delta vs Static Lookup**: 8.362 min reduction (**62.24% lower MAE on synthetic data**).
- **MAE delta vs Ridge**: 1.3653 min reduction (**21.21% lower MAE on synthetic data**).
- **MAE delta vs LightGBM**: 0.0313 min reduction (statistically tied — LightGBM CPU is an equally strong sanity baseline on these features).
- **P90 coverage** (`actual <= p90`): **89.41%** (target band 87–93%: **PASS**). Lower-bound coverage check: `actual < p10` = **11.02%**; combined P10–P90 interval coverage = **78.39%** (target ~80%). Monotonicity violations after post-processing: **0**.

### Per-workflow Test MAE (minutes) — all 6 item types

| Item type | Test rows | Static lookup | Ridge | LightGBM | XGBoost P50 | XGB vs Static improvement |
|---|---:|---:|---:|---:|---:|---:|
| `bed_unit` | 2,757 | 15.2255 | 6.4048 | 5.2984 | **5.2142** | 65.75% |
| `sample` | 3,012 | 6.4352 | 3.8017 | 2.9726 | **2.9666** | 53.90% |
| `handoff` | 2,240 | 7.1727 | 4.5167 | 3.1892 | **3.1601** | 55.94% |
| `equipment` | 2,326 | 32.2176 | 14.1587 | 11.3677 | **11.3456** | 64.78% |
| `queue_token` | 2,377 | 12.1870 | 6.2293 | 4.9501 | **4.9280** | 59.56% |
| `appointment` | 2,288 | 8.8220 | 4.1961 | 3.3407 | **3.3195** | 62.37% |

`equipment` has higher absolute MAE mainly because `under_maintenance` has a 65-minute base median and heavy operational spread, whereas `checked_in`/`called` base medians are ~3 minutes.

### Ablation: WITH vs WITHOUT `config_prior_duration_min`

| Feature set | Columns | Val MAE (min) | Held-out Test MAE (min) | Test RMSE (min) | Test Median AE (min) |
|---|---:|---:|---:|---:|---:|
| WITH `config_prior_duration_min` (deployed) | 28 | 5.254 | **5.0725** | 13.1728 | 2.1933 |
| WITHOUT `config_prior_duration_min` | 27 | 5.300 | **5.1051** | 13.2029 | 2.2271 |

- **Difference (WITH minus WITHOUT) on Test: -0.0326 min** — removing the static config prior barely changes MAE (0.6% relative).
- This is the key ablation proof: the model is **not** just memorizing `task_duration_configs`. Without the config prior, SHAP top-5 source drivers on Test are `stage` (11.29 min mean |SHAP|), `default_buffer_minutes` (2.29), `elapsed_since_created_min` (2.14), `dept_stage_queue_len` (1.78), and `prior_blocked_attempts` (1.50) — i.e., genuine stage/queue/rework patterns learned from timestamps and operational state.
- For the deployed with-prior model, top-3 source drivers are `config_prior_duration_min` (7.48), `stage` (4.32), and `dept_stage_queue_len` (1.85). The SHAP bar and impact plots are saved in `artifacts/shap_summary.png`, and top-3 JSON details (including the W2 morning-cleaning demo row) are in `artifacts/shap_top_drivers.json` and embedded in `metrics.json["shap"]`.

### Inference latency (CPU-loaded native boosters)

| Measurement | Mean / Total |
|---|---:|
| Pure model single-row `p50` inference (`inplace_predict`) | ~0.24 ms mean (p95 ~0.76 ms) |
| Full `predict_duration` wrapper (encode + 3 boosters + Pydantic contract validation + checks) | ~5.5 ms mean (p95 ~7.3 ms) |
| 1,000-row batch — pure model (`p10`+`p50`+`p90`) | ~13.8 ms total (~0.014 ms/row) |
| 1,000-row batch — full vectorized pipeline (encode + 3 boosters + monotonic clamp) | ~15.5 ms total (~0.015 ms/row) |

Exact values from the latest run are in `metrics.json -> inference_latency_ms`.

---

## 8. Output JSON Contract & Fallback Rules

### Exact 14 keys (Section 05), validated by strict Pydantic model

Example (normal W2 morning cleaning scenario):

```json
{
  "item_type": "bed_unit",
  "stage": "cleaning_in_progress",
  "dept_code": "W2",
  "predicted_duration_min": 37.7,
  "p10_min": 28.1,
  "p50_min": 37.7,
  "p90_min": 52.4,
  "baseline_config_min": 20.0,
  "model_name": "xgboost_hist_cuda",
  "model_version": "0.1.0-smoke",
  "source_label": "ml_synthetic_smoke_test",
  "is_synthetic_smoke_test": true,
  "fallback_used": false,
  "warning": "Pipeline smoke test trained on synthetic data only. Do NOT use for real hospital accuracy claims or clinical decisions."
}
```

Guarantees enforced on every return path (model or fallback):
- Exactly the 14 `CONTRACT_KEYS` in order (`extra="forbid"`, `strict=True` Pydantic validation).
- `max(1.0, round(val, 1))` applied to durations; `p10_min <= p50_min <= p90_min` guaranteed after rounding.
- `is_synthetic_smoke_test` is always `True`; `source_label` is `"ml_synthetic_smoke_test"`; `warning` is the required non-clinical warning string.
- Zero Section 04 banned words in any key or value (asserted by `assert_response_contract`). Caller-supplied label strings containing banned words or unexpected length are replaced with `"unknown"`.

### Automatic fallback triggers (`fallback_used: true`)

On fallback, `predicted_duration_min = p10_min = p50_min = p90_min = baseline_config_min` (from `config_prior_duration_min` if supplied and valid, else `STATIC_DURATION_CONFIG[(item_type, stage)]`, floored at `1.0`), `model_name = "static_config_fallback"`. Triggers:

1. **Unseen or invalid category**: any of the 6 categorical model inputs is missing, `None`, not a string, or not in the train-fitted `encoder.categories` vocabulary (e.g. `dept_code="UNSEEN_DEPT_99"`). Explicit check is required because one-hot encoding alone silently produces all-zeros for unknown categories.
2. **NaN burst**: **3 or more** model numeric features are missing, non-numeric, `NaN`, or infinite. (1–2 isolated bad numeric values are median-imputed from train medians and still return model predictions with `fallback_used: false`.)
3. **Missing or unreadable model/schema files**: `feature_schema.json` or any of `xgb_p10.json`, `xgb_p50.json`, `xgb_p90.json` is absent or fails to load.

### Section 09 Step 5 smoke-test outcomes (all passing)

| Check | Scenario | P10 / P50 (predicted) / P90 | Baseline | `fallback_used` |
|---|---|---|---|---|
| 1 | Normal W2 cleaning, morning wave | 28.1 / **37.7** / 52.4 | 20.0 | `false` |
| 2 | W4 cleaning, shift-change freeze + maintenance down | 56.6 / **78.8** / 118.8 | 20.0 | `false` |
| 3 | `sample` `in_transit` during OPD surge | 17.3 / **23.5** / 36.6 | 12.0 | `false` |
| 4 | Unseen category (`dept_code="UNSEEN_DEPT_99"`) | 20.0 / **20.0** / 20.0 | 20.0 | **`true`** |
| 5 | Cross-cutting contract/monotonicity/positivity/zero-ban assertions (+ unseen stage, missing model dir, NaN burst extras) | All asserted | — | Pass |

Scenario 2 correctly exceeds scenario 1 (78.8 min vs 37.7 min) under shift-change + maintenance congestion.

---

## 9. Optional FastAPI Plug-in Behind `DURATION_SOURCE` (Default = `static`)

The live Ripple Engine should **keep using transparent `task_duration_configs` math by default**. `duration_provider.py` implements the env-flag rule, and the FastAPI pattern below keeps imports lazy so the core app still boots and serves traffic **even when `ml/` does not exist**:

```python
# In FastAPI service layer (illustrative — backend lives outside ml/)
import os

def remaining_duration_estimate(item_type: str, stage: str, dept_code: str, feature_row: dict | None = None) -> dict:
    mode = os.environ.get("DURATION_SOURCE", "static").strip().lower()  # DEFAULT: static

    if mode == "ml_smoke":
        try:
            from ml.duration_provider import estimate_duration  # lazy import; ml/ may be absent

            payload = dict(feature_row or {})
            payload.update({"item_type": item_type, "stage": stage, "dept_code": dept_code})
            out = estimate_duration(payload, duration_source="ml_smoke")
            # Every ML estimate is badged for UI display:
            # out["ui_badge"] == "Synthetic ML Smoke Test — Demo Only"
            return out
        except Exception:
            pass  # Never break live flow on ML import/artifact failure; fall through to static math.

    # Default transparent static config math (identical to task_duration_configs.expected_duration_min):
    from your_backend.config_lookup import expected_duration_min

    val = float(expected_duration_min(item_type, stage))
    return {
        "remaining_min": val,
        "duration_source": "static",
        "ui_badge": "Static task_duration_configs (transparent math)",
    }
```

Or using `ml/duration_provider.py` directly:
- `DURATION_SOURCE=static` (default, or any unrecognized value): returns static baseline math with `ui_badge = "Static task_duration_configs (transparent math)"`.
- `DURATION_SOURCE=ml_smoke`: loads exported JSON boosters read-only and returns the 14-key contract plus `"duration_source": "ml_smoke"` and `"ui_badge": "Synthetic ML Smoke Test — Demo Only"` (or `"Static config fallback (ML unavailable/unseen)"` if fallback fired).

Note: `estimate_duration` adds `"duration_source"` and `"ui_badge"` for backend/UI convenience. The strict 14-key plug-in contract is returned by `predict_smoke_test.predict_duration` (use that directly where the exact Section 05 schema is validated).

---

## 10. Honesty Checklist for Slides & Demo

- Label every slide, chart, and screenshot: **"Synthetic Pipeline Smoke Test"**.
- Say "trained and evaluated on synthetic operational traces matching our 16-table schema" — never imply hospital deployment accuracy.
- Keep `DURATION_SOURCE=static` for the live demo; if showing `ml_smoke`, display the badge `"Synthetic ML Smoke Test — Demo Only"`.
- Show the two honest findings together: (a) XGBoost P90 coverage is well calibrated (89.41% on held-out synthetic test), and (b) the without-`config_prior_duration_min` ablation achieves nearly the same MAE (5.105 vs 5.072 min on synthetic test), proving timestamp/load features carry the signal.
