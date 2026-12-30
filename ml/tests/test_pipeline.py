"""Unit and artifact smoke tests for the offline ML module (standard-library unittest)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))

from duration_provider import UI_ML_BADGE, estimate_duration  # noqa: E402
from feature_spec import (  # noqa: E402
    BANNED_VOCABULARY,
    CATEGORICAL_FEATURES,
    CONTRACT_KEYS,
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURE_NAMES,
    ITEM_TYPES,
    NUMERIC_FEATURES,
    STAGE_START_COL,
    STATIC_DURATION_CONFIG,
    TARGET_COLUMN,
    FeatureEncoder,
    find_banned_words,
    temporal_split,
    validate_dataset_safety,
)
from generate_synthetic_data import generate_synthetic_data  # noqa: E402
from history_labels import compute_stage_durations_from_history  # noqa: E402
from predict_smoke_test import (  # noqa: E402
    DEFAULT_ARTIFACTS_DIR,
    make_smoke_input,
    predict_duration,
    run_builtin_smoke_tests,
)


class FeatureAndSchemaTests(unittest.TestCase):
    def test_feature_columns_exact_and_no_forbidden(self) -> None:
        self.assertEqual(len(FEATURE_COLUMNS), 28)
        self.assertEqual(len(set(FEATURE_COLUMNS)), 28)
        self.assertEqual(len(CATEGORICAL_FEATURES), 6)
        self.assertEqual(len(NUMERIC_FEATURES), 22)
        self.assertFalse(set(FEATURE_COLUMNS) & FORBIDDEN_FEATURE_NAMES)
        self.assertIn("hour_sin", FEATURE_COLUMNS)
        self.assertIn("hour_cos", FEATURE_COLUMNS)
        self.assertIn("dept_unavailable_res_count", FEATURE_COLUMNS)
        self.assertIn("config_prior_duration_min", FEATURE_COLUMNS)

    def test_static_config_has_21_stages_and_6_item_types(self) -> None:
        self.assertEqual(len(STATIC_DURATION_CONFIG), 21)
        self.assertEqual(len({k[0] for k in STATIC_DURATION_CONFIG}), 6)
        self.assertEqual(set(k[0] for k in STATIC_DURATION_CONFIG), set(ITEM_TYPES))

    def test_no_banned_words_in_source_or_sql_files(self) -> None:
        # Scan all authored .py and .sql files outside feature_spec's BANNED_VOCABULARY list itself.
        targets = (
            list(ML_DIR.glob("*.py"))
            + list(ML_DIR.glob("sql/*.sql"))
            + list(Path(__file__).parent.glob("*.py"))
        )
        readme_path = ML_DIR / "README.md"
        if readme_path.exists():
            targets.append(readme_path)
        for path in targets:
            text = path.read_text(encoding="utf-8")
            if path.name == "feature_spec.py":
                # Strip the constant definition block before scanning.
                start = text.index("BANNED_VOCABULARY: list[str] = [")
                end = text.index("\n]", start)
                text = text[:start] + text[end + 1 :]
            self.assertEqual(find_banned_words(text), [], f"Banned word literal found in {path.name}")


class SyntheticDataSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = generate_synthetic_data(rows=4200, seed=42, days=45)

    def test_generator_passes_safety_checker(self) -> None:
        report = validate_dataset_safety(self.df, min_stage_rows=50)
        self.assertTrue(report["passed"])
        self.assertEqual(list(self.df.columns[:28]), FEATURE_COLUMNS)
        self.assertTrue((self.df[TARGET_COLUMN] > 0).all())
        self.assertTrue((self.df[TARGET_COLUMN] <= 480.0).all())

    def test_generator_is_reproducible(self) -> None:
        again_full = generate_synthetic_data(rows=4200, seed=42, days=45)
        pd.testing.assert_frame_equal(self.df, again_full)
        other_seed = generate_synthetic_data(rows=4200, seed=99, days=45)
        self.assertFalse(np.allclose(self.df[TARGET_COLUMN].to_numpy(), other_seed[TARGET_COLUMN].to_numpy()))

    def test_checker_rejects_email_and_phone(self) -> None:
        bad_email = self.df.head(200).copy()
        bad_email.loc[0, "stage"] = "contact test.user@example.com"
        with self.assertRaises(AssertionError):
            validate_dataset_safety(bad_email, require_exact_columns=False)

        bad_phone = self.df.head(200).copy()
        bad_phone.loc[1, "stage"] = "call 9876543210 now"
        with self.assertRaises(AssertionError):
            validate_dataset_safety(bad_phone, require_exact_columns=False)

    def test_checker_rejects_banned_words(self) -> None:
        bad = self.df.head(200).copy()
        bad.loc[0, "stage"] = f"note_{BANNED_VOCABULARY[0]}"
        with self.assertRaises(AssertionError):
            validate_dataset_safety(bad, require_exact_columns=False)

        bad_col = self.df.head(50).rename(columns={"stage": f"{BANNED_VOCABULARY[4]}_col"})
        with self.assertRaises(AssertionError):
            validate_dataset_safety(bad_col, require_exact_columns=False)

    def test_checker_rejects_nan_nonpositive_target_and_extra_columns(self) -> None:
        bad_nan = self.df.head(100).copy()
        bad_nan.loc[0, TARGET_COLUMN] = np.nan
        with self.assertRaises(AssertionError):
            validate_dataset_safety(bad_nan)

        bad_zero = self.df.head(100).copy()
        bad_zero.loc[0, TARGET_COLUMN] = 0.0
        with self.assertRaises(AssertionError):
            validate_dataset_safety(bad_zero)

        bad_extra = self.df.head(100).copy()
        bad_extra["actor_id"] = "worker-1"
        with self.assertRaises(AssertionError):
            validate_dataset_safety(bad_extra)


class HistoryTargetDerivationTests(unittest.TestCase):
    def test_history_target_excludes_blocked_and_later_reversed(self) -> None:
        base = pd.Timestamp("2026-03-01 08:00:00", tz="UTC")
        def ts(mins: float) -> str:
            return (base + pd.Timedelta(minutes=mins)).isoformat()

        events = pd.DataFrame(
            [
                # Item A: valid 30-min stay in stage1, then 60-min stay in stage2 (one slow 600-min tail separately).
                {"event_id": "a1", "item_id": "A", "occurred_at": ts(0), "to_status": "stage1", "validation_result": "accepted", "reversal_of_event_id": None},
                {"event_id": "ab", "item_id": "A", "occurred_at": ts(10), "to_status": "blocked_stage", "validation_result": "blocked", "reversal_of_event_id": None},
                {"event_id": "a2", "item_id": "A", "occurred_at": ts(30), "to_status": "stage2", "validation_result": "accepted", "reversal_of_event_id": None},
                {"event_id": "a3", "item_id": "A", "occurred_at": ts(90), "to_status": "done", "validation_result": "accepted", "reversal_of_event_id": None},
                # Item B: event b2 is later reversed by rb, so b1 must pair directly with b3.
                {"event_id": "b1", "item_id": "B", "occurred_at": ts(0), "to_status": "s_a", "validation_result": "accepted", "reversal_of_event_id": None},
                {"event_id": "b2", "item_id": "B", "occurred_at": ts(20), "to_status": "s_bad", "validation_result": "accepted", "reversal_of_event_id": None},
                {"event_id": "b3", "item_id": "B", "occurred_at": ts(50), "to_status": "s_b", "validation_result": "accepted", "reversal_of_event_id": None},
                {"event_id": "b4", "item_id": "B", "occurred_at": ts(80), "to_status": "s_end", "validation_result": "accepted", "reversal_of_event_id": None},
                {"event_id": "rb", "item_id": "B", "occurred_at": ts(85), "to_status": "s_a", "validation_result": "reversed", "reversal_of_event_id": "b2"},
                # Item C: outlier flags (<0.25 min and >480 min) flagged, not silently dropped.
                {"event_id": "c1", "item_id": "C", "occurred_at": ts(0), "to_status": "c_short", "validation_result": "accepted", "reversal_of_event_id": None},
                {"event_id": "c2", "item_id": "C", "occurred_at": ts(0.1), "to_status": "c_long", "validation_result": "accepted", "reversal_of_event_id": None},
                {"event_id": "c3", "item_id": "C", "occurred_at": ts(0.1 + 600), "to_status": "c_end", "validation_result": "accepted", "reversal_of_event_id": None},
            ]
        )
        out = compute_stage_durations_from_history(events)
        a_rows = out[out["item_id"] == "A"].sort_values("enter_stage_ts")
        self.assertEqual(len(a_rows), 2)
        self.assertAlmostEqual(a_rows.iloc[0][TARGET_COLUMN], 30.0)
        self.assertEqual(a_rows.iloc[0]["stage"], "stage1")
        self.assertAlmostEqual(a_rows.iloc[1][TARGET_COLUMN], 60.0)

        b_rows = out[out["item_id"] == "B"].sort_values("enter_stage_ts")
        self.assertEqual(len(b_rows), 2)
        self.assertNotIn("s_bad", set(b_rows["stage"]))
        self.assertEqual(list(b_rows["stage"]), ["s_a", "s_b"])
        self.assertAlmostEqual(b_rows.iloc[0][TARGET_COLUMN], 50.0)
        self.assertAlmostEqual(b_rows.iloc[1][TARGET_COLUMN], 30.0)

        c_rows = out[out["item_id"] == "C"].sort_values("enter_stage_ts")
        self.assertEqual(len(c_rows), 2)
        self.assertTrue(c_rows["is_outlier"].all())
        self.assertAlmostEqual(c_rows.iloc[1][TARGET_COLUMN], 600.0)


class EncoderAndSplitTests(unittest.TestCase):
    def test_temporal_split_is_chronological_and_exact(self) -> None:
        df = generate_synthetic_data(rows=10000, seed=7, days=30)
        shuffled = df.sample(frac=1.0, random_state=123).reset_index(drop=True)
        tr, va, te, meta = temporal_split(shuffled)
        self.assertEqual((len(tr), len(va), len(te)), (7000, 1500, 1500))
        self.assertLessEqual(tr[STAGE_START_COL].max(), va[STAGE_START_COL].min())
        self.assertLessEqual(va[STAGE_START_COL].max(), te[STAGE_START_COL].min())
        self.assertEqual(meta["method"], "chronological_sorted_stage_start_time")

    def test_encoder_fit_on_train_only_and_json_roundtrip(self) -> None:
        df = generate_synthetic_data(rows=2000, seed=11, days=20)
        tr, va, _, _ = temporal_split(df)
        enc = FeatureEncoder(FEATURE_COLUMNS).fit(tr)
        enc2 = FeatureEncoder.from_dict(enc.to_dict())
        X1 = enc.transform(va)
        X2 = enc2.transform(va)
        self.assertTrue(np.allclose(X1, X2))
        # Row with an unseen category value produces all-zero one-hot for that feature (no crash).
        mod = va.head(1).copy()
        mod["dept_code"] = "NOT_A_TRAIN_DEPT"
        X_unseen = enc.transform(mod)
        self.assertEqual(X_unseen.shape[1], X1.shape[1])
        dept_onehot_indices = [
            i for i, name in enumerate(enc.output_columns) if name.startswith("dept_code=")
        ]
        self.assertTrue(np.all(X_unseen[0, dept_onehot_indices] == 0.0))


@unittest.skipUnless((DEFAULT_ARTIFACTS_DIR / "metrics.json").exists(), "Trained artifacts not present yet")
class TrainedArtifactTests(unittest.TestCase):
    def test_predict_contract_and_fallbacks(self) -> None:
        payload = make_smoke_input(item_type="bed_unit", stage="cleaning_in_progress", dept_code="W2", hour_of_day=10)
        resp = predict_duration(payload)
        self.assertEqual(list(resp.keys()), CONTRACT_KEYS)
        self.assertFalse(resp["fallback_used"])
        self.assertGreater(resp["predicted_duration_min"], 0.0)
        self.assertLessEqual(resp["p10_min"], resp["p50_min"])
        self.assertLessEqual(resp["p50_min"], resp["p90_min"])

        unseen = predict_duration(dict(payload, role_code="UNSEEN_ROLE_XYZ"))
        self.assertTrue(unseen["fallback_used"])
        self.assertEqual(unseen["predicted_duration_min"], unseen["baseline_config_min"])

        missing = predict_duration(payload, artifacts_dir=ML_DIR / "nonexistent_artifacts_dir")
        self.assertTrue(missing["fallback_used"])

    def test_builtin_smoke_suite_passes(self) -> None:
        report = run_builtin_smoke_tests()
        self.assertTrue(report["passed"])
        self.assertEqual(report["scenario_count"], 4)

    def test_duration_source_flag_wrapper(self) -> None:
        payload = make_smoke_input(item_type="bed_unit", stage="cleaning_in_progress", dept_code="W2")
        static_out = estimate_duration(payload, duration_source="static")
        self.assertEqual(static_out["duration_source"], "static")
        self.assertEqual(static_out["predicted_duration_min"], 20.0)
        self.assertFalse(static_out["is_synthetic_smoke_test"])

        ml_out = estimate_duration(payload, duration_source="ml_smoke")
        self.assertEqual(ml_out["duration_source"], "ml_smoke")
        self.assertEqual(ml_out["ui_badge"], UI_ML_BADGE)
        self.assertTrue(ml_out["is_synthetic_smoke_test"])

        unknown_out = estimate_duration(payload, duration_source="not_a_mode")
        self.assertEqual(unknown_out["duration_source"], "static")

    def test_cli_input_json_inline_and_file(self) -> None:
        import json
        import subprocess
        import tempfile

        full = make_smoke_input(item_type="bed_unit", stage="cleaning_in_progress", dept_code="W2", hour_of_day=10)
        script = str(ML_DIR / "predict_smoke_test.py")
        py = sys.executable

        r_inline = subprocess.run([py, script, "--input-json", json.dumps(full)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r_inline.returncode, 0, r_inline.stderr)
        out_inline = json.loads(r_inline.stdout)
        self.assertFalse(out_inline["fallback_used"])
        self.assertEqual(list(out_inline.keys()), CONTRACT_KEYS)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "payload.json"
            p.write_text(json.dumps(full), encoding="utf-8")
            r_file = subprocess.run([py, script, "--input-json", str(p)], capture_output=True, text=True, timeout=60)
            self.assertEqual(r_file.returncode, 0, r_file.stderr)
            out_file = json.loads(r_file.stdout)
            self.assertEqual(out_inline, out_file)

    def test_metrics_and_schema_files_are_honest_and_consistent(self) -> None:
        import json

        schema = json.loads((DEFAULT_ARTIFACTS_DIR / "feature_schema.json").read_text(encoding="utf-8"))
        metrics = json.loads((DEFAULT_ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["dataset_type"], "synthetic_smoke_test_only")
        self.assertEqual(schema["dataset_type"], "synthetic_smoke_test_only")
        self.assertEqual(find_banned_words(json.dumps(metrics)), [])
        self.assertFalse(set(schema["model_features"]) & FORBIDDEN_FEATURE_NAMES)
        self.assertTrue(set(ITEM_TYPES).issubset(set(metrics["per_workflow_mae"].keys())))
        self.assertIn("ablation_config_prior_duration_min", metrics)
        self.assertTrue((DEFAULT_ARTIFACTS_DIR / "shap_summary.png").exists())
        self.assertGreater((DEFAULT_ARTIFACTS_DIR / "shap_summary.png").stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
