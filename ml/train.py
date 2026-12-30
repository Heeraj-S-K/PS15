"""Train baseline, Ridge, LightGBM, and XGBoost P10/P50/P90 models (Section 09).

- Temporal 70/15/15 split sorted by stage_start_time (never random shuffle).
- Encoders/imputers fitted on TRAIN only.
- Early stopping on VAL only.
- Compares log-target squared error vs. raw-target absolute error for P50 on Val.
- Trains ablation WITH vs. WITHOUT config_prior_duration_min and exports both P50 variants.
- Selects primary feature set by lowest Val P50 MAE (tie-break: WITHOUT config prior).
- Exports native XGBoost .json boosters sliced to best_iteration + 1.

Usage:
    python train.py
    python train.py --rows 10000          # quick debugging on first 10k chronological rows
    python train.py --no-gpu              # force CPU training
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge

from feature_spec import (
    CONFIG_PRIOR_FEATURE,
    DATASET_TYPE,
    PLOT_BANNER,
    FEATURE_COLUMNS,
    MODEL_VERSION,
    SEED,
    STAGE_START_COL,
    STATIC_DURATION_CONFIG,
    STATUS_LABEL,
    TARGET_COLUMN,
    FeatureEncoder,
    compute_regression_metrics,
    pinball_loss,
    temporal_split,
    validate_dataset_safety,
)

ML_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = ML_DIR / "data" / "synthetic_stage_events.parquet"
DEFAULT_ARTIFACTS_DIR = ML_DIR / "artifacts"

XGB_BASE_PARAMS: dict[str, Any] = {
    "tree_method": "hist",
    "n_estimators": 1200,
    "learning_rate": 0.04,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 10,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "early_stopping_rounds": 50,
}

LGBM_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "n_estimators": 2000,
    "learning_rate": 0.04,
    "num_leaves": 63,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "verbose": -1,
}


def detect_cuda(args_no_gpu: bool = False) -> tuple[str, str]:
    """Return (device, gpu_name). Verifies an actual tiny CUDA XGBoost fit."""
    if args_no_gpu:
        return "cpu", "forced_by_flag"
    try:
        gpu_name = "unknown"
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if out.returncode == 0 and out.stdout.strip():
                gpu_name = out.stdout.strip().splitlines()[0].strip()
        except Exception:
            pass

        rng = np.random.default_rng(0)
        X_probe = rng.normal(size=(256, 4)).astype(np.float32)
        y_probe = np.abs(X_probe[:, 0])
        probe = xgb.XGBRegressor(
            tree_method="hist",
            device="cuda",
            n_estimators=2,
            max_depth=2,
        )
        probe.fit(X_probe, y_probe, verbose=False)
        return "cuda", gpu_name
    except Exception as exc:
        print(f"[warn] CUDA check failed ({exc!r}); falling back to CPU device='cpu'.")
        return "cpu", f"unavailable: {type(exc).__name__}"


def fit_xgb_model(
    *,
    objective: str,
    quantile_alpha: float | None,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    device: str,
    seed: int,
    n_estimators: int,
) -> tuple[xgb.Booster, dict[str, Any]]:
    params = dict(XGB_BASE_PARAMS)
    params["n_estimators"] = n_estimators
    params["device"] = device
    params["objective"] = objective
    params["random_state"] = seed
    params["n_jobs"] = min(8, os.cpu_count() or 4)
    if quantile_alpha is not None:
        params["quantile_alpha"] = quantile_alpha

    t0 = time.perf_counter()
    model = xgb.XGBRegressor(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    elapsed = time.perf_counter() - t0

    best_iteration = int(model.best_iteration) if model.best_iteration is not None else n_estimators - 1
    best_score = float(model.best_score) if model.best_score is not None else None
    # Slice to best_iteration + 1 so portable boosters never keep trailing non-best rounds.
    booster = model.get_booster()[: best_iteration + 1]
    booster.set_param({"device": "cpu"})
    info = {
        "best_iteration": best_iteration,
        "saved_tree_rounds": int(booster.num_boosted_rounds()),
        "best_score_val": round(best_score, 6) if best_score is not None else None,
        "train_seconds": round(elapsed, 3),
        "objective": objective,
        "quantile_alpha": quantile_alpha,
    }
    return booster, info


def save_and_verify_booster(booster: xgb.Booster, path: Path, X_sample: np.ndarray) -> None:
    booster.save_model(str(path))
    reloaded = xgb.Booster()
    reloaded.load_model(str(path))
    expected = booster.inplace_predict(X_sample)
    actual = reloaded.inplace_predict(X_sample)
    if not np.allclose(expected, actual, atol=1e-4, rtol=1e-5):
        raise AssertionError(f"Reloaded booster mismatch for {path.name}")


def enforce_monotonic_quantiles(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stacked = np.sort(np.column_stack([p10, p50, p90]), axis=1)
    stacked = np.maximum(stacked, 1.0)
    return stacked[:, 0], stacked[:, 1], stacked[:, 2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train offline ML duration estimator.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Input parquet dataset.")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR, help="Artifact output dir.")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed.")
    parser.add_argument("--rows", type=int, default=None, help="Optional max rows (oldest N after sorting).")
    parser.add_argument("--n-estimators", type=int, default=int(XGB_BASE_PARAMS["n_estimators"]))
    parser.add_argument("--no-gpu", action="store_true", help="Force CPU XGBoost training.")
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Dataset not found at {args.data}. Run generate_synthetic_data.py first.")

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    pipeline_t0 = time.perf_counter()

    df = pd.read_parquet(args.data)
    if args.rows is not None and args.rows < len(df):
        df = df.sort_values(STAGE_START_COL, kind="mergesort").iloc[: args.rows].reset_index(drop=True)
    min_stage = min(2000, max(1, len(df) // 50))
    validate_dataset_safety(df, min_stage_rows=min_stage)

    train_df, val_df, test_df, split_meta = temporal_split(df)
    print("Temporal split (no shuffle):")
    print(f"  Train: {len(train_df):,} rows  [{split_meta['train_start']} .. {split_meta['train_end']}]")
    print(f"  Val  : {len(val_df):,} rows  [{split_meta['val_start']} .. {split_meta['val_end']}]")
    print(f"  Test : {len(test_df):,} rows  [{split_meta['test_start']} .. {split_meta['test_end']}]")

    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.float64)
    y_val = val_df[TARGET_COLUMN].to_numpy(dtype=np.float64)
    y_log_train = np.log1p(y_train)
    y_log_val = np.log1p(y_val)

    device, gpu_name = detect_cuda(args.no_gpu)
    model_name = f"xgboost_hist_{device}"
    print(f"\nXGBoost training device: {device} ({gpu_name}) -> model_name='{model_name}'")

    # Baseline 0: static lookup from task_duration_configs.
    static_val_pred = val_df["config_prior_duration_min"].to_numpy(dtype=np.float64)
    static_val_metrics = compute_regression_metrics(y_val, static_val_pred)
    print(f"Val Baseline 0 (static lookup) MAE: {static_val_metrics['mae_min']:.3f} min")

    # Full 28-feature encoder fitted on TRAIN ONLY (for Ridge, LightGBM, and with-prior XGB).
    enc_full = FeatureEncoder(FEATURE_COLUMNS).fit(train_df)
    X_train_full = enc_full.transform(train_df, scale_numeric=False)
    X_val_full = enc_full.transform(val_df, scale_numeric=False)

    # Baseline 2: Ridge on standardized numeric + one-hot categorical features (raw minutes).
    t0 = time.perf_counter()
    X_train_ridge = enc_full.transform(train_df, scale_numeric=True)
    X_val_ridge = enc_full.transform(val_df, scale_numeric=True)
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_train_ridge, y_train)
    ridge_fit_seconds = time.perf_counter() - t0
    ridge_val_pred = np.maximum(ridge.predict(X_val_ridge), 1.0)
    ridge_val_metrics = compute_regression_metrics(y_val, ridge_val_pred)
    joblib.dump(ridge, args.artifacts_dir / "ridge_baseline.joblib")
    print(f"Val Baseline 2 (Ridge) MAE: {ridge_val_metrics['mae_min']:.3f} min ({ridge_fit_seconds:.2f}s)")

    # Baseline 1: LightGBM on CPU (trained on log1p target, expm1 inversion).
    t0 = time.perf_counter()
    lgbm = lgb.LGBMRegressor(**LGBM_PARAMS, random_state=args.seed, n_jobs=min(8, os.cpu_count() or 4))
    lgbm.fit(
        X_train_full,
        y_log_train,
        eval_X=X_val_full,
        eval_y=y_log_val,
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    lgbm_fit_seconds = time.perf_counter() - t0
    lgbm_best_iter = int(lgbm.best_iteration_ or lgbm.n_estimators)
    lgbm_val_pred = np.maximum(np.expm1(lgbm.predict(X_val_full)), 1.0)
    lgbm_val_metrics = compute_regression_metrics(y_val, lgbm_val_pred)
    joblib.dump(lgbm, args.artifacts_dir / "lgbm_p50.joblib")
    print(f"Val Baseline 1 (LightGBM CPU) MAE: {lgbm_val_metrics['mae_min']:.3f} min ({lgbm_fit_seconds:.2f}s, best_iter={lgbm_best_iter})")

    # P50 method candidates x ablation feature sets (WITH vs WITHOUT config_prior_duration_min).
    feature_sets = {
        "without_config_prior": [c for c in FEATURE_COLUMNS if c != CONFIG_PRIOR_FEATURE],
        "with_config_prior": list(FEATURE_COLUMNS),
    }
    ablation_results: dict[str, Any] = {}
    ablation_encoders: dict[str, dict[str, Any]] = {}

    print("\nTraining P50 candidates (log-squarederror vs absoluteerror on y) and prior-config ablation...")
    for variant_name, cols in feature_sets.items():
        enc = FeatureEncoder(cols).fit(train_df)
        X_tr = enc.transform(train_df)
        X_v = enc.transform(val_df)

        candidates: dict[str, Any] = {}
        best_candidate: dict[str, Any] | None = None

        # Candidate A: squared error on y_log = log1p(y), inverted via expm1.
        booster_a, info_a = fit_xgb_model(
            objective="reg:squarederror",
            quantile_alpha=None,
            X_train=X_tr,
            y_train=y_log_train,
            X_val=X_v,
            y_val=y_log_val,
            feature_names=enc.output_columns,
            device=device,
            seed=args.seed,
            n_estimators=args.n_estimators,
        )
        pred_a = np.maximum(np.expm1(booster_a.inplace_predict(X_v)), 1.0)
        metrics_a = compute_regression_metrics(y_val, pred_a)
        candidates["log1p_squarederror"] = {"info": info_a, "val_metrics": metrics_a}
        best_candidate = {
            "method": "log1p_squarederror",
            "val_mae": metrics_a["mae_min"],
            "booster": booster_a,
            "info": info_a,
        }

        # Candidate B: absolute error directly on raw y (median objective).
        booster_b, info_b = fit_xgb_model(
            objective="reg:absoluteerror",
            quantile_alpha=None,
            X_train=X_tr,
            y_train=y_train,
            X_val=X_v,
            y_val=y_val,
            feature_names=enc.output_columns,
            device=device,
            seed=args.seed,
            n_estimators=args.n_estimators,
        )
        pred_b = np.maximum(booster_b.inplace_predict(X_v), 1.0)
        metrics_b = compute_regression_metrics(y_val, pred_b)
        candidates["raw_absoluteerror"] = {"info": info_b, "val_metrics": metrics_b}
        if metrics_b["mae_min"] < best_candidate["val_mae"]:
            best_candidate = {
                "method": "raw_absoluteerror",
                "val_mae": metrics_b["mae_min"],
                "booster": booster_b,
                "info": info_b,
            }

        ablation_file = f"xgb_p50_ablation_{variant_name}.json"
        save_and_verify_booster(best_candidate["booster"], args.artifacts_dir / ablation_file, X_v[:256])
        ablation_encoders[variant_name] = enc.to_dict()
        ablation_results[variant_name] = {
            "feature_columns": cols,
            "model_file": ablation_file,
            "best_method": best_candidate["method"],
            "val_metrics_best_method": compute_regression_metrics(
                y_val, np.maximum(best_candidate["booster"].inplace_predict(X_v), 1.0)
            ),
            "best_iteration": best_candidate["info"]["best_iteration"],
            "candidates": candidates,
        }
        print(
            f"  {variant_name:20s}: log1p_sqerr MAE={metrics_a['mae_min']:.3f} | "
            f"abs_err MAE={metrics_b['mae_min']:.3f} -> best={best_candidate['method']}"
        )

    # Primary selection: lowest Val MAE; tie-break toward without_config_prior.
    val_mae_with = ablation_results["with_config_prior"]["val_metrics_best_method"]["mae_min"]
    val_mae_without = ablation_results["without_config_prior"]["val_metrics_best_method"]["mae_min"]
    if val_mae_without <= val_mae_with:
        primary_variant = "without_config_prior"
    else:
        primary_variant = "with_config_prior"

    primary_cols = ablation_results[primary_variant]["feature_columns"]
    primary_method = ablation_results[primary_variant]["best_method"]
    enc_primary = FeatureEncoder.from_dict(ablation_encoders[primary_variant])
    X_train_p = enc_primary.transform(train_df)
    X_val_p = enc_primary.transform(val_df)
    print(f"\nPrimary model variant selected on Val: {primary_variant} ({primary_method})")

    # Reuse the exact best P50 booster (retrain cleanly so exported booster metadata matches variant method).
    if primary_method == "log1p_squarederror":
        xgb_p50_booster, p50_info = fit_xgb_model(
            objective="reg:squarederror",
            quantile_alpha=None,
            X_train=X_train_p,
            y_train=y_log_train,
            X_val=X_val_p,
            y_val=y_log_val,
            feature_names=enc_primary.output_columns,
            device=device,
            seed=args.seed,
            n_estimators=args.n_estimators,
        )
        p50_val_pred = np.maximum(np.expm1(xgb_p50_booster.inplace_predict(X_val_p)), 1.0)
    else:
        xgb_p50_booster, p50_info = fit_xgb_model(
            objective="reg:absoluteerror",
            quantile_alpha=None,
            X_train=X_train_p,
            y_train=y_train,
            X_val=X_val_p,
            y_val=y_val,
            feature_names=enc_primary.output_columns,
            device=device,
            seed=args.seed,
            n_estimators=args.n_estimators,
        )
        p50_val_pred = np.maximum(xgb_p50_booster.inplace_predict(X_val_p), 1.0)

    # P10 and P90 quantile models trained directly on raw y (reg:quantileerror).
    xgb_p10_booster, p10_info = fit_xgb_model(
        objective="reg:quantileerror",
        quantile_alpha=0.10,
        X_train=X_train_p,
        y_train=y_train,
        X_val=X_val_p,
        y_val=y_val,
        feature_names=enc_primary.output_columns,
        device=device,
        seed=args.seed,
        n_estimators=args.n_estimators,
    )
    xgb_p90_booster, p90_info = fit_xgb_model(
        objective="reg:quantileerror",
        quantile_alpha=0.90,
        X_train=X_train_p,
        y_train=y_train,
        X_val=X_val_p,
        y_val=y_val,
        feature_names=enc_primary.output_columns,
        device=device,
        seed=args.seed,
        n_estimators=args.n_estimators,
    )
    p10_val_raw = np.maximum(xgb_p10_booster.inplace_predict(X_val_p), 1.0)
    p90_val_raw = np.maximum(xgb_p90_booster.inplace_predict(X_val_p), 1.0)
    p10_val, p50_val_mono, p90_val = enforce_monotonic_quantiles(p10_val_raw, p50_val_pred, p90_val_raw)
    val_p90_coverage = float(np.mean(y_val <= p90_val) * 100.0)

    # Export portable native JSON boosters.
    save_and_verify_booster(xgb_p10_booster, args.artifacts_dir / "xgb_p10.json", X_val_p[:256])
    save_and_verify_booster(xgb_p50_booster, args.artifacts_dir / "xgb_p50.json", X_val_p[:256])
    save_and_verify_booster(xgb_p90_booster, args.artifacts_dir / "xgb_p90.json", X_val_p[:256])

    static_map = {f"{it}::{st}": float(val) for (it, st), val in STATIC_DURATION_CONFIG.items()}
    schema = {
        "model_version": MODEL_VERSION,
        "dataset_type": DATASET_TYPE,
        "banner": PLOT_BANNER,
        "status_label": STATUS_LABEL,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "model_name": model_name,
        "inference_model_name": f"{model_name}_cpu_booster",
        "device_trained": device,
        "gpu_name": gpu_name,
        "inference_backend": "xgboost native Booster loaded from JSON on CPU via inplace_predict (portable across OS/GPU)",
        "target_column": TARGET_COLUMN,
        "stage_start_column": STAGE_START_COL,
        "feature_columns_all": list(FEATURE_COLUMNS),
        "model_features": list(primary_cols),
        "includes_config_prior": primary_variant == "with_config_prior",
        "primary_variant": primary_variant,
        "primary_p50_method": primary_method,
        "model_output_feature_names": list(enc_primary.output_columns),
        "encoder": enc_primary.to_dict(),
        "baseline_encoders": {"full_features": enc_full.to_dict()},
        "ablation": {
            "note": "Both variants are selected on Val MAE and also exported for held-out Test MAE in evaluate.py.",
            "selection_rule": "Lowest Val P50 MAE; tie-break favors without_config_prior.",
            "val_p50_mae_with_config_prior": val_mae_with,
            "val_p50_mae_without_config_prior": val_mae_without,
            "primary_variant": primary_variant,
            "variants": ablation_results,
            "encoders": ablation_encoders,
        },
        "static_duration_config_map": static_map,
        "temporal_split": split_meta,
        "safety": {
            "safety_floor_min": 1.0,
            "nan_burst_min_count": 3,
            "monotonic_quantiles_enforced": True,
            "monotonic_rule": "row-wise sort of [p10, p50, p90] then max(1.0, x) and round(..., 1)",
        },
        "training": {
            "xgb_base_params": XGB_BASE_PARAMS,
            "lgbm_params": LGBM_PARAMS,
            "ridge_alpha": 10.0,
            "ridge_target_transform": "identity (raw minutes)",
            "lgbm_target_transform": "log1p with expm1 inversion",
            "best_iterations": {
                "xgb_p50": p50_info["best_iteration"],
                "xgb_p10": p10_info["best_iteration"],
                "xgb_p90": p90_info["best_iteration"],
                "lgbm_p50": lgbm_best_iter,
            },
            "fit_details": {
                "xgb_p50": p50_info,
                "xgb_p10": p10_info,
                "xgb_p90": p90_info,
                "lgbm_train_seconds": round(lgbm_fit_seconds, 3),
                "ridge_train_seconds": round(ridge_fit_seconds, 3),
            },
            "val_metrics": {
                "static_lookup_baseline": static_val_metrics,
                "ridge": ridge_val_metrics,
                "lightgbm_p50": lgbm_val_metrics,
                "xgboost_p50": compute_regression_metrics(y_val, p50_val_mono),
                "p10_below_actual_pct": round(float(np.mean(y_val < p10_val) * 100.0), 3),
                "p90_coverage_pct": round(val_p90_coverage, 3),
                "pinball_p10": round(pinball_loss(y_val, p10_val, 0.10), 4),
                "pinball_p50": round(pinball_loss(y_val, p50_val_mono, 0.50), 4),
                "pinball_p90": round(pinball_loss(y_val, p90_val, 0.90), 4),
            },
        },
    }

    schema_path = args.artifacts_dir / "feature_schema.json"
    schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    total_seconds = time.perf_counter() - pipeline_t0
    print("\nSaved models and feature_schema.json to", args.artifacts_dir)
    print("Val summary (XGB primary):", json.dumps(schema["training"]["val_metrics"], indent=2))
    print(f"Total training wall time: {total_seconds:.2f}s")
    print(STATUS_LABEL)


if __name__ == "__main__":
    main()
