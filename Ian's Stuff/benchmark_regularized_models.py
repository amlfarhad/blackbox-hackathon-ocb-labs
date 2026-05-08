"""
Benchmark regularized linear regression families with person-level cross-validation.

This script reuses the Stage 1 feature engineering so we can compare linear models
on the same input space, but with a proper out-of-fold evaluation instead of the
current in-sample proxy score.

Models benchmarked:
    - RidgeCV
    - LassoCV
    - ElasticNetCV
    - BayesianRidge
    - ARDRegression

Outputs:
    outputs/regularized_regression_benchmark.csv
    outputs/best_regularized_oof_predictions.csv
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    ARDRegression,
    BayesianRidge,
    ElasticNetCV,
    LassoCV,
    RidgeCV,
)
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))

from stage1_ml import CSV_DIR, load_survey, make_features, make_targets  # noqa: E402
from evaluate import score as hackathon_score  # noqa: E402


def load_xy() -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Load engineered features X and aligned targets Y."""
    s1 = load_survey(CSV_DIR / "survey_1_numbers.csv")
    s2 = load_survey(CSV_DIR / "survey_2_numbers.csv")
    s3 = load_survey(CSV_DIR / "survey_3_numbers.csv")
    s4 = load_survey(CSV_DIR / "survey_4_numbers.csv")

    feat_df = make_features(s1, s2)
    tgt_df = make_targets(s3, s4)
    merged = feat_df.merge(tgt_df, on="person_id", how="inner")

    feature_cols = [c for c in feat_df.columns if c != "person_id" and c in merged.columns]
    target_cols = [c for c in tgt_df.columns if c != "person_id" and c in merged.columns]
    return merged[["person_id"] + feature_cols], merged[["person_id"] + target_cols], feature_cols, target_cols


def build_models(inner_cv: int = 2) -> dict[str, object]:
    """Return the regularized linear models we can benchmark on this setup."""
    alpha_grid = np.logspace(-4, 2, 6)
    return {
        "ridge": RidgeCV(alphas=np.logspace(-3, 4, 10)),
        "lasso": LassoCV(
            alphas=alpha_grid,
            cv=inner_cv,
            max_iter=3000,
            n_jobs=-1,
            selection="random",
        ),
        "elasticnet": ElasticNetCV(
            alphas=alpha_grid,
            l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.99],
            cv=inner_cv,
            max_iter=3000,
            n_jobs=-1,
            selection="random",
        ),
        "bayesian_ridge": BayesianRidge(),
        "ard": ARDRegression(),
    }


def make_scale_ranges(target_df: pd.DataFrame, target_cols: list[str]) -> dict[str, tuple[float, float]]:
    ranges = {}
    for col in target_cols:
        vals = pd.to_numeric(target_df[col], errors="coerce").dropna()
        if vals.empty:
            ranges[col] = (0.0, 1.0)
        else:
            ranges[col] = (float(vals.min()), float(vals.max()))
    return ranges


def fit_fold_transformers(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Median impute + standardize on the training fold only."""
    X_train = np.where(np.isinf(X_train), np.nan, X_train)
    X_test = np.where(np.isinf(X_test), np.nan, X_test)

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)
    return X_train_scaled, X_test_scaled


def evaluate_models(
    feature_df: pd.DataFrame,
    target_df: pd.DataFrame,
    feature_cols: list[str],
    target_cols: list[str],
    folds: int,
    min_train: int,
    inner_cv: int,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    """Run person-level CV for each regularized regression family."""
    models = build_models(inner_cv=inner_cv)
    person_ids = feature_df["person_id"].to_numpy()
    X = feature_df[feature_cols].to_numpy(dtype=float)
    Y = target_df[target_cols].apply(pd.to_numeric, errors="coerce")
    scale_ranges = make_scale_ranges(target_df, target_cols)
    kf = KFold(n_splits=folds, shuffle=True, random_state=42)

    oof_predictions = {
        model_name: pd.DataFrame({"person_id": person_ids})
        for model_name in models
    }
    for model_name in oof_predictions:
        for col in target_cols:
            oof_predictions[model_name][col] = np.nan

    summary_rows = []

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X), start=1):
        print(f"\nFold {fold_idx}/{folds}", flush=True)
        X_train_scaled, X_test_scaled = fit_fold_transformers(X[train_idx], X[test_idx])

        for model_name, model in models.items():
            print(f"  Benchmarking {model_name}...", flush=True)
            for col in target_cols:
                y = Y[col].to_numpy(dtype=float)
                y_train = y[train_idx]
                y_test = y[test_idx]

                train_mask = ~np.isnan(y_train)
                test_mask = ~np.isnan(y_test)
                if not test_mask.any():
                    continue

                mn, mx = scale_ranges[col]

                if train_mask.sum() < min_train:
                    if train_mask.any():
                        fallback = float(np.nanmean(y_train[train_mask]))
                    else:
                        fallback = float(np.nanmean(y))
                    preds = np.full(test_mask.sum(), np.clip(fallback, mn, mx))
                else:
                    estimator = clone(model)
                    estimator.fit(X_train_scaled[train_mask], y_train[train_mask])
                    preds = estimator.predict(X_test_scaled[test_mask])
                    preds = np.clip(preds, mn, mx)

                target_frame = oof_predictions[model_name]
                target_frame.loc[test_idx[test_mask], col] = preds

    benchmark_path = OUT_DIR / "regularized_regression_benchmark_oof_tmp.csv"

    for model_name, pred_df in oof_predictions.items():
        pred_path = OUT_DIR / f"{model_name}_oof_predictions.csv"
        pred_df.to_csv(pred_path, index=False)
        metrics = hackathon_score(str(pred_path), verbose=False)
        summary_rows.append(
            {
                "model": model_name,
                "accuracy": metrics["accuracy"],
                "pearson_r": metrics["pearson_r"],
                "final_score": metrics["final_score"],
                "n_cols_scored": metrics["n_cols_scored"],
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["final_score", "pearson_r", "accuracy"], ascending=False
    ).reset_index(drop=True)
    summary_df.to_csv(OUT_DIR / "regularized_regression_benchmark.csv", index=False)

    best_model = summary_df.iloc[0]["model"]
    best_pred_df = deepcopy(oof_predictions[best_model])
    best_pred_df.to_csv(OUT_DIR / "best_regularized_oof_predictions.csv", index=False)

    # Kept for easy inspection during local runs.
    summary_df.to_csv(benchmark_path, index=False)

    return summary_df, oof_predictions, best_pred_df


def main():
    ap = argparse.ArgumentParser(description="Benchmark regularized regression models with CV.")
    ap.add_argument("--folds", type=int, default=5, help="Number of person-level CV folds.")
    ap.add_argument(
        "--min-train",
        type=int,
        default=10,
        help="Minimum observed training rows required for a target before using mean fallback.",
    )
    ap.add_argument(
        "--inner-cv",
        type=int,
        default=2,
        help="Inner CV folds for LassoCV / ElasticNetCV tuning.",
    )
    args = ap.parse_args()

    print("Loading engineered feature matrix...")
    feature_df, target_df, feature_cols, target_cols = load_xy()
    print(
        f"  People: {len(feature_df)} | Features: {len(feature_cols)} | Targets: {len(target_cols)}"
    )
    print(
        f"  CV folds: {args.folds} | Inner CV: {args.inner_cv} | "
        f"Min observed train rows: {args.min_train}"
    )

    summary_df, _, _ = evaluate_models(
        feature_df=feature_df,
        target_df=target_df,
        feature_cols=feature_cols,
        target_cols=target_cols,
        folds=args.folds,
        min_train=args.min_train,
        inner_cv=args.inner_cv,
    )

    print("\nRegularized regression benchmark complete.")
    print(summary_df.to_string(index=False))
    print(f"\nSaved summary to {OUT_DIR / 'regularized_regression_benchmark.csv'}")
    print(f"Saved best OOF predictions to {OUT_DIR / 'best_regularized_oof_predictions.csv'}")


if __name__ == "__main__":
    main()
