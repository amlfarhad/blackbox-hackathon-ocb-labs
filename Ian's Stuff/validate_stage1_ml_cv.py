"""
validate_stage1_ml_cv.py - Cross-validate the Stage 1 RF + HGB regression stack.

This script evaluates the current Stage 1 model the right way for pre-LLM
validation: it creates out-of-fold predictions for held-out people, then scores
those predictions with the same hackathon metric used elsewhere in the repo.

Outputs:
    outputs/stage1_cv_predictions.csv
    outputs/stage1_cv_summary.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))

from stage1_ml import load_survey, make_features, make_targets, CSV_DIR  # noqa: E402
from evaluate import score as hackathon_score  # noqa: E402


def load_xy() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load the aligned feature matrix, target matrix, and person IDs."""
    s1 = load_survey(CSV_DIR / "survey_1_numbers.csv")
    s2 = load_survey(CSV_DIR / "survey_2_numbers.csv")
    s3 = load_survey(CSV_DIR / "survey_3_numbers.csv")
    s4 = load_survey(CSV_DIR / "survey_4_numbers.csv")

    feat_df = make_features(s1, s2)
    tgt_df = make_targets(s3, s4)
    merged = feat_df.merge(tgt_df, on="person_id", how="inner")

    feature_cols = [c for c in feat_df.columns if c != "person_id" and c in merged.columns]
    target_cols = [c for c in tgt_df.columns if c != "person_id" and c in merged.columns]

    X = merged[feature_cols].to_numpy(dtype=float)
    Y = merged[target_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    person_ids = merged["person_id"].to_numpy()
    return X, Y, person_ids, target_cols


def fit_stage1_fold(
    X_train_raw: np.ndarray,
    X_test_raw: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
) -> np.ndarray:
    """Fit the Stage 1 blend for one target on one fold and predict the held-out people."""
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_train = imputer.fit_transform(np.where(np.isinf(X_train_raw), np.nan, X_train_raw))
    X_test = imputer.transform(np.where(np.isinf(X_test_raw), np.nan, X_test_raw))

    rf = RandomForestRegressor(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=3,
        oob_score=False,
        n_jobs=-1,
        random_state=random_state,
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    try:
        hgb = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=3,
            random_state=random_state,
        )
        hgb.fit(X_train, y_train)
        hgb_pred = hgb.predict(X_test)
    except Exception:
        hgb_pred = rf_pred

    return 0.5 * rf_pred + 0.5 * hgb_pred


def validate_stage1_split(test_size: float, min_train: int) -> tuple[pd.DataFrame, dict]:
    """Create test split predictions for the current Stage 1 stack."""
    X, Y, person_ids, target_cols = load_xy()
    print(f"Loaded {len(person_ids)} people, {X.shape[1]} features, {len(target_cols)} targets.")

    oof_preds = np.full_like(Y, np.nan, dtype=float)
    train_idx, test_idx = train_test_split(np.arange(len(X)), test_size=test_size, random_state=42)

    print(f"\nTraining on {len(train_idx)} people ({(1-test_size)*100:.0f}%), Evaluating on {len(test_idx)} people ({test_size*100:.0f}%)")
    X_train_raw = X[train_idx]
    X_test_raw = X[test_idx]

    for j, col in enumerate(target_cols):
        y_train_full = Y[train_idx, j]
        y_test_full = Y[test_idx, j]

        train_mask = ~np.isnan(y_train_full)
        test_mask = ~np.isnan(y_test_full)
        if not test_mask.any():
            continue

        if train_mask.sum() < min_train:
            fallback = float(np.nanmean(y_train_full[train_mask])) if train_mask.any() else float(np.nanmean(Y[:, j]))
            oof_preds[test_idx[test_mask], j] = fallback
            continue

        preds = fit_stage1_fold(
            X_train_raw=X_train_raw[train_mask],
            X_test_raw=X_test_raw[test_mask],
            y_train=y_train_full[train_mask],
            random_state=42,
        )

        observed = y_train_full[train_mask]
        if observed.size:
            preds = np.clip(preds, float(np.nanmin(observed)), float(np.nanmax(observed)))
        oof_preds[test_idx[test_mask], j] = preds

        if j % 75 == 0 or j == len(target_cols) - 1:
            print(f"  [{j+1}/{len(target_cols)}] {col[:40]}")

    pred_df = pd.DataFrame(oof_preds, columns=target_cols)
    pred_df.insert(0, "person_id", person_ids)

    out_path = OUT_DIR / "stage1_cv_predictions.csv"
    pred_df.to_csv(out_path, index=False)
    metrics = hackathon_score(str(out_path), verbose=False)

    summary = {
        "test_size": test_size,
        "min_train": min_train,
        "accuracy": metrics["accuracy"],
        "pearson_r": metrics["pearson_r"],
        "final_score": metrics["final_score"],
        "n_cols_scored": metrics["n_cols_scored"],
    }
    pd.DataFrame([summary]).to_csv(OUT_DIR / "stage1_cv_summary.csv", index=False)
    return pred_df, summary


def main():
    ap = argparse.ArgumentParser(description="Validate Stage 1 RF + HGB predictions (Train/Test Split).")
    ap.add_argument("--test-size", type=float, default=0.3, help="Fraction of people to hold out for testing (default: 0.3).")
    ap.add_argument(
        "--min-train",
        type=int,
        default=10,
        help="Minimum observed training rows required for a target before fallback to the mean.",
    )
    args = ap.parse_args()

    _, summary = validate_stage1_split(test_size=args.test_size, min_train=args.min_train)

    print("\nStage 1 CV validation complete.")
    print(
        f"  Accuracy: {summary['accuracy']:.4f} | "
        f"Pearson r: {summary['pearson_r']:.4f} | "
        f"Final: {summary['final_score']:.4f}"
    )
    print(f"  Columns scored: {summary['n_cols_scored']}")
    print(f"  Predictions -> {OUT_DIR / 'stage1_cv_predictions.csv'}")
    print(f"  Summary -> {OUT_DIR / 'stage1_cv_summary.csv'}")


if __name__ == "__main__":
    main()
