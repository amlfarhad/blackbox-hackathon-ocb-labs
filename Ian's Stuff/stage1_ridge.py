"""
stage1_ridge.py - Stage 1 Ridge regression baseline on Survey 1+2 features.

This is a linear baseline that uses the same engineered feature matrix as
stage1_ml.py, but fits a separate RidgeCV model for each Survey 3/4 target.

Outputs:
    outputs/ridge_predictions.csv
    outputs/ridge_coefficients.csv
    outputs/ridge_alpha_by_target.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

from stage1_ml import load_survey, make_features, make_targets, CSV_DIR  # noqa: E402


def load_data():
    s1 = load_survey(CSV_DIR / "survey_1_numbers.csv")
    s2 = load_survey(CSV_DIR / "survey_2_numbers.csv")
    s3 = load_survey(CSV_DIR / "survey_3_numbers.csv")
    s4 = load_survey(CSV_DIR / "survey_4_numbers.csv")

    feat_df = make_features(s1, s2)
    tgt_df = make_targets(s3, s4)
    merged = feat_df.merge(tgt_df, on="person_id", how="inner")

    feature_cols = [c for c in feat_df.columns if c != "person_id" and c in merged.columns]
    target_cols = [c for c in tgt_df.columns if c != "person_id" and c in merged.columns]
    return merged, feature_cols, target_cols


def preprocess_features(X_raw: np.ndarray) -> tuple[np.ndarray, SimpleImputer, StandardScaler]:
    X_raw = np.where(np.isinf(X_raw), np.nan, X_raw)
    # Keep all feature columns so coefficient vectors stay aligned with feature_cols.
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    X_imp = imputer.fit_transform(X_raw)
    X_scaled = scaler.fit_transform(X_imp)
    return X_scaled, imputer, scaler


def fit_ridge():
    print("Loading surveys...")
    merged, feature_cols, target_cols = load_data()

    person_ids = merged["person_id"].to_numpy()
    X_raw = merged[feature_cols].to_numpy(dtype=float)
    Y_raw = merged[target_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    X_scaled, _, _ = preprocess_features(X_raw)

    print(f"  People: {len(person_ids)} | Features: {len(feature_cols)} | Targets: {len(target_cols)}")

    preds = np.full((len(person_ids), len(target_cols)), np.nan)
    coefs = np.zeros((len(target_cols), len(feature_cols)))
    alpha_rows = []
    alpha_grid = np.logspace(-3, 4, 10)

    for j, col in enumerate(target_cols):
        y = Y_raw[:, j]
        valid_mask = ~np.isnan(y)

        observed = y[valid_mask]
        if valid_mask.sum() < 10:
            if observed.size:
                preds[:, j] = float(np.nanmean(observed))
            coefs[j] = 0.0
            alpha_rows.append({"target": col, "alpha": np.nan, "n_train": int(valid_mask.sum())})
            continue

        model = RidgeCV(alphas=alpha_grid)
        model.fit(X_scaled[valid_mask], y[valid_mask])

        raw_pred = model.predict(X_scaled)
        mn, mx = float(np.nanmin(observed)), float(np.nanmax(observed))
        preds[:, j] = np.clip(raw_pred, mn, mx)
        coefs[j] = model.coef_
        alpha_rows.append({"target": col, "alpha": float(model.alpha_), "n_train": int(valid_mask.sum())})

        if j % 50 == 0 or j == len(target_cols) - 1:
            print(f"  [{j+1}/{len(target_cols)}] {col[:40]}")

    predictions_df = pd.DataFrame(preds, columns=target_cols)
    predictions_df.insert(0, "person_id", person_ids)

    coef_df = pd.DataFrame(coefs, index=target_cols, columns=feature_cols)
    alpha_df = pd.DataFrame(alpha_rows)

    return predictions_df, coef_df, alpha_df


def main():
    predictions_df, coef_df, alpha_df = fit_ridge()

    pred_path = OUT_DIR / "ridge_predictions.csv"
    coef_path = OUT_DIR / "ridge_coefficients.csv"
    alpha_path = OUT_DIR / "ridge_alpha_by_target.csv"

    predictions_df.to_csv(pred_path, index=False)
    coef_df.to_csv(coef_path)
    alpha_df.to_csv(alpha_path, index=False)

    print("\nRidge baseline complete.")
    print(f"  Predictions -> {pred_path}")
    print(f"  Coefficients -> {coef_path}")
    print(f"  Alpha summary -> {alpha_path}")


if __name__ == "__main__":
    main()
