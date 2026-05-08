"""
stage1_ml.py — Stage 1: Train RF + HistGradientBoosting on Survey 1+2 features
to predict Survey 3+4 targets. Outputs predictions + per-cell uncertainty estimates.

Usage:
    python scripts/stage1_ml.py
Outputs:
    outputs/stage1_predictions.csv   — (n_people × n_targets) predicted values
    outputs/stage1_uncertainty.csv   — (n_people × n_targets) RF tree std dev
    outputs/stage1_feature_importance.csv — (n_targets × n_features) importances
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
CSV_DIR = ROOT / "hackathon_dataset" / "personas_csv"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)


# ── Feature engineering helpers ───────────────────────────────────────────────
BIG5_DOMAINS = {
    "Extraversion":      [1, 6, 11, 16, 21, 26, 31, 36],
    "Agreeableness":     [2, 7, 12, 17, 22, 27, 32, 37, 42],
    "Conscientiousness": [3, 8, 13, 18, 23, 28, 33, 38, 43],
    "Neuroticism":       [4, 9, 14, 19, 24, 29, 34, 39],
    "Openness":          [5, 10, 15, 20, 25, 30, 35, 40, 41, 44],
}
REVERSED_ITEMS = {2, 6, 8, 9, 12, 18, 21, 23, 24, 27, 31, 34, 35, 37, 41, 43}


def load_survey(path: Path, skip_rows=(1, 2)) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=list(skip_rows), low_memory=False)
    df.columns = df.columns.str.strip()
    df["person_id"] = df["person_id"].astype(str).str.strip().str.lower()
    return df


def compute_big5(s1: pd.DataFrame) -> pd.DataFrame:
    """Return DataFrame with Big Five domain scores (index = person_id)."""
    rows = {"person_id": s1["person_id"].values}
    for domain, items in BIG5_DOMAINS.items():
        cols = [f"Big Five _{i}" for i in items if f"Big Five _{i}" in s1.columns]
        data = s1[cols].apply(pd.to_numeric, errors="coerce").copy()
        for item_num in items:
            col = f"Big Five _{item_num}"
            if col in data.columns and item_num in REVERSED_ITEMS:
                data[col] = 6 - data[col]
        rows[f"B5_{domain[:4]}"] = data.mean(axis=1).values
    return pd.DataFrame(rows)


def make_features(s1: pd.DataFrame, s2: pd.DataFrame) -> pd.DataFrame:
    """Merge S1 + S2, add Big Five subscores, return numeric feature matrix."""
    b5 = compute_big5(s1)

    # Numeric-only S1 (drop demographics Q11–Q24 which are categorical codes)
    s1_num = s1.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")
    s2_num = s2.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")

    feat = pd.concat(
        [s1["person_id"].reset_index(drop=True),
         s1_num.reset_index(drop=True),
         s2_num.reset_index(drop=True)],
        axis=1,
    )
    feat = feat.merge(b5, on="person_id", how="left")
    return feat


def make_targets(s3: pd.DataFrame, s4: pd.DataFrame) -> pd.DataFrame:
    """Combine S3 + S4 into a single target DataFrame."""
    s3_num = s3.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")
    s4_num = s4.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")

    # Prefix columns to avoid name collisions after concat
    s3_num.columns = ["S3__" + c for c in s3_num.columns]
    s4_num.columns = ["S4__" + c for c in s4_num.columns]

    targets = pd.concat(
        [s3["person_id"].reset_index(drop=True),
         s3_num.reset_index(drop=True),
         s4_num.reset_index(drop=True)],
        axis=1,
    )
    return targets


# ── Main training loop ────────────────────────────────────────────────────────
def train(uncertainty_pct: int = 30, n_jobs: int = -1, verbose: bool = True):
    """
    Train per-target RF + XGB models. Returns:
        predictions_df  — (n_people × n_targets) blended predictions
        uncertainty_df  — (n_people × n_targets) RF tree std
        importances_df  — (n_targets × n_features) RF feature importances
    """
    print("Loading surveys…")
    s1 = load_survey(CSV_DIR / "survey_1_numbers.csv")
    s2 = load_survey(CSV_DIR / "survey_2_numbers.csv")
    s3 = load_survey(CSV_DIR / "survey_3_numbers.csv")
    s4 = load_survey(CSV_DIR / "survey_4_numbers.csv")

    feat_df = make_features(s1, s2)
    tgt_df = make_targets(s3, s4)

    # Align on person_id (inner join — should all be 233)
    merged = feat_df.merge(tgt_df, on="person_id", how="inner")
    person_ids = merged["person_id"].values

    feature_cols = [c for c in feat_df.columns if c != "person_id"]
    target_cols = [c for c in tgt_df.columns if c != "person_id"]

    # Filter out columns not in `merged` (shouldn't happen with target/feature split, but safeguards `importances_df` columns)
    feature_cols = [c for c in feature_cols if c in merged.columns]
    target_cols = [c for c in target_cols if c in merged.columns]

    X_raw = merged[feature_cols].values.astype(float)
    Y_raw = merged[target_cols].values.astype(float)

    # Replace ±inf with NaN before imputation
    X_raw = np.where(np.isinf(X_raw), np.nan, X_raw)
    Y_raw = np.where(np.isinf(Y_raw), np.nan, Y_raw)

    # Impute features (median) — wraps to pandas to keep column names
    imputer = SimpleImputer(strategy="median").set_output(transform="pandas")
    X_df = imputer.fit_transform(pd.DataFrame(X_raw, columns=feature_cols))
    
    X = X_df.values
    feature_cols = X_df.columns.tolist()  # Updated to precisely matching columns

    n_people, n_features = X.shape
    n_targets = len(target_cols)
    print(f"  People: {n_people} | Features: {n_features} | Targets: {n_targets}")

    preds = np.full((n_people, n_targets), np.nan)
    uncerts = np.full((n_people, n_targets), np.nan)
    importances = np.zeros((n_targets, n_features))

    rf_kwargs = dict(n_estimators=200, max_features="sqrt", min_samples_leaf=3,
                     oob_score=False, n_jobs=n_jobs, random_state=42)
    # HistGradientBoostingRegressor: sklearn's native equivalent to XGBoost;
    # handles NaN natively, fast, no native deps.
    hgb_kwargs = dict(max_iter=200, learning_rate=0.05, max_depth=4,
                      min_samples_leaf=3, random_state=42)

    for j, col in enumerate(target_cols):
        y = Y_raw[:, j]
        valid_mask = ~np.isnan(y)

        if valid_mask.sum() < 10:
            # Not enough data — use column mean as fallback
            preds[:, j] = np.nanmean(y)
            uncerts[:, j] = np.nanstd(y)
            continue

        X_tr = X[valid_mask]
        y_tr = y[valid_mask]

        # ── RF ────────────────────────────────────────
        rf = RandomForestRegressor(**rf_kwargs)
        rf.fit(X_tr, y_tr)

        # Predict for ALL people (including those with NaN targets — the real test set)
        rf_pred = rf.predict(X)
        # Per-person uncertainty = std across individual trees
        tree_preds = np.array([t.predict(X) for t in rf.estimators_])  # (n_trees, n_people)
        rf_std = tree_preds.std(axis=0)

        # ── HistGradientBoosting (sklearn, no native deps) ────────────────
        try:
            hgb = HistGradientBoostingRegressor(**hgb_kwargs)
            hgb.fit(X_tr, y_tr)
            hgb_pred = hgb.predict(X)
        except Exception:
            hgb_pred = rf_pred  # fallback to RF if HGB fails

        # Blend: 50% RF + 50% HGB
        preds[:, j] = 0.5 * rf_pred + 0.5 * hgb_pred
        uncerts[:, j] = rf_std
        importances[j] = rf.feature_importances_

        if verbose and (j % 50 == 0 or j == n_targets - 1):
            print(f"  [{j+1}/{n_targets}] {col[:40]}")

    # ── Build output DataFrames ───────────────────────────────────────────────
    predictions_df = pd.DataFrame(preds, columns=target_cols)
    predictions_df.insert(0, "person_id", person_ids)

    uncertainty_df = pd.DataFrame(uncerts, columns=target_cols)
    uncertainty_df.insert(0, "person_id", person_ids)

    importances_df = pd.DataFrame(importances, index=target_cols, columns=feature_cols)

    return predictions_df, uncertainty_df, importances_df, target_cols, tgt_df


def main(uncertainty_pct: int = 30):
    predictions_df, uncertainty_df, importances_df, _, _ = train(uncertainty_pct)

    predictions_df.to_csv(OUT_DIR / "stage1_predictions.csv", index=False)
    uncertainty_df.to_csv(OUT_DIR / "stage1_uncertainty.csv", index=False)
    importances_df.to_csv(OUT_DIR / "stage1_feature_importance.csv")

    print(f"\n✅  Stage 1 complete.")
    print(f"    Predictions → {OUT_DIR / 'stage1_predictions.csv'}")
    print(f"    Uncertainty → {OUT_DIR / 'stage1_uncertainty.csv'}")
    print(f"    Importances → {OUT_DIR / 'stage1_feature_importance.csv'}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--uncertainty-pct", type=int, default=30,
                    help="Top N%% of tree-std to flag as uncertain (default 30)")
    args = ap.parse_args()
    main(args.uncertainty_pct)
