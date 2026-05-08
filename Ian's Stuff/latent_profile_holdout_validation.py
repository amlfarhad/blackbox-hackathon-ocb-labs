"""
latent_profile_holdout_validation.py - Learn and predict respondent-level latent profiles.

Idea:
1. Use Survey 1 + Survey 2 as input features.
2. Treat Survey 3 + Survey 4 as a whole response profile.
3. Learn latent factors of the response profile on the training split only.
4. Predict those latent factors from Survey 1 + Survey 2.
5. Reconstruct the full answer profile and evaluate both:
   - official hackathon metric
   - respondent-level whole-profile correlation

This is designed to improve respondent-level correlation by modeling the overall
answer pattern instead of each item independently.

Outputs:
    outputs/latent_profile_holdout_predictions.csv
    outputs/latent_profile_holdout_baseline_predictions.csv
    outputs/latent_profile_holdout_summary.csv
    outputs/latent_profile_holdout_component_search.csv
    outputs/latent_profile_holdout_respondent_results.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import respondent_profile_score, score as hackathon_score  # noqa: E402
from persona_holdout_validation import fit_stage1_predict, load_merged_data  # noqa: E402


def preprocess_features(X_train_raw: np.ndarray, X_eval_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median-impute and standardize X using train-only statistics."""
    X_train_raw = np.where(np.isinf(X_train_raw), np.nan, X_train_raw)
    X_eval_raw = np.where(np.isinf(X_eval_raw), np.nan, X_eval_raw)

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    X_train = imputer.fit_transform(X_train_raw)
    X_eval = imputer.transform(X_eval_raw)
    X_train = scaler.fit_transform(X_train)
    X_eval = scaler.transform(X_eval)
    return X_train, X_eval


def preprocess_targets(Y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Standardize Y by question using train-only stats and fill missing values with 0
    in the standardized space so PCA can be fit.
    """
    means = np.nanmean(Y_train, axis=0)
    means = np.where(np.isnan(means), 0.0, means)
    stds = np.nanstd(Y_train, axis=0)
    stds = np.where((stds < 1e-9) | np.isnan(stds), 1.0, stds)

    Y_std = (Y_train - means) / stds
    Y_filled = np.where(np.isnan(Y_std), 0.0, Y_std)
    return Y_filled, means, stds


def fit_latent_profile_model(
    X_train_raw: np.ndarray,
    Y_train: np.ndarray,
    X_eval_raw: np.ndarray,
    n_components: int,
) -> np.ndarray:
    """Fit PCA on train Y, Ridge on latent scores, and reconstruct Y for eval rows."""
    X_train, X_eval = preprocess_features(X_train_raw, X_eval_raw)
    Y_filled, means, stds = preprocess_targets(Y_train)

    max_components = min(n_components, X_train.shape[0] - 1, Y_filled.shape[1])
    max_components = max(1, max_components)

    pca = PCA(n_components=max_components, random_state=42)
    train_scores = pca.fit_transform(Y_filled)

    ridge = RidgeCV(alphas=np.logspace(-3, 4, 10))
    ridge.fit(X_train, train_scores)

    eval_scores = ridge.predict(X_eval)
    eval_recon_std = pca.inverse_transform(eval_scores)
    eval_recon = eval_recon_std * stds + means

    # Keep predictions inside train-observed ranges per target.
    for j in range(Y_train.shape[1]):
        observed = Y_train[:, j]
        observed = observed[~np.isnan(observed)]
        if observed.size:
            eval_recon[:, j] = np.clip(eval_recon[:, j], float(observed.min()), float(observed.max()))
        else:
            eval_recon[:, j] = np.nan

    return eval_recon


def compute_respondent_metric_from_frames(pred_df: pd.DataFrame, true_df: pd.DataFrame) -> float:
    """
    Lightweight in-memory respondent-level Pearson metric matching evaluate.py's
    z-scored-by-question diagnostic.
    """
    means = true_df.mean(axis=0, skipna=True)
    stds = true_df.std(axis=0, skipna=True).replace(0.0, 1.0).fillna(1.0)
    pred_z = (pred_df - means) / stds
    true_z = (true_df - means) / stds

    vals = []
    for i in range(len(pred_z)):
        yp = pred_z.iloc[i].to_numpy(dtype=float)
        yt = true_z.iloc[i].to_numpy(dtype=float)
        mask = ~(np.isnan(yp) | np.isnan(yt))
        if mask.sum() < 5:
            continue
        yp = yp[mask]
        yt = yt[mask]
        if yp.std() < 1e-9 or yt.std() < 1e-9:
            vals.append(0.0)
        else:
            vals.append(float(np.corrcoef(yp, yt)[0, 1]))
    return float(np.mean(vals)) if vals else 0.0


def choose_components(
    X_train_raw: np.ndarray,
    Y_train: np.ndarray,
    candidate_components: list[int],
) -> tuple[int, pd.DataFrame]:
    """Choose latent dimensionality via inner CV on respondent-level correlation."""
    inner = KFold(n_splits=3, shuffle=True, random_state=42)
    rows = []

    for n_components in candidate_components:
        fold_scores = []
        for fold_idx, (tr_idx, val_idx) in enumerate(inner.split(X_train_raw), start=1):
            preds = fit_latent_profile_model(
                X_train_raw=X_train_raw[tr_idx],
                Y_train=Y_train[tr_idx],
                X_eval_raw=X_train_raw[val_idx],
                n_components=n_components,
            )
            pred_df = pd.DataFrame(preds)
            true_df = pd.DataFrame(Y_train[val_idx])
            score_val = compute_respondent_metric_from_frames(pred_df, true_df)
            fold_scores.append(score_val)

        rows.append(
            {
                "n_components": n_components,
                "mean_respondent_pearson_r": float(np.mean(fold_scores)),
                "std_respondent_pearson_r": float(np.std(fold_scores)),
            }
        )

    search_df = pd.DataFrame(rows).sort_values(
        ["mean_respondent_pearson_r", "n_components"],
        ascending=[False, True],
    ).reset_index(drop=True)
    best_n = int(search_df.iloc[0]["n_components"])
    return best_n, search_df


def main():
    ap = argparse.ArgumentParser(description="Validate a latent respondent-profile model on a holdout split.")
    ap.add_argument("--test-size", type=float, default=0.30, help="Holdout fraction for the test split.")
    ap.add_argument("--min-train", type=int, default=10, help="Minimum labels per target for the Stage 1 baseline fallback.")
    args = ap.parse_args()

    merged, feature_cols, target_cols = load_merged_data()
    print(f"Loaded {len(merged)} people, {len(feature_cols)} features, {len(target_cols)} targets.")

    train_df, test_df = train_test_split(
        merged,
        test_size=args.test_size,
        random_state=42,
        shuffle=True,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    print(f"Train people: {len(train_df)} | Test people: {len(test_df)}")

    X_train = train_df[feature_cols].to_numpy(dtype=float)
    X_test = test_df[feature_cols].to_numpy(dtype=float)
    Y_train = train_df[target_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    candidate_components = [5, 10, 15, 20, 30, 40]
    candidate_components = [c for c in candidate_components if c < len(train_df)]
    print(f"Searching latent dimensions: {candidate_components}")
    best_n, search_df = choose_components(X_train, Y_train, candidate_components)
    search_path = OUT_DIR / "latent_profile_holdout_component_search.csv"
    search_df.to_csv(search_path, index=False)
    print(f"Selected {best_n} latent components based on respondent-level inner CV.")

    print("\nRunning latent-profile holdout prediction...")
    latent_preds = fit_latent_profile_model(
        X_train_raw=X_train,
        Y_train=Y_train,
        X_eval_raw=X_test,
        n_components=best_n,
    )

    latent_pred_df = pd.DataFrame(latent_preds, columns=target_cols)
    latent_pred_df.insert(0, "person_id", test_df["person_id"].to_numpy())
    latent_path = OUT_DIR / "latent_profile_holdout_predictions.csv"
    latent_pred_df.to_csv(latent_path, index=False)

    print("Running Stage 1 baseline on the same holdout split for comparison...")
    baseline_preds = fit_stage1_predict(
        X_train_raw=X_train,
        Y_train=Y_train,
        X_eval_raw=X_test,
        min_train=args.min_train,
        random_state=42,
        label="stage1 baseline holdout",
    )
    baseline_pred_df = pd.DataFrame(baseline_preds, columns=target_cols)
    baseline_pred_df.insert(0, "person_id", test_df["person_id"].to_numpy())
    baseline_path = OUT_DIR / "latent_profile_holdout_baseline_predictions.csv"
    baseline_pred_df.to_csv(baseline_path, index=False)

    latent_metrics = hackathon_score(str(latent_path), verbose=False)
    baseline_metrics = hackathon_score(str(baseline_path), verbose=False)
    latent_resp = respondent_profile_score(str(latent_path), verbose=False)
    baseline_resp = respondent_profile_score(str(baseline_path), verbose=False)

    summary_df = pd.DataFrame(
        [
            {
                "model": "stage1_baseline",
                "accuracy": baseline_metrics["accuracy"],
                "pearson_r": baseline_metrics["pearson_r"],
                "final_score": baseline_metrics["final_score"],
                "mean_respondent_pearson_r": baseline_resp["mean_respondent_pearson_r"],
                "median_respondent_pearson_r": baseline_resp["median_respondent_pearson_r"],
                "mean_respondent_cosine": baseline_resp["mean_respondent_cosine"],
                "n_cols_scored": baseline_metrics["n_cols_scored"],
                "n_latent_components": np.nan,
            },
            {
                "model": "latent_profile",
                "accuracy": latent_metrics["accuracy"],
                "pearson_r": latent_metrics["pearson_r"],
                "final_score": latent_metrics["final_score"],
                "mean_respondent_pearson_r": latent_resp["mean_respondent_pearson_r"],
                "median_respondent_pearson_r": latent_resp["median_respondent_pearson_r"],
                "mean_respondent_cosine": latent_resp["mean_respondent_cosine"],
                "n_cols_scored": latent_metrics["n_cols_scored"],
                "n_latent_components": best_n,
            },
        ]
    )
    summary_path = OUT_DIR / "latent_profile_holdout_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    respondent_rows = []
    for model_name, path in [
        ("stage1_baseline", baseline_path),
        ("latent_profile", latent_path),
    ]:
        res = respondent_profile_score(str(path), verbose=False)
        for row in res["respondent_results"]:
            row["model"] = model_name
            respondent_rows.append(row)
    respondent_df = pd.DataFrame(respondent_rows)
    respondent_path = OUT_DIR / "latent_profile_holdout_respondent_results.csv"
    respondent_df.to_csv(respondent_path, index=False)

    print("\nLatent profile holdout complete.")
    print(summary_df.to_string(index=False))
    print(f"\nSaved latent predictions -> {latent_path}")
    print(f"Saved baseline predictions -> {baseline_path}")
    print(f"Saved component search -> {search_path}")
    print(f"Saved summary -> {summary_path}")
    print(f"Saved respondent diagnostics -> {respondent_path}")


if __name__ == "__main__":
    main()
