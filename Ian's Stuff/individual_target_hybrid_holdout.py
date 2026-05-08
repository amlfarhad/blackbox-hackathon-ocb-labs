"""
individual_target_hybrid_holdout.py - Per-question model selection/blending on a 70/30 holdout.

For each target question individually:
1. Create train-only out-of-fold predictions from:
   - Stage 1 RF + HGB baseline
   - Ridge baseline
2. Choose the best blend weight per target by the official score
   (accuracy + Pearson r on the inner OOF train data).
3. Refit both models on the full training split.
4. Predict the held-out test split and blend per target using the selected weight.

This targets better accuracy/correlation tradeoffs without grouping questions into
families.

Outputs:
    outputs/individual_target_hybrid_predictions.csv
    outputs/individual_target_hybrid_weights.csv
    outputs/individual_target_hybrid_summary.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import respondent_profile_score, score as hackathon_score  # noqa: E402
from persona_holdout_validation import fit_stage1_predict, load_merged_data  # noqa: E402


def fit_ridge_predict(
    X_train_raw: np.ndarray,
    Y_train: np.ndarray,
    X_eval_raw: np.ndarray,
    min_train: int,
) -> np.ndarray:
    """Fit RidgeCV independently for all targets and predict eval rows."""
    X_train_raw = np.where(np.isinf(X_train_raw), np.nan, X_train_raw)
    X_eval_raw = np.where(np.isinf(X_eval_raw), np.nan, X_eval_raw)

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    X_train = imputer.fit_transform(X_train_raw)
    X_eval = imputer.transform(X_eval_raw)
    X_train = scaler.fit_transform(X_train)
    X_eval = scaler.transform(X_eval)

    preds = np.full((X_eval.shape[0], Y_train.shape[1]), np.nan)
    alpha_grid = np.logspace(-3, 4, 10)

    for j in range(Y_train.shape[1]):
        y = Y_train[:, j]
        valid_mask = ~np.isnan(y)
        if valid_mask.sum() < min_train:
            preds[:, j] = np.nanmean(y) if valid_mask.any() else np.nan
            continue

        model = RidgeCV(alphas=alpha_grid)
        model.fit(X_train[valid_mask], y[valid_mask])
        raw_pred = model.predict(X_eval)

        observed = y[valid_mask]
        preds[:, j] = np.clip(raw_pred, float(np.nanmin(observed)), float(np.nanmax(observed)))

    return preds


def per_target_metric(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Return (accuracy, pearson_r, final_score) for one target."""
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    if mask.sum() < 5:
        return 0.0, 0.0, 0.0

    yt = y_true[mask]
    yp = y_pred[mask]

    scale_range = yt.max() - yt.min()
    if scale_range == 0:
        scale_range = 1.0
    acc = max(0.0, 1.0 - np.mean(np.abs(yp - yt)) / scale_range)

    if yt.std() < 1e-9 or yp.std() < 1e-9:
        r = 0.0
    else:
        r, _ = pearsonr(yp, yt)
        r = max(0.0, float(r))

    return acc, r, acc + r


def main():
    ap = argparse.ArgumentParser(description="Per-question hybrid model selection on a holdout split.")
    ap.add_argument("--test-size", type=float, default=0.30, help="Holdout fraction for the test split.")
    ap.add_argument("--min-train", type=int, default=10, help="Minimum labels per target before fallback.")
    ap.add_argument("--inner-folds", type=int, default=3, help="Inner CV folds on the training split.")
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

    print("\nBuilding train-only OOF predictions for per-target blending...")
    baseline_oof = np.full_like(Y_train, np.nan, dtype=float)
    ridge_oof = np.full_like(Y_train, np.nan, dtype=float)
    kf = KFold(n_splits=args.inner_folds, shuffle=True, random_state=42)

    for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X_train), start=1):
        print(f"  Inner fold {fold_idx}/{args.inner_folds}")
        baseline_val = fit_stage1_predict(
            X_train_raw=X_train[tr_idx],
            Y_train=Y_train[tr_idx],
            X_eval_raw=X_train[val_idx],
            min_train=args.min_train,
            random_state=42 + fold_idx,
            label=f"inner baseline fold {fold_idx}",
        )
        ridge_val = fit_ridge_predict(
            X_train_raw=X_train[tr_idx],
            Y_train=Y_train[tr_idx],
            X_eval_raw=X_train[val_idx],
            min_train=args.min_train,
        )
        baseline_oof[val_idx] = baseline_val
        ridge_oof[val_idx] = ridge_val

    candidate_weights = [0.0, 0.25, 0.5, 0.75, 1.0]
    weight_rows = []
    selected_weights = np.zeros(len(target_cols))

    print("\nSelecting best per-target blend weights...")
    for j, col in enumerate(target_cols):
        y_true = Y_train[:, j]
        best = None
        for w in candidate_weights:
            blended = w * baseline_oof[:, j] + (1.0 - w) * ridge_oof[:, j]
            acc, r, final = per_target_metric(y_true, blended)
            row = {
                "target": col,
                "baseline_weight": w,
                "ridge_weight": 1.0 - w,
                "accuracy": acc,
                "pearson_r": r,
                "final_score": final,
            }
            if best is None or final > best["final_score"] or (
                final == best["final_score"] and r > best["pearson_r"]
            ):
                best = row
        weight_rows.append(best)
        selected_weights[j] = best["baseline_weight"]

    weights_df = pd.DataFrame(weight_rows)
    weights_path = OUT_DIR / "individual_target_hybrid_weights.csv"
    weights_df.to_csv(weights_path, index=False)

    print("\nRefitting full models on the train split...")
    baseline_test = fit_stage1_predict(
        X_train_raw=X_train,
        Y_train=Y_train,
        X_eval_raw=X_test,
        min_train=args.min_train,
        random_state=42,
        label="full baseline test",
    )
    ridge_test = fit_ridge_predict(
        X_train_raw=X_train,
        Y_train=Y_train,
        X_eval_raw=X_test,
        min_train=args.min_train,
    )

    hybrid_test = np.full_like(baseline_test, np.nan)
    for j in range(len(target_cols)):
        w = selected_weights[j]
        hybrid_test[:, j] = w * baseline_test[:, j] + (1.0 - w) * ridge_test[:, j]

    hybrid_pred_df = pd.DataFrame(hybrid_test, columns=target_cols)
    hybrid_pred_df.insert(0, "person_id", test_df["person_id"].to_numpy())
    hybrid_path = OUT_DIR / "individual_target_hybrid_predictions.csv"
    hybrid_pred_df.to_csv(hybrid_path, index=False)

    baseline_pred_df = pd.DataFrame(baseline_test, columns=target_cols)
    baseline_pred_df.insert(0, "person_id", test_df["person_id"].to_numpy())
    baseline_path = OUT_DIR / "individual_target_hybrid_baseline_predictions.csv"
    baseline_pred_df.to_csv(baseline_path, index=False)

    ridge_pred_df = pd.DataFrame(ridge_test, columns=target_cols)
    ridge_pred_df.insert(0, "person_id", test_df["person_id"].to_numpy())
    ridge_path = OUT_DIR / "individual_target_hybrid_ridge_predictions.csv"
    ridge_pred_df.to_csv(ridge_path, index=False)

    summary_df = pd.DataFrame(
        [
            {
                "model": "stage1_baseline",
                **{k: v for k, v in hackathon_score(str(baseline_path), verbose=False).items() if k != "col_results"},
                **{k: v for k, v in respondent_profile_score(str(baseline_path), verbose=False).items() if k not in {"respondent_results", "n_respondents_scored"}},
            },
            {
                "model": "ridge",
                **{k: v for k, v in hackathon_score(str(ridge_path), verbose=False).items() if k != "col_results"},
                **{k: v for k, v in respondent_profile_score(str(ridge_path), verbose=False).items() if k not in {"respondent_results", "n_respondents_scored"}},
            },
            {
                "model": "individual_target_hybrid",
                **{k: v for k, v in hackathon_score(str(hybrid_path), verbose=False).items() if k != "col_results"},
                **{k: v for k, v in respondent_profile_score(str(hybrid_path), verbose=False).items() if k not in {"respondent_results", "n_respondents_scored"}},
            },
        ]
    )
    summary_path = OUT_DIR / "individual_target_hybrid_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\nIndividual-target hybrid holdout complete.")
    print(summary_df.to_string(index=False))
    print(f"\nSaved hybrid predictions -> {hybrid_path}")
    print(f"Saved weight table -> {weights_path}")
    print(f"Saved summary -> {summary_path}")


if __name__ == "__main__":
    main()
