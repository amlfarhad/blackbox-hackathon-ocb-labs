"""
persona_cv_validation.py - Cross-validate persona-augmented Stage 1 predictions.

For each fold:
1. Fit the Stage 1 RF + HGB regression stack on the training people.
2. Generate train-side prediction signatures and test-side baseline predictions.
3. Fit personas on the training signatures only.
4. Add soft persona weights to the feature matrix.
5. Refit Stage 1 on original features + persona weights.
6. Compare baseline vs persona-augmented predictions on the held-out fold.

Outputs:
    outputs/persona_cv_baseline_oof_predictions.csv
    outputs/persona_cv_oof_predictions.csv
    outputs/persona_cv_results.csv
    outputs/persona_cv_fold_results.csv
    outputs/persona_cv_assignments.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import score as hackathon_score  # noqa: E402
from persona_holdout_validation import (  # noqa: E402
    build_persona_features,
    choose_persona_count,
    fit_stage1_predict,
    load_merged_data,
)


def score_prediction_frame(pred_df: pd.DataFrame, out_name: str) -> dict:
    """Persist a prediction frame and score it with the repo metric."""
    path = OUT_DIR / out_name
    pred_df.to_csv(path, index=False)
    return hackathon_score(str(path), verbose=False)


def main():
    ap = argparse.ArgumentParser(description="Cross-validate persona-augmented Stage 1 predictions.")
    ap.add_argument("--folds", type=int, default=3, help="Number of person-level CV folds.")
    ap.add_argument(
        "--min-train",
        type=int,
        default=10,
        help="Minimum observed labels per target before fallback to the mean.",
    )
    args = ap.parse_args()

    merged, feature_cols, target_cols = load_merged_data()
    print(f"Loaded {len(merged)} people, {len(feature_cols)} features, {len(target_cols)} targets.")

    person_ids = merged["person_id"].to_numpy()
    X = merged[feature_cols].to_numpy(dtype=float)
    Y = merged[target_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    baseline_oof = pd.DataFrame({"person_id": person_ids})
    persona_oof = pd.DataFrame({"person_id": person_ids})
    for col in target_cols:
        baseline_oof[col] = np.nan
        persona_oof[col] = np.nan

    fold_rows = []
    assignment_rows = []
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=42)

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X), start=1):
        print(f"\nFold {fold_idx}/{args.folds}")
        X_train = X[train_idx]
        X_test = X[test_idx]
        Y_train = Y[train_idx]

        baseline_test_preds = fit_stage1_predict(
            X_train_raw=X_train,
            Y_train=Y_train,
            X_eval_raw=X_test,
            min_train=args.min_train,
            random_state=42 + fold_idx,
            label=f"fold {fold_idx} baseline test",
        )
        baseline_train_preds = fit_stage1_predict(
            X_train_raw=X_train,
            Y_train=Y_train,
            X_eval_raw=X_train,
            min_train=args.min_train,
            random_state=42 + fold_idx,
            label=f"fold {fold_idx} train signatures",
        )

        best_k, silhouette_df = choose_persona_count(baseline_train_preds)
        print(f"  Fold {fold_idx}: selected {best_k} personas")

        persona_train_df, persona_test_df, _ = build_persona_features(
            signature_train=baseline_train_preds,
            signature_eval=baseline_test_preds,
            n_clusters=best_k,
        )

        persona_weight_cols = [c for c in persona_train_df.columns if c.startswith("persona_w_")]
        X_train_persona = np.hstack([X_train, persona_train_df[persona_weight_cols].to_numpy(dtype=float)])
        X_test_persona = np.hstack([X_test, persona_test_df[persona_weight_cols].to_numpy(dtype=float)])

        persona_test_preds = fit_stage1_predict(
            X_train_raw=X_train_persona,
            Y_train=Y_train,
            X_eval_raw=X_test_persona,
            min_train=args.min_train,
            random_state=123 + fold_idx,
            label=f"fold {fold_idx} persona test",
        )

        baseline_oof.loc[test_idx, target_cols] = baseline_test_preds
        persona_oof.loc[test_idx, target_cols] = persona_test_preds

        fold_baseline_df = pd.DataFrame(baseline_test_preds, columns=target_cols)
        fold_baseline_df.insert(0, "person_id", person_ids[test_idx])
        fold_persona_df = pd.DataFrame(persona_test_preds, columns=target_cols)
        fold_persona_df.insert(0, "person_id", person_ids[test_idx])

        baseline_metrics = score_prediction_frame(
            fold_baseline_df,
            f"persona_cv_fold{fold_idx}_baseline_predictions.csv",
        )
        persona_metrics = score_prediction_frame(
            fold_persona_df,
            f"persona_cv_fold{fold_idx}_persona_predictions.csv",
        )

        fold_rows.extend(
            [
                {
                    "fold": fold_idx,
                    "model": "baseline_stage1",
                    "accuracy": baseline_metrics["accuracy"],
                    "pearson_r": baseline_metrics["pearson_r"],
                    "final_score": baseline_metrics["final_score"],
                    "n_cols_scored": baseline_metrics["n_cols_scored"],
                    "n_personas": best_k,
                },
                {
                    "fold": fold_idx,
                    "model": "persona_augmented_stage1",
                    "accuracy": persona_metrics["accuracy"],
                    "pearson_r": persona_metrics["pearson_r"],
                    "final_score": persona_metrics["final_score"],
                    "n_cols_scored": persona_metrics["n_cols_scored"],
                    "n_personas": best_k,
                },
            ]
        )

        top_weight = persona_test_df[persona_weight_cols].max(axis=1).to_numpy()
        assignment_rows.extend(
            [
                {
                    "fold": fold_idx,
                    "person_id": pid,
                    "persona_cluster": int(cluster),
                    "top_persona_weight": float(weight),
                    "n_personas": best_k,
                }
                for pid, cluster, weight in zip(
                    person_ids[test_idx],
                    persona_test_df["persona_cluster"].to_numpy(),
                    top_weight,
                )
            ]
        )

        silhouette_df.to_csv(OUT_DIR / f"persona_cv_fold{fold_idx}_silhouette.csv", index=False)

    baseline_oof_path = OUT_DIR / "persona_cv_baseline_oof_predictions.csv"
    persona_oof_path = OUT_DIR / "persona_cv_oof_predictions.csv"
    baseline_oof.to_csv(baseline_oof_path, index=False)
    persona_oof.to_csv(persona_oof_path, index=False)

    overall_baseline = hackathon_score(str(baseline_oof_path), verbose=False)
    overall_persona = hackathon_score(str(persona_oof_path), verbose=False)

    results_df = pd.DataFrame(
        [
            {
                "model": "baseline_stage1",
                "accuracy": overall_baseline["accuracy"],
                "pearson_r": overall_baseline["pearson_r"],
                "final_score": overall_baseline["final_score"],
                "n_cols_scored": overall_baseline["n_cols_scored"],
                "folds": args.folds,
            },
            {
                "model": "persona_augmented_stage1",
                "accuracy": overall_persona["accuracy"],
                "pearson_r": overall_persona["pearson_r"],
                "final_score": overall_persona["final_score"],
                "n_cols_scored": overall_persona["n_cols_scored"],
                "folds": args.folds,
            },
        ]
    )
    fold_results_df = pd.DataFrame(fold_rows)
    assignments_df = pd.DataFrame(assignment_rows)

    results_df.to_csv(OUT_DIR / "persona_cv_results.csv", index=False)
    fold_results_df.to_csv(OUT_DIR / "persona_cv_fold_results.csv", index=False)
    assignments_df.to_csv(OUT_DIR / "persona_cv_assignments.csv", index=False)

    print("\nPersona CV complete.")
    print(results_df.to_string(index=False))
    print(f"\nSaved baseline OOF predictions -> {baseline_oof_path}")
    print(f"Saved persona OOF predictions -> {persona_oof_path}")
    print(f"Saved overall results -> {OUT_DIR / 'persona_cv_results.csv'}")
    print(f"Saved fold results -> {OUT_DIR / 'persona_cv_fold_results.csv'}")
    print(f"Saved persona assignments -> {OUT_DIR / 'persona_cv_assignments.csv'}")


if __name__ == "__main__":
    main()
