"""
subset_survey_experiments.py - Compare survey-subset prediction setups.

Experiments:
1. Survey 1 + 2 -> Survey 3
2. Survey 1 + 2 -> Survey 4
3. Survey 1 + 2 + 3 -> Survey 4

Each experiment uses the current Stage 1 RF + HGB blend on a 70/30 holdout split
so we can see whether narrowing the task or adding Survey 3 boosts correlation.

Outputs:
    outputs/subset_experiment_results.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import score as hackathon_score  # noqa: E402
from persona_holdout_validation import fit_stage1_predict  # noqa: E402
from stage1_ml import CSV_DIR, load_survey, make_features  # noqa: E402


def load_surveys() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    s1 = load_survey(CSV_DIR / "survey_1_numbers.csv")
    s2 = load_survey(CSV_DIR / "survey_2_numbers.csv")
    s3 = load_survey(CSV_DIR / "survey_3_numbers.csv")
    s4 = load_survey(CSV_DIR / "survey_4_numbers.csv")
    return s1, s2, s3, s4


def make_prefixed_numeric(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    numeric = df.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")
    numeric.columns = [f"{prefix}{c}" for c in numeric.columns]
    out = pd.concat([df[["person_id"]].reset_index(drop=True), numeric.reset_index(drop=True)], axis=1)
    return out


def evaluate_setup(
    feature_df: pd.DataFrame,
    target_df: pd.DataFrame,
    label: str,
    test_size: float,
    min_train: int,
) -> dict:
    merged = feature_df.merge(target_df, on="person_id", how="inner")
    feature_cols = [c for c in feature_df.columns if c != "person_id" and c in merged.columns]
    target_cols = [c for c in target_df.columns if c != "person_id" and c in merged.columns]

    train_df, test_df = train_test_split(
        merged,
        test_size=test_size,
        random_state=42,
        shuffle=True,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    X_train = train_df[feature_cols].to_numpy(dtype=float)
    X_test = test_df[feature_cols].to_numpy(dtype=float)
    Y_train = train_df[target_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    preds = fit_stage1_predict(
        X_train_raw=X_train,
        Y_train=Y_train,
        X_eval_raw=X_test,
        min_train=min_train,
        random_state=42,
        label=label,
    )

    pred_df = pd.DataFrame(preds, columns=target_cols)
    pred_df.insert(0, "person_id", test_df["person_id"].to_numpy())
    out_path = OUT_DIR / f"{label.replace(' ', '_').replace('+', 'plus').replace('->', 'to').lower()}_predictions.csv"
    pred_df.to_csv(out_path, index=False)
    metrics = hackathon_score(str(out_path), verbose=False)

    return {
        "experiment": label,
        "train_people": len(train_df),
        "test_people": len(test_df),
        "n_features": len(feature_cols),
        "n_targets": len(target_cols),
        "accuracy": metrics["accuracy"],
        "pearson_r": metrics["pearson_r"],
        "final_score": metrics["final_score"],
        "n_cols_scored": metrics["n_cols_scored"],
        "predictions_path": str(out_path),
    }


def main():
    ap = argparse.ArgumentParser(description="Compare survey-subset prediction setups.")
    ap.add_argument("--test-size", type=float, default=0.30, help="Holdout fraction for the test split.")
    ap.add_argument("--min-train", type=int, default=10, help="Minimum observed labels per target before fallback.")
    args = ap.parse_args()

    s1, s2, s3, s4 = load_surveys()

    base_features = make_features(s1, s2)
    s3_targets = make_prefixed_numeric(s3, "S3__")
    s4_targets = make_prefixed_numeric(s4, "S4__")
    s3_features = make_prefixed_numeric(s3, "S3F__")
    s123_features = base_features.merge(s3_features, on="person_id", how="inner")

    results = []
    print("Running Survey 1+2 -> Survey 3...")
    results.append(
        evaluate_setup(
            feature_df=base_features,
            target_df=s3_targets,
            label="S1+S2 -> S3",
            test_size=args.test_size,
            min_train=args.min_train,
        )
    )

    print("\nRunning Survey 1+2 -> Survey 4...")
    results.append(
        evaluate_setup(
            feature_df=base_features,
            target_df=s4_targets,
            label="S1+S2 -> S4",
            test_size=args.test_size,
            min_train=args.min_train,
        )
    )

    print("\nRunning Survey 1+2+3 -> Survey 4...")
    results.append(
        evaluate_setup(
            feature_df=s123_features,
            target_df=s4_targets,
            label="S1+S2+S3 -> S4",
            test_size=args.test_size,
            min_train=args.min_train,
        )
    )

    results_df = pd.DataFrame(results).sort_values(["pearson_r", "final_score"], ascending=False).reset_index(drop=True)
    out_path = OUT_DIR / "subset_experiment_results.csv"
    results_df.to_csv(out_path, index=False)

    print("\nSubset experiment results:")
    print(results_df[["experiment", "accuracy", "pearson_r", "final_score", "n_targets", "n_cols_scored"]].to_string(index=False))
    print(f"\nSaved summary -> {out_path}")


if __name__ == "__main__":
    main()
