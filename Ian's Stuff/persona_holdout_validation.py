"""
persona_holdout_validation.py - Build personas from Stage 1 predictions and run
a 70/30 holdout evaluation.

Pipeline:
1. Split people into a 70/30 train/test holdout.
2. Fit the current Stage 1 RF + HGB stack on the training people only.
3. Use the Stage 1 prediction vectors as persona signatures.
4. Fit KMeans personas on the training signatures only.
5. Convert persona distances into soft membership weights for both train/test.
6. Refit Stage 1 on original features + persona features.
7. Compare baseline vs persona-augmented holdout performance.

Outputs:
    outputs/holdout_baseline_predictions.csv
    outputs/holdout_persona_predictions.csv
    outputs/holdout_persona_summary.csv
    outputs/holdout_persona_assignments.csv
    outputs/holdout_persona_results.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))

from stage1_ml import load_survey, make_features, make_targets, CSV_DIR  # noqa: E402
from evaluate import score as hackathon_score  # noqa: E402


def load_merged_data() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Load aligned Survey 1/2 features with Survey 3/4 targets."""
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


def impute_features(X_train_raw: np.ndarray, X_eval_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median-impute feature matrices using train-only statistics."""
    X_train_raw = np.where(np.isinf(X_train_raw), np.nan, X_train_raw)
    X_eval_raw = np.where(np.isinf(X_eval_raw), np.nan, X_eval_raw)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_train = imputer.fit_transform(X_train_raw)
    X_eval = imputer.transform(X_eval_raw)
    return X_train, X_eval


def fit_stage1_predict(
    X_train_raw: np.ndarray,
    Y_train: np.ndarray,
    X_eval_raw: np.ndarray,
    min_train: int,
    random_state: int,
    label: str,
) -> np.ndarray:
    """Fit the Stage 1 RF + HGB blend on the train split and predict for eval rows."""
    X_train, X_eval = impute_features(X_train_raw, X_eval_raw)
    n_targets = Y_train.shape[1]
    preds = np.full((X_eval.shape[0], n_targets), np.nan)

    rf_kwargs = dict(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=3,
        oob_score=False,
        n_jobs=-1,
        random_state=random_state,
    )
    hgb_kwargs = dict(
        max_iter=200,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=3,
        random_state=random_state,
    )

    for j in range(n_targets):
        y = Y_train[:, j]
        valid_mask = ~np.isnan(y)

        if valid_mask.sum() < min_train:
            preds[:, j] = np.nanmean(y) if valid_mask.any() else np.nan
            continue

        y_tr = y[valid_mask]
        X_tr = X_train[valid_mask]

        rf = RandomForestRegressor(**rf_kwargs)
        rf.fit(X_tr, y_tr)
        rf_pred = rf.predict(X_eval)

        try:
            hgb = HistGradientBoostingRegressor(**hgb_kwargs)
            hgb.fit(X_tr, y_tr)
            hgb_pred = hgb.predict(X_eval)
        except Exception:
            hgb_pred = rf_pred

        blended = 0.5 * rf_pred + 0.5 * hgb_pred
        preds[:, j] = np.clip(blended, float(np.nanmin(y_tr)), float(np.nanmax(y_tr)))

        if j % 75 == 0 or j == n_targets - 1:
            print(f"  {label}: [{j+1}/{n_targets}]")

    return preds


def choose_persona_count(signature_train: np.ndarray, min_k: int = 4, max_k: int = 8) -> tuple[int, pd.DataFrame]:
    """Choose persona count via silhouette score on the train signatures."""
    signature_train = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(signature_train)
    scaler = StandardScaler()
    sig_scaled = scaler.fit_transform(signature_train)

    rows = []
    best_k = min_k
    best_score = -np.inf

    max_k = min(max_k, len(signature_train) - 1)
    for k in range(min_k, max_k + 1):
        model = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = model.fit_predict(sig_scaled)
        score = silhouette_score(sig_scaled, labels)
        rows.append({"k": k, "silhouette": float(score)})
        if score > best_score:
            best_score = score
            best_k = k

    return best_k, pd.DataFrame(rows)


def softmax_negative_distances(distances: np.ndarray, temperature: float) -> np.ndarray:
    """Convert KMeans distances to soft persona weights."""
    logits = -distances / max(temperature, 1e-6)
    logits = logits - logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=1, keepdims=True)


def build_persona_features(
    signature_train: np.ndarray,
    signature_eval: np.ndarray,
    n_clusters: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit personas on train signatures and return soft membership features."""
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    signature_train = imputer.fit_transform(signature_train)
    signature_eval = imputer.transform(signature_eval)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(signature_train)
    eval_scaled = scaler.transform(signature_eval)

    kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=42)
    train_labels = kmeans.fit_predict(train_scaled)
    eval_labels = kmeans.predict(eval_scaled)

    train_dist = kmeans.transform(train_scaled)
    eval_dist = kmeans.transform(eval_scaled)
    temperature = float(np.median(train_dist[train_dist > 0])) if np.any(train_dist > 0) else 1.0

    train_weights = softmax_negative_distances(train_dist, temperature)
    eval_weights = softmax_negative_distances(eval_dist, temperature)

    weight_cols = [f"persona_w_{i}" for i in range(n_clusters)]
    train_df = pd.DataFrame(train_weights, columns=weight_cols)
    eval_df = pd.DataFrame(eval_weights, columns=weight_cols)
    train_df["persona_cluster"] = train_labels
    eval_df["persona_cluster"] = eval_labels

    centroid_df = pd.DataFrame(kmeans.cluster_centers_, columns=[f"sig_{i}" for i in range(signature_train.shape[1])])
    centroid_df.insert(0, "persona_cluster", np.arange(n_clusters))
    return train_df, eval_df, centroid_df


def summarize_personas(
    feature_train_df: pd.DataFrame,
    persona_train_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create a light persona summary for interpretation."""
    summary = pd.concat([feature_train_df.reset_index(drop=True), persona_train_df.reset_index(drop=True)], axis=1)
    big5_cols = [c for c in feature_train_df.columns if c.startswith("B5_")]
    group = summary.groupby("persona_cluster")

    rows = []
    for cluster_id, frame in group:
        row = {"persona_cluster": int(cluster_id), "n_people": int(len(frame))}
        for col in big5_cols:
            row[col] = float(frame[col].mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("persona_cluster").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description="Validate personas on a 70/30 holdout split.")
    ap.add_argument("--test-size", type=float, default=0.30, help="Holdout fraction for the test split.")
    ap.add_argument("--min-train", type=int, default=10, help="Minimum observed labels per target before fallback.")
    args = ap.parse_args()

    merged, feature_cols, target_cols = load_merged_data()
    print(f"Loaded {len(merged)} people, {len(feature_cols)} features, {len(target_cols)} targets.")

    train_df, test_df = train_test_split(merged, test_size=args.test_size, random_state=42, shuffle=True)
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    print(f"Train people: {len(train_df)} | Test people: {len(test_df)}")

    X_train = train_df[feature_cols].to_numpy(dtype=float)
    X_test = test_df[feature_cols].to_numpy(dtype=float)
    Y_train = train_df[target_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    print("\nStep 1: baseline Stage 1 holdout fit...")
    baseline_test_preds = fit_stage1_predict(
        X_train_raw=X_train,
        Y_train=Y_train,
        X_eval_raw=X_test,
        min_train=args.min_train,
        random_state=42,
        label="baseline test",
    )
    baseline_train_preds = fit_stage1_predict(
        X_train_raw=X_train,
        Y_train=Y_train,
        X_eval_raw=X_train,
        min_train=args.min_train,
        random_state=42,
        label="baseline train signatures",
    )

    baseline_pred_df = pd.DataFrame(baseline_test_preds, columns=target_cols)
    baseline_pred_df.insert(0, "person_id", test_df["person_id"].to_numpy())
    baseline_path = OUT_DIR / "holdout_baseline_predictions.csv"
    baseline_pred_df.to_csv(baseline_path, index=False)
    baseline_metrics = hackathon_score(str(baseline_path), verbose=False)

    print("Step 2: fit personas from baseline prediction signatures...")
    best_k, silhouette_df = choose_persona_count(baseline_train_preds)
    print(f"  Selected {best_k} personas from train signatures.")

    persona_train_df, persona_test_df, _ = build_persona_features(
        signature_train=baseline_train_preds,
        signature_eval=baseline_test_preds,
        n_clusters=best_k,
    )

    persona_assignments = pd.concat(
        [
            pd.DataFrame({"person_id": train_df["person_id"], "split": "train"}),
            pd.DataFrame({"person_id": test_df["person_id"], "split": "test"}),
        ],
        axis=0,
        ignore_index=True,
    )
    persona_features_all = pd.concat([persona_train_df, persona_test_df], axis=0, ignore_index=True)
    persona_assignments = pd.concat([persona_assignments, persona_features_all], axis=1)
    persona_assignments.to_csv(OUT_DIR / "holdout_persona_assignments.csv", index=False)

    persona_summary = summarize_personas(train_df[feature_cols], persona_train_df)
    persona_summary.to_csv(OUT_DIR / "holdout_persona_summary.csv", index=False)
    silhouette_df.to_csv(OUT_DIR / "holdout_persona_silhouette.csv", index=False)

    persona_feature_cols = [c for c in persona_train_df.columns if c.startswith("persona_w_")]
    X_train_persona = np.hstack([X_train, persona_train_df[persona_feature_cols].to_numpy(dtype=float)])
    X_test_persona = np.hstack([X_test, persona_test_df[persona_feature_cols].to_numpy(dtype=float)])

    print("Step 3: persona-augmented Stage 1 holdout fit...")
    persona_test_preds = fit_stage1_predict(
        X_train_raw=X_train_persona,
        Y_train=Y_train,
        X_eval_raw=X_test_persona,
        min_train=args.min_train,
        random_state=123,
        label="persona-augmented test",
    )

    persona_pred_df = pd.DataFrame(persona_test_preds, columns=target_cols)
    persona_pred_df.insert(0, "person_id", test_df["person_id"].to_numpy())
    persona_path = OUT_DIR / "holdout_persona_predictions.csv"
    persona_pred_df.to_csv(persona_path, index=False)
    persona_metrics = hackathon_score(str(persona_path), verbose=False)

    results_df = pd.DataFrame(
        [
            {
                "model": "baseline_stage1",
                "accuracy": baseline_metrics["accuracy"],
                "pearson_r": baseline_metrics["pearson_r"],
                "final_score": baseline_metrics["final_score"],
                "n_cols_scored": baseline_metrics["n_cols_scored"],
                "train_people": len(train_df),
                "test_people": len(test_df),
                "n_personas": best_k,
            },
            {
                "model": "persona_augmented_stage1",
                "accuracy": persona_metrics["accuracy"],
                "pearson_r": persona_metrics["pearson_r"],
                "final_score": persona_metrics["final_score"],
                "n_cols_scored": persona_metrics["n_cols_scored"],
                "train_people": len(train_df),
                "test_people": len(test_df),
                "n_personas": best_k,
            },
        ]
    )
    results_df.to_csv(OUT_DIR / "holdout_persona_results.csv", index=False)

    print("\nHoldout validation complete.")
    print(results_df.to_string(index=False))
    print(f"\nSaved baseline predictions -> {baseline_path}")
    print(f"Saved persona predictions -> {persona_path}")
    print(f"Saved persona assignments -> {OUT_DIR / 'holdout_persona_assignments.csv'}")
    print(f"Saved persona summary -> {OUT_DIR / 'holdout_persona_summary.csv'}")
    print(f"Saved silhouette scores -> {OUT_DIR / 'holdout_persona_silhouette.csv'}")
    print(f"Saved results -> {OUT_DIR / 'holdout_persona_results.csv'}")


if __name__ == "__main__":
    main()
