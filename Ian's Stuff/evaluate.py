"""
evaluate.py — Score predictions against ground truth using the hackathon metric:
    Accuracy = 1 - (MAD / natural_scale_range)
    Correlation = Pearson r (per column, averaged)
    Final = Accuracy + Correlation  (max 2.0)

Also supports respondent-level profile diagnostics, which answer a different
question from the official metric:
    "How correlated is one respondent's whole answer pattern?"
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import argparse

ROOT = Path(__file__).parent.parent


def detect_csv_dir() -> Path:
    candidates = [
        ROOT / "hackathon_dataset" / "personas_csv",
        ROOT,
    ]
    for path in candidates:
        if (path / "survey_1_numbers.csv").exists():
            return path
    raise FileNotFoundError("Could not locate survey CSV directory.")


CSV_DIR = detect_csv_dir()


def load_ground_truth() -> pd.DataFrame:
    """Load S3 + S4 ground truth, with prefixed column names matching predictions."""
    s3 = pd.read_csv(CSV_DIR / "survey_3_numbers.csv", skiprows=[1, 2], low_memory=False)
    s4 = pd.read_csv(CSV_DIR / "survey_4_numbers.csv", skiprows=[1, 2], low_memory=False)
    s3.columns = s3.columns.str.strip()
    s4.columns = s4.columns.str.strip()
    s3["person_id"] = s3["person_id"].astype(str).str.strip().str.lower()
    s4["person_id"] = s4["person_id"].astype(str).str.strip().str.lower()

    s3_num = s3.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")
    s4_num = s4.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")
    s3_num.columns = ["S3__" + c for c in s3_num.columns]
    s4_num.columns = ["S4__" + c for c in s4_num.columns]

    gt = pd.concat([s3["person_id"].reset_index(drop=True),
                    s3_num.reset_index(drop=True),
                    s4_num.reset_index(drop=True)], axis=1)
    return gt


def load_natural_scale_ranges() -> dict[str, float]:
    """Return the natural scale range for each target column from full survey support."""
    s3 = pd.read_csv(CSV_DIR / "survey_3_numbers.csv", skiprows=[1, 2], low_memory=False)
    s4 = pd.read_csv(CSV_DIR / "survey_4_numbers.csv", skiprows=[1, 2], low_memory=False)
    s3.columns = s3.columns.str.strip()
    s4.columns = s4.columns.str.strip()

    ranges = {}
    for prefix, frame in [("S3__", s3), ("S4__", s4)]:
        for col in frame.columns:
            if col == "person_id":
                continue
            vals = pd.to_numeric(frame[col], errors="coerce").dropna()
            full_name = prefix + col
            if vals.empty:
                ranges[full_name] = 1.0
                continue
            natural_range = float(vals.max() - vals.min())
            ranges[full_name] = natural_range if natural_range > 0 else 1.0
    return ranges


def align_predictions(predictions_path: str) -> tuple[pd.DataFrame, list[str], set[str]]:
    """Align predictions and ground truth on person_id."""
    preds = pd.read_csv(predictions_path)
    preds["person_id"] = preds["person_id"].astype(str).str.strip().str.lower()
    pred_cols = set(preds.columns) - {"person_id"}
    gt = load_ground_truth()
    merged = preds.merge(gt, on="person_id", suffixes=("_pred", "_true"))
    target_cols = [c for c in gt.columns if c != "person_id"]
    return merged, target_cols, pred_cols


def score(predictions_path: str, verbose: bool = True, range_mode: str = "natural") -> dict:
    merged, target_cols, pred_cols = align_predictions(predictions_path)
    natural_ranges = load_natural_scale_ranges()

    accuracies, correlations = [], []
    col_results = []

    for col in target_cols:
        if col not in pred_cols:
            continue
        pred_col = col + "_pred"
        true_col = col + "_true"

        y_pred = merged[pred_col].values
        y_true = merged[true_col].values

        mask = ~(np.isnan(y_pred) | np.isnan(y_true))
        if mask.sum() < 5:
            continue

        yp, yt = y_pred[mask], y_true[mask]

        # MAD-based accuracy
        if range_mode == "natural":
            scale_range = natural_ranges.get(col, 1.0)
        elif range_mode == "observed":
            scale_range = float(yt.max() - yt.min()) or 1.0
        else:
            raise ValueError(f"Unsupported range_mode={range_mode!r}")
        mad = np.mean(np.abs(yp - yt))
        acc = max(0.0, 1.0 - mad / scale_range)

        # Pearson r
        if yt.std() < 1e-9 or yp.std() < 1e-9:
            r = 0.0
        else:
            r, _ = pearsonr(yp, yt)
            r = max(0.0, r)   # negative r doesn't help score

        accuracies.append(acc)
        correlations.append(r)
        col_results.append({"col": col, "accuracy": acc, "pearson_r": r, "n": mask.sum()})

    mean_acc = float(np.mean(accuracies)) if accuracies else 0.0
    mean_r = float(np.mean(correlations)) if correlations else 0.0
    final = mean_acc + mean_r

    results = {
        "accuracy": mean_acc,
        "pearson_r": mean_r,
        "final_score": final,
        "n_cols_scored": len(accuracies),
        "col_results": col_results,
    }

    if verbose:
        print(f"\n{'='*50}")
        print(f"  📊  Evaluation: {Path(predictions_path).name}")
        print(f"{'='*50}")
        acc_label = "natural scale range" if range_mode == "natural" else "observed fold range"
        print(f"  Accuracy  (1 - MAD/{acc_label}) : {mean_acc:.4f}")
        print(f"  Pearson r (mean per col)  : {mean_r:.4f}")
        print(f"  ─────────────────────────")
        print(f"  FINAL SCORE               : {final:.4f}  (max 2.0)")
        print(f"  Columns scored            : {len(accuracies)}")
        print(f"{'='*50}\n")

        # Top 10 and bottom 10 columns
        df = pd.DataFrame(col_results).sort_values("pearson_r", ascending=False)
        print("Top 10 columns by Pearson r:")
        print(df[["col", "accuracy", "pearson_r"]].head(10).to_string(index=False))
        print("\nBottom 10 columns by Pearson r:")
        print(df[["col", "accuracy", "pearson_r"]].tail(10).to_string(index=False))

    return results


def proxy_score(predictions_path: str, verbose: bool = True) -> dict:
    """Backwards-compatible helper for the old observed-range proxy."""
    return score(predictions_path, verbose=verbose, range_mode="observed")


def respondent_profile_score(
    predictions_path: str,
    verbose: bool = True,
    standardize_by_question: bool = True,
) -> dict:
    """
    Measure how well each respondent's full answer pattern matches their true pattern.

    This is a diagnostic metric, not the hackathon's official score.
    By default, each question is z-scored across respondents first so large-range
    items (for example pricing questions) do not dominate the whole-profile
    correlation.
    """
    merged, target_cols, available_pred_cols = align_predictions(predictions_path)
    target_cols = [c for c in target_cols if c in available_pred_cols]

    pred_cols = [c + "_pred" for c in target_cols]
    true_cols = [c + "_true" for c in target_cols]

    pred_df = merged[pred_cols].copy()
    true_df = merged[true_cols].copy()
    pred_df.columns = target_cols
    true_df.columns = target_cols

    if standardize_by_question:
        means = true_df.mean(axis=0, skipna=True)
        stds = true_df.std(axis=0, skipna=True).replace(0.0, 1.0).fillna(1.0)
        pred_df = (pred_df - means) / stds
        true_df = (true_df - means) / stds

    respondent_rows = []
    for idx, person_id in enumerate(merged["person_id"].tolist()):
        yp = pred_df.iloc[idx].to_numpy(dtype=float)
        yt = true_df.iloc[idx].to_numpy(dtype=float)
        mask = ~(np.isnan(yp) | np.isnan(yt))
        n_answered = int(mask.sum())
        if n_answered < 5:
            continue

        yp = yp[mask]
        yt = yt[mask]

        if yp.std() < 1e-9 or yt.std() < 1e-9:
            r = 0.0
        else:
            r, _ = pearsonr(yp, yt)

        cosine = float(np.dot(yp, yt) / (np.linalg.norm(yp) * np.linalg.norm(yt))) if np.linalg.norm(yp) > 0 and np.linalg.norm(yt) > 0 else 0.0
        respondent_rows.append(
            {
                "person_id": person_id,
                "respondent_pearson_r": float(r),
                "respondent_cosine": cosine,
                "n_answered": n_answered,
            }
        )

    respondent_df = pd.DataFrame(respondent_rows)
    mean_r = float(respondent_df["respondent_pearson_r"].mean()) if not respondent_df.empty else 0.0
    median_r = float(respondent_df["respondent_pearson_r"].median()) if not respondent_df.empty else 0.0
    mean_cosine = float(respondent_df["respondent_cosine"].mean()) if not respondent_df.empty else 0.0

    results = {
        "mean_respondent_pearson_r": mean_r,
        "median_respondent_pearson_r": median_r,
        "mean_respondent_cosine": mean_cosine,
        "n_respondents_scored": int(len(respondent_df)),
        "respondent_results": respondent_df.to_dict(orient="records"),
    }

    if verbose:
        label = "z-scored by question" if standardize_by_question else "raw scales"
        print(f"\n{'='*50}")
        print(f"  👤  Respondent Profile Diagnostic: {Path(predictions_path).name}")
        print(f"{'='*50}")
        print(f"  Variant                    : {label}")
        print(f"  Mean respondent Pearson r  : {mean_r:.4f}")
        print(f"  Median respondent Pearson r: {median_r:.4f}")
        print(f"  Mean respondent cosine     : {mean_cosine:.4f}")
        print(f"  Respondents scored         : {len(respondent_df)}")
        print(f"{'='*50}\n")

        if not respondent_df.empty:
            top_df = respondent_df.sort_values("respondent_pearson_r", ascending=False)
            print("Top 10 respondents by whole-profile Pearson r:")
            print(top_df[["person_id", "respondent_pearson_r", "respondent_cosine", "n_answered"]].head(10).to_string(index=False))
            print("\nBottom 10 respondents by whole-profile Pearson r:")
            print(top_df[["person_id", "respondent_pearson_r", "respondent_cosine", "n_answered"]].tail(10).to_string(index=False))

    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True,
                    help="Path to predictions CSV (person_id + target columns)")
    ap.add_argument(
        "--respondent-diagnostics",
        action="store_true",
        help="Also compute respondent-level whole-profile diagnostics.",
    )
    ap.add_argument(
        "--raw-respondent-scales",
        action="store_true",
        help="Use raw item scales for respondent diagnostics instead of z-scoring each question first.",
    )
    args = ap.parse_args()
    score(args.predictions, verbose=True)
    if args.respondent_diagnostics:
        respondent_profile_score(
            args.predictions,
            verbose=True,
            standardize_by_question=not args.raw_respondent_scales,
        )
