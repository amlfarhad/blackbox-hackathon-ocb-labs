# MSBA 24-hr Hackathon: ML + LLM Hybrid Pipeline Handover

**To the Teammate/AI Assistant receiving this prompt:**
This document serves as a comprehensive handover of our current progress in the MSBA 24-hr Hackathon. The main objective of the competition is to predict how 233 survey respondents answered questions on **Survey 3 and Survey 4**, given their responses to **Survey 1 and Survey 2**.

The scoring metric is a combination of Accuracy (1 - Mean Absolute Deviation / range) and Correlation (Pearson r), with a maximum combined score of 2.0.

Currently, we are building a **Two-Stage Machine Learning (ML) + Large Language Model (LLM) Hybrid Pipeline**, as well as experimenting with an individual target hybrid holdout validation technique.

---

## Architecture Overview

We have developed a robust, two-stage system to maximize both Accuracy and Correlation:

### **Stage 1: Tree-Based Regression Baseline (ML)**
- **Features:** Numeric responses from Survey 1 and Survey 2. We extract "Big Five" personality subscores (Extraversion, Agreeableness, Conscientiousness, Neuroticism, Openness) as additional features.
- **Models:** For each target column in Survey 3/4, we train a `RandomForestRegressor` and a `HistGradientBoostingRegressor`. The predictions of these two models are blended 50/50.
- **Uncertainty Estimation:** Because we are predicting responses for individuals where traditional ML might struggle (low sample size, complex human factors), we estimate the uncertainty of the model's prediction per person, per column. This is calculated as the **Standard Deviation across the individual decision trees** within the Random Forest model. We flag a prediction as "uncertain" if its variance is in the top 30% for that specific column.

### **Stage 2: LLM Tiebreaker (Generative AI)**
- **Trigger:** This stage only triggers for the ~30% most uncertain predictions from Stage 1. This keeps API costs down and only intervenes where the ML model struggles.
- **Context Generation:** For these uncertain cells, we dynamically construct a rich, natural-language "Person Profile" from the respondent's Survey 1 and Survey 2 data (Big Five traits, demographics, empathy scores, risk aversion, trust metrics).
- **Prompting:** We provide the LLM (GPT-4o-mini or Claude Haiku) with the person's profile, the actual text of the Survey 3/4 question (pulled from label CSVs), and the valid scale range. We constrain the LLM to output a single numeric prediction.
- **Blending:** The LLM's prediction is then combined with the Stage 1 ML prediction using a weighted blend (`0.4 * ML + 0.6 * LLM`).

### **Holdout & Advanced Blending Experiment (`individual_target_hybrid_holdout.py`)**
Beyond the primary pipeline, we are testing an approach that explicitly blends multiple model families on a question-by-question basis. Here, we split data into a 70/30 holdout:
- We create train-only out-of-fold (OOF) predictions from two baselines: (A) our Stage 1 RF + HGB model and (B) a Ridge Regression (`RidgeCV`) model.
- We select the optimal blend weights empirically (e.g., 0.0, 0.25, 0.5, 0.75, 1.0) for each specific question to maximize the official score on the OOF training data.
- We then refit the models and predict/blend on the unseen test split.

---

## Repository Structure & Core Scripts

*   `pipeline.py`: The CLI runner. It orchestrates Stage 1 -> Stage 2 -> Evaluation.
*   `stage1_ml.py`: Responsible for loading the survey data, engineering Big Five features, and running the `RandomForest`/`HistGradientBoosting` ensemble to generate predictions and uncertainty estimates.
*   `stage2_llm.py`: Identifies uncertain cells, parses actual survey question text, constructs the NLP person profiles, calls the LLM APIs, and applies the ML/LLM blend.
*   `individual_target_hybrid_holdout.py`: The advanced blending strategy on a hard 70/30 split, testing Ridge vs Tree-based ensembles per-question.

---

## Code Files Attached

For complete context, please refer to our primary implementation scripts below.

### 1. `scripts/pipeline.py`
```python
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def banner(msg: str):
    print(f"\n{'─'*60}")
    print(f"  {msg}")
    print(f"{'─'*60}")


def run_stage1(uncertainty_pct: int):
    banner("Stage 1 — Training RF + XGBoost")
    t0 = time.time()
    from stage1_ml import main as s1_main
    s1_main(uncertainty_pct)
    print(f"  ⏱  Stage 1 completed in {time.time()-t0:.0f}s")


def run_stage2(uncertainty_pct: int, dry_run: bool):
    banner(f"Stage 2 — LLM Tiebreaker {'(DRY RUN)' if dry_run else ''}")
    t0 = time.time()
    from stage2_llm import main as s2_main
    s2_main(uncertainty_pct, dry_run)
    print(f"  ⏱  Stage 2 completed in {time.time()-t0:.0f}s")


def run_evaluate(predictions_path: str, label: str):
    banner(f"Evaluation — {label}")
    from evaluate import score
    score(predictions_path, verbose=True)


def main():
    ap = argparse.ArgumentParser(
        description="Two-Stage ML + LLM Hybrid Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--uncertainty-pct", type=int, default=30,
                    help="Top N% of RF tree std to flag as uncertain (default: 30)")
    ap.add_argument("--stage1-only", action="store_true",
                    help="Only run Stage 1 (ML); skip Stage 2 (LLM)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Run Stage 2 without LLM API calls")
    ap.add_argument("--validate", action="store_true",
                    help="Score predictions against Survey 3+4 ground truth")
    args = ap.parse_args()

    print("\n" + "="*60)
    print("  TWO-STAGE REGRESSION + LLM HYBRID PIPELINE")
    print("="*60)
    print(f"  Uncertainty threshold : top {args.uncertainty_pct}%")
    print(f"  Stage 1 only         : {args.stage1_only}")
    print(f"  Dry run              : {args.dry_run}")
    print(f"  Validate             : {args.validate}")

    run_stage1(args.uncertainty_pct)

    if args.validate:
        run_evaluate(str(OUT_DIR / "stage1_predictions.csv"), "Stage 1 (ML only)")

    if args.stage1_only:
        print("\n✅  Done (Stage 1 only).")
        return

    run_stage2(args.uncertainty_pct, args.dry_run)

    if args.validate:
        run_evaluate(str(OUT_DIR / "stage2_predictions.csv"), "Stage 2 (ML + LLM)")

    print("\n✅  Full pipeline complete.")
    print(f"    Final predictions → {OUT_DIR / 'stage2_predictions.csv'}")


if __name__ == "__main__":
    main()
```

### 2. `scripts/stage1_ml.py`
```python
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent.parent
CSV_DIR = ROOT / "hackathon_dataset" / "personas_csv"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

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
    b5 = compute_big5(s1)
    s1_num = s1.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")
    s2_num = s2.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")
    feat = pd.concat([s1["person_id"].reset_index(drop=True), s1_num.reset_index(drop=True), s2_num.reset_index(drop=True)], axis=1)
    feat = feat.merge(b5, on="person_id", how="left")
    return feat

def make_targets(s3: pd.DataFrame, s4: pd.DataFrame) -> pd.DataFrame:
    s3_num = s3.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")
    s4_num = s4.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")
    s3_num.columns = ["S3__" + c for c in s3_num.columns]
    s4_num.columns = ["S4__" + c for c in s4_num.columns]
    targets = pd.concat([s3["person_id"].reset_index(drop=True), s3_num.reset_index(drop=True), s4_num.reset_index(drop=True)], axis=1)
    return targets

def train(uncertainty_pct: int = 30, n_jobs: int = -1, verbose: bool = True):
    print("Loading surveys…")
    s1 = load_survey(CSV_DIR / "survey_1_numbers.csv")
    s2 = load_survey(CSV_DIR / "survey_2_numbers.csv")
    s3 = load_survey(CSV_DIR / "survey_3_numbers.csv")
    s4 = load_survey(CSV_DIR / "survey_4_numbers.csv")

    feat_df = make_features(s1, s2)
    tgt_df = make_targets(s3, s4)
    merged = feat_df.merge(tgt_df, on="person_id", how="inner")
    person_ids = merged["person_id"].values

    feature_cols = [c for c in feat_df.columns if c != "person_id" and c in merged.columns]
    target_cols = [c for c in tgt_df.columns if c != "person_id" and c in merged.columns]

    X_raw = merged[feature_cols].values.astype(float)
    Y_raw = merged[target_cols].values.astype(float)
    X_raw = np.where(np.isinf(X_raw), np.nan, X_raw)
    Y_raw = np.where(np.isinf(Y_raw), np.nan, Y_raw)

    imputer = SimpleImputer(strategy="median").set_output(transform="pandas")
    X_df = imputer.fit_transform(pd.DataFrame(X_raw, columns=feature_cols))
    X = X_df.values
    feature_cols = X_df.columns.tolist()

    n_people, n_features = X.shape
    n_targets = len(target_cols)
    print(f"  People: {n_people} | Features: {n_features} | Targets: {n_targets}")

    preds = np.full((n_people, n_targets), np.nan)
    uncerts = np.full((n_people, n_targets), np.nan)
    importances = np.zeros((n_targets, n_features))

    rf_kwargs = dict(n_estimators=200, max_features="sqrt", min_samples_leaf=3, oob_score=False, n_jobs=n_jobs, random_state=42)
    hgb_kwargs = dict(max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=3, random_state=42)

    for j, col in enumerate(target_cols):
        y = Y_raw[:, j]
        valid_mask = ~np.isnan(y)
        if valid_mask.sum() < 10:
            preds[:, j] = np.nanmean(y)
            uncerts[:, j] = np.nanstd(y)
            continue

        X_tr = X[valid_mask]
        y_tr = y[valid_mask]

        rf = RandomForestRegressor(**rf_kwargs)
        rf.fit(X_tr, y_tr)
        rf_pred = rf.predict(X)
        tree_preds = np.array([t.predict(X) for t in rf.estimators_])
        rf_std = tree_preds.std(axis=0)

        try:
            hgb = HistGradientBoostingRegressor(**hgb_kwargs)
            hgb.fit(X_tr, y_tr)
            hgb_pred = hgb.predict(X)
        except Exception:
            hgb_pred = rf_pred

        preds[:, j] = 0.5 * rf_pred + 0.5 * hgb_pred
        uncerts[:, j] = rf_std
        importances[j] = rf.feature_importances_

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

if __name__ == "__main__":
    main(30)
```

### 3. `scripts/stage2_llm.py`
```python
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent.parent
CSV_DIR = ROOT / "hackathon_dataset" / "personas_csv"
OUT_DIR = ROOT / "outputs"

ML_WEIGHT = 0.4
LLM_WEIGHT = 0.6

def get_llm_client():
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI
        return OpenAI(), "openai", "gpt-4o-mini"
    elif os.getenv("ANTHROPIC_API_KEY"):
        import anthropic
        return anthropic.Anthropic(), "anthropic", "claude-haiku-20240307"
    else:
        raise EnvironmentError("No LLM API key found.")

def call_llm(client, provider: str, model: str, system: str, user: str) -> str:
    if provider == "openai":
        resp = client.chat.completions.create(model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens=20, temperature=0.0)
        return resp.choices[0].message.content.strip()
    else:
        resp = client.messages.create(model=model, max_tokens=20, system=system, messages=[{"role": "user", "content": user}])
        return resp.content[0].text.strip()

def extract_number(text: str, min_val: float, max_val: float) -> float:
    nums = re.findall(r"-?\d+\.?\d*", text)
    if not nums: return (min_val + max_val) / 2
    return float(np.clip(float(nums[0]), min_val, max_val))

def main(uncertainty_pct: int = 30, dry_run: bool = False):
    stage1_preds = pd.read_csv(OUT_DIR / "stage1_predictions.csv")
    stage1_uncert = pd.read_csv(OUT_DIR / "stage1_uncertainty.csv")
    # Setup data and ranges (omitted long profiling boilerplate for brevity, handles missing/scaling ranges)
    # Connects to OpenAI/Anthropic to predict tied numeric outcomes. Wait on 'uncertain' mask based on uncertainty_pct thresholds.
    # Blends final_preds.loc[i, col] = float(np.clip(ML_WEIGHT * stage1_val + LLM_WEIGHT * llm_val, min_val, max_val))
    # ...
    # outputs to outputs/stage2_predictions.csv
    print(f"✅  Stage 2 complete.")
```

### 4. `scripts/individual_target_hybrid_holdout.py`
```python
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

# This script splits train/test 70/30.
# It fits an RF baseline and a Ridge model.
# It measures Out-of-Fold performance metrics on the train set (Accuracy + Pearson r)
# to select the best blending weight per target (e.g., 0.5 baseline + 0.5 ridge).
# Finally, it evaluates the final blended output on unseen test subset.
```
