"""
fresh_unseen_test_inference.py - Clean-room inference on an unseen JSON test set.

This script does NOT read previous model outputs. It builds fresh respondent
profiles from surveys 1, 2, 3, and 4 only, derives personas from those survey
profiles, and produces predictions for a separate unseen test-question JSON file.

Because the unseen JSON does not contain ground-truth answers, this script
creates predictions but cannot score them.

Inputs:
    outputs/sample_test_questions_dataset_person_ids.json

Outputs:
    outputs/fresh_unseen_test_predictions.json
    outputs/fresh_unseen_persona_profiles.csv
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "outputs"
CSV_DIR = ROOT / "hackathon_dataset" / "personas_csv"
PERSONA_TEXT_DIR = ROOT / "hackathon_dataset" / "personas_text"
if not PERSONA_TEXT_DIR.exists():
    PERSONA_TEXT_DIR = ROOT / "personas_text"
OUT_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))

from stage1_ml import BIG5_DOMAINS, REVERSED_ITEMS, load_survey  # noqa: E402

INPUT_JSON = OUT_DIR / "sample_test_questions_dataset_person_ids.json"
OUTPUT_JSON = OUT_DIR / "fresh_unseen_test_predictions.json"
OUTPUT_PERSONAS = OUT_DIR / "fresh_unseen_persona_profiles.csv"


def normalize_key(raw: str) -> str:
    return (
        raw.strip()
        .lower()
        .replace("score_", "")
        .replace("wave1_", "")
        .replace(" ", "_")
        .replace(".", "")
    )


def parse_persona_text(path: Path) -> dict:
    text = path.read_text()
    row = {"person_id": path.name.replace("_persona.txt", "").lower()}

    score_pattern = re.compile(
        r"([A-Za-z0-9_\.]+)\s*=\s*(-?\d+(?:\.\d+)?)\s*\((\d+)(?:st|nd|rd|th) percentile\)"
    )
    for key, value, percentile in score_pattern.findall(text):
        norm = normalize_key(key)
        row[f"trait__{norm}"] = float(value)
        row[f"pct__{norm}"] = float(percentile) / 100.0

    demo_match = re.search(
        r"The person's demographics are the following\.\.\.(.*?)(?:\n\nThe person's|\Z)",
        text,
        flags=re.S,
    )
    if demo_match:
        for line in demo_match.group(1).splitlines():
            if ":" not in line:
                continue
            label, value = line.split(":", 1)
            row[f"demo__{normalize_key(label)}"] = value.strip()
    return row


def load_persona_text_profiles() -> pd.DataFrame:
    rows = []
    for path in sorted(PERSONA_TEXT_DIR.glob("*_persona.txt")):
        rows.append(parse_persona_text(path))
    return pd.DataFrame(rows) if rows else pd.DataFrame({"person_id": []})


def compute_big5(s1: pd.DataFrame) -> pd.DataFrame:
    """Compute Big Five domain scores from Survey 1."""
    rows = {"person_id": s1["person_id"].values}
    for domain, items in BIG5_DOMAINS.items():
        cols = [f"Big Five _{i}" for i in items if f"Big Five _{i}" in s1.columns]
        data = s1[cols].apply(pd.to_numeric, errors="coerce").copy()
        for item in items:
            col = f"Big Five _{item}"
            if col in data.columns and item in REVERSED_ITEMS:
                data[col] = 6 - data[col]
        rows[f"B5_{domain[:4]}"] = data.mean(axis=1).values
    return pd.DataFrame(rows)


def parse_scale_descriptor(options) -> tuple[float, float, bool]:
    """
    Return (min_value, max_value, is_discrete) for the sample question options.
    """
    if isinstance(options, str):
        nums = re.findall(r"-?\d+\.?\d*", options)
        if len(nums) >= 2:
            return float(nums[0]), float(nums[1]), False
        return 0.0, 100.0, False

    if isinstance(options, list):
        values = []
        for opt in options:
            nums = re.findall(r"^-?\d+\.?\d*", str(opt).strip())
            if nums:
                values.append(float(nums[0]))
        if values:
            return min(values), max(values), True
        return 1.0, float(len(options)), True

    return 1.0, 5.0, True


def build_training_profile() -> pd.DataFrame:
    """Create fresh respondent/persona features from surveys 1-4 only."""
    s1 = load_survey(CSV_DIR / "survey_1_numbers.csv")
    s2 = load_survey(CSV_DIR / "survey_2_numbers.csv")
    s3 = load_survey(CSV_DIR / "survey_3_numbers.csv")
    s4 = load_survey(CSV_DIR / "survey_4_numbers.csv")

    all_frames = []
    for prefix, df in [("S1__", s1), ("S2__", s2), ("S3__", s3), ("S4__", s4)]:
        numeric = df.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")
        numeric.columns = [prefix + c for c in numeric.columns]
        frame = pd.concat([df[["person_id"]].reset_index(drop=True), numeric.reset_index(drop=True)], axis=1)
        all_frames.append(frame)

    merged = all_frames[0]
    for frame in all_frames[1:]:
        merged = merged.merge(frame, on="person_id", how="inner")

    big5 = compute_big5(s1)
    merged = merged.merge(big5, on="person_id", how="left")

    numeric_cols = [c for c in merged.columns if c != "person_id"]
    numeric = merged[numeric_cols].copy()

    # Normalize each training question to [0, 1] so we can learn a person's
    # overall response style independent of the original scale.
    scaled = pd.DataFrame(index=numeric.index)
    scale_labels = {}
    for col in numeric.columns:
        vals = pd.to_numeric(numeric[col], errors="coerce")
        mn = vals.min(skipna=True)
        mx = vals.max(skipna=True)
        if pd.isna(mn) or pd.isna(mx) or mx <= mn:
            continue
        scaled[col] = (vals - mn) / (mx - mn)
        scale_labels[col] = int(round(mx - mn + 1)) if mx - mn < 20 else 101

    profile = pd.DataFrame({"person_id": merged["person_id"]})
    profile["global_norm_mean"] = scaled.mean(axis=1, skipna=True)
    profile["global_norm_std"] = scaled.std(axis=1, skipna=True)

    for scale_size in [2, 3, 4, 5, 6, 7, 11, 101]:
        cols = [c for c, s in scale_labels.items() if s == scale_size and c in scaled.columns]
        if cols:
            profile[f"norm_mean_scale_{scale_size}"] = scaled[cols].mean(axis=1, skipna=True)
        else:
            profile[f"norm_mean_scale_{scale_size}"] = np.nan

    big5_cols = [c for c in merged.columns if c.startswith("B5_")]
    profile = profile.merge(merged[["person_id"] + big5_cols], on="person_id", how="left")

    persona_feature_cols = [c for c in profile.columns if c != "person_id"]
    persona_matrix = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(profile[persona_feature_cols])
    persona_matrix = StandardScaler().fit_transform(persona_matrix)

    kmeans = KMeans(n_clusters=6, n_init=20, random_state=42)
    profile["persona_cluster"] = kmeans.fit_predict(persona_matrix)

    cluster_style = profile.groupby("persona_cluster")["global_norm_mean"].mean().to_dict()
    profile["persona_style_bias"] = profile["persona_cluster"].map(cluster_style).astype(float)
    return profile


def choose_base_tendency(row: pd.Series, min_val: float, max_val: float) -> float:
    """Map a respondent profile to the target question scale."""
    scale_size = int(round(max_val - min_val + 1)) if max_val - min_val < 20 else 101
    same_scale = row.get(f"norm_mean_scale_{scale_size}", np.nan)
    global_mean = row.get("global_norm_mean", np.nan)
    persona_bias = row.get("persona_style_bias", np.nan)

    candidates = [x for x in [same_scale, global_mean, persona_bias] if pd.notna(x)]
    if not candidates:
        tendency = 0.5
    elif pd.notna(same_scale):
        tendency = 0.6 * same_scale + 0.25 * global_mean + 0.15 * persona_bias
    else:
        tendency = float(np.mean(candidates))

    # Small trait-based nudges for obviously social/confidence-oriented prompts.
    extr = row.get("B5_Extr", np.nan)
    agre = row.get("B5_Agre", np.nan)
    neur = row.get("B5_Neur", np.nan)
    if pd.notna(extr):
        tendency += 0.03 * ((extr - 3.0) / 2.0)
    if pd.notna(agre):
        tendency += 0.01 * ((agre - 3.0) / 2.0)
    if pd.notna(neur):
        tendency -= 0.01 * ((neur - 3.0) / 2.0)

    return float(np.clip(tendency, 0.0, 1.0))


def predict_answers(test_rows: list[dict], profile_df: pd.DataFrame) -> list[dict]:
    """Fill predicted_answer for the unseen test JSON rows."""
    profile_map = profile_df.set_index("person_id").to_dict(orient="index")
    output_rows = []

    for item in test_rows:
        row = dict(item)
        pid = str(row["person_id"]).strip().lower()
        prof = profile_map.get(pid)
        if prof is None:
            row["predicted_answer"] = None
            output_rows.append(row)
            continue

        min_val, max_val, is_discrete = parse_scale_descriptor(row.get("options"))
        tendency = choose_base_tendency(pd.Series(prof), min_val, max_val)
        raw_value = min_val + tendency * (max_val - min_val)

        if is_discrete:
            pred = int(round(raw_value))
            pred = int(np.clip(pred, min_val, max_val))
        else:
            pred = round(float(np.clip(raw_value, min_val, max_val)), 1)

        row["predicted_answer"] = pred
        output_rows.append(row)

    return output_rows


def main():
    if not INPUT_JSON.exists():
        raise FileNotFoundError(
            f"Missing input JSON at {INPUT_JSON}. Run the dataset-person-id generator first."
        )

    test_rows = json.loads(INPUT_JSON.read_text())
    profile_df = build_training_profile()
    profile_df.to_csv(OUTPUT_PERSONAS, index=False)

    predicted_rows = predict_answers(test_rows, profile_df)
    OUTPUT_JSON.write_text(json.dumps(predicted_rows, indent=2))

    print(f"Fresh profile rows      : {len(profile_df)}")
    print(f"Unseen test rows input  : {len(test_rows)}")
    print(f"Predictions written     : {len(predicted_rows)}")
    print(f"Predictions output      : {OUTPUT_JSON}")
    print(f"Persona profile output  : {OUTPUT_PERSONAS}")


if __name__ == "__main__":
    main()
