"""
Ian pipeline — single-file upgraded benchmark runner.

This script keeps Ian's approach in the ML / respondent-embedding family:
- survey-driven numeric modeling
- per-target stacked blending
- optional Survey 4 sidecar features
- official scoring-guide-style evaluation on the repeated real-item holdout

Usage:
    python3 "Ian's Stuff/pipeline.py"
    python3 "Ian's Stuff/pipeline.py" --variant stacked_nos4
    python3 "Ian's Stuff/pipeline.py" --questions-json sample_test_questions-2.json
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.cross_decomposition import PLSRegression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover - fallback for environments without xgboost
    XGBRegressor = None

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", message="Skipping features without any observed values*")

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "outputs" / "ian_stacked_holdout"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PERSONA_TEXT_DIR = ROOT / "hackathon_dataset" / "personas_text"
if not PERSONA_TEXT_DIR.exists():
    PERSONA_TEXT_DIR = ROOT / "personas_text"

REVERSED_BIG5_ITEMS = {2, 6, 8, 9, 12, 18, 21, 23, 24, 27, 31, 34, 35, 37, 41, 43}
BIG5_DOMAINS = {
    "Extraversion": [1, 6, 11, 16, 21, 26, 31, 36],
    "Agreeableness": [2, 7, 12, 17, 22, 27, 32, 37, 42],
    "Conscientiousness": [3, 8, 13, 18, 23, 28, 33, 38, 43],
    "Neuroticism": [4, 9, 14, 19, 24, 29, 34, 39],
    "Openness": [5, 10, 15, 20, 25, 30, 35, 40, 41, 44],
}
HOLDOUT_ITEMS = [
    {"survey_file": "survey_1_numbers.csv", "survey_key": "s1", "column": "Big Five _11", "question_id": "RH01"},
    {"survey_file": "survey_1_numbers.csv", "survey_key": "s1", "column": "Big Five _36", "question_id": "RH02"},
    {"survey_file": "survey_1_numbers.csv", "survey_key": "s1", "column": "Empathy_18", "question_id": "RH03"},
    {"survey_file": "survey_1_numbers.csv", "survey_key": "s1", "column": "Empathy_20", "question_id": "RH04"},
    {"survey_file": "survey_2_numbers.csv", "survey_key": "s2", "column": "Individualism_5", "question_id": "RH05"},
    {"survey_file": "survey_2_numbers.csv", "survey_key": "s2", "column": "Individualism_10", "question_id": "RH06"},
    {"survey_file": "survey_2_numbers.csv", "survey_key": "s2", "column": "Conscientiousness_5", "question_id": "RH07"},
    {"survey_file": "survey_2_numbers.csv", "survey_key": "s2", "column": "Conscientiousness_7", "question_id": "RH08"},
    {"survey_file": "survey_3_numbers.csv", "survey_key": "s3", "column": "Need for closure _1", "question_id": "RH09"},
    {"survey_file": "survey_3_numbers.csv", "survey_key": "s3", "column": "Need for closure _10", "question_id": "RH10"},
    {"survey_file": "survey_3_numbers.csv", "survey_key": "s3", "column": "Need for closure _14", "question_id": "RH11"},
    {"survey_file": "survey_3_numbers.csv", "survey_key": "s3", "column": "Regulatory Focus _2", "question_id": "RH12"},
    {"survey_file": "survey_3_numbers.csv", "survey_key": "s3", "column": "Regulatory Focus _6", "question_id": "RH13"},
    {"survey_file": "survey_3_numbers.csv", "survey_key": "s3", "column": "Self-Monitoring_4", "question_id": "RH14"},
    {"survey_file": "survey_3_numbers.csv", "survey_key": "s3", "column": "Self-Monitoring_6", "question_id": "RH15"},
    {"survey_file": "survey_3_numbers.csv", "survey_key": "s3", "column": "Self-Monitoring_8", "question_id": "RH16"},
]

QUESTION_HINT_DIM_TO_TRAITS = {
    "extraversion_expressiveness": {"extraversion": 1.0, "agency": 0.35},
    "agreeableness_prosociality": {"agreeableness": 1.0, "communion": 0.8, "bes": 0.25},
    "conscientiousness_discipline": {"conscientiousness": 1.0, "mentalaccounting": 0.35},
    "openness_novelty_seeking": {"openness": 1.0, "needforcognition": 0.3},
    "neuroticism_emotional_volatility": {"neuroticism": 1.0, "anxiety": 0.8},
    "deliberation_reflection": {"needforcognition": 1.0, "mentalaccounting": 0.35},
    "uniqueness_nonconformity": {"agency": 0.45, "openness": 0.45, "socialdesirability": -0.25},
    "frugality_spending_restraint": {"minimalism": 0.8, "mentalaccounting": 0.45, "presentbias": -0.2},
    "analytical_competence": {"needforcognition": 0.75, "overconfidence": -0.2},
    "self_presentation_image_awareness": {"selfmonitor": 1.0, "socialdesirability": 0.55},
    "risk_tolerance": {"riskaversion": -1.0},
    "fairness_economic_generosity": {"agreeableness": 0.35, "communion": 0.6, "bes": 0.25},
}

QUESTION_HINT_DERIVED_TO_TRAITS = {
    "tech_openness": {"openness": 0.9, "needforcognition": 0.3, "riskaversion": -0.2},
    "message_curation": {"selfmonitor": 0.85, "conscientiousness": 0.35, "anxiety": 0.2},
    "adaptive_self_presentation": {"selfmonitor": 0.7, "socialdesirability": 0.4},
    "social_perceptiveness": {"bes": 0.7, "selfmonitor": 0.2},
    "communal_engagement": {"communion": 0.9, "agreeableness": 0.5, "bes": 0.35},
    "opinion_closure": {"needforclosure": 0.8, "openness": -0.35},
    "impression_flexibility": {"selfmonitor": 0.45, "openness": 0.25, "needforclosure": -0.15},
    "playfulness": {"extraversion": 0.35, "openness": 0.25, "agreeableness": -0.1},
    "social_visibility": {"selfmonitor": 0.4, "extraversion": 0.35, "socialdesirability": 0.15},
    "aesthetic_sensitivity": {"openness": 0.45, "selfmonitor": 0.35},
    "conventionality": {"needforclosure": 0.35, "openness": -0.25, "socialdesirability": 0.15},
}

QUESTION_HINT_DOMAIN_TO_TRAITS = {
    "message_self_monitoring": {"selfmonitor": 0.95, "conscientiousness": 0.35, "anxiety": 0.25},
    "self_monitoring": {"selfmonitor": 0.9, "socialdesirability": 0.3},
    "spontaneity_invite": {"openness": 0.45, "riskaversion": -0.35, "extraversion": 0.2},
    "tool_exploration": {"openness": 0.8, "needforcognition": 0.25, "riskaversion": -0.2},
    "appearance_perception": {"selfmonitor": 0.75, "bes": 0.25, "openness": 0.2},
    "taste_perception": {"selfmonitor": 0.4, "openness": 0.5},
    "conflict_style": {"extraversion": 0.45, "agreeableness": 0.3, "agency": 0.35},
    "ethics_support": {"agreeableness": 0.3, "communion": 0.5, "socialdesirability": 0.2},
    "favor_support": {"agreeableness": 0.35, "communion": 0.45, "agency": 0.2},
    "habit_impulse_support": {"conscientiousness": 0.55, "presentbias": -0.45, "anxiety": 0.15},
    "leisure_preference_support": {"openness": 0.45, "extraversion": 0.25, "minimalism": 0.15},
    "epistemic_evaluation_support": {"needforcognition": 0.65, "mentalaccounting": 0.25, "overconfidence": -0.15},
    "source_trust_support": {"needforcognition": 0.55, "selfmonitor": 0.1, "socialdesirability": 0.05},
    "social_sharing": {"extraversion": 0.5, "selfmonitor": 0.25, "openness": 0.15},
    "social_media": {"selfmonitor": 0.35, "extraversion": 0.2, "socialdesirability": 0.1},
}

QUESTION_HINT_TAG_TO_TRAIT_AFFINITY = {
    "high endorsement": {"extraversion": 0.15, "agency": 0.1},
    "low endorsement": {"riskaversion": 0.15, "anxiety": 0.1},
    "conditional control": {"conscientiousness": 0.5, "needforclosure": 0.45, "openness": -0.2},
    "playful escalation": {"extraversion": 0.6, "openness": 0.45, "agreeableness": -0.2},
    "de-escalation": {"agreeableness": 0.55, "communion": 0.35, "agency": -0.1},
    "withdrawal": {"extraversion": -0.65, "anxiety": 0.15},
    "positive self-report": {"socialdesirability": 0.15},
    "negative self-report": {"socialdesirability": -0.15},
}


@dataclass
class TargetSpec:
    question_id: str
    survey_file: str
    survey_key: str
    column: str
    feature_name: str
    question_text: str
    context: str | None
    values: np.ndarray
    natural_range: float
    unique_values: list[float]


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
        row[f"pct__{normalize_key(key)}"] = float(percentile) / 100.0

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


def load_persona_sidecar() -> pd.DataFrame:
    rows = [parse_persona_text(path) for path in sorted(PERSONA_TEXT_DIR.glob("*_persona.txt"))]
    return pd.DataFrame(rows) if rows else pd.DataFrame({"person_id": []})


def banner(msg: str) -> None:
    print("\n" + "=" * 70)
    print(msg)
    print("=" * 70)


def load_clean_survey(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=0, low_memory=False)
    df.columns = df.columns.str.strip()
    valid_mask = df["person_id"].astype(str).str.fullmatch(r"[A-Za-z0-9]{5}", na=False)
    df = df.loc[valid_mask].reset_index(drop=True)
    df["person_id"] = df["person_id"].astype(str).str.strip().str.lower()
    return df


def load_question_lookup(path: Path) -> dict[str, str]:
    raw = pd.read_csv(path, header=None, low_memory=False)
    header = raw.iloc[0].astype(str).str.strip().tolist()
    question = raw.iloc[1].astype(str).str.strip().tolist()
    return {col: text for col, text in zip(header, question)}


def split_prompt(text: str) -> tuple[str | None, str]:
    text = str(text).replace("\n", " ").strip()
    if " - " in text:
        context, question = text.rsplit(" - ", 1)
        return context.strip(), question.strip()
    return None, text


def compute_big5(s1: pd.DataFrame) -> pd.DataFrame:
    rows = {"person_id": s1["person_id"].values}
    for domain, items in BIG5_DOMAINS.items():
        cols = [f"Big Five _{i}" for i in items if f"Big Five _{i}" in s1.columns]
        data = s1[cols].apply(pd.to_numeric, errors="coerce").copy()
        for item_num in items:
            col = f"Big Five _{item_num}"
            if col in data.columns and item_num in REVERSED_BIG5_ITEMS:
                data[col] = 6 - data[col]
        rows[f"B5_{domain[:4]}"] = data.mean(axis=1).values
    return pd.DataFrame(rows)


def add_survey_summaries(df: pd.DataFrame, prefix: str, source: pd.DataFrame) -> pd.DataFrame:
    numeric = source.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")
    normalized_cols = {}
    for col in numeric.columns:
        vals = numeric[col]
        mn = vals.min(skipna=True)
        mx = vals.max(skipna=True)
        if pd.isna(mn) or pd.isna(mx) or mx <= mn:
            continue
        normalized_cols[col] = (vals - mn) / (mx - mn)
    normalized = pd.DataFrame(normalized_cols, index=numeric.index) if normalized_cols else pd.DataFrame(index=numeric.index)
    out = df.copy()
    if not normalized.empty:
        out[f"{prefix}_norm_mean"] = normalized.mean(axis=1, skipna=True)
        out[f"{prefix}_norm_std"] = normalized.std(axis=1, skipna=True)
    out[f"{prefix}_missing_rate"] = numeric.isna().mean(axis=1)
    binary_cols = [c for c in numeric.columns if set(numeric[c].dropna().unique()).issubset({0, 1})]
    if binary_cols:
        out[f"{prefix}_binary_rate"] = numeric[binary_cols].mean(axis=1, skipna=True)
    return out


def build_feature_table(use_survey4_sidecar: bool) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    survey_paths = {
        "s1": ROOT / "survey_1_numbers.csv",
        "s2": ROOT / "survey_2_numbers.csv",
        "s3": ROOT / "survey_3_numbers.csv",
        "s4": ROOT / "survey_4_numbers.csv",
    }
    surveys = {key: load_clean_survey(path) for key, path in survey_paths.items()}

    frames = [surveys["s1"][["person_id"]].copy()]
    for survey_key, survey in surveys.items():
        numeric = survey.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")
        numeric.columns = [f"{survey_key}__{col}" for col in numeric.columns]
        frames.append(pd.concat([surveys["s1"][["person_id"]].reset_index(drop=True), numeric.reset_index(drop=True)], axis=1))

    feature_df = frames[0]
    for frame in frames[1:]:
        feature_df = feature_df.merge(frame, on="person_id", how="inner")

    feature_df = feature_df.merge(compute_big5(surveys["s1"]), on="person_id", how="left")
    for survey_key in ["s1", "s2", "s3"]:
        feature_df = add_survey_summaries(feature_df, survey_key, surveys[survey_key])

    if use_survey4_sidecar:
        s4 = surveys["s4"]
        s4_num = s4.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")
        purchase_cols = [c for c in s4_num.columns if c.endswith("_Q295")]
        named_task_cols = [c for c in s4_num.columns if c not in purchase_cols and c != "Form A _1"]
        sidecar = pd.DataFrame({"person_id": s4["person_id"]})
        if purchase_cols:
            sidecar["s4_purchase_yes_rate"] = s4_num[purchase_cols].mean(axis=1, skipna=True)
        if "Form A _1" in s4_num.columns:
            sidecar["s4_base_rate_estimate"] = pd.to_numeric(s4_num["Form A _1"], errors="coerce")
        if named_task_cols:
            named_block = s4_num[named_task_cols]
            sidecar["s4_named_task_mean"] = named_block.mean(axis=1, skipna=True)
            sidecar["s4_named_task_std"] = named_block.std(axis=1, skipna=True)
        feature_df = feature_df.merge(sidecar, on="person_id", how="left")

    numeric_feature_cols = [c for c in feature_df.columns if c != "person_id"]
    missing_rates = feature_df[numeric_feature_cols].isna().mean(axis=0)
    nunique = feature_df[numeric_feature_cols].nunique(dropna=True)
    keep_cols = [c for c in numeric_feature_cols if missing_rates[c] <= 0.97 and nunique[c] > 1]
    feature_df = feature_df[["person_id"] + keep_cols].copy()
    sidecar = load_persona_sidecar()
    if not sidecar.empty:
        feature_df = feature_df.merge(sidecar, on="person_id", how="left")
    return feature_df, surveys


def load_question_rows(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def parse_scale_descriptor(options) -> tuple[float, float, bool]:
    if isinstance(options, str):
        nums = re.findall(r"-?\d+\.?\d*", options)
        if len(nums) >= 2:
            return float(nums[0]), float(nums[1]), False
        return 0.0, 100.0, False
    values = []
    if isinstance(options, list):
        for opt in options:
            nums = re.findall(r"^-?\d+\.?\d*", str(opt).strip())
            if nums:
                values.append(float(nums[0]))
    if values:
        return min(values), max(values), True
    return 1.0, float(len(options) if isinstance(options, list) else 5), True


def option_by_number(options: list[str], number: int) -> str:
    for opt in options:
        if str(opt).strip().startswith(f"{number}"):
            return opt
    idx = max(0, min(len(options) - 1, number - 1))
    return options[idx]


def canonicalize_options(options):
    if isinstance(options, list):
        return [str(opt) for opt in options]
    return str(options or "")


def question_signature_key(question_id, question_text, context, options):
    payload = {
        "question_id": str(question_id or "").strip(),
        "question_text": str(question_text or "").strip(),
        "context": str(context or "").strip(),
        "options": canonicalize_options(options),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def load_question_hints(path: Path | None) -> dict[str, dict]:
    if path is None:
        return {}
    rows = json.loads(path.read_text())
    out = {}
    for row in rows:
        qkey = str(row.get("question_key") or "").strip()
        if qkey:
            out[qkey] = row
        qid = str(row.get("question_id") or "").strip()
        if qid and qid not in out:
            out[qid] = row
    return out


def build_survey_value_lookup(surveys: dict[str, pd.DataFrame]) -> dict[tuple[str, str], dict]:
    survey_file_map = {
        "s1": "survey_1_numbers.csv",
        "s2": "survey_2_numbers.csv",
        "s3": "survey_3_numbers.csv",
        "s4": "survey_4_numbers.csv",
    }
    lookup = {}
    for survey_key, survey in surveys.items():
        survey_file = survey_file_map.get(survey_key, survey_key)
        frame = survey.copy()
        frame["person_id"] = frame["person_id"].astype(str).str.strip().str.lower()
        frame = frame.set_index("person_id")
        for col in frame.columns:
            vals = pd.to_numeric(frame[col], errors="coerce").dropna()
            if len(vals) < 20:
                continue
            low = float(vals.min())
            high = float(vals.max())
            if not np.isfinite(low) or not np.isfinite(high) or high <= low:
                continue
            lookup[(survey_file, col)] = {
                "values": vals.to_dict(),
                "low": low,
                "high": high,
            }
    return lookup


def hint_lookup(question: dict, hint_map: dict[str, dict]) -> dict | None:
    qkey = question_signature_key(
        question.get("question_id"),
        question.get("question_text"),
        question.get("context"),
        question.get("options"),
    )
    if qkey in hint_map:
        return hint_map[qkey]
    qid = str(question.get("question_id") or "").strip()
    return hint_map.get(qid)


def row_trait(row: pd.Series, trait: str) -> float:
    value = row.get(f"pct__{trait}", np.nan)
    if pd.notna(value):
        return float(value)
    return 0.5


def option_position(options: list[str], option: str) -> float:
    if len(options) <= 1 or option not in options:
        return 0.5
    return options.index(option) / (len(options) - 1)


def pick_nearest_position_option(options: list[str], target: float) -> str:
    target = float(np.clip(target, 0.0, 1.0))
    ranked = sorted(
        ((abs(option_position(options, option) - target), option) for option in options),
        key=lambda item: item[0],
    )
    return ranked[0][1]


def normalize_option_to_question(raw_option: object, question: dict) -> str | None:
    options = question.get("options")
    if not isinstance(options, list):
        return None
    text = str(raw_option or "").strip()
    if not text:
        return None
    lowered = text.lower()
    for option in options:
        if lowered == str(option).strip().lower():
            return str(option)
    match = re.match(r"^\s*(\d+)\b", text)
    if match:
        return option_by_number(options, int(match.group(1)))
    for option in options:
        otext = str(option).strip().lower()
        if lowered in otext or otext in lowered:
            return str(option)
    return None


def build_hint_trait_weights(hint: dict) -> dict[str, float]:
    if not hint:
        return {}
    payload = hint.get("offline_semantic_payload") or {}
    confidence = float(
        np.clip(
            float(hint.get("semantic_confidence", hint.get("confidence", 0.0)) or 0.0),
            0.0,
            1.0,
        )
    )
    empirical = float(np.clip(float(hint.get("empirical_signal_strength", 0.0) or 0.0), 0.0, 1.0))
    disagreement = float(np.clip(float(hint.get("disagreement_score", 0.0) or 0.0), 0.0, 1.0))
    scale = (0.25 + 0.45 * confidence + 0.30 * empirical) * (1.0 - 0.35 * disagreement)
    priors: dict[str, float] = {}
    for source in (payload.get("trait_weights", {}) or {}, hint.get("trait_weights", {}) or {}):
        for trait, value in source.items():
            priors[str(trait)] = priors.get(str(trait), 0.0) + float(value) * scale
    for dim, value in (hint.get("relevant_dimensions", {}) or {}).items():
        if dim not in QUESTION_HINT_DIM_TO_TRAITS:
            continue
        magnitude = min(1.0, abs(float(value)) * 2.5)
        for trait, weight in QUESTION_HINT_DIM_TO_TRAITS[dim].items():
            priors[trait] = priors.get(trait, 0.0) + magnitude * weight * scale
    for name, value in (hint.get("relevant_derived", {}) or {}).items():
        if name not in QUESTION_HINT_DERIVED_TO_TRAITS:
            continue
        magnitude = min(1.0, abs(float(value)) * 2.0)
        for trait, weight in QUESTION_HINT_DERIVED_TO_TRAITS[name].items():
            priors[trait] = priors.get(trait, 0.0) + magnitude * weight * scale
    for domain in (hint.get("matched_domains", []) or [])[:8]:
        for trait, weight in QUESTION_HINT_DOMAIN_TO_TRAITS.get(str(domain), {}).items():
            priors[trait] = priors.get(trait, 0.0) + 0.2 * weight * scale
    return {trait: float(np.clip(value, -1.0, 1.0)) for trait, value in priors.items() if abs(value) > 1e-9}


def build_hint_option_affinities(question: dict, hint: dict) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    payload = hint.get("offline_semantic_payload") or {}
    for source in ((payload.get("option_affinities", {}) or {}), (hint.get("option_affinities", {}) or {})):
        for raw_option, affinities in source.items():
            option = normalize_option_to_question(raw_option, question)
            if not option:
                continue
            target = out.setdefault(option, {})
            for trait, value in (affinities or {}).items():
                target[str(trait)] = float(np.clip(target.get(str(trait), 0.0) + float(value), -1.0, 1.0))
    for item in hint.get("option_signatures", []) or []:
        option = normalize_option_to_question(item.get("option"), question)
        if not option:
            continue
        affinities = out.setdefault(option, {})
        for dim, value in (item.get("signature", {}) or {}).items():
            for trait, weight in QUESTION_HINT_DIM_TO_TRAITS.get(dim, {}).items():
                affinities[trait] = affinities.get(trait, 0.0) + float(value) * weight
        for tag in (item.get("semantic_tags", []) or [])[:6]:
            for trait, weight in QUESTION_HINT_TAG_TO_TRAIT_AFFINITY.get(str(tag), {}).items():
                affinities[trait] = affinities.get(trait, 0.0) + weight
        out[option] = {trait: float(np.clip(value, -1.0, 1.0)) for trait, value in affinities.items() if abs(value) > 1e-9}
    return out


def compute_hint_anchor(question: dict, row: pd.Series, hint: dict, survey_value_lookup: dict[tuple[str, str], dict]) -> float | None:
    refs = hint.get("empirical_match_refs", []) or hint.get("empirical_anchor_candidates", []) or []
    if not refs:
        return None
    pid = str(question.get("person_id") or "").strip().lower()
    center_sum = 0.0
    center_weight = 0.0
    for ref in refs[:5]:
        sim = float(ref.get("similarity", 0.0) or 0.0)
        if sim < 0.18:
            continue
        entry = survey_value_lookup.get((str(ref.get("survey_file")), str(ref.get("column"))))
        if not entry:
            continue
        value = entry["values"].get(pid)
        if value is None:
            continue
        low = float(entry["low"])
        high = float(entry["high"])
        if high <= low:
            continue
        normalized = ((float(value) - low) / (high - low)) * 2.0 - 1.0
        center_sum += sim * normalized
        center_weight += sim
    if center_weight <= 0:
        return None
    return center_sum / center_weight


def infer_unseen_answer_from_hint(question: dict, row: pd.Series, hint: dict, survey_value_lookup: dict[tuple[str, str], dict]) -> tuple[object, str, float] | None:
    if not hint:
        return None
    payload = hint.get("offline_semantic_payload") or {}
    options = question.get("options")
    option_list = options if isinstance(options, list) else [str(options)]
    if not option_list:
        return None

    min_val, max_val, is_discrete = parse_scale_descriptor(options)
    tendency = choose_norm_tendency(row, min_val, max_val)
    anchor = compute_hint_anchor(question, row, hint, survey_value_lookup)
    trait_weights = build_hint_trait_weights(hint)
    option_affinities = build_hint_option_affinities(question, hint)
    trait_scalar = 0.0
    for trait, weight in trait_weights.items():
        trait_scalar += float(weight) * (row_trait(row, trait) - 0.5)
    trait_scalar = float(np.clip(trait_scalar, -0.75, 0.75))
    hint_conf = float(np.clip(float(hint.get("semantic_confidence", hint.get("confidence", 0.0)) or 0.0), 0.0, 1.0))
    empirical = float(np.clip(float(hint.get("empirical_signal_strength", 0.0) or 0.0), 0.0, 1.0))
    disagreement = float(np.clip(float(hint.get("disagreement_score", 0.0) or 0.0), 0.0, 1.0))
    confidence = float(
        np.clip(
            (0.20 + 0.45 * hint_conf + 0.25 * empirical + (0.10 if anchor is not None else 0.0))
            * (1.0 - 0.30 * disagreement),
            0.0,
            0.95,
        )
    )

    numeric_rule = hint.get("numeric_rule") or payload.get("numeric_rule")
    if numeric_rule and isinstance(options, str):
        baseline = float(np.clip(float(numeric_rule.get("baseline", 0.5) or 0.5), 0.0, 1.0))
        value01 = baseline
        for trait, slope in (numeric_rule.get("trait_slopes", {}) or {}).items():
            value01 += float(slope) * (row_trait(row, str(trait)) - 0.5)
        if anchor is not None:
            value01 = 0.65 * value01 + 0.35 * ((anchor + 1.0) / 2.0)
        else:
            value01 = 0.78 * value01 + 0.22 * tendency
        value = min_val + float(np.clip(value01, 0.0, 1.0)) * (max_val - min_val)
        return round(float(np.clip(value, min_val, max_val)), 1), "hint_numeric_rule", confidence

    if isinstance(options, str):
        base = 0.5 + 0.60 * trait_scalar
        if anchor is not None:
            base = 0.52 * base + 0.48 * ((anchor + 1.0) / 2.0)
        else:
            base = 0.80 * base + 0.20 * tendency
        value = min_val + float(np.clip(base, 0.0, 1.0)) * (max_val - min_val)
        return round(float(np.clip(value, min_val, max_val)), 1), "hint_numeric_semantic", confidence

    if option_affinities:
        scores = {}
        for option in option_list:
            total = 0.0
            for trait, affinity in option_affinities.get(str(option), {}).items():
                total += float(affinity) * (row_trait(row, trait) - 0.5)
            if anchor is not None:
                total += 0.18 * (1.0 - abs(option_position(option_list, str(option)) - ((anchor + 1.0) / 2.0)))
            total += 0.05 * (0.5 - abs(option_position(option_list, str(option)) - tendency))
            scores[str(option)] = total
        if scores:
            return max(scores.items(), key=lambda item: item[1])[0], "hint_option_semantic", confidence

    target = 0.5 + 0.70 * trait_scalar
    if anchor is not None:
        target = 0.55 * target + 0.45 * ((anchor + 1.0) / 2.0)
    else:
        target = 0.80 * target + 0.20 * tendency
    if is_discrete:
        pred = pick_nearest_position_option(option_list, target)
        return pred, "hint_scale_semantic", confidence
    value = min_val + float(np.clip(target, 0.0, 1.0)) * (max_val - min_val)
    return round(float(np.clip(value, min_val, max_val)), 1), "hint_continuous_semantic", confidence


def choose_norm_tendency(row: pd.Series, min_val: float, max_val: float) -> float:
    scale_size = int(round(max_val - min_val + 1)) if max_val - min_val < 20 else 101
    same_scale = row.get(f"s3_norm_mean", np.nan) if scale_size >= 5 else row.get(f"s2_norm_mean", np.nan)
    global_mean = row.get("s1_norm_mean", np.nan)
    if pd.notna(same_scale):
        tendency = 0.65 * float(same_scale) + 0.35 * float(global_mean if pd.notna(global_mean) else 0.5)
    else:
        tendency = float(global_mean if pd.notna(global_mean) else 0.5)
    return float(np.clip(tendency, 0.0, 1.0))


def infer_unseen_answer(question: dict, row: pd.Series) -> tuple[object, str, float]:
    text = " ".join(filter(None, [question.get("context"), question.get("question_text")])).lower()
    options = question.get("options")
    option_list = options if isinstance(options, list) else [str(options)]
    demo = {k.replace("demo__", ""): row.get(k, "") for k in row.index if k.startswith("demo__")}
    pct = {k.replace("pct__", ""): row.get(k, np.nan) for k in row.index if k.startswith("pct__")}

    political = str(demo.get("political_views", "")).lower()
    affiliation = str(demo.get("political_affiliation", "")).lower()
    employment = str(demo.get("employment_status", "")).lower()
    income = str(demo.get("income", "")).lower()
    race = str(demo.get("race", "")).lower()
    education = str(demo.get("education_level", "")).lower()
    age = str(demo.get("age", "")).lower()
    citizen = str(demo.get("citizen_of_the_us", "")).lower()

    ext = float(pct.get("extraversion", np.nan)) if pd.notna(pct.get("extraversion", np.nan)) else 0.5
    agr = float(pct.get("agreeableness", np.nan)) if pd.notna(pct.get("agreeableness", np.nan)) else 0.5
    con = float(pct.get("conscientiousness", np.nan)) if pd.notna(pct.get("conscientiousness", np.nan)) else 0.5
    opn = float(pct.get("openness", np.nan)) if pd.notna(pct.get("openness", np.nan)) else 0.5
    neu = float(pct.get("neuroticism", np.nan)) if pd.notna(pct.get("neuroticism", np.nan)) else 0.5
    selfmonitor = float(pct.get("selfmonitor", np.nan)) if pd.notna(pct.get("selfmonitor", np.nan)) else 0.5

    if "did you do any work for either pay or profit" in text:
        if "retired" in employment:
            return option_by_number(option_list, 3), "employment-status", 0.93
        if "disabled" in employment:
            return option_by_number(option_list, 4), "employment-status", 0.93
        if "unable" in employment:
            return option_by_number(option_list, 5), "employment-status", 0.93
        if any(term in employment for term in ["full-time", "part-time", "self-employed"]):
            return option_by_number(option_list, 1), "employment-status", 0.88
        return option_by_number(option_list, 2), "employment-status", 0.6

    if "financial situation" in text:
        if any(term in income for term in ["100,000", "150,000", "200,000"]):
            return option_by_number(option_list, 1), "income-satisfaction", 0.85
        if any(term in income for term in ["75,000", "50,000"]):
            return option_by_number(option_list, 2), "income-satisfaction", 0.7
        return option_by_number(option_list, 3), "income-satisfaction", 0.62

    if "people running the press" in text:
        if "very conservative" in political or "conservative" in political or "republican" in affiliation:
            return option_by_number(option_list, 3), "press-trust-politics", 0.88
        if "very liberal" in political or "liberal" in political or "democrat" in affiliation:
            return option_by_number(option_list, 1), "press-trust-politics", 0.8
        return option_by_number(option_list, 2), "press-trust-politics", 0.65

    if "preference in hiring and promotion of black people" in text:
        if "black" in race and ("liberal" in political or "democrat" in affiliation):
            return option_by_number(option_list, 1), "affirmative-action-politics-race", 0.85
        if "very liberal" in political or ("liberal" in political and "white" not in race):
            return option_by_number(option_list, 2), "affirmative-action-politics-race", 0.76
        if "conservative" in political or "republican" in affiliation or "white" in race:
            return option_by_number(option_list, 4 if "strongly oppose" in " ".join(option_list).lower() else 3), "affirmative-action-politics-race", 0.8
        return option_by_number(option_list, 3), "affirmative-action-politics-race", 0.55

    if "government in washington should do everything possible" in text:
        if "very liberal" in political:
            return option_by_number(option_list, 1), "poverty-role-politics", 0.9
        if "liberal" in political:
            return option_by_number(option_list, 2), "poverty-role-politics", 0.82
        if "moderate" in political:
            return option_by_number(option_list, 3), "poverty-role-politics", 0.7
        if "conservative" in political or "republican" in affiliation:
            return option_by_number(option_list, 5), "poverty-role-politics", 0.88
        return option_by_number(option_list, 3), "poverty-role-politics", 0.55

    if "highest level of education your father completed" in text:
        if "postgraduate" in education:
            return option_by_number(option_list, 6), "parent-education-proxy", 0.58
        if "college graduate" in education or "postgraduate" in education:
            return option_by_number(option_list, 5), "parent-education-proxy", 0.55
        if "some college" in education:
            return option_by_number(option_list, 3), "parent-education-proxy", 0.5
        if "high school" in education:
            return option_by_number(option_list, 2), "parent-education-proxy", 0.5
        return option_by_number(option_list, 1), "parent-education-proxy", 0.45

    if "whether or not you voted in that election" in text:
        if "no" not in citizen and any(token in age for token in ["30-49", "50-64", "65", "75+"]):
            return option_by_number(option_list, 1), "turnout-demographics", 0.75
        if citizen == "yes" and ("postgraduate" in education or "100,000" in income):
            return option_by_number(option_list, 1), "turnout-demographics", 0.72
        return option_by_number(option_list, 2), "turnout-demographics", 0.52

    if "did you vote for joe biden or donald trump" in text:
        if "democrat" in affiliation or "very liberal" in political or "liberal" in political:
            return option_by_number(option_list, 1), "vote-choice-politics", 0.94
        if "republican" in affiliation or "very conservative" in political or "conservative" in political:
            return option_by_number(option_list, 2), "vote-choice-politics", 0.94
        return option_by_number(option_list, 3), "vote-choice-politics", 0.5

    if "number of likes" in text:
        score = 4 + round(2.2 * (ext - 0.5) + 1.4 * (selfmonitor - 0.5) - 0.8 * (1 if "50-64" in age or "65" in age else 0))
        score = int(np.clip(score, 1, 7))
        return option_by_number(option_list, score), "social-sharing-importance", 0.58

    if "receive poorer service than other people at restaurants or stores" in text:
        if any(term in race for term in ["black", "hispanic", "asian", "native"]):
            return option_by_number(option_list, 3), "experienced-discrimination", 0.62
        return option_by_number(option_list, 5 if neu < 0.6 else 4), "experienced-discrimination", 0.52

    min_val, max_val, is_discrete = parse_scale_descriptor(options)
    tendency = choose_norm_tendency(row, min_val, max_val)
    raw_value = min_val + tendency * (max_val - min_val)
    if is_discrete:
        pred = int(np.clip(round(raw_value), min_val, max_val))
        return option_by_number(option_list, pred), "generic-scale-tendency", 0.35
    return round(float(np.clip(raw_value, min_val, max_val)), 1), "generic-scale-tendency", 0.35


def run_unseen_inference(
    questions_json: Path,
    output_json: Path,
    profile_csv: Path,
    question_hints_json: Path | None = None,
) -> dict:
    feature_df, surveys = build_feature_table(use_survey4_sidecar=True)
    questions = load_question_rows(questions_json)
    profile_csv.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(profile_csv, index=False)
    feature_map = feature_df.set_index("person_id").to_dict(orient="index")
    hint_map = load_question_hints(question_hints_json)
    survey_value_lookup = build_survey_value_lookup(surveys)

    out_rows = []
    family_counts = {}
    for item in questions:
        row = dict(item)
        pid = str(row["person_id"]).strip().lower()
        prof = feature_map.get(pid)
        if prof is None:
            row["predicted_answer"] = None
            row["ian_family"] = "missing-profile"
            row["ian_confidence"] = 0.0
        else:
            hint = hint_lookup(row, hint_map)
            hinted = infer_unseen_answer_from_hint(row, pd.Series(prof), hint, survey_value_lookup) if hint else None
            if hinted is not None:
                pred, family, conf = hinted
            else:
                pred, family, conf = infer_unseen_answer(row, pd.Series(prof))
            row["predicted_answer"] = pred
            row["ian_family"] = family
            row["ian_confidence"] = conf
            family_counts[family] = family_counts.get(family, 0) + 1
        out_rows.append(row)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(out_rows, indent=2))
    return {"rows": len(out_rows), "families": family_counts, "output": str(output_json)}


def build_target_specs(surveys: dict[str, pd.DataFrame]) -> list[TargetSpec]:
    question_lookups = {
        "survey_1_numbers.csv": load_question_lookup(ROOT / "survey_1_numbers.csv"),
        "survey_2_numbers.csv": load_question_lookup(ROOT / "survey_2_numbers.csv"),
        "survey_3_numbers.csv": load_question_lookup(ROOT / "survey_3_numbers.csv"),
    }
    out = []
    for item in HOLDOUT_ITEMS:
        survey = surveys[item["survey_key"]]
        lookup = question_lookups[item["survey_file"]]
        values = pd.to_numeric(survey[item["column"]], errors="coerce").to_numpy(dtype=float)
        valid_mask = ~np.isnan(values)
        unique_values = sorted(np.unique(values[valid_mask]).tolist())
        natural_range = float(np.nanmax(values[valid_mask]) - np.nanmin(values[valid_mask])) if valid_mask.any() else 1.0
        context, question_text = split_prompt(lookup[item["column"]])
        out.append(
            TargetSpec(
                question_id=item["question_id"],
                survey_file=item["survey_file"],
                survey_key=item["survey_key"],
                column=item["column"],
                feature_name=f"{item['survey_key']}__{item['column']}",
                question_text=question_text,
                context=context,
                values=values,
                natural_range=natural_range if natural_range > 0 else 1.0,
                unique_values=unique_values,
            )
        )
    return out


def official_target_score(y_true: np.ndarray, y_pred: np.ndarray, natural_range: float) -> tuple[float, float, float]:
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    if mask.sum() < 5:
        return 0.0, 0.0, 0.0
    yt = y_true[mask]
    yp = y_pred[mask]
    acc = max(0.0, 1.0 - np.mean(np.abs(yp - yt)) / max(natural_range, 1.0))
    if np.std(yt) < 1e-9 or np.std(yp) < 1e-9:
        corr = 0.0
    else:
        corr = max(0.0, float(pearsonr(yp, yt).statistic))
    return acc, corr, acc + corr


def build_model_factories(spec: TargetSpec) -> dict[str, object]:
    small_scale = len(spec.unique_values) <= 5
    min_leaf = 3 if small_scale else 4
    factories = {
        "hgb": lambda: HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.035,
            max_iter=260,
            min_samples_leaf=min_leaf,
            l2_regularization=0.1,
            random_state=42,
        ),
        "extra": lambda: ExtraTreesRegressor(
            n_estimators=700,
            max_features=0.35,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "rf": lambda: RandomForestRegressor(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }
    if XGBRegressor is not None:
        factories["xgb"] = lambda: XGBRegressor(
            n_estimators=650,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.82,
            colsample_bytree=0.7,
            reg_lambda=2.5,
            reg_alpha=0.1,
            min_child_weight=2,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=1,
            verbosity=0,
        )
    return factories


def weighted_knn_expectation(X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray, n_neighbors: int = 15) -> np.ndarray:
    n_neighbors = max(3, min(n_neighbors, len(X_train)))
    model = KNeighborsRegressor(n_neighbors=n_neighbors, weights="distance")
    model.fit(X_train, y_train)
    return model.predict(X_eval)


def cluster_prior_predictions(cluster_train: np.ndarray, y_train: np.ndarray, cluster_eval: np.ndarray) -> np.ndarray:
    global_mean = float(np.mean(y_train))
    cluster_means = {}
    for cluster_id in np.unique(cluster_train):
        cluster_vals = y_train[cluster_train == cluster_id]
        cluster_means[int(cluster_id)] = float(np.mean(cluster_vals)) if len(cluster_vals) else global_mean
    return np.array([cluster_means.get(int(cluster_id), global_mean) for cluster_id in cluster_eval], dtype=float)


def fit_predict_factory(factory, X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray) -> np.ndarray:
    model = factory()
    model.fit(X_train, y_train)
    return np.asarray(model.predict(X_eval), dtype=float)


def calibrate_predictions(pred: np.ndarray, y_true: np.ndarray, spec: TargetSpec) -> tuple[np.ndarray, dict[str, float]]:
    mask = ~(np.isnan(pred) | np.isnan(y_true))
    if mask.sum() < 10:
        return pred, {"alpha": 1.0, "bias": 0.0, "score": 0.0, "correlation": 0.0}

    low, high = min(spec.unique_values), max(spec.unique_values)
    pred_mean = float(np.nanmean(pred[mask]))
    best = None
    alpha_grid = [0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0]
    bias_grid = [-0.35, -0.2, -0.1, 0.0, 0.1, 0.2, 0.35]
    for alpha in alpha_grid:
        for bias in bias_grid:
            adjusted = pred.copy()
            adjusted[mask] = pred_mean + alpha * (pred[mask] - pred_mean) + bias
            adjusted = np.clip(adjusted, low, high)
            acc, corr, final = official_target_score(y_true[mask], adjusted[mask], spec.natural_range)
            std_ratio = float(np.std(adjusted[mask]) / max(np.std(y_true[mask]), 1e-9))
            target = (
                final
                + 0.04 * corr
                - 0.02 * abs(1.0 - min(std_ratio, 1.8))
            )
            candidate = {
                "alpha": alpha,
                "bias": bias,
                "score": target,
                "accuracy": acc,
                "correlation": corr,
            }
            if best is None or candidate["score"] > best["score"]:
                best = candidate

    calibrated = pred.copy()
    calibrated[mask] = pred_mean + best["alpha"] * (pred[mask] - pred_mean) + best["bias"]
    calibrated = np.clip(calibrated, low, high)
    return calibrated, best


def fit_fold_transforms(
    X_train_raw: np.ndarray,
    X_eval_raw: np.ndarray,
    n_components: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_train_raw = np.where(np.isfinite(X_train_raw), X_train_raw, np.nan)
    X_eval_raw = np.where(np.isfinite(X_eval_raw), X_eval_raw, np.nan)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train = imputer.fit_transform(X_train_raw)
    X_eval = imputer.transform(X_eval_raw)
    X_train_scaled = scaler.fit_transform(X_train)
    X_eval_scaled = scaler.transform(X_eval)

    n_components = min(n_components, X_train_scaled.shape[0] - 1, X_train_scaled.shape[1])
    n_components = max(3, n_components)
    pca = PCA(n_components=n_components, random_state=42)
    embed_train = pca.fit_transform(X_train_scaled)
    embed_eval = pca.transform(X_eval_scaled)

    n_clusters = min(6, max(3, len(embed_train) // 40))
    kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=42)
    cluster_train = kmeans.fit_predict(embed_train)
    cluster_eval = kmeans.predict(embed_eval)
    dist_train = kmeans.transform(embed_train)
    dist_eval = kmeans.transform(embed_eval)

    compact_train = np.hstack([embed_train, dist_train])
    compact_eval = np.hstack([embed_eval, dist_eval])
    return X_train_scaled, X_eval_scaled, compact_train, compact_eval, cluster_train, cluster_eval


def prepare_local_matrices(X_train_raw: np.ndarray, X_eval_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X_train_raw = np.where(np.isfinite(X_train_raw), X_train_raw, np.nan)
    X_eval_raw = np.where(np.isfinite(X_eval_raw), X_eval_raw, np.nan)
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train_raw)
    X_eval = imputer.transform(X_eval_raw)
    return X_train, X_eval


def select_top_feature_indices(X_train: np.ndarray, y_train: np.ndarray, max_features: int = 60) -> np.ndarray:
    corrs = []
    for col_idx in range(X_train.shape[1]):
        col = X_train[:, col_idx]
        if np.std(col) < 1e-9:
            corrs.append(0.0)
            continue
        corr = np.corrcoef(col, y_train)[0, 1]
        corrs.append(abs(corr) if np.isfinite(corr) else 0.0)
    corrs = np.asarray(corrs)
    keep = min(max_features, X_train.shape[1])
    return np.argsort(corrs)[-keep:]


def local_item_neighbor_predictions(X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray, n_neighbors: int = 25) -> np.ndarray:
    n_neighbors = max(5, min(n_neighbors, len(X_train)))
    sim = cosine_similarity(X_eval, X_train)
    nn = np.argsort(-sim, axis=1)[:, :n_neighbors]
    out = np.empty(len(X_eval), dtype=float)
    for row_idx, neigh_idx in enumerate(nn):
        weights = np.maximum(sim[row_idx, neigh_idx], 1e-6)
        out[row_idx] = float(np.sum(weights * y_train[neigh_idx]) / np.sum(weights))
    return out


def baseline_predictions(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    preds = np.full(len(y), np.nan, dtype=float)
    valid_mask = ~np.isnan(y)
    kf = KFold(n_splits=2, shuffle=True, random_state=42)
    for train_idx, val_idx in kf.split(X):
        fold_train = train_idx[valid_mask[train_idx]]
        fold_val = val_idx[valid_mask[val_idx]]
        if len(fold_val) == 0:
            continue
        _, _, compact_train, compact_val, cluster_train, cluster_val = fit_fold_transforms(X[fold_train], X[fold_val])
        y_train = y[fold_train]
        factories = build_model_factories(
            TargetSpec("", "", "", "", "", "", None, y_train, float(np.nanmax(y_train) - np.nanmin(y_train) or 1.0), sorted(np.unique(y_train).tolist()))
        )
        fold_preds = []
        for name in ["hgb", "extra", "rf", "xgb"]:
            if name in factories:
                fold_preds.append(fit_predict_factory(factories[name], compact_train, y_train, compact_val))
        fold_preds.append(weighted_knn_expectation(compact_train, y_train, compact_val, n_neighbors=17))
        fold_preds.append(cluster_prior_predictions(cluster_train, y_train, cluster_val))
        preds[fold_val] = np.mean(fold_preds, axis=0)
    return preds


def build_same_survey_matrix(spec: TargetSpec, surveys: dict[str, pd.DataFrame], person_ids: list[str]) -> np.ndarray:
    survey = surveys[spec.survey_key].copy()
    survey["person_id"] = survey["person_id"].astype(str).str.strip().str.lower()
    survey = survey.set_index("person_id")
    local_cols = [col for col in survey.columns if col != spec.column]
    local = survey.loc[person_ids, local_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return local.to_numpy(dtype=float)


def align_target_to_feature_order(spec: TargetSpec, surveys: dict[str, pd.DataFrame], feature_person_ids: pd.Series) -> np.ndarray:
    survey = surveys[spec.survey_key][["person_id", spec.column]].copy()
    survey["person_id"] = survey["person_id"].astype(str).str.strip().str.lower()
    survey[spec.column] = pd.to_numeric(survey[spec.column], errors="coerce")
    aligned = (
        pd.DataFrame({"person_id": feature_person_ids.astype(str).str.strip().str.lower()})
        .merge(survey, on="person_id", how="left")[spec.column]
        .to_numpy(dtype=float)
    )
    return aligned


def build_oof_base_predictions(X: np.ndarray, X_local: np.ndarray, y: np.ndarray, spec: TargetSpec) -> dict[str, np.ndarray]:
    preds = {
        "hgb": np.full(len(y), np.nan, dtype=float),
        "extra": np.full(len(y), np.nan, dtype=float),
        "rf": np.full(len(y), np.nan, dtype=float),
        "neighbor": np.full(len(y), np.nan, dtype=float),
        "cluster": np.full(len(y), np.nan, dtype=float),
        "survey_et": np.full(len(y), np.nan, dtype=float),
        "survey_pls": np.full(len(y), np.nan, dtype=float),
        "survey_itemknn": np.full(len(y), np.nan, dtype=float),
    }
    if XGBRegressor is not None:
        preds["xgb"] = np.full(len(y), np.nan, dtype=float)
    valid_indices = np.where(~np.isnan(y))[0]
    if len(valid_indices) < 20:
        mean_val = float(np.nanmean(y))
        for name in preds:
            preds[name][valid_indices] = mean_val
        return preds

    kf = KFold(n_splits=2, shuffle=True, random_state=42)
    for train_sub, val_sub in kf.split(valid_indices):
        fold_train = valid_indices[train_sub]
        fold_val = valid_indices[val_sub]
        _, _, compact_train, compact_val, cluster_train, cluster_val = fit_fold_transforms(X[fold_train], X[fold_val])
        X_local_train, X_local_val = prepare_local_matrices(X_local[fold_train], X_local[fold_val])
        y_train = y[fold_train]
        factories = build_model_factories(spec)
        for name in [n for n in ["hgb", "extra", "rf", "xgb"] if n in factories]:
            preds[name][fold_val] = fit_predict_factory(factories[name], compact_train, y_train, compact_val)

        preds["neighbor"][fold_val] = weighted_knn_expectation(compact_train, y_train, compact_val, n_neighbors=17)
        preds["cluster"][fold_val] = cluster_prior_predictions(cluster_train, y_train, cluster_val)
        top_idx = select_top_feature_indices(X_local_train, y_train, max_features=60)
        survey_et = ExtraTreesRegressor(
            n_estimators=1000,
            max_features=0.3,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        survey_et.fit(X_local_train[:, top_idx], y_train)
        preds["survey_et"][fold_val] = survey_et.predict(X_local_val[:, top_idx])
        ncomp = max(2, min(8, len(top_idx), len(fold_train) - 1))
        survey_pls = PLSRegression(n_components=ncomp)
        survey_pls.fit(X_local_train[:, top_idx], y_train)
        preds["survey_pls"][fold_val] = survey_pls.predict(X_local_val[:, top_idx]).ravel()
        preds["survey_itemknn"][fold_val] = local_item_neighbor_predictions(X_local_train, y_train, X_local_val, n_neighbors=25)

    low, high = min(spec.unique_values), max(spec.unique_values)
    for name in preds:
        preds[name] = np.clip(preds[name], low, high)
    return preds


def select_blend(oof_preds: dict[str, np.ndarray], y: np.ndarray, spec: TargetSpec) -> tuple[dict[str, float], dict]:
    candidate_weights = []
    model_names = list(oof_preds)
    for name in model_names:
        candidate_weights.append({name: 1.0})
    for i, left in enumerate(model_names):
        for right in model_names[i + 1:]:
            for w in [0.2, 0.35, 0.5, 0.65, 0.8]:
                candidate_weights.append({left: w, right: 1.0 - w})
    tree_pool = [name for name in ["hgb", "extra", "rf", "xgb"] if name in model_names]
    if len(tree_pool) >= 2:
        candidate_weights.append({name: 1.0 / len(tree_pool) for name in tree_pool})
    survey_pool = [name for name in ["survey_et", "survey_pls", "survey_itemknn"] if name in model_names]
    if len(survey_pool) >= 2:
        candidate_weights.append({name: 1.0 / len(survey_pool) for name in survey_pool})
    trio_candidates = [
        tuple([name for name in ["hgb", "neighbor", "cluster"] if name in model_names]),
        tuple([name for name in ["extra", "neighbor", "cluster"] if name in model_names]),
        tuple([name for name in ["rf", "neighbor", "cluster"] if name in model_names]),
        tuple([name for name in ["hgb", "extra", "neighbor"] if name in model_names]),
        tuple([name for name in ["hgb", "xgb", "neighbor"] if name in model_names]),
        tuple([name for name in ["extra", "rf", "neighbor"] if name in model_names]),
        tuple([name for name in ["survey_et", "survey_itemknn"] if name in model_names]),
        tuple([name for name in ["survey_et", "survey_pls"] if name in model_names]),
        tuple([name for name in ["survey_et", "extra", "survey_itemknn"] if name in model_names]),
        tuple([name for name in ["survey_et", "hgb", "survey_itemknn"] if name in model_names]),
        tuple([name for name in ["survey_et", "neighbor", "cluster"] if name in model_names]),
    ]
    for trio in trio_candidates:
        if len(trio) >= 2:
            candidate_weights.append({name: 1.0 / len(trio) for name in trio})

    best = None
    for weights in candidate_weights:
        pred = np.zeros(len(y), dtype=float)
        for name, weight in weights.items():
            pred += weight * oof_preds[name]
        pred = np.clip(pred, min(spec.unique_values), max(spec.unique_values))
        pred, calibration = calibrate_predictions(pred, y, spec)
        acc, corr, final = official_target_score(y, pred, spec.natural_range)
        std_ratio = float(np.std(pred) / max(np.std(y), 1e-9))
        if best is None or (final + 0.04 * corr - 0.02 * abs(1.0 - min(std_ratio, 1.8))) > best["target_score"]:
            best = {
                "weights": weights,
                "calibration": {"alpha": calibration["alpha"], "bias": calibration["bias"]},
                "accuracy": acc,
                "correlation": corr,
                "final_score": final,
                "std_ratio": std_ratio,
                "target_score": final + 0.04 * corr - 0.02 * abs(1.0 - min(std_ratio, 1.8)),
            }
    return best["weights"], best


def fit_full_base_predictors(X: np.ndarray, X_local: np.ndarray, y: np.ndarray, spec: TargetSpec) -> dict[str, np.ndarray]:
    _, _, compact, _, cluster_ids, _ = fit_fold_transforms(X, X)
    X_local_fit, X_local_eval = prepare_local_matrices(X_local, X_local)
    preds = {}
    factories = build_model_factories(spec)
    for name in [n for n in ["hgb", "extra", "rf", "xgb"] if n in factories]:
        preds[name] = fit_predict_factory(factories[name], compact, y, compact)
    preds["neighbor"] = weighted_knn_expectation(compact, y, compact, n_neighbors=17)
    preds["cluster"] = cluster_prior_predictions(cluster_ids, y, cluster_ids)
    top_idx = select_top_feature_indices(X_local_fit, y, max_features=60)
    survey_et = ExtraTreesRegressor(
        n_estimators=1000,
        max_features=0.3,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    survey_et.fit(X_local_fit[:, top_idx], y)
    preds["survey_et"] = survey_et.predict(X_local_eval[:, top_idx])
    ncomp = max(2, min(8, len(top_idx), len(y) - 1))
    survey_pls = PLSRegression(n_components=ncomp)
    survey_pls.fit(X_local_fit[:, top_idx], y)
    preds["survey_pls"] = survey_pls.predict(X_local_eval[:, top_idx]).ravel()
    preds["survey_itemknn"] = local_item_neighbor_predictions(X_local_fit, y, X_local_eval, n_neighbors=25)
    low, high = min(spec.unique_values), max(spec.unique_values)
    for name in preds:
        preds[name] = np.clip(preds[name], low, high)
    return preds


def combine_predictions(base_preds: dict[str, np.ndarray], weights: dict[str, float], spec: TargetSpec, calibration: dict[str, float] | None = None) -> np.ndarray:
    pred = np.zeros(len(next(iter(base_preds.values()))), dtype=float)
    for name, weight in weights.items():
        pred += weight * base_preds[name]
    if calibration:
        pred_mean = float(np.mean(pred))
        pred = pred_mean + calibration.get("alpha", 1.0) * (pred - pred_mean) + calibration.get("bias", 0.0)
    return np.clip(pred, min(spec.unique_values), max(spec.unique_values))


def score_benchmark(pred_rows: list[dict], target_specs: list[TargetSpec]) -> dict:
    pred_df = pd.DataFrame(pred_rows)
    pred_df["person_id"] = pred_df["person_id"].astype(str).str.strip().str.lower()
    pred_df["predicted_answer"] = pred_df["predicted_answer"].astype(float)
    spec_map = {spec.question_id: spec for spec in target_specs}
    survey_person_ids = {
        "survey_1_numbers.csv": load_clean_survey(ROOT / "survey_1_numbers.csv")["person_id"].tolist(),
        "survey_2_numbers.csv": load_clean_survey(ROOT / "survey_2_numbers.csv")["person_id"].tolist(),
        "survey_3_numbers.csv": load_clean_survey(ROOT / "survey_3_numbers.csv")["person_id"].tolist(),
    }

    per_question = []
    accs = []
    corrs = []
    exact_hits = 0
    within1_hits = 0
    total = 0

    for question_id, frame in pred_df.groupby("question_id"):
        spec = spec_map[question_id]
        gold_df = pd.DataFrame({"person_id": survey_person_ids[spec.survey_file], "gold": spec.values})
        merged = frame.merge(gold_df, on="person_id", how="inner")
        merged = merged[pd.notna(merged["gold"])].copy()
        y_pred = merged["predicted_answer"].to_numpy(dtype=float)
        y_true = merged["gold"].to_numpy(dtype=float)
        acc, corr, _ = official_target_score(y_true, y_pred, spec.natural_range)
        per_question.append(
            {
                "question_id": spec.question_id,
                "accuracy": acc,
                "correlation": corr,
                "question_text": spec.question_text,
                "n": len(merged),
            }
        )
        accs.append(acc)
        corrs.append(corr)
        exact_hits += int((np.round(y_pred) == np.round(y_true)).sum())
        within1_hits += int((np.abs(np.round(y_pred) - np.round(y_true)) <= 1).sum())
        total += len(merged)

    return {
        "metrics": {
            "mean_accuracy": float(np.mean(accs)),
            "mean_correlation": float(np.mean(corrs)),
            "questions_with_corr": len(corrs),
            "exact_match_accuracy": exact_hits / total if total else 0.0,
            "within_1_accuracy": within1_hits / total if total else 0.0,
        },
        "per_question": per_question,
    }


def run_variant(variant: str) -> tuple[dict, Path]:
    use_survey4_sidecar = variant.endswith("_s4")
    stacked = variant.startswith("stacked")
    run_dir = OUT_DIR / variant
    run_dir.mkdir(parents=True, exist_ok=True)

    feature_df, surveys = build_feature_table(use_survey4_sidecar=use_survey4_sidecar)
    target_specs = build_target_specs(surveys)
    feature_drop = {spec.feature_name for spec in target_specs if spec.feature_name in feature_df.columns}
    feature_cols = [c for c in feature_df.columns if c != "person_id" and c not in feature_drop]
    X_full = feature_df[feature_cols].to_numpy(dtype=float)
    X_full = np.where(np.isfinite(X_full), X_full, np.nan)

    pred_rows = []
    deploy_rows = []
    blend_rows = []
    for idx, spec in enumerate(target_specs, start=1):
        print(f"[{variant}] target {idx}/{len(target_specs)}: {spec.question_id} {spec.question_text[:60]}", flush=True)
        aligned_values = align_target_to_feature_order(spec, surveys, feature_df["person_id"])
        valid_mask = ~np.isnan(aligned_values)
        X = X_full[valid_mask]
        y = aligned_values[valid_mask]
        person_ids = feature_df.loc[valid_mask, "person_id"].tolist()
        X_local = build_same_survey_matrix(spec, surveys, person_ids)

        if stacked:
            oof_base_preds = build_oof_base_predictions(X, X_local, y, spec)
            weights, weight_meta = select_blend(oof_base_preds, y, spec)
            eval_preds = combine_predictions(oof_base_preds, weights, spec, calibration=weight_meta.get("calibration"))
            full_base_preds = fit_full_base_predictors(X, X_local, y, spec)
            deploy_preds = combine_predictions(full_base_preds, weights, spec, calibration=weight_meta.get("calibration"))
            blend_rows.append(
                {
                    "question_id": spec.question_id,
                    "question_text": spec.question_text,
                    "weights": json.dumps(weights, sort_keys=True),
                    "calibration": json.dumps(weight_meta.get("calibration", {}), sort_keys=True),
                    "oof_accuracy": weight_meta["accuracy"],
                    "oof_correlation": weight_meta["correlation"],
                    "oof_final_score": weight_meta["final_score"],
                    "oof_std_ratio": weight_meta.get("std_ratio"),
                }
            )
        else:
            eval_preds = np.clip(
                baseline_predictions(X, y),
                min(spec.unique_values),
                max(spec.unique_values),
            )
            deploy_preds = eval_preds

        for person_id, pred in zip(person_ids, eval_preds):
            pred_rows.append(
                {
                    "person_id": person_id,
                    "question_id": spec.question_id,
                    "context": spec.context,
                    "question_text": spec.question_text,
                    "predicted_answer": float(pred),
                }
            )
        for person_id, pred in zip(person_ids, deploy_preds):
            deploy_rows.append(
                {
                    "person_id": person_id,
                    "question_id": spec.question_id,
                    "context": spec.context,
                    "question_text": spec.question_text,
                    "predicted_answer": float(pred),
                }
            )

    metrics = score_benchmark(pred_rows, target_specs)
    (run_dir / "predictions.json").write_text(json.dumps(pred_rows, indent=2))
    (run_dir / "deploy_predictions.json").write_text(json.dumps(deploy_rows, indent=2))
    (run_dir / "benchmark_metrics.json").write_text(json.dumps(metrics, indent=2))
    if blend_rows:
        pd.DataFrame(blend_rows).to_csv(run_dir / "blend_weights.csv", index=False)
    return metrics, run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Ian single-file stacked benchmark runner")
    ap.add_argument(
        "--variant",
        choices=["baseline_nos4", "stacked_nos4", "stacked_s4", "all"],
        default="all",
        help="Which variant to run.",
    )
    ap.add_argument(
        "--questions-json",
        type=Path,
        help="Run unseen-question inference on a hackathon-format JSON file instead of the holdout benchmark.",
    )
    ap.add_argument(
        "--output-json",
        type=Path,
        default=OUT_DIR / "unseen_inference" / "predictions.json",
        help="Where to write unseen-question predictions.",
    )
    ap.add_argument(
        "--profile-csv",
        type=Path,
        default=OUT_DIR / "unseen_inference" / "feature_profiles.csv",
        help="Where to write the assembled person feature table for unseen inference.",
    )
    ap.add_argument(
        "--question-hints-json",
        type=Path,
        default=None,
        help="Optional psychometric question-schema file (e.g. our model's question_schema.json) to drive unseen inference.",
    )
    args = ap.parse_args()

    if args.questions_json:
        banner("IAN SINGLE-FILE UNSEEN INFERENCE")
        summary = run_unseen_inference(
            questions_json=args.questions_json,
            output_json=args.output_json,
            profile_csv=args.profile_csv,
            question_hints_json=args.question_hints_json,
        )
        print(json.dumps(summary, indent=2))
        return

    variants = ["baseline_nos4", "stacked_nos4", "stacked_s4"] if args.variant == "all" else [args.variant]
    banner("IAN SINGLE-FILE PIPELINE")
    rows = []
    for variant in variants:
        metrics, run_dir = run_variant(variant)
        row = {"model": variant, **metrics["metrics"], "path": str(run_dir)}
        rows.append(row)
        print(json.dumps(row, indent=2))

    if rows:
        summary_df = pd.DataFrame(rows).sort_values(["mean_accuracy", "mean_correlation"], ascending=False)
        summary_df.to_csv(OUT_DIR / "summary_rescored.csv", index=False)
        banner("SUMMARY")
        print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
