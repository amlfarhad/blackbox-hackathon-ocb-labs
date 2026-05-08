from __future__ import annotations

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
from urllib import error, request

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")


ROOT = Path(__file__).resolve().parent.parent
CSV_DIR = ROOT / "hackathon_dataset" / "personas_csv"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)


# =========================
# LLM utils
# =========================

DEFAULT_HTTP_HEADERS = {
    "Accept": "application/json",
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
}


def load_env_files() -> list[str]:
    loaded: list[str] = []
    for path in (ROOT / ".env", ROOT / "persona_api" / ".env"):
        if not path.exists():
            continue
        for raw_line in path.read_text().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
                loaded.append(key)
    return loaded


def detect_llm_provider() -> dict[str, Any] | None:
    load_env_files()
    if os.getenv("GROQ_API_KEY"):
        return {
            "provider": "groq",
            "api_key": os.environ["GROQ_API_KEY"],
            "base_url": "https://api.groq.com/openai/v1/chat/completions",
            "model": os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
            "openai_compatible": True,
        }
    if os.getenv("OPENROUTER_API_KEY"):
        headers = {}
        if os.getenv("OPENROUTER_HTTP_REFERER"):
            headers["HTTP-Referer"] = os.environ["OPENROUTER_HTTP_REFERER"]
        if os.getenv("OPENROUTER_APP_TITLE"):
            headers["X-Title"] = os.environ["OPENROUTER_APP_TITLE"]
        return {
            "provider": "openrouter",
            "api_key": os.environ["OPENROUTER_API_KEY"],
            "base_url": "https://openrouter.ai/api/v1/chat/completions",
            "model": os.getenv("OPENROUTER_MODEL", "openrouter/free"),
            "openai_compatible": True,
            "extra_headers": headers,
        }
    if os.getenv("OPENAI_API_KEY"):
        return {
            "provider": "openai",
            "api_key": os.environ["OPENAI_API_KEY"],
            "base_url": "https://api.openai.com/v1/chat/completions",
            "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            "openai_compatible": True,
        }
    if os.getenv("ANTHROPIC_API_KEY"):
        return {
            "provider": "anthropic",
            "api_key": os.environ["ANTHROPIC_API_KEY"],
            "base_url": "https://api.anthropic.com/v1/messages",
            "model": os.getenv("ANTHROPIC_MODEL", "claude-3-haiku-20240307"),
            "openai_compatible": False,
        }
    return None


def provider_summary(config: dict[str, Any] | None) -> str:
    if not config:
        return "none"
    return f"{config['provider']}:{config['model']}"


def _post_json(url: str, payload: dict[str, Any], *, headers: dict[str, str], timeout: int) -> dict[str, Any]:
    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM HTTP {exc.code}: {body}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"LLM request failed: {exc}") from exc


def call_chat_completion(
    config: dict[str, Any],
    system: str,
    user: str,
    *,
    max_tokens: int = 40,
    temperature: float = 0.0,
    timeout: int = 45,
) -> str:
    if config.get("openai_compatible", False):
        payload = {
            "model": config["model"],
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = {
            "Authorization": f"Bearer {config['api_key']}",
            "Content-Type": "application/json",
        }
        headers.update(DEFAULT_HTTP_HEADERS)
        headers.update(config.get("extra_headers", {}))
        data = _post_json(config["base_url"], payload, headers=headers, timeout=timeout)
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
            return "\n".join(part for part in parts if part).strip()
        return str(content).strip()

    payload = {
        "model": config["model"],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "system": system,
        "messages": [{"role": "user", "content": user}],
    }
    headers = {
        "x-api-key": config["api_key"],
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    headers.update(DEFAULT_HTTP_HEADERS)
    data = _post_json(config["base_url"], payload, headers=headers, timeout=timeout)
    content = data.get("content", [])
    if content and isinstance(content, list):
        first = content[0]
        if isinstance(first, dict):
            return str(first.get("text", "")).strip()
    return ""


# =========================
# scale_utils.py
# =========================

_RANGE_RE = re.compile(
    r"(?:scale\s+of|scale\s+from|from|ranges?\s+from)\s+(-?\d+(?:\.\d+)?)\s+to\s+(-?\d+(?:\.\d+)?)",
    flags=re.IGNORECASE,
)


def _load_question_texts() -> dict[str, str]:
    texts: dict[str, str] = {}
    for survey_num, prefix in [(3, "S3__"), (4, "S4__")]:
        raw = pd.read_csv(
            CSV_DIR / f"survey_{survey_num}_labels.csv",
            header=None,
            nrows=2,
            low_memory=False,
        )
        col_names = raw.iloc[0].astype(str).str.strip().tolist()
        question_texts = raw.iloc[1].astype(str).str.strip().tolist()
        for col, text in zip(col_names, question_texts):
            if col.lower() == "person_id":
                continue
            texts[prefix + col] = text
    return texts


def _extract_bounds_from_text(question_text: str) -> tuple[float, float] | None:
    if not question_text or question_text == "nan":
        return None
    match = _RANGE_RE.search(question_text)
    if match:
        lo = float(match.group(1))
        hi = float(match.group(2))
        return (min(lo, hi), max(lo, hi))
    if "scale from 0 to 100" in question_text.lower():
        return (0.0, 100.0)
    return None


def _is_integer_like(values: np.ndarray) -> bool:
    if values.size == 0:
        return True
    return bool(np.all(np.isfinite(values)) and np.allclose(values, np.round(values)))


def _looks_binary_indicator(orig_col: str) -> bool:
    return bool(
        orig_col.startswith("Beck Depression")
        or re.fullmatch(r"D\d+_\d+", orig_col)
        or orig_col.startswith("Q198_")
        or orig_col.startswith("Q203_")
        or orig_col.startswith("Q275_")
        or orig_col.startswith("Wason Selection _")
        or orig_col.endswith("_choice questions")
    )


def _infer_bounds(target_col: str, question_text: str, values: pd.Series) -> tuple[float, float]:
    explicit = _extract_bounds_from_text(question_text)
    if explicit is not None:
        return explicit

    observed = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    orig_col = target_col.split("__", 1)[1] if "__" in target_col else target_col
    if observed.size == 0:
        return (0.0, 1.0)

    obs_min = float(np.nanmin(observed))
    obs_max = float(np.nanmax(observed))

    if target_col == "S4__base_rate" and set(np.unique(observed)).issubset({30.0, 70.0}):
        return (30.0, 70.0)

    if _is_integer_like(observed):
        unique_ints = set(np.round(observed).astype(int).tolist())
        if unique_ints.issubset({0, 1}):
            return (0.0, 1.0)
        if unique_ints.issubset({1, 2}):
            return (1.0, 2.0)
        if len(unique_ints) == 1 and 1 in unique_ints and _looks_binary_indicator(orig_col):
            return (0.0, 1.0)
        canonical_ranges = [
            (0.0, 4.0),
            (1.0, 4.0),
            (1.0, 5.0),
            (1.0, 7.0),
            (1.0, 10.0),
            (1.0, 11.0),
            (0.0, 100.0),
        ]
        for lo, hi in canonical_ranges:
            if obs_min >= lo and obs_max <= hi:
                return (lo, hi)
    return (obs_min, obs_max)


@lru_cache(maxsize=1)
def get_target_scale_ranges() -> dict[str, tuple[float, float]]:
    question_texts = _load_question_texts()
    ranges: dict[str, tuple[float, float]] = {}
    for survey_num, prefix in [(3, "S3__"), (4, "S4__")]:
        df = pd.read_csv(
            CSV_DIR / f"survey_{survey_num}_numbers.csv",
            skiprows=[1, 2],
            low_memory=False,
        )
        df.columns = df.columns.str.strip()
        for col in [c for c in df.columns if c != "person_id"]:
            prefixed = prefix + col
            ranges[prefixed] = _infer_bounds(prefixed, question_texts.get(prefixed, ""), df[col])
    return ranges


def get_scale_range_for_target(target_col: str) -> tuple[float, float]:
    return get_target_scale_ranges().get(target_col, (0.0, 1.0))


# =========================
# psychometric_personas.py
# =========================

PERSONA_KEYWORDS = (
    "b5_",
    "big five",
    "empathy",
    "trust",
    "risk",
    "loss",
    "cognition",
    "crt",
    "literacy",
    "numeracy",
    "individualism",
    "collectivism",
)

B5_LABELS = {
    "B5_Extr": "extraversion",
    "B5_Agre": "agreeableness",
    "B5_Cons": "conscientiousness",
    "B5_Neur": "neuroticism",
    "B5_Open": "openness",
}


def select_persona_feature_cols(feature_cols: list[str]) -> list[str]:
    selected = []
    for col in feature_cols:
        col_lower = col.lower()
        if any(keyword in col_lower for keyword in PERSONA_KEYWORDS):
            selected.append(col)
    if len(selected) >= 12:
        return selected
    broader = [c for c in feature_cols if not c.startswith("Q1")]
    return broader if len(broader) >= 12 else feature_cols


def softmax_negative_distances(distances: np.ndarray, temperature: float) -> np.ndarray:
    logits = -distances / max(temperature, 1e-6)
    logits = logits - logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=1, keepdims=True)


def _choose_persona_count(train_scaled: np.ndarray, min_k: int, max_k: int, random_state: int) -> tuple[int, pd.DataFrame]:
    rows = []
    best_k = max(2, min_k)
    best_score = -np.inf
    max_allowed = min(max_k, len(train_scaled) - 1)
    if max_allowed < 2:
        return 1, pd.DataFrame([{"k": 1, "silhouette": np.nan}])

    for k in range(max(2, min_k), max_allowed + 1):
        model = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = model.fit_predict(train_scaled)
        if len(np.unique(labels)) < 2:
            score = -np.inf
        else:
            score = silhouette_score(train_scaled, labels)
        rows.append({"k": k, "silhouette": float(score)})
        if score > best_score:
            best_score = score
            best_k = k
    return best_k, pd.DataFrame(rows)


def _summarize_personas(feature_train_df: pd.DataFrame, persona_train_df: pd.DataFrame) -> pd.DataFrame:
    summary = pd.concat([feature_train_df.reset_index(drop=True), persona_train_df.reset_index(drop=True)], axis=1)
    b5_cols = [c for c in feature_train_df.columns if c.startswith("B5_")]
    group = summary.groupby("persona_cluster")
    rows = []
    for cluster_id, frame in group:
        row = {"persona_cluster": int(cluster_id), "n_people": int(len(frame))}
        for col in b5_cols:
            row[col] = float(frame[col].mean()) if col in frame.columns else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values("persona_cluster").reset_index(drop=True)


def _describe_persona(row: pd.Series) -> str:
    phrases = []
    for col, label in B5_LABELS.items():
        val = row.get(col, np.nan)
        if pd.isna(val):
            continue
        if val >= 3.6:
            phrases.append(f"high {label}")
        elif val <= 2.4:
            phrases.append(f"low {label}")
    if not phrases:
        phrases = ["balanced Big Five profile"]
    return ", ".join(phrases[:3])


def build_persona_descriptions(summary_df: pd.DataFrame) -> dict[int, str]:
    descriptions = {}
    for _, row in summary_df.iterrows():
        descriptions[int(row["persona_cluster"])] = _describe_persona(row)
    return descriptions


def build_psychometric_personas(
    X_train_raw: np.ndarray,
    X_eval_raw: np.ndarray,
    feature_cols: list[str],
    min_k: int = 4,
    max_k: int = 8,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    selected_cols = select_persona_feature_cols(feature_cols)
    selected_idx = [feature_cols.index(c) for c in selected_cols]

    X_train_sel = np.where(np.isinf(X_train_raw[:, selected_idx]), np.nan, X_train_raw[:, selected_idx])
    X_eval_sel = np.where(np.isinf(X_eval_raw[:, selected_idx]), np.nan, X_eval_raw[:, selected_idx])

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    train_imp = imputer.fit_transform(X_train_sel)
    eval_imp = imputer.transform(X_eval_sel)
    train_scaled = scaler.fit_transform(train_imp)
    eval_scaled = scaler.transform(eval_imp)

    best_k, silhouette_df = _choose_persona_count(train_scaled, min_k=min_k, max_k=max_k, random_state=random_state)
    if best_k == 1:
        train_df = pd.DataFrame({"persona_cluster": np.zeros(len(X_train_raw), dtype=int), "persona_w_0": np.ones(len(X_train_raw))})
        eval_df = pd.DataFrame({"persona_cluster": np.zeros(len(X_eval_raw), dtype=int), "persona_w_0": np.ones(len(X_eval_raw))})
        feature_train_df = pd.DataFrame(X_train_raw, columns=feature_cols)[selected_cols]
        summary_df = _summarize_personas(feature_train_df, train_df)
        meta = {
            "selected_cols": selected_cols,
            "n_personas": 1,
            "descriptions": build_persona_descriptions(summary_df),
        }
        return train_df, eval_df, summary_df, silhouette_df, meta

    kmeans = KMeans(n_clusters=best_k, n_init=20, random_state=random_state)
    train_labels = kmeans.fit_predict(train_scaled)
    eval_labels = kmeans.predict(eval_scaled)
    train_dist = kmeans.transform(train_scaled)
    eval_dist = kmeans.transform(eval_scaled)
    temperature = float(np.median(train_dist[train_dist > 0])) if np.any(train_dist > 0) else 1.0

    train_weights = softmax_negative_distances(train_dist, temperature)
    eval_weights = softmax_negative_distances(eval_dist, temperature)
    weight_cols = [f"persona_w_{i}" for i in range(best_k)]

    train_df = pd.DataFrame(train_weights, columns=weight_cols)
    train_df["persona_cluster"] = train_labels
    eval_df = pd.DataFrame(eval_weights, columns=weight_cols)
    eval_df["persona_cluster"] = eval_labels

    feature_train_df = pd.DataFrame(X_train_raw, columns=feature_cols)[selected_cols]
    summary_df = _summarize_personas(feature_train_df, train_df)
    meta = {
        "selected_cols": selected_cols,
        "n_personas": best_k,
        "descriptions": build_persona_descriptions(summary_df),
    }
    return train_df, eval_df, summary_df, silhouette_df, meta


def format_persona_mixture(persona_row: pd.Series, descriptions: dict[int, str], top_n: int = 2) -> str:
    weight_cols = [c for c in persona_row.index if c.startswith("persona_w_")]
    if not weight_cols:
        return "No persona mixture available."
    pairs = []
    for col in weight_cols:
        cluster_id = int(col.replace("persona_w_", ""))
        pairs.append((cluster_id, float(persona_row[col])))
    pairs.sort(key=lambda x: x[1], reverse=True)
    lines = []
    for cluster_id, weight in pairs[:top_n]:
        desc = descriptions.get(cluster_id, "general psychometric archetype")
        lines.append(f"{weight:.0%} Persona {cluster_id}: {desc}")
    return "\n".join(lines)


# =========================
# stage1_ml.py
# =========================

BIG5_DOMAINS = {
    "Extraversion": [1, 6, 11, 16, 21, 26, 31, 36],
    "Agreeableness": [2, 7, 12, 17, 22, 27, 32, 37, 42],
    "Conscientiousness": [3, 8, 13, 18, 23, 28, 33, 38, 43],
    "Neuroticism": [4, 9, 14, 19, 24, 29, 34, 39],
    "Openness": [5, 10, 15, 20, 25, 30, 35, 40, 41, 44],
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
    feat = pd.concat(
        [s1["person_id"].reset_index(drop=True), s1_num.reset_index(drop=True), s2_num.reset_index(drop=True)],
        axis=1,
    )
    return feat.merge(b5, on="person_id", how="left")


def make_targets(s3: pd.DataFrame, s4: pd.DataFrame) -> pd.DataFrame:
    s3_num = s3.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")
    s4_num = s4.drop(columns=["person_id"]).apply(pd.to_numeric, errors="coerce")
    s3_num.columns = ["S3__" + c for c in s3_num.columns]
    s4_num.columns = ["S4__" + c for c in s4_num.columns]
    return pd.concat(
        [s3["person_id"].reset_index(drop=True), s3_num.reset_index(drop=True), s4_num.reset_index(drop=True)],
        axis=1,
    )


def train_stage1(uncertainty_pct: int = 30, n_jobs: int = -1, verbose: bool = True):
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

    X_base_raw = merged[feature_cols].values.astype(float)
    Y_raw = merged[target_cols].values.astype(float)
    X_base_raw = np.where(np.isinf(X_base_raw), np.nan, X_base_raw)
    Y_raw = np.where(np.isinf(Y_raw), np.nan, Y_raw)

    persona_df, _, persona_summary_df, silhouette_df, persona_meta = build_psychometric_personas(
        X_train_raw=X_base_raw,
        X_eval_raw=X_base_raw,
        feature_cols=feature_cols,
        random_state=42,
    )
    persona_weight_cols = [c for c in persona_df.columns if c.startswith("persona_w_")]
    persona_cols = persona_weight_cols + ["persona_cluster"]
    persona_numeric = persona_df[persona_cols].copy()
    X_raw = np.hstack([X_base_raw, persona_numeric.to_numpy(dtype=float)])
    feature_cols = feature_cols + persona_cols

    imputer = SimpleImputer(strategy="median").set_output(transform="pandas")
    X_df = imputer.fit_transform(pd.DataFrame(X_raw, columns=feature_cols))
    X = X_df.values
    feature_cols = X_df.columns.tolist()

    n_people, n_features = X.shape
    n_targets = len(target_cols)
    scale_ranges = get_target_scale_ranges()
    print(f"  People: {n_people} | Features: {n_features} | Targets: {n_targets}")
    print(f"  Psychometric personas: {persona_meta['n_personas']} clusters on {len(persona_meta['selected_cols'])} Survey 1+2 features")

    preds = np.full((n_people, n_targets), np.nan)
    uncerts = np.full((n_people, n_targets), np.nan)
    importances = np.zeros((n_targets, n_features))

    rf_kwargs = dict(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=3,
        oob_score=False,
        n_jobs=n_jobs,
        random_state=42,
    )
    hgb_kwargs = dict(
        max_iter=200,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=3,
        random_state=42,
    )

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
        tree_preds = np.array([tree.predict(X) for tree in rf.estimators_])
        rf_std = tree_preds.std(axis=0)

        try:
            hgb = HistGradientBoostingRegressor(**hgb_kwargs)
            hgb.fit(X_tr, y_tr)
            hgb_pred = hgb.predict(X)
        except Exception:
            hgb_pred = rf_pred

        blended = 0.5 * rf_pred + 0.5 * hgb_pred
        min_val, max_val = scale_ranges.get(col, (float(np.nanmin(y_tr)), float(np.nanmax(y_tr))))
        preds[:, j] = np.clip(blended, min_val, max_val)
        uncerts[:, j] = rf_std
        importances[j] = rf.feature_importances_

        if verbose and (j % 50 == 0 or j == n_targets - 1):
            print(f"  [{j+1}/{n_targets}] {col[:40]}")

    predictions_df = pd.DataFrame(preds, columns=target_cols)
    predictions_df.insert(0, "person_id", person_ids)

    uncertainty_df = pd.DataFrame(uncerts, columns=target_cols)
    uncertainty_df.insert(0, "person_id", person_ids)

    importances_df = pd.DataFrame(importances, index=target_cols, columns=feature_cols)

    persona_outputs = {
        "assignments_df": pd.concat([merged[["person_id"]].reset_index(drop=True), persona_df.reset_index(drop=True)], axis=1),
        "summary_df": persona_summary_df,
        "silhouette_df": silhouette_df,
    }
    return predictions_df, uncertainty_df, importances_df, target_cols, tgt_df, persona_outputs


def stage1_main(uncertainty_pct: int = 30) -> None:
    predictions_df, uncertainty_df, importances_df, _, _, persona_outputs = train_stage1(uncertainty_pct)
    predictions_df.to_csv(OUT_DIR / "stage1_predictions.csv", index=False)
    uncertainty_df.to_csv(OUT_DIR / "stage1_uncertainty.csv", index=False)
    importances_df.to_csv(OUT_DIR / "stage1_feature_importance.csv")
    persona_outputs["assignments_df"].to_csv(OUT_DIR / "stage1_persona_assignments.csv", index=False)
    persona_outputs["summary_df"].to_csv(OUT_DIR / "stage1_persona_summary.csv", index=False)
    persona_outputs["silhouette_df"].to_csv(OUT_DIR / "stage1_persona_silhouette.csv", index=False)
    print("\n✅  Stage 1 complete.")
    print(f"    Predictions → {OUT_DIR / 'stage1_predictions.csv'}")
    print(f"    Uncertainty → {OUT_DIR / 'stage1_uncertainty.csv'}")
    print(f"    Importances → {OUT_DIR / 'stage1_feature_importance.csv'}")
    print(f"    Personas → {OUT_DIR / 'stage1_persona_assignments.csv'}")


# =========================
# evaluate.py
# =========================

def load_ground_truth() -> pd.DataFrame:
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

    return pd.concat(
        [s3["person_id"].reset_index(drop=True), s3_num.reset_index(drop=True), s4_num.reset_index(drop=True)],
        axis=1,
    )


def align_predictions(predictions_path: str) -> tuple[pd.DataFrame, list[str], set[str]]:
    preds = pd.read_csv(predictions_path)
    preds["person_id"] = preds["person_id"].astype(str).str.strip().str.lower()
    pred_cols = set(preds.columns) - {"person_id"}
    gt = load_ground_truth()
    merged = preds.merge(gt, on="person_id", suffixes=("_pred", "_true"))
    target_cols = [c for c in gt.columns if c != "person_id"]
    return merged, target_cols, pred_cols


def score_predictions(predictions_path: str, verbose: bool = True) -> dict:
    merged, target_cols, pred_cols = align_predictions(predictions_path)
    scale_ranges = get_target_scale_ranges()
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
        min_scale, max_scale = scale_ranges.get(col, (float(np.nanmin(yt)), float(np.nanmax(yt))))
        scale_range = max_scale - min_scale
        if scale_range <= 0:
            scale_range = 1.0
        mad = np.mean(np.abs(yp - yt))
        acc = max(0.0, 1.0 - mad / scale_range)
        if yt.std() < 1e-9 or yp.std() < 1e-9:
            r = 0.0
        else:
            r, _ = pearsonr(yp, yt)
            r = max(0.0, r)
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
        print(f"  Accuracy  (1 - MAD/scale) : {mean_acc:.4f}")
        print(f"  Pearson r (mean per col)  : {mean_r:.4f}")
        print(f"  ─────────────────────────")
        print(f"  FINAL SCORE               : {final:.4f}  (max 2.0)")
        print(f"  Columns scored            : {len(accuracies)}")
        print(f"{'='*50}\n")
        df = pd.DataFrame(col_results).sort_values("pearson_r", ascending=False)
        print("Top 10 columns by Pearson r:")
        print(df[["col", "accuracy", "pearson_r"]].head(10).to_string(index=False))
        print("\nBottom 10 columns by Pearson r:")
        print(df[["col", "accuracy", "pearson_r"]].tail(10).to_string(index=False))
    return results


def respondent_profile_score(
    predictions_path: str,
    verbose: bool = True,
    standardize_by_question: bool = True,
) -> dict:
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


# =========================
# persona_holdout_validation.py
# =========================

def load_merged_data() -> tuple[pd.DataFrame, list[str], list[str]]:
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
    X_train_raw = np.where(np.isinf(X_train_raw), np.nan, X_train_raw)
    X_eval_raw = np.where(np.isinf(X_eval_raw), np.nan, X_eval_raw)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    return imputer.fit_transform(X_train_raw), imputer.transform(X_eval_raw)


def fit_stage1_predict(
    X_train_raw: np.ndarray,
    Y_train: np.ndarray,
    X_eval_raw: np.ndarray,
    feature_cols: list[str],
    target_cols: list[str],
    min_train: int,
    random_state: int,
    label: str,
) -> np.ndarray:
    psych_train_df, psych_eval_df, _, _, _ = build_psychometric_personas(
        X_train_raw=X_train_raw,
        X_eval_raw=X_eval_raw,
        feature_cols=feature_cols,
        random_state=random_state,
    )
    psych_weight_cols = [c for c in psych_train_df.columns if c.startswith("persona_w_")]
    X_train_raw = np.hstack([X_train_raw, psych_train_df[psych_weight_cols].to_numpy(dtype=float)])
    X_eval_raw = np.hstack([X_eval_raw, psych_eval_df[psych_weight_cols].to_numpy(dtype=float)])

    X_train, X_eval = impute_features(X_train_raw, X_eval_raw)
    n_targets = Y_train.shape[1]
    scale_ranges = get_target_scale_ranges()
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
        mn, mx = scale_ranges.get(target_cols[j], (float(np.nanmin(y_tr)), float(np.nanmax(y_tr))))
        preds[:, j] = np.clip(blended, mn, mx)

        if j % 75 == 0 or j == n_targets - 1:
            print(f"  {label}: [{j+1}/{n_targets}]")
    return preds


def choose_persona_count(signature_train: np.ndarray, min_k: int = 4, max_k: int = 8) -> tuple[int, pd.DataFrame]:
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


def build_persona_features(
    signature_train: np.ndarray,
    signature_eval: np.ndarray,
    n_clusters: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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


def summarize_personas(feature_train_df: pd.DataFrame, persona_train_df: pd.DataFrame) -> pd.DataFrame:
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


def persona_holdout_main(test_size: float = 0.30, min_train: int = 10) -> None:
    merged, feature_cols, target_cols = load_merged_data()
    print(f"Loaded {len(merged)} people, {len(feature_cols)} features, {len(target_cols)} targets.")

    train_df, test_df = train_test_split(merged, test_size=test_size, random_state=42, shuffle=True)
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    print(f"Train people: {len(train_df)} | Test people: {len(test_df)}")

    X_train = train_df[feature_cols].to_numpy(dtype=float)
    X_test = test_df[feature_cols].to_numpy(dtype=float)
    Y_train = train_df[target_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    print("\nStep 1: baseline Stage 1 holdout fit...")
    baseline_test_preds = fit_stage1_predict(X_train, Y_train, X_test, feature_cols, target_cols, min_train, 42, "baseline test")
    baseline_train_preds = fit_stage1_predict(X_train, Y_train, X_train, feature_cols, target_cols, min_train, 42, "baseline train signatures")

    baseline_pred_df = pd.DataFrame(baseline_test_preds, columns=target_cols)
    baseline_pred_df.insert(0, "person_id", test_df["person_id"].to_numpy())
    baseline_path = OUT_DIR / "holdout_baseline_predictions.csv"
    baseline_pred_df.to_csv(baseline_path, index=False)
    baseline_metrics = score_predictions(str(baseline_path), verbose=False)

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
        X_train_persona,
        Y_train,
        X_test_persona,
        feature_cols + persona_feature_cols,
        target_cols,
        min_train,
        123,
        "persona-augmented test",
    )

    persona_pred_df = pd.DataFrame(persona_test_preds, columns=target_cols)
    persona_pred_df.insert(0, "person_id", test_df["person_id"].to_numpy())
    persona_path = OUT_DIR / "holdout_persona_predictions.csv"
    persona_pred_df.to_csv(persona_path, index=False)
    persona_metrics = score_predictions(str(persona_path), verbose=False)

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


# =========================
# persona_cv_validation.py
# =========================

def score_prediction_frame(pred_df: pd.DataFrame, out_name: str) -> dict:
    path = OUT_DIR / out_name
    pred_df.to_csv(path, index=False)
    return score_predictions(str(path), verbose=False)


def persona_cv_main(folds: int = 3, min_train: int = 10) -> None:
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
    kf = KFold(n_splits=folds, shuffle=True, random_state=42)

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X), start=1):
        print(f"\nFold {fold_idx}/{folds}")
        X_train = X[train_idx]
        X_test = X[test_idx]
        Y_train = Y[train_idx]

        baseline_test_preds = fit_stage1_predict(X_train, Y_train, X_test, feature_cols, target_cols, min_train, 42 + fold_idx, f"fold {fold_idx} baseline test")
        baseline_train_preds = fit_stage1_predict(X_train, Y_train, X_train, feature_cols, target_cols, min_train, 42 + fold_idx, f"fold {fold_idx} train signatures")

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
            X_train_persona,
            Y_train,
            X_test_persona,
            feature_cols + persona_weight_cols,
            target_cols,
            min_train,
            123 + fold_idx,
            f"fold {fold_idx} persona test",
        )

        baseline_oof.loc[test_idx, target_cols] = baseline_test_preds
        persona_oof.loc[test_idx, target_cols] = persona_test_preds

        fold_baseline_df = pd.DataFrame(baseline_test_preds, columns=target_cols)
        fold_baseline_df.insert(0, "person_id", person_ids[test_idx])
        fold_persona_df = pd.DataFrame(persona_test_preds, columns=target_cols)
        fold_persona_df.insert(0, "person_id", person_ids[test_idx])

        baseline_metrics = score_prediction_frame(fold_baseline_df, f"persona_cv_fold{fold_idx}_baseline_predictions.csv")
        persona_metrics = score_prediction_frame(fold_persona_df, f"persona_cv_fold{fold_idx}_persona_predictions.csv")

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

    overall_baseline = score_predictions(str(baseline_oof_path), verbose=False)
    overall_persona = score_predictions(str(persona_oof_path), verbose=False)

    results_df = pd.DataFrame(
        [
            {
                "model": "baseline_stage1",
                "accuracy": overall_baseline["accuracy"],
                "pearson_r": overall_baseline["pearson_r"],
                "final_score": overall_baseline["final_score"],
                "n_cols_scored": overall_baseline["n_cols_scored"],
                "folds": folds,
            },
            {
                "model": "persona_augmented_stage1",
                "accuracy": overall_persona["accuracy"],
                "pearson_r": overall_persona["pearson_r"],
                "final_score": overall_persona["final_score"],
                "n_cols_scored": overall_persona["n_cols_scored"],
                "folds": folds,
            },
        ]
    )
    pd.DataFrame(fold_rows).to_csv(OUT_DIR / "persona_cv_fold_results.csv", index=False)
    pd.DataFrame(assignment_rows).to_csv(OUT_DIR / "persona_cv_assignments.csv", index=False)
    results_df.to_csv(OUT_DIR / "persona_cv_results.csv", index=False)

    print("\nPersona CV complete.")
    print(results_df.to_string(index=False))
    print(f"\nSaved baseline OOF predictions -> {baseline_oof_path}")
    print(f"Saved persona OOF predictions -> {persona_oof_path}")
    print(f"Saved overall results -> {OUT_DIR / 'persona_cv_results.csv'}")
    print(f"Saved fold results -> {OUT_DIR / 'persona_cv_fold_results.csv'}")
    print(f"Saved persona assignments -> {OUT_DIR / 'persona_cv_assignments.csv'}")


# =========================
# validate_stage1_ml_cv.py
# =========================

def load_xy() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    s1 = load_survey(CSV_DIR / "survey_1_numbers.csv")
    s2 = load_survey(CSV_DIR / "survey_2_numbers.csv")
    s3 = load_survey(CSV_DIR / "survey_3_numbers.csv")
    s4 = load_survey(CSV_DIR / "survey_4_numbers.csv")

    feat_df = make_features(s1, s2)
    tgt_df = make_targets(s3, s4)
    merged = feat_df.merge(tgt_df, on="person_id", how="inner")

    feature_cols = [c for c in feat_df.columns if c != "person_id" and c in merged.columns]
    target_cols = [c for c in tgt_df.columns if c != "person_id" and c in merged.columns]
    X = merged[feature_cols].to_numpy(dtype=float)
    Y = merged[target_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    person_ids = merged["person_id"].to_numpy()
    return X, Y, person_ids, feature_cols, target_cols


def validate_stage1_split(test_size: float, min_train: int) -> tuple[pd.DataFrame, dict]:
    X, Y, person_ids, feature_cols, target_cols = load_xy()
    scale_ranges = get_target_scale_ranges()
    print(f"Loaded {len(person_ids)} people, {X.shape[1]} features, {len(target_cols)} targets.")

    oof_preds = np.full_like(Y, np.nan, dtype=float)
    train_idx, test_idx = train_test_split(np.arange(len(X)), test_size=test_size, random_state=42)

    print(f"\nTraining on {len(train_idx)} people ({(1-test_size)*100:.0f}%), Evaluating on {len(test_idx)} people ({test_size*100:.0f}%)")
    X_train_raw = X[train_idx]
    X_test_raw = X[test_idx]

    for j, col in enumerate(target_cols):
        y_train_full = Y[train_idx, j]
        y_test_full = Y[test_idx, j]
        train_mask = ~np.isnan(y_train_full)
        test_mask = ~np.isnan(y_test_full)
        if not test_mask.any():
            continue
        if train_mask.sum() < min_train:
            fallback = float(np.nanmean(y_train_full[train_mask])) if train_mask.any() else float(np.nanmean(Y[:, j]))
            oof_preds[test_idx[test_mask], j] = fallback
            continue

        preds = fit_stage1_predict(
            X_train_raw=X_train_raw[train_mask],
            Y_train=y_train_full[train_mask][:, np.newaxis],
            X_eval_raw=X_test_raw[test_mask],
            feature_cols=feature_cols,
            target_cols=[col],
            min_train=min_train,
            random_state=42,
            label=f"cv split {col}",
        )[:, 0]

        observed = y_train_full[train_mask]
        if observed.size:
            mn, mx = scale_ranges.get(col, (float(np.nanmin(observed)), float(np.nanmax(observed))))
            preds = np.clip(preds, mn, mx)
        oof_preds[test_idx[test_mask], j] = preds

        if j % 75 == 0 or j == len(target_cols) - 1:
            print(f"  [{j+1}/{len(target_cols)}] {col[:40]}")

    pred_df = pd.DataFrame(oof_preds, columns=target_cols)
    pred_df.insert(0, "person_id", person_ids)
    out_path = OUT_DIR / "stage1_cv_predictions.csv"
    pred_df.to_csv(out_path, index=False)
    metrics = score_predictions(str(out_path), verbose=False)

    summary = {
        "test_size": test_size,
        "min_train": min_train,
        "accuracy": metrics["accuracy"],
        "pearson_r": metrics["pearson_r"],
        "final_score": metrics["final_score"],
        "n_cols_scored": metrics["n_cols_scored"],
    }
    pd.DataFrame([summary]).to_csv(OUT_DIR / "stage1_cv_summary.csv", index=False)
    return pred_df, summary


def validate_stage1_main(test_size: float = 0.3, min_train: int = 10) -> None:
    _, summary = validate_stage1_split(test_size=test_size, min_train=min_train)
    print("\nStage 1 CV validation complete.")
    print(f"  Accuracy: {summary['accuracy']:.4f} | Pearson r: {summary['pearson_r']:.4f} | Final: {summary['final_score']:.4f}")
    print(f"  Columns scored: {summary['n_cols_scored']}")
    print(f"  Predictions -> {OUT_DIR / 'stage1_cv_predictions.csv'}")
    print(f"  Summary -> {OUT_DIR / 'stage1_cv_summary.csv'}")


# =========================
# stage2 persona ensemble logic
# =========================

def _load_stage2_persona_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    stage1 = pd.read_csv(OUT_DIR / "stage1_predictions.csv")
    personas = pd.read_csv(OUT_DIR / "stage1_persona_assignments.csv")
    stage1["person_id"] = stage1["person_id"].astype(str).str.lower()
    personas["person_id"] = personas["person_id"].astype(str).str.lower()
    merged = stage1.merge(personas, on="person_id", how="inner")
    if merged.empty:
        raise ValueError("Stage 1 predictions and persona assignments did not align.")
    return stage1, merged


def _build_soft_prototypes(merged: pd.DataFrame, target_cols: list[str], weight_cols: list[str]) -> pd.DataFrame:
    rows = []
    for weight_col in weight_cols:
        weights = merged[weight_col].to_numpy(dtype=float)
        denom = weights.sum()
        proto = {"cluster_id": int(weight_col.replace("persona_w_", ""))}
        for col in target_cols:
            values = merged[col].to_numpy(dtype=float)
            proto[col] = float(np.dot(weights, values) / denom) if denom > 0 else float(np.nanmean(values))
        rows.append(proto)
    return pd.DataFrame(rows).sort_values("cluster_id").reset_index(drop=True)


def stage2_persona_main(blend_floor: float = 0.18, blend_ceiling: float = 0.42) -> None:
    stage1, merged = _load_stage2_persona_inputs()
    target_cols = [c for c in stage1.columns if c != "person_id"]
    weight_cols = [c for c in merged.columns if c.startswith("persona_w_")]
    if not weight_cols:
        raise ValueError("No persona weight columns found in stage1_persona_assignments.csv.")

    prototypes = _build_soft_prototypes(merged, target_cols, weight_cols)
    proto_lookup = prototypes.set_index("cluster_id")

    archetype_preds = []
    for _, row in merged.iterrows():
        pred_row = {"person_id": row["person_id"]}
        weights = np.array([float(row[col]) for col in weight_cols], dtype=float)
        weights = weights / weights.sum() if weights.sum() > 0 else np.full(len(weight_cols), 1.0 / len(weight_cols))
        for col in target_cols:
            proto_values = np.array(
                [float(proto_lookup.loc[int(wc.replace("persona_w_", "")), col]) for wc in weight_cols],
                dtype=float,
            )
            pred_row[col] = float(np.dot(weights, proto_values))
        archetype_preds.append(pred_row)
    archetype_df = pd.DataFrame(archetype_preds)

    final_df = stage1.copy()
    uncertainty_path = OUT_DIR / "stage1_uncertainty.csv"
    if uncertainty_path.exists():
        uncertainty_df = pd.read_csv(uncertainty_path)
        uncertainty_df["person_id"] = uncertainty_df["person_id"].astype(str).str.lower()
        uncertainty_df = uncertainty_df.set_index("person_id")
        for col in target_cols:
            col_unc = uncertainty_df.loc[final_df["person_id"], col].to_numpy(dtype=float)
            if np.isnan(col_unc).all() or np.nanmax(col_unc) - np.nanmin(col_unc) < 1e-9:
                alpha = np.full(len(col_unc), blend_floor)
            else:
                norm = (col_unc - np.nanmin(col_unc)) / (np.nanmax(col_unc) - np.nanmin(col_unc))
                alpha = blend_floor + norm * (blend_ceiling - blend_floor)
            final_df[col] = (1.0 - alpha) * final_df[col].to_numpy(dtype=float) + alpha * archetype_df[col].to_numpy(dtype=float)
    else:
        for col in target_cols:
            final_df[col] = 0.75 * final_df[col].to_numpy(dtype=float) + 0.25 * archetype_df[col].to_numpy(dtype=float)

    final_path = OUT_DIR / "stage2_persona_ensemble_predictions.csv"
    archetype_path = OUT_DIR / "stage2_persona_ensemble_only.csv"
    final_df.to_csv(final_path, index=False)
    archetype_df.to_csv(archetype_path, index=False)
    print("Stage 2 persona ensemble complete.")
    print(f"  Final predictions -> {final_path}")
    print(f"  Archetype-only predictions -> {archetype_path}")


# =========================
# stage2_llm.py
# =========================

ML_WEIGHT = 0.4
LLM_WEIGHT = 0.6


def extract_number(text: str, min_val: float, max_val: float) -> float:
    nums = re.findall(r"-?\d+\.?\d*", text)
    if not nums:
        return (min_val + max_val) / 2
    val = float(nums[0])
    return float(np.clip(val, min_val, max_val))


def load_question_labels() -> dict:
    labels = {}
    for survey_num, prefix in [(3, "S3__"), (4, "S4__")]:
        path = CSV_DIR / f"survey_{survey_num}_labels.csv"
        raw = pd.read_csv(path, nrows=3, header=None, low_memory=False)
        col_names = raw.iloc[0].astype(str).str.strip().tolist()
        question_text = raw.iloc[1].astype(str).str.strip().tolist()
        for col, q in zip(col_names, question_text):
            if col.lower() != "person_id" and q not in ("", "nan"):
                labels[prefix + col] = q
    return labels


def _b5_score(s1_row: pd.Series, domain: str, items: list[int]) -> float:
    vals = []
    for item in items:
        col = f"Big Five _{item}"
        if col in s1_row.index:
            v = pd.to_numeric(s1_row[col], errors="coerce")
            if not pd.isna(v):
                vals.append(6 - v if item in REVERSED_ITEMS else v)
    return float(np.mean(vals)) if vals else np.nan


def build_profile(person_id: str, s1: pd.DataFrame, s2: pd.DataFrame) -> str:
    row1 = s1[s1["person_id"] == person_id]
    row2 = s2[s2["person_id"] == person_id]
    if row1.empty:
        return f"Person {person_id}: no Survey 1 data available."

    r1 = row1.iloc[0]
    lines = []
    b5_parts = []
    for domain, items in BIG5_DOMAINS.items():
        score = _b5_score(r1, domain, items)
        if not np.isnan(score):
            b5_parts.append(f"{domain[:4]}={score:.1f}")
    if b5_parts:
        lines.append("Big Five (1-5): " + ", ".join(b5_parts))

    demo_map = {
        "Q12": "sex(1=M,2=F)",
        "Q13": "age_group",
        "Q14": "education",
        "Q17": "political_id",
        "Q18": "income_group",
        "Q19": "political_views",
    }
    demo_parts = []
    for col, label in demo_map.items():
        if col in r1.index:
            val = pd.to_numeric(r1[col], errors="coerce")
            if not pd.isna(val):
                demo_parts.append(f"{label}={val:.0f}")
    if demo_parts:
        lines.append("Demographics: " + ", ".join(demo_parts))

    emp_cols = [c for c in r1.index if c.startswith("Empathy_")]
    emp_vals = pd.to_numeric(r1[emp_cols], errors="coerce").dropna()
    if not emp_vals.empty:
        lines.append(f"Empathy mean: {emp_vals.mean():.2f}")

    nfc_cols = [c for c in r1.index if "need for cognition" in c.lower()]
    nfc_vals = pd.to_numeric(r1[nfc_cols], errors="coerce").dropna()
    if not nfc_vals.empty:
        lines.append(f"Need for Cognition mean: {nfc_vals.mean():.2f}")

    if not row2.empty:
        r2 = row2.iloc[0]
        ind_cols = [c for c in r2.index if c.startswith("Individualism_")]
        ind_vals = pd.to_numeric(r2[ind_cols], errors="coerce").dropna()
        if not ind_vals.empty:
            lines.append(f"Individualism mean: {ind_vals.mean():.2f}")

        trust_cols = [c for c in r2.index if "trust" in c.lower()]
        trust_vals = pd.to_numeric(r2[trust_cols], errors="coerce").dropna()
        if not trust_vals.empty:
            lines.append(f"Trust-related mean: {trust_vals.mean():.2f}")
    return "\n".join(lines) if lines else f"Person {person_id}: limited profile data."


def load_persona_context(feature_df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, dict[int, str]]:
    assignments_path = OUT_DIR / "stage1_persona_assignments.csv"
    summary_path = OUT_DIR / "stage1_persona_summary.csv"

    if assignments_path.exists() and summary_path.exists():
        assignments_df = pd.read_csv(assignments_path)
        assignments_df["person_id"] = assignments_df["person_id"].astype(str).str.strip().str.lower()
        summary_df = pd.read_csv(summary_path)
        descriptions = build_persona_descriptions(summary_df)
        return assignments_df, descriptions

    persona_df, _, _, _, meta = build_psychometric_personas(
        X_train_raw=feature_df[feature_cols].to_numpy(dtype=float),
        X_eval_raw=feature_df[feature_cols].to_numpy(dtype=float),
        feature_cols=feature_cols,
        random_state=42,
    )
    assignments_df = pd.concat([feature_df[["person_id"]].reset_index(drop=True), persona_df.reset_index(drop=True)], axis=1)
    return assignments_df, meta["descriptions"]


def stage2_llm_main(uncertainty_pct: int = 30, dry_run: bool = False, max_calls: int | None = None) -> None:
    print("Loading Stage 1 outputs…")
    stage1_preds = pd.read_csv(OUT_DIR / "stage1_predictions.csv")
    stage1_uncert = pd.read_csv(OUT_DIR / "stage1_uncertainty.csv")
    stage1_preds["person_id"] = stage1_preds["person_id"].astype(str).str.lower()
    stage1_uncert["person_id"] = stage1_uncert["person_id"].astype(str).str.lower()
    target_cols = [c for c in stage1_preds.columns if c != "person_id"]

    print("Loading survey data for profiling…")
    s1 = pd.read_csv(CSV_DIR / "survey_1_numbers.csv", skiprows=[1, 2], low_memory=False)
    s2 = pd.read_csv(CSV_DIR / "survey_2_numbers.csv", skiprows=[1, 2], low_memory=False)
    s1.columns = s1.columns.str.strip()
    s2.columns = s2.columns.str.strip()
    s1["person_id"] = s1["person_id"].astype(str).str.strip().str.lower()
    s2["person_id"] = s2["person_id"].astype(str).str.strip().str.lower()
    feature_df = make_features(s1, s2)
    feature_cols = [c for c in feature_df.columns if c != "person_id"]
    persona_assignments_df, persona_descriptions = load_persona_context(feature_df, feature_cols)
    persona_assignments_df = persona_assignments_df.set_index("person_id")

    scale_ranges = get_target_scale_ranges()
    question_labels = load_question_labels()

    uncert_mat = stage1_uncert.drop(columns=["person_id"]).values
    thresholds = np.nanpercentile(uncert_mat, 100 - uncertainty_pct, axis=0)
    is_uncertain = uncert_mat > thresholds[np.newaxis, :]
    n_uncertain = is_uncertain.sum()
    print(f"  Uncertain cells: {n_uncertain} ({100*n_uncertain/is_uncertain.size:.1f}% of all predictions)")

    if dry_run:
        print("  [DRY RUN] Skipping LLM calls.")
        stage1_preds.to_csv(OUT_DIR / "stage2_predictions.csv", index=False)
        return

    llm_config = detect_llm_provider()
    if not llm_config:
        raise EnvironmentError("No LLM API key found. Set GROQ_API_KEY, OPENROUTER_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY.")
    print(f"  Using {provider_summary(llm_config)}")

    final_preds = stage1_preds.copy()
    person_ids = stage1_preds["person_id"].values

    system_prompt = (
        "You are an expert psychometrician. "
        "When given a person's survey profile and psychometric archetype mix, "
        "predict their numeric response to the given question. "
        "Use the archetype mixture as a soft prior, but personalize the final answer "
        "to the respondent. Respond with a SINGLE number only, no explanation."
    )

    llm_calls = 0
    total_uncertain = int(is_uncertain.sum())

    for j, col in enumerate(target_cols):
        col_uncertain_mask = is_uncertain[:, j]
        if not col_uncertain_mask.any():
            continue

        q_text = question_labels.get(col, col.replace("S3__", "").replace("S4__", ""))
        min_val, max_val = scale_ranges[col]
        scale_desc = f"{min_val:.0f} to {max_val:.0f}"

        for i, (pid, uncertain) in enumerate(zip(person_ids, col_uncertain_mask)):
            if not uncertain:
                continue
            if max_calls is not None and llm_calls >= max_calls:
                final_preds.to_csv(OUT_DIR / "stage2_predictions.csv", index=False)
                print(f"\n⚠️  Reached max LLM calls: {max_calls}")
                print(f"    Partial output → {OUT_DIR / 'stage2_predictions.csv'}")
                return

            profile = build_profile(pid, s1, s2)
            persona_mix = "No persona mixture available."
            if pid in persona_assignments_df.index:
                persona_mix = format_persona_mixture(persona_assignments_df.loc[pid], persona_descriptions, top_n=2)
            stage1_val = float(stage1_preds.loc[i, col])

            user_prompt = (
                f"Person profile:\n{profile}\n\n"
                f"Psychometric archetype mix:\n{persona_mix}\n\n"
                f"Question: {q_text}\n"
                f"Scale: {scale_desc} (integer or decimal)\n"
                f"Respond with a single number."
            )

            try:
                raw = call_chat_completion(llm_config, system_prompt, user_prompt, max_tokens=20, temperature=0.0)
                llm_val = extract_number(raw, min_val, max_val)
                blended = ML_WEIGHT * stage1_val + LLM_WEIGHT * llm_val
                final_preds.loc[i, col] = float(np.clip(blended, min_val, max_val))
            except Exception:
                pass

            llm_calls += 1
            if llm_calls % 100 == 0:
                print(f"  LLM calls: {llm_calls}/{total_uncertain}")

    final_preds.to_csv(OUT_DIR / "stage2_predictions.csv", index=False)
    print(f"\n✅  Stage 2 complete. {llm_calls} LLM calls made.")
    print(f"    Output → {OUT_DIR / 'stage2_predictions.csv'}")


# =========================
# visualize_outputs.py
# =========================

def _setup_plotting():
    os.environ.setdefault("MPLCONFIGDIR", str(OUT_DIR / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    plt.style.use("default")
    sns.set_theme(style="whitegrid", palette="muted")
    plot_dir = OUT_DIR / "plots"
    plot_dir.mkdir(exist_ok=True, parents=True)
    return plt, sns, plot_dir


def plot_feature_importances(imp_df: pd.DataFrame):
    plt, sns, plot_dir = _setup_plotting()
    print("Generating Feature Importances plot...")
    mean_imp = imp_df.mean(axis=0).sort_values(ascending=False)
    top_features = mean_imp.head(20)
    plt.figure(figsize=(10, 8))
    sns.barplot(x=top_features.values, y=top_features.index, palette="viridis")
    plt.title("Top 20 Features by Average Importance (Stage 1 ML)", fontsize=14, pad=15)
    plt.xlabel("Mean RF Feature Importance", fontsize=12)
    plt.ylabel("Feature Name", fontsize=12)
    plt.tight_layout()
    out_path = plot_dir / "feature_importances_top20.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def plot_uncertainty_distribution(uncert_df: pd.DataFrame):
    plt, sns, plot_dir = _setup_plotting()
    print("Generating Uncertainty Distribution plot...")
    uncert_mat = uncert_df.drop(columns=["person_id"]).values.flatten()
    uncert_mat = uncert_mat[~np.isnan(uncert_mat)]
    plt.figure(figsize=(10, 6))
    sns.histplot(uncert_mat, bins=50, kde=True, color="coral", stat="density", alpha=0.6)
    p70 = np.percentile(uncert_mat, 70)
    plt.axvline(x=p70, color="red", linestyle="--", linewidth=2, label=f"Top 30% Threshold (>{p70:.3f})")
    plt.title("Distribution of ML Prediction Uncertainty (RF Tree Std Dev)", fontsize=14, pad=15)
    plt.xlabel("Standard Deviation across RF Trees", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.legend()
    plt.tight_layout()
    out_path = plot_dir / "uncertainty_distribution.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def plot_prediction_heatmap(preds_df: pd.DataFrame, title: str, out_name: str):
    plt, sns, plot_dir = _setup_plotting()
    print(f"Generating {title}...")
    p_df = preds_df.drop(columns=["person_id"])
    col_vars = p_df.var().sort_values(ascending=False)
    top_cols = col_vars.head(30).index
    plot_data = p_df[top_cols]
    plt.figure(figsize=(12, 10))
    sns.heatmap(plot_data.T, cmap="coolwarm", center=plot_data.values.mean(), xticklabels=False, yticklabels=True, cbar_kws={"label": "Predicted Value"})
    plt.title(title, fontsize=14, pad=15)
    plt.xlabel("People (n=233)", fontsize=12)
    plt.ylabel("Target Question", fontsize=12)
    plt.tight_layout()
    out_path = plot_dir / out_name
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def plot_regularized_benchmark(benchmark_df: pd.DataFrame):
    plt, sns, plot_dir = _setup_plotting()
    print("Generating Regularized Regression Benchmark plot...")
    plot_df = benchmark_df.sort_values("final_score", ascending=False).copy()
    melted = plot_df.melt(id_vars=["model"], value_vars=["accuracy", "pearson_r", "final_score"], var_name="metric", value_name="score")
    plt.figure(figsize=(10, 6))
    sns.barplot(data=melted, x="model", y="score", hue="metric", palette="Set2")
    plt.title("Regularized Regression Benchmark", fontsize=14, pad=15)
    plt.xlabel("Model", fontsize=12)
    plt.ylabel("Score", fontsize=12)
    plt.ylim(0, max(1.05, float(melted["score"].max()) * 1.1))
    plt.xticks(rotation=15)
    plt.tight_layout()
    out_path = plot_dir / "regularized_regression_benchmark.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def plot_ridge_alpha_distribution(alpha_df: pd.DataFrame):
    plt, sns, plot_dir = _setup_plotting()
    print("Generating Ridge Alpha Distribution plot...")
    plot_df = alpha_df.dropna(subset=["alpha"]).copy()
    if plot_df.empty:
        return None
    alpha_counts = plot_df["alpha"].value_counts().sort_index()
    plt.figure(figsize=(10, 6))
    sns.barplot(x=alpha_counts.index.astype(str), y=alpha_counts.values, color="steelblue")
    plt.title("RidgeCV Selected Alpha by Target", fontsize=14, pad=15)
    plt.xlabel("Selected Alpha", fontsize=12)
    plt.ylabel("Number of Targets", fontsize=12)
    plt.xticks(rotation=30)
    plt.tight_layout()
    out_path = plot_dir / "ridge_alpha_distribution.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def plot_ridge_coefficient_importance(coef_df: pd.DataFrame):
    plt, sns, plot_dir = _setup_plotting()
    print("Generating Ridge Coefficient Importance plot...")
    mean_abs_coef = coef_df.abs().mean(axis=0).sort_values(ascending=False)
    top_features = mean_abs_coef.head(20)
    plt.figure(figsize=(10, 8))
    sns.barplot(x=top_features.values, y=top_features.index, palette="mako")
    plt.title("Top 20 Ridge Features by Mean Absolute Coefficient", fontsize=14, pad=15)
    plt.xlabel("Mean |Coefficient|", fontsize=12)
    plt.ylabel("Feature Name", fontsize=12)
    plt.tight_layout()
    out_path = plot_dir / "ridge_coefficients_top20.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def visualize_outputs_main() -> None:
    print(f"Loading CSVs from {OUT_DIR}...")
    generated_paths = []
    stage1_pred_path = OUT_DIR / "stage1_predictions.csv"
    stage1_uncert_path = OUT_DIR / "stage1_uncertainty.csv"
    stage1_importance_path = OUT_DIR / "stage1_feature_importance.csv"
    ridge_pred_path = OUT_DIR / "ridge_predictions.csv"
    ridge_coef_path = OUT_DIR / "ridge_coefficients.csv"
    ridge_alpha_path = OUT_DIR / "ridge_alpha_by_target.csv"
    benchmark_path = OUT_DIR / "regularized_regression_benchmark.csv"

    if stage1_pred_path.exists() and stage1_uncert_path.exists() and stage1_importance_path.exists():
        preds = pd.read_csv(stage1_pred_path)
        uncert = pd.read_csv(stage1_uncert_path)
        importances = pd.read_csv(stage1_importance_path, index_col=0)
        print(f"Loaded Stage 1 outputs for {len(preds)} people and {len(preds.columns)-1} targets.")
        generated_paths.append(plot_feature_importances(importances))
        generated_paths.append(plot_uncertainty_distribution(uncert))
        generated_paths.append(plot_prediction_heatmap(preds, "Stage 1 Prediction Heatmap (Top 30 Targets by Variance)", "prediction_heatmap_top30.png"))
    else:
        print("Stage 1 output files not found; skipping tree-model plots.")

    if ridge_pred_path.exists():
        ridge_preds = pd.read_csv(ridge_pred_path)
        print(f"Loaded Ridge predictions for {len(ridge_preds)} people and {len(ridge_preds.columns)-1} targets.")
        generated_paths.append(plot_prediction_heatmap(ridge_preds, "Ridge Prediction Heatmap (Top 30 Targets by Variance)", "ridge_prediction_heatmap_top30.png"))
    else:
        print("Ridge prediction file not found; skipping Ridge heatmap.")

    if ridge_coef_path.exists():
        ridge_coef = pd.read_csv(ridge_coef_path, index_col=0)
        generated_paths.append(plot_ridge_coefficient_importance(ridge_coef))
    else:
        print("Ridge coefficient file not found; skipping Ridge coefficient plot.")

    if ridge_alpha_path.exists():
        ridge_alpha = pd.read_csv(ridge_alpha_path)
        alpha_plot = plot_ridge_alpha_distribution(ridge_alpha)
        if alpha_plot is not None:
            generated_paths.append(alpha_plot)
    else:
        print("Ridge alpha file not found; skipping Ridge alpha plot.")

    if benchmark_path.exists():
        benchmark_df = pd.read_csv(benchmark_path)
        generated_paths.append(plot_regularized_benchmark(benchmark_df))
    else:
        print("Regularized benchmark file not found; skipping benchmark comparison plot.")

    print("\n✅ Visualizations complete! Saved to:")
    for path in generated_paths:
        print(f"  - {path}")


# =========================
# pipeline.py
# =========================

def banner(msg: str) -> None:
    print(f"\n{'─'*60}")
    print(f"  {msg}")
    print(f"{'─'*60}")


def run_stage1_pipeline(uncertainty_pct: int) -> None:
    banner("Stage 1 — Training RF + XGBoost")
    t0 = time.time()
    stage1_main(uncertainty_pct)
    print(f"  ⏱  Stage 1 completed in {time.time()-t0:.0f}s")


def run_stage2_pipeline(uncertainty_pct: int, dry_run: bool, max_calls: int | None = None) -> None:
    banner(f"Stage 2 — LLM Tiebreaker {'(DRY RUN)' if dry_run else ''}")
    t0 = time.time()
    stage2_llm_main(uncertainty_pct, dry_run, max_calls)
    print(f"  ⏱  Stage 2 completed in {time.time()-t0:.0f}s")


def run_stage2_persona_pipeline() -> None:
    banner("Stage 2 — Persona Archetype Ensemble")
    t0 = time.time()
    stage2_persona_main()
    print(f"  ⏱  Stage 2 completed in {time.time()-t0:.0f}s")


def run_evaluate(predictions_path: str, label: str) -> None:
    banner(f"Evaluation — {label}")
    score_predictions(predictions_path, verbose=True)


def pipeline_main(
    uncertainty_pct: int = 30,
    stage1_only: bool = False,
    dry_run: bool = False,
    validate: bool = False,
    stage2_mode: str = "auto",
    max_calls: int | None = None,
) -> None:
    print("\n" + "=" * 60)
    print("  TWO-STAGE REGRESSION + LLM HYBRID PIPELINE")
    print("=" * 60)
    print(f"  Uncertainty threshold : top {uncertainty_pct}%")
    print(f"  Stage 1 only         : {stage1_only}")
    print(f"  Dry run              : {dry_run}")
    print(f"  Validate             : {validate}")
    print(f"  Stage 2 mode         : {stage2_mode}")

    run_stage1_pipeline(uncertainty_pct)
    if validate:
        run_evaluate(str(OUT_DIR / "stage1_predictions.csv"), "Stage 1 (ML only)")

    if stage1_only:
        print("\n✅  Done (Stage 1 only).")
        return

    if stage2_mode == "auto":
        llm_config = detect_llm_provider()
        stage2_mode = "llm" if llm_config else "persona"

    if stage2_mode == "llm":
        run_stage2_pipeline(uncertainty_pct, dry_run, max_calls=max_calls)
        final_output = OUT_DIR / "stage2_predictions.csv"
    else:
        run_stage2_persona_pipeline()
        final_output = OUT_DIR / "stage2_persona_ensemble_predictions.csv"

    if validate:
        label = "Stage 2 (ML + LLM)" if stage2_mode == "llm" else "Stage 2 (Persona Ensemble)"
        run_evaluate(str(final_output), label)

    print("\n✅  Full pipeline complete.")
    print(f"    Final predictions → {final_output}")


# =========================
# CLI
# =========================

def command_stage1(args: argparse.Namespace) -> None:
    stage1_main(args.uncertainty_pct)


def command_stage2_llm(args: argparse.Namespace) -> None:
    stage2_llm_main(args.uncertainty_pct, args.dry_run, args.max_calls)


def command_stage2_persona(args: argparse.Namespace) -> None:
    stage2_persona_main(args.blend_floor, args.blend_ceiling)


def command_evaluate(args: argparse.Namespace) -> None:
    score_predictions(args.predictions, verbose=True)
    if args.respondent_diagnostics:
        respondent_profile_score(args.predictions, verbose=True, standardize_by_question=not args.raw_respondent_scales)


def command_validate_stage1(args: argparse.Namespace) -> None:
    validate_stage1_main(args.test_size, args.min_train)


def command_persona_holdout(args: argparse.Namespace) -> None:
    persona_holdout_main(args.test_size, args.min_train)


def command_persona_cv(args: argparse.Namespace) -> None:
    persona_cv_main(args.folds, args.min_train)


def command_visualize(args: argparse.Namespace) -> None:
    visualize_outputs_main()


def command_pipeline(args: argparse.Namespace) -> None:
    pipeline_main(
        uncertainty_pct=args.uncertainty_pct,
        stage1_only=args.stage1_only,
        dry_run=args.dry_run,
        validate=args.validate,
        stage2_mode=args.stage2_mode,
        max_calls=args.max_calls,
    )


def command_scale_ranges(args: argparse.Namespace) -> None:
    if args.target:
        lo, hi = get_scale_range_for_target(args.target)
        print(json.dumps({"target": args.target, "min": lo, "max": hi}, indent=2))
        return
    ranges = get_target_scale_ranges()
    items = [{"target": key, "min": value[0], "max": value[1]} for key, value in sorted(ranges.items())]
    if args.limit is not None:
        items = items[: args.limit]
    print(json.dumps(items, indent=2))


def command_psychometric_personas(args: argparse.Namespace) -> None:
    s1 = load_survey(CSV_DIR / "survey_1_numbers.csv")
    s2 = load_survey(CSV_DIR / "survey_2_numbers.csv")
    feat_df = make_features(s1, s2)
    feature_cols = [c for c in feat_df.columns if c != "person_id"]
    X = feat_df[feature_cols].to_numpy(dtype=float)
    if args.sample_size and args.sample_size < len(X):
        X = X[: args.sample_size]
        feat_df = feat_df.iloc[: args.sample_size].reset_index(drop=True)

    train_df, _, summary_df, silhouette_df, meta = build_psychometric_personas(
        X_train_raw=X,
        X_eval_raw=X,
        feature_cols=feature_cols,
        min_k=args.min_k,
        max_k=args.max_k,
        random_state=args.random_state,
    )
    payload = {
        "n_people": int(len(feat_df)),
        "n_personas": int(meta["n_personas"]),
        "selected_feature_count": int(len(meta["selected_cols"])),
        "selected_features": meta["selected_cols"][: args.feature_limit],
        "persona_descriptions": meta["descriptions"],
        "summary": summary_df.to_dict(orient="records"),
        "silhouette_search": silhouette_df.to_dict(orient="records"),
        "top_persona_weights_preview": train_df.head(args.preview_rows).to_dict(orient="records"),
    }
    output_path = ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved psychometric persona inspection -> {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="True all-in-one version of the scripts/ pipeline.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p = subparsers.add_parser("stage1", help="Run Stage 1 RF + HGB predictions.")
    p.add_argument("--uncertainty-pct", type=int, default=30)
    p.set_defaults(func=command_stage1)

    p = subparsers.add_parser("stage2-llm", help="Run Stage 2 LLM refinement.")
    p.add_argument("--uncertainty-pct", type=int, default=30)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-calls", type=int, default=None)
    p.set_defaults(func=command_stage2_llm)

    p = subparsers.add_parser("stage2-persona", help="Run the persona ensemble Stage 2.")
    p.add_argument("--blend-floor", type=float, default=0.18)
    p.add_argument("--blend-ceiling", type=float, default=0.42)
    p.set_defaults(func=command_stage2_persona)

    p = subparsers.add_parser("evaluate", help="Score a predictions CSV.")
    p.add_argument("--predictions", required=True)
    p.add_argument("--respondent-diagnostics", action="store_true")
    p.add_argument("--raw-respondent-scales", action="store_true")
    p.set_defaults(func=command_evaluate)

    p = subparsers.add_parser("validate-stage1", help="Run Stage 1 train/test validation.")
    p.add_argument("--test-size", type=float, default=0.3)
    p.add_argument("--min-train", type=int, default=10)
    p.set_defaults(func=command_validate_stage1)

    p = subparsers.add_parser("persona-holdout", help="Run persona holdout validation.")
    p.add_argument("--test-size", type=float, default=0.3)
    p.add_argument("--min-train", type=int, default=10)
    p.set_defaults(func=command_persona_holdout)

    p = subparsers.add_parser("persona-cv", help="Run persona cross-validation.")
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--min-train", type=int, default=10)
    p.set_defaults(func=command_persona_cv)

    p = subparsers.add_parser("visualize", help="Generate output plots.")
    p.set_defaults(func=command_visualize)

    p = subparsers.add_parser("pipeline", help="Run the full two-stage pipeline.")
    p.add_argument("--uncertainty-pct", type=int, default=30)
    p.add_argument("--stage1-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--validate", action="store_true")
    p.add_argument("--stage2-mode", choices=["auto", "persona", "llm"], default="auto")
    p.add_argument("--max-calls", type=int, default=None)
    p.set_defaults(func=command_pipeline)

    p = subparsers.add_parser("scale-ranges", help="Inspect inferred target scale ranges.")
    p.add_argument("--target", default=None)
    p.add_argument("--limit", type=int, default=25)
    p.set_defaults(func=command_scale_ranges)

    p = subparsers.add_parser("psychometric-personas", help="Inspect psychometric persona metadata.")
    p.add_argument("--sample-size", type=int, default=50)
    p.add_argument("--min-k", type=int, default=4)
    p.add_argument("--max-k", type=int, default=8)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--feature-limit", type=int, default=30)
    p.add_argument("--preview-rows", type=int, default=5)
    p.add_argument("--output", default="outputs/mega_psychometric_personas_inspection.json")
    p.set_defaults(func=command_psychometric_personas)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
