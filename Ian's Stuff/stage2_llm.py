"""
stage2_llm.py — Stage 2: LLM tiebreaker for highly uncertain ML predictions.

For each (person, target_column) pair flagged as uncertain by Stage 1, this script:
  1. Builds a rich natural-language person profile from Survey 1+2 data
  2. Retrieves the actual question text from label CSVs
  3. Sends a structured prompt to the LLM asking for a numeric prediction
  4. Blends: final = 0.4 × stage1_pred + 0.6 × llm_pred

Supports both OpenAI and Anthropic. Set one of:
    export OPENAI_API_KEY=sk-...
    export ANTHROPIC_API_KEY=sk-ant-...

Usage:
    python scripts/stage2_llm.py --uncertainty-pct 30 [--dry-run]
Output:
    outputs/stage2_predictions.csv
"""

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

# ── LLM blend weight ──────────────────────────────────────────────────────────
ML_WEIGHT = 0.4
LLM_WEIGHT = 0.6


# ── Detect available LLM ──────────────────────────────────────────────────────
def get_llm_client():
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI
        client = OpenAI()
        provider = "openai"
        model = "gpt-4o-mini"
        print(f"  Using OpenAI ({model})")
    elif os.getenv("ANTHROPIC_API_KEY"):
        import anthropic
        client = anthropic.Anthropic()
        provider = "anthropic"
        model = "claude-haiku-20240307"
        print(f"  Using Anthropic ({model})")
    else:
        raise EnvironmentError(
            "No LLM API key found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY."
        )
    return client, provider, model


def call_llm(client, provider: str, model: str, system: str, user: str) -> str:
    """Unified LLM call. Returns raw string response."""
    if provider == "openai":
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            max_tokens=20,
            temperature=0.0,
        )
        return resp.choices[0].message.content.strip()
    else:  # anthropic
        resp = client.messages.create(
            model=model,
            max_tokens=20,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text.strip()


def extract_number(text: str, min_val: float, max_val: float) -> float:
    """Parse the first number from LLM output and clamp to scale range."""
    nums = re.findall(r"-?\d+\.?\d*", text)
    if not nums:
        return (min_val + max_val) / 2  # fallback to midpoint
    val = float(nums[0])
    return float(np.clip(val, min_val, max_val))


# ── Load question text from label CSVs ───────────────────────────────────────
def load_question_labels() -> dict:
    """
    Returns {prefixed_col_name: question_text} for S3 and S4 targets.
    Label CSVs have question text in rows 0 (col name) and 1/2 (label text).
    """
    labels = {}
    for survey_num, prefix in [(3, "S3__"), (4, "S4__")]:
        path = CSV_DIR / f"survey_{survey_num}_labels.csv"
        raw = pd.read_csv(path, nrows=3, header=None, low_memory=False)
        # Row 0 = column names, Row 1 = question text (sometimes Row 2 too)
        col_names = raw.iloc[0].astype(str).str.strip().tolist()
        question_text = raw.iloc[1].astype(str).str.strip().tolist()
        for col, q in zip(col_names, question_text):
            if col.lower() != "person_id" and q not in ("", "nan"):
                labels[prefix + col] = q
    return labels


# ── Build person profile ───────────────────────────────────────────────────────
BIG5_DOMAINS = {
    "Extraversion":      [1, 6, 11, 16, 21, 26, 31, 36],
    "Agreeableness":     [2, 7, 12, 17, 22, 27, 32, 37, 42],
    "Conscientiousness": [3, 8, 13, 18, 23, 28, 33, 38, 43],
    "Neuroticism":       [4, 9, 14, 19, 24, 29, 34, 39],
    "Openness":          [5, 10, 15, 20, 25, 30, 35, 40, 41, 44],
}
REVERSED_ITEMS = {2, 6, 8, 9, 12, 18, 21, 23, 24, 27, 31, 34, 35, 37, 41, 43}


def _b5_score(s1_row: pd.Series, domain: str, items: list) -> float:
    vals = []
    for item in items:
        col = f"Big Five _{item}"
        if col in s1_row.index:
            v = pd.to_numeric(s1_row[col], errors="coerce")
            if not pd.isna(v):
                vals.append(6 - v if item in REVERSED_ITEMS else v)
    return float(np.mean(vals)) if vals else np.nan


def build_profile(person_id: str, s1: pd.DataFrame, s2: pd.DataFrame) -> str:
    """Return a compact natural-language profile for the given person."""
    row1 = s1[s1["person_id"] == person_id]
    row2 = s2[s2["person_id"] == person_id]

    if row1.empty:
        return f"Person {person_id}: no Survey 1 data available."

    r1 = row1.iloc[0]
    lines = []

    # Big Five
    b5_parts = []
    for domain, items in BIG5_DOMAINS.items():
        score = _b5_score(r1, domain, items)
        if not np.isnan(score):
            b5_parts.append(f"{domain[:4]}={score:.1f}")
    if b5_parts:
        lines.append("Big Five (1-5): " + ", ".join(b5_parts))

    # Demographics from S1
    demo_map = {"Q12": "sex(1=M,2=F)", "Q13": "age_group", "Q14": "education",
                "Q17": "political_id", "Q18": "income_group", "Q19": "political_views"}
    demo_parts = []
    for col, label in demo_map.items():
        if col in r1.index:
            val = pd.to_numeric(r1[col], errors="coerce")
            if not pd.isna(val):
                demo_parts.append(f"{label}={val:.0f}")
    if demo_parts:
        lines.append("Demographics: " + ", ".join(demo_parts))

    # Empathy + NfC + Risk from S1
    emp_cols = [c for c in r1.index if c.startswith("Empathy_")]
    emp_vals = pd.to_numeric(r1[emp_cols], errors="coerce").dropna()
    if not emp_vals.empty:
        lines.append(f"Empathy mean: {emp_vals.mean():.2f}")

    nfc_cols = [c for c in r1.index if "need for cognition" in c.lower()]
    nfc_vals = pd.to_numeric(r1[nfc_cols], errors="coerce").dropna()
    if not nfc_vals.empty:
        lines.append(f"Need for Cognition mean: {nfc_vals.mean():.2f}")

    # Survey 2 highlights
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


# ── Main ─────────────────────────────────────────────────────────────────────
def main(uncertainty_pct: int = 30, dry_run: bool = False):
    print("Loading Stage 1 outputs…")
    stage1_preds = pd.read_csv(OUT_DIR / "stage1_predictions.csv")
    stage1_uncert = pd.read_csv(OUT_DIR / "stage1_uncertainty.csv")

    stage1_preds["person_id"] = stage1_preds["person_id"].astype(str).str.lower()
    stage1_uncert["person_id"] = stage1_uncert["person_id"].astype(str).str.lower()

    target_cols = [c for c in stage1_preds.columns if c != "person_id"]

    # Load surveys for profiling
    print("Loading survey data for profiling…")
    s1 = pd.read_csv(CSV_DIR / "survey_1_numbers.csv", skiprows=[1, 2], low_memory=False)
    s2 = pd.read_csv(CSV_DIR / "survey_2_numbers.csv", skiprows=[1, 2], low_memory=False)
    s1.columns = s1.columns.str.strip()
    s2.columns = s2.columns.str.strip()
    s1["person_id"] = s1["person_id"].astype(str).str.strip().str.lower()
    s2["person_id"] = s2["person_id"].astype(str).str.strip().str.lower()

    # Load also original S3/S4 for scale range info
    s3 = pd.read_csv(CSV_DIR / "survey_3_numbers.csv", skiprows=[1, 2], low_memory=False)
    s4 = pd.read_csv(CSV_DIR / "survey_4_numbers.csv", skiprows=[1, 2], low_memory=False)
    s3.columns = s3.columns.str.strip()
    s4.columns = s4.columns.str.strip()

    # Build per-column (min, max) scale ranges from observed data
    scale_ranges = {}
    for col in target_cols:
        orig_col = col.replace("S3__", "").replace("S4__", "")
        if col.startswith("S3__"):
            src = s3
        else:
            src = s4
        if orig_col in src.columns:
            vals = pd.to_numeric(src[orig_col], errors="coerce").dropna()
            if not vals.empty:
                scale_ranges[col] = (vals.min(), vals.max())
            else:
                scale_ranges[col] = (1.0, 7.0)
        else:
            scale_ranges[col] = (1.0, 7.0)

    question_labels = load_question_labels()

    # Compute per-column uncertainty threshold (top N%)
    uncert_mat = stage1_uncert.drop(columns=["person_id"]).values
    thresholds = np.nanpercentile(uncert_mat, 100 - uncertainty_pct, axis=0)

    # Count uncertain cells for reporting
    is_uncertain = uncert_mat > thresholds[np.newaxis, :]
    n_uncertain = is_uncertain.sum()
    print(f"  Uncertain cells: {n_uncertain} ({100*n_uncertain/is_uncertain.size:.1f}% of all predictions)")

    if dry_run:
        print("  [DRY RUN] Skipping LLM calls.")
        stage1_preds.to_csv(OUT_DIR / "stage2_predictions.csv", index=False)
        return

    # Start LLM
    client, provider, model = get_llm_client()

    # Copy Stage 1 predictions as starting point
    final_preds = stage1_preds.copy()
    person_ids = stage1_preds["person_id"].values

    system_prompt = (
        "You are an expert psychometrician. "
        "When given a person's survey profile, predict their numeric response "
        "to the given question. Respond with a SINGLE number only, no explanation."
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

            profile = build_profile(pid, s1, s2)
            stage1_val = float(stage1_preds.loc[i, col])

            user_prompt = (
                f"Person profile:\n{profile}\n\n"
                f"Question: {q_text}\n"
                f"Scale: {scale_desc} (integer or decimal)\n"
                f"Respond with a single number."
            )

            try:
                raw = call_llm(client, provider, model, system_prompt, user_prompt)
                llm_val = extract_number(raw, min_val, max_val)
                blended = ML_WEIGHT * stage1_val + LLM_WEIGHT * llm_val
                final_preds.loc[i, col] = float(np.clip(blended, min_val, max_val))
            except Exception as e:
                # On any LLM error, keep Stage 1 prediction
                pass

            llm_calls += 1
            if llm_calls % 100 == 0:
                print(f"  LLM calls: {llm_calls}/{total_uncertain}")

    final_preds.to_csv(OUT_DIR / "stage2_predictions.csv", index=False)
    print(f"\n✅  Stage 2 complete. {llm_calls} LLM calls made.")
    print(f"    Output → {OUT_DIR / 'stage2_predictions.csv'}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--uncertainty-pct", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true",
                    help="Skip LLM calls; just pass through Stage 1 predictions")
    args = ap.parse_args()
    main(args.uncertainty_pct, args.dry_run)
