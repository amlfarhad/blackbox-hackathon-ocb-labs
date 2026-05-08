#!/usr/bin/env python3
"""
Behavioral Prediction Engine  v3
==================================
Local, deterministic, no-API, no-GPU prediction system.

This version operates in known-person mode first:
- provided dataset person_ids use their learned latent profile directly
- nearest-neighbor smoothing adds a small robustness layer for unseen questions
- unknown person_ids fall back to population baselines and prototype priors

Usage:
    python3 src/predictor.py <questions_file.json>

Outputs (all under outputs/):
    predictions.json             — filled predicted_answer for every person × question
    question_schema.json         — per-question behavioral interpretation artifact
    prediction_explanations.jsonl — human-readable scoring trace per prediction
    prediction_diagnostics.md    — distributional sanity checks
    predictor_notes.md           — architecture + patch guide
"""

import json, hashlib, math, os, re, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__import__("os").environ.get("HACKATHON_OUTPUT_DIR", str(BASE_DIR / "outputs")))

# ============================================================================
# PATCH CONFIG  ← ONE PLACE TO EDIT UNDER TIME PRESSURE
# ============================================================================
# Tune these constants during hackathon iteration without touching the engine.

PATCH = {
    # Ordinal spread: how many scale points a 1-SD person departs from midpoint
    # Higher = more extreme answers. Default 2.0. Range 1.0–3.5.
    "ordinal_spread": 2.0,

    # Numeric spread: how many 0-100 points a 1-SD signal moves the answer
    # Default 15. Range 8–25.
    "numeric_spread": 15,

    # Ambiguity shrink: fraction of midpoint pull per unit of ambiguity_score
    # 0 = no shrink, 0.2 = moderate pull toward neutral for uncertain profiles
    "ambiguity_shrink": 0.08,

    # Prototype prior strength: multiplier on prior shifts
    # 0 = priors off, 1 = full weight. Default 0.20.
    "prior_strength": 0.20,

    # Option-level signal weight vs question-level signal weight
    # 0.5 means option signatures contribute at half the weight of question dims
    "option_weight": 0.5,

    # Noise amplitude: spread of per-person deterministic jitter in score space
    # Higher = more between-person variation for tied questions. Default 0.30.
    "noise_amplitude": 0.30,

    # Psychometric richness controls from latent survey space
    "signature_dim_weight": 0.18,
    "profile_intensity_spread_weight": 0.25,
    "prototype_clarity_prior_weight": 0.12,
    "semantic_retrieval_weight": 1.00,
    "semantic_rule_residual_weight": 0.55,
    "empirical_similarity_floor": 0.18,
    "empirical_response_center_weight": 0.55,
    "adaptive_raw_dim_bonus": 0.12,
    "direct_response_anchor_weight": 0.55,
}

# ============================================================================
# MODULE 1: TRAINING ASSETS + PROFILE BUILDERS
# ============================================================================

LATENT_DIMS = [
    "openness_novelty_seeking",
    "conscientiousness_discipline",
    "extraversion_expressiveness",
    "agreeableness_prosociality",
    "neuroticism_emotional_volatility",
    "risk_tolerance",
    "deliberation_reflection",
    "self_presentation_image_awareness",
    "uniqueness_nonconformity",
    "frugality_spending_restraint",
    "fairness_economic_generosity",
    "analytical_competence",
]


QUESTION_KEYS = {
    "person_id", "question_id", "context", "question_text", "options", "predicted_answer"
}

SURVEY_NUMBER_FILES = [
    "survey_1_numbers.csv",
    "survey_2_numbers.csv",
    "survey_3_numbers.csv",
    "survey_4_numbers.csv",
]

TOKEN_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from", "how",
    "i", "if", "in", "is", "it", "me", "my", "of", "on", "or", "that", "the",
    "their", "them", "there", "this", "to", "up", "what", "when", "which", "with",
    "would", "you", "your",
}

AUX_TRAITS = [
    "promotion_focus",
    "prevention_focus",
    "adaptive_self_presentation",
    "social_perceptiveness",
    "communal_values",
    "agentic_values",
    "empathy",
    "need_for_cognition",
    "need_for_closure",
    "maximization",
    "social_desirability",
    "self_monitoring",
    "conscientiousness_ext",
    "bf_conscientiousness",
    "beck_anxiety",
    "s4_purchase_yes_rate",
    "s4_forma_base_rate_estimate",
]


def compute_aux_composites(person_dims, person_derived, aux_traits):
    return {
        "empathic_resonance": (
            0.34 * aux_traits.get("empathy", 0.0)
            + 0.22 * aux_traits.get("communal_values", 0.0)
            + 0.16 * person_dims.get("agreeableness_prosociality", 0.0)
            + 0.14 * person_derived.get("cooperative_warmth", 0.0)
            + 0.08 * aux_traits.get("social_desirability", 0.0)
        ),
        "emotion_attunement": (
            0.34 * aux_traits.get("social_perceptiveness", 0.0)
            + 0.22 * aux_traits.get("adaptive_self_presentation", 0.0)
            + 0.28 * aux_traits.get("empathy", 0.0)
            + 0.10 * aux_traits.get("need_for_cognition", 0.0)
            + 0.12 * person_derived.get("cooperative_warmth", 0.0)
            + 0.10 * person_dims.get("self_presentation_image_awareness", 0.0)
        ),
        "communal_engagement": (
            0.32 * aux_traits.get("communal_values", 0.0)
            + 0.18 * aux_traits.get("empathy", 0.0)
            + 0.16 * aux_traits.get("social_perceptiveness", 0.0)
            + 0.14 * person_derived.get("cooperative_warmth", 0.0)
            + 0.12 * person_dims.get("extraversion_expressiveness", 0.0)
            + 0.10 * aux_traits.get("promotion_focus", 0.0)
        ),
        "opinion_certainty": (
            0.34 * aux_traits.get("need_for_closure", 0.0)
            + 0.14 * person_dims.get("conscientiousness_discipline", 0.0)
            + 0.10 * aux_traits.get("prevention_focus", 0.0)
            - 0.20 * person_dims.get("openness_novelty_seeking", 0.0)
            - 0.16 * person_dims.get("uniqueness_nonconformity", 0.0)
            - 0.16 * aux_traits.get("need_for_cognition", 0.0)
        ),
        "impression_flexibility": (
            0.42 * aux_traits.get("adaptive_self_presentation", 0.0)
            + 0.24 * aux_traits.get("self_monitoring", 0.0)
            + 0.14 * aux_traits.get("social_perceptiveness", 0.0)
            + 0.12 * person_dims.get("self_presentation_image_awareness", 0.0)
            - 0.10 * person_dims.get("neuroticism_emotional_volatility", 0.0)
            - 0.12 * aux_traits.get("beck_anxiety", 0.0)
        ),
        "message_curation": (
            0.28 * aux_traits.get("adaptive_self_presentation", 0.0)
            + 0.22 * aux_traits.get("self_monitoring", 0.0)
            + 0.18 * aux_traits.get("social_desirability", 0.0)
            + 0.16 * person_dims.get("deliberation_reflection", 0.0)
            + 0.08 * aux_traits.get("s4_forma_base_rate_estimate", 0.0)
            + 0.14 * person_dims.get("self_presentation_image_awareness", 0.0)
            + 0.12 * person_derived.get("self_consciousness", 0.0)
        ),
        "conflict_assertiveness": (
            0.28 * aux_traits.get("agentic_values", 0.0)
            + 0.18 * person_dims.get("extraversion_expressiveness", 0.0)
            + 0.16 * person_derived.get("confidence_assertiveness", 0.0)
            + 0.14 * person_dims.get("uniqueness_nonconformity", 0.0)
            - 0.18 * aux_traits.get("communal_values", 0.0)
            - 0.10 * aux_traits.get("empathy", 0.0)
        ),
        "conflict_deescalation": (
            0.28 * aux_traits.get("communal_values", 0.0)
            + 0.22 * aux_traits.get("empathy", 0.0)
            + 0.18 * aux_traits.get("social_perceptiveness", 0.0)
            + 0.14 * person_dims.get("deliberation_reflection", 0.0)
            + 0.12 * person_derived.get("cooperative_warmth", 0.0)
            - 0.10 * person_dims.get("uniqueness_nonconformity", 0.0)
        ),
        "playful_provocation": (
            0.28 * person_dims.get("uniqueness_nonconformity", 0.0)
            + 0.22 * person_derived.get("playfulness", 0.0)
            + 0.16 * person_dims.get("extraversion_expressiveness", 0.0)
            + 0.14 * aux_traits.get("social_perceptiveness", 0.0)
            - 0.16 * aux_traits.get("communal_values", 0.0)
            - 0.12 * person_dims.get("agreeableness_prosociality", 0.0)
        ),
        "social_withdrawal": (
            0.22 * aux_traits.get("prevention_focus", 0.0)
            + 0.18 * person_derived.get("conventionality", 0.0)
            + 0.14 * person_dims.get("conscientiousness_discipline", 0.0)
            - 0.28 * person_dims.get("extraversion_expressiveness", 0.0)
            - 0.12 * person_dims.get("risk_tolerance", 0.0)
        ),
        "conditional_control_preference": (
            0.24 * aux_traits.get("prevention_focus", 0.0)
            + 0.22 * aux_traits.get("adaptive_self_presentation", 0.0)
            + 0.18 * aux_traits.get("need_for_closure", 0.0)
            + 0.14 * aux_traits.get("conscientiousness_ext", 0.0)
            + 0.10 * aux_traits.get("s4_forma_base_rate_estimate", 0.0)
            + 0.12 * person_dims.get("deliberation_reflection", 0.0)
            + 0.10 * person_derived.get("tech_openness", 0.0)
        ),
        "repair_orientation": (
            0.28 * aux_traits.get("communal_values", 0.0)
            + 0.24 * aux_traits.get("empathy", 0.0)
            + 0.16 * aux_traits.get("social_desirability", 0.0)
            + 0.10 * aux_traits.get("self_monitoring", 0.0)
            + 0.12 * person_dims.get("agreeableness_prosociality", 0.0)
            + 0.10 * person_derived.get("self_consciousness", 0.0)
        ),
        "obligation_tension": (
            0.22 * aux_traits.get("communal_values", 0.0)
            + 0.18 * aux_traits.get("empathy", 0.0)
            + 0.16 * aux_traits.get("prevention_focus", 0.0)
            + 0.14 * aux_traits.get("need_for_closure", 0.0)
            + 0.10 * aux_traits.get("social_desirability", 0.0)
            + 0.08 * aux_traits.get("self_monitoring", 0.0)
            + 0.12 * person_dims.get("neuroticism_emotional_volatility", 0.0)
        ),
        "boundary_assertion": (
            0.22 * aux_traits.get("maximization", 0.0)
            + 0.18 * aux_traits.get("prevention_focus", 0.0)
            + 0.14 * aux_traits.get("conscientiousness_ext", 0.0)
            + 0.08 * aux_traits.get("s4_forma_base_rate_estimate", 0.0)
            + 0.10 * person_dims.get("deliberation_reflection", 0.0)
            - 0.16 * aux_traits.get("communal_values", 0.0)
            - 0.10 * aux_traits.get("empathy", 0.0)
        ),
        "compromise_orientation": (
            0.24 * aux_traits.get("adaptive_self_presentation", 0.0)
            + 0.18 * aux_traits.get("social_perceptiveness", 0.0)
            + 0.16 * person_dims.get("deliberation_reflection", 0.0)
            + 0.12 * aux_traits.get("prevention_focus", 0.0)
            + 0.10 * aux_traits.get("communal_values", 0.0)
        ),
        "adventurous_leisure": (
            0.24 * person_dims.get("openness_novelty_seeking", 0.0)
            + 0.18 * person_dims.get("extraversion_expressiveness", 0.0)
            + 0.14 * aux_traits.get("promotion_focus", 0.0)
            + 0.10 * aux_traits.get("s4_purchase_yes_rate", 0.0)
            + 0.12 * aux_traits.get("agentic_values", 0.0)
            + 0.10 * person_derived.get("aesthetic_sensitivity", 0.0)
        ),
        "restorative_homebody": (
            0.24 * person_derived.get("conventionality", 0.0)
            + 0.20 * aux_traits.get("prevention_focus", 0.0)
            + 0.14 * aux_traits.get("bf_conscientiousness", 0.0)
            - 0.08 * aux_traits.get("s4_purchase_yes_rate", 0.0)
            - 0.16 * person_dims.get("extraversion_expressiveness", 0.0)
            - 0.12 * person_dims.get("openness_novelty_seeking", 0.0)
        ),
        "evidence_discernment": (
            0.34 * person_dims.get("analytical_competence", 0.0)
            + 0.24 * person_dims.get("deliberation_reflection", 0.0)
            + 0.18 * aux_traits.get("need_for_cognition", 0.0)
            + 0.12 * aux_traits.get("social_perceptiveness", 0.0)
            + 0.10 * aux_traits.get("self_monitoring", 0.0)
            - 0.16 * person_derived.get("impulsive_casualness", 0.0)
            - 0.10 * aux_traits.get("need_for_closure", 0.0)
        ),
        "social_proof_susceptibility": (
            0.24 * person_derived.get("social_visibility", 0.0)
            + 0.18 * person_dims.get("extraversion_expressiveness", 0.0)
            + 0.16 * person_dims.get("self_presentation_image_awareness", 0.0)
            + 0.12 * aux_traits.get("social_desirability", 0.0)
            + 0.10 * person_derived.get("social_conformity_pressure", 0.0)
            - 0.24 * person_dims.get("analytical_competence", 0.0)
            - 0.12 * aux_traits.get("need_for_cognition", 0.0)
        ),
        "surface_impression_weight": (
            0.26 * person_derived.get("aesthetic_sensitivity", 0.0)
            + 0.22 * person_dims.get("self_presentation_image_awareness", 0.0)
            + 0.12 * person_derived.get("social_visibility", 0.0)
            + 0.10 * aux_traits.get("adaptive_self_presentation", 0.0)
            - 0.18 * person_dims.get("analytical_competence", 0.0)
        ),
        "ideological_filtering": (
            0.26 * aux_traits.get("need_for_closure", 0.0)
            + 0.20 * person_derived.get("conventionality", 0.0)
            + 0.16 * aux_traits.get("prevention_focus", 0.0)
            + 0.14 * person_dims.get("uniqueness_nonconformity", 0.0)
            - 0.18 * person_dims.get("analytical_competence", 0.0)
            - 0.12 * aux_traits.get("need_for_cognition", 0.0)
        ),
    }


def normalize_free_text(text):
    return str(text or "").replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"').lower()


def tokenize_text(text):
    tokens = re.findall(r"[a-z0-9']+", normalize_free_text(text))
    return [t for t in tokens if len(t) > 1 and t not in TOKEN_STOPWORDS]


SEMANTIC_EXPANSION_RULES = [
    (r"\bhigh[- ]energy\b|\benergetic\b|\blively\b|\bactive\b", " energetic lively active energy "),
    (r"\boutgoing\b|\bsociable\b|\bsocializing\b|\bsocial situations?\b|\bconversation\b|\baround others\b", " outgoing sociable social conversation people "),
    (r"\bunhappy\b|\bsad(?:ness)?\b|\bupset\b|\bdistress(?:ed)?\b", " sad unhappy upset distressed "),
    (r"\bhappy\b|\bgood mood\b|\bcheerful\b|\bjoyful\b", " happy cheerful good mood "),
    (r"\bemotionally untouched\b|\buntouched\b|\bfeel much emotional impact\b", " low empathy emotionally untouched unaffected "),
    (r"\bwell[- ]being\b|\bdoing well\b|\bwelfare\b|\bcare about\b|\bcoworkers?\b", " care wellbeing welfare coworkers concern "),
    (r"\bdisorganized\b|\bpoorly organized\b|\bmessy\b|\bunorganized\b|\border does not always show up\b|\bkeep things\b", " disorganized messy unorganized order organization "),
    (r"\binefficient\b|\bwasteful\b|\bnot very efficient\b", " inefficient wasteful inefficient "),
    (r"\buncertain\b|\bunclear\b|\bambigu(?:ous|ity)\b", " uncertain unclear ambiguous "),
    (r"\bunpredictable\b|\bunexpected\b|\bhard to predict\b", " unpredictable unexpected hard_to_predict "),
    (r"\bopinion(?:s)?\b|\bviewpoints?\b|\bperspectives?\b|\bconclusion\b|\bview\b", " opinions viewpoints perspectives conclusion "),
    (r"\brules?\b|\bregulations?\b|\bformal structure\b|\bstructure\b", " rules regulations structure formal "),
    (r"\bnew way\b|\bdifferent approach\b|\bnew or different\b|\bnovel\b", " novel new different approach "),
    (r"\bcome out ahead\b|\boutperform\b|\bbetter than other people\b|\bahead of the people around me\b", " competition outperform ahead achievement "),
    (r"\badjust how i act\b|\bchange my behavior\b|\bdifferent people and different situations\b|\bdifferent people or settings\b", " adapt behavior self monitoring impression management "),
    (r"\bput(?:ting)? (?:myself )?in the best possible light\b|\bgood front\b|\bbest face forward\b", " impression management good front self presentation "),
    (r"\bshift how i present myself\b|\bpresent myself across social situations\b", " self monitoring adapt behavior self presentation social situations "),
    (r"\btrue emotions?\b|\breally feeling\b|\bfeelings?\b|\bthrough their eyes\b|\bfrom .* eyes\b", " emotions feelings eyes read_people social perception "),
]


def semantic_expand_text(text):
    text = " ".join(normalize_free_text(text).split())
    extras = []
    for pattern, expansion in SEMANTIC_EXPANSION_RULES:
        if re.search(pattern, text):
            extras.append(expansion.strip())
    if extras:
        return f"{text} {' '.join(extras)}".strip()
    return text


def build_semantic_document(*parts):
    base = " ".join(str(part or "").strip() for part in parts if part).strip()
    expanded = semantic_expand_text(base)
    return f"{base} {expanded}".strip() if expanded and expanded != base else base


def unique_preserve(seq):
    out = []
    seen = set()
    for item in seq:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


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


def parse_excluded_columns():
    raw = os.environ.get("PIPELINE_EXCLUDE_COLUMNS_JSON")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return {str(k): {str(vv) for vv in vals} for k, vals in data.items() if isinstance(vals, list)}


def clean_item_prompt_text(prompt, column):
    prompt = " ".join(str(prompt or "").replace("\n", " ").split())
    if " - " in prompt:
        stem = prompt.rsplit(" - ", 1)[-1].strip(" .")
    else:
        stem = prompt.strip(" .")

    if len(stem) < 8 or stem.lower() == column.lower():
        stem = column.replace("_", " ").strip()

    placeholder_hits = ("[currentloopnumber]", "[totalloops]", "please do not refresh this page")
    if any(hit in stem.lower() for hit in placeholder_hits):
        return ""
    return stem


def infer_item_response_signature(values):
    unique = sorted({int(v) for v in values if float(v).is_integer()})
    if len(unique) < 2:
        return None
    min_v = min(unique)
    max_v = max(unique)
    if min_v >= 0 and max_v <= 100 and max_v - min_v > 10:
        return {"type": "numeric_bounded", "n_options": None, "low": min_v, "high": max_v}
    return {"type": "ordinal_empirical", "n_options": len(unique), "low": min_v, "high": max_v}


def normalized_response_center(values, low, high):
    if high <= low or len(values) == 0:
        return 0.0
    mean_val = float(np.mean(values))
    return ((mean_val - low) / (high - low)) * 2.0 - 1.0


def cosine_similarity(weight_a, norm_a, weight_b, norm_b):
    if norm_a <= 0 or norm_b <= 0:
        return 0.0
    shared = set(weight_a) & set(weight_b)
    dot = sum(weight_a[t] * weight_b[t] for t in shared)
    return dot / (norm_a * norm_b)


def extract_scale_name(column, prompt, survey_file):
    base = str(column or "").replace("_", " ").strip()
    base = re.sub(r"\s+\d+(?:\.\d+)?$", "", base).strip()
    base = re.sub(r"\s+", " ", base)
    if re.search(r"[A-Za-z]", base) and len(base) >= 4 and not re.fullmatch(r"\d+(?:\.\d+)?", base):
        return base
    prompt = " ".join(str(prompt or "").split())
    if prompt:
        return f"{survey_file.replace('_numbers.csv', '')} prompt"
    return survey_file.replace("_numbers.csv", "")


def survey_file_aliases(filename):
    aliases = {filename}
    m = re.match(r"survey_(\d+)_numbers\.csv", str(filename))
    if m:
        aliases.add(f"s{m.group(1)}")
    return aliases


def infer_training_item_domains(scale_name, combined_text):
    text_lower = combined_text.lower()
    domains = []
    scale_lower = scale_name.lower()

    if "empathy" in scale_lower:
        if re.search(r"\beyes?\b|\btrue emotions?\b|\breally feeling\b", text_lower):
            domains.append("social_perception_direct")
        elif re.search(r"\btrouble\b|\bhard\b|\bfigure out\b|\bpick up\b|\bwhen .* happy\b", text_lower):
            domains.append("emotion_perception_difficulty_direct")
        else:
            domains.append("affective_empathy_direct")

    if "self-monitoring" in scale_lower or "self monitoring" in scale_lower:
        if re.search(r"\b(trouble|hard|difficulty|difficult|struggle|not easily|can.t|cannot|unable)\b", text_lower):
            domains.append("self_monitoring_difficulty_direct")
        if re.search(r"\b(adjust|alter|adapt|change my behavior|meet the requirements|fit different people|suit different people)\b", text_lower):
            domains.append("self_monitoring_adaptability_direct")
        if re.search(r"\bimpression\b|\bfront\b|\bcome across\b|\bpresent myself\b", text_lower):
            domains.append("self_presentation")

    if "need for closure" in scale_lower:
        if re.search(r"\bopinion|viewpoints|perspectives|conclusion\b", text_lower):
            domains.append("opinion_closure_direct")
        if re.search(r"\buncertain|uncertainty|unclear|ambigu|unpredict|unexpected\b", text_lower):
            domains.append("uncertainty_aversion_direct")

    if "regulatory focus" in scale_lower:
        if re.search(r"\brules?\b|\bstructure\b|\bregulations?\b", text_lower):
            domains.append("rules_structure_direct")
        if re.search(r"\bnew way\b|\bdifferent\b|\bnovel\b", text_lower):
            domains.append("novelty_direct_statement")

    if "conscientiousness" in scale_lower:
        if re.search(r"\b(disorganized|inefficient|careless|wasteful|messy)\b", text_lower):
            domains.append("disorganization_direct")
        if re.search(r"\b(efficient|organized|orderly|systematic|productive)\b", text_lower):
            domains.append("organization_efficiency_direct")

    if "big five" in scale_lower:
        if re.search(r"\boutgoing\b|\bsociable\b|\benergy\b", text_lower):
            domains.append("energy_sociability_direct")
        if re.search(r"\b(efficient|organized|orderly|systematic)\b", text_lower):
            domains.append("organization_efficiency_direct")
        if re.search(r"\b(disorganized|careless|inefficient|messy)\b", text_lower):
            domains.append("disorganization_direct")

    if "individualism" in scale_lower:
        if re.search(r"\bbetter than\b|\boutperform\b|\bahead\b", text_lower):
            domains.append("competition_direct")
        if re.search(r"\bwell[- ]being\b|\bcoworkers?\b|\bcare\b", text_lower):
            domains.append("communal_concern_direct")

    return unique_preserve(domains)


def build_empirical_item_bank(summary):
    latent = pd.read_csv(OUTPUT_DIR / "latent_trait_table.csv").set_index("person_id")
    latent = latent[LATENT_DIMS].astype(float)
    latent_std = (latent - latent.mean()) / latent.std(ddof=0).replace(0, 1.0)
    excluded = parse_excluded_columns()

    raw_items = []
    doc_freq = Counter()
    for filename in SURVEY_NUMBER_FILES:
        path = BASE_DIR / filename
        if not path.exists():
            continue
        df = pd.read_csv(path, dtype=str)
        if df.empty or "person_id" not in df.columns:
            continue
        label_path = BASE_DIR / filename.replace("_numbers.csv", "_labels.csv")
        if label_path.exists():
            label_df = pd.read_csv(label_path, dtype=str)
            question_row = label_df.iloc[0].to_dict() if len(label_df) else {}
            label_data = label_df.iloc[1:].copy()
            if "person_id" in label_data.columns:
                label_data["person_id"] = label_data["person_id"].astype(str).str.strip()
                label_data = label_data[
                    label_data["person_id"].ne("")
                    & label_data["person_id"].ne("nan")
                    & label_data["person_id"].ne("person_id")
                ].set_index("person_id")
            else:
                label_data = pd.DataFrame()
        else:
            question_row = df.iloc[0].to_dict() if len(df) else {}
            label_data = pd.DataFrame()
        data = df.iloc[1:].copy()
        data["person_id"] = data["person_id"].astype(str).str.strip()
        data = data[data["person_id"].ne("") & data["person_id"].ne("nan") & data["person_id"].ne("person_id")]
        data = data.set_index("person_id")
        common_people = data.index.intersection(latent_std.index)
        if common_people.empty:
            continue
        excluded_cols = set()
        for alias in survey_file_aliases(filename):
            excluded_cols |= excluded.get(alias, set())

        for col in data.columns:
            if col in excluded_cols:
                continue
            series = pd.to_numeric(data.loc[common_people, col], errors="coerce")
            valid = series.notna()
            if valid.sum() < 80:
                continue
            valid_series = series.loc[valid].astype(float)
            if not label_data.empty and col in label_data.columns:
                valid_labels = label_data.loc[valid_series.index, col].astype(str)
            else:
                valid_labels = pd.Series(index=valid_series.index, data="")
            response_signature = infer_item_response_signature(valid_series.tolist())
            if response_signature is None:
                continue
            std = float(valid_series.std(ddof=0))
            if std == 0:
                continue

            x = ((valid_series - valid_series.mean()) / std).to_numpy(dtype=float)
            person_ids = valid_series.index
            coeffs = {}
            for dim in LATENT_DIMS:
                y = latent_std.loc[person_ids, dim].to_numpy(dtype=float)
                y_std = float(np.std(y))
                if y_std == 0:
                    continue
                corr = float(np.dot(x, y) / len(x))
                if abs(corr) >= 0.06:
                    coeffs[dim] = max(-1.0, min(1.0, corr))
            if not coeffs:
                continue

            prompt = clean_item_prompt_text(question_row.get(col, ""), col)
            scale_name = extract_scale_name(col, prompt, filename)
            combined_text = build_semantic_document(prompt, col.replace("_", " "), scale_name)
            tokens = tokenize_text(combined_text)
            if len(set(tokens)) < 3:
                continue
            token_counts = Counter(tokens)
            for tok in token_counts:
                doc_freq[tok] += 1
            item_domains = infer_training_item_domains(scale_name, combined_text)
            raw_items.append({
                "column": col,
                "survey_file": filename,
                "scale_name": scale_name,
                "prompt": prompt,
                "text": combined_text,
                "token_counts": token_counts,
                "coeffs": coeffs,
                "response_signature": response_signature,
                "response_center": normalized_response_center(
                    valid_series.to_numpy(dtype=float),
                    response_signature["low"],
                    response_signature["high"],
                ),
                "domains": item_domains,
                "response_values": {str(pid): float(val) for pid, val in valid_series.items()},
                "response_labels": {str(pid): str(lbl) for pid, lbl in valid_labels.items()},
            })

    if not raw_items:
        return {"items": []}

    n_docs = len(raw_items)
    idf = {
        tok: math.log((1 + n_docs) / (1 + freq)) + 1.0
        for tok, freq in doc_freq.items()
    }

    items = []
    for item in raw_items:
        weights = {tok: count * idf[tok] for tok, count in item["token_counts"].items() if tok in idf}
        norm = math.sqrt(sum(v * v for v in weights.values()))
        items.append({
            **item,
            "weights": weights,
            "norm": norm,
        })
    item_docs = [item["text"] for item in items]
    word_vectorizer = TfidfVectorizer(
        lowercase=True,
        sublinear_tf=True,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[\w']+\b",
    )
    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        lowercase=True,
        sublinear_tf=True,
        ngram_range=(3, 5),
    )
    item_word_matrix = word_vectorizer.fit_transform(item_docs)
    item_char_matrix = char_vectorizer.fit_transform(item_docs)

    family_groups = defaultdict(list)
    for idx, item in enumerate(items):
        if item["domains"]:
            for domain in item["domains"]:
                family_groups[f"domain::{domain}"].append(idx)
                family_groups[f"scale_domain::{item['scale_name']}::{domain}"].append(idx)
        family_groups[f"scale::{item['scale_name']}"].append(idx)

    families = []
    scale_domain_counts = defaultdict(Counter)
    scale_item_counts = Counter()
    for item in items:
        scale_item_counts[item["scale_name"]] += 1
        for domain in item["domains"]:
            scale_domain_counts[item["scale_name"]][domain] += 1
    for family_name, member_indices in family_groups.items():
        if len(member_indices) < 2:
            continue
        if family_name.startswith("scale::"):
            scale_name = family_name.split("::", 1)[1]
            counts = scale_domain_counts.get(scale_name, Counter())
            total = scale_item_counts.get(scale_name, 0)
            if counts and total:
                dominant_ratio = counts.most_common(1)[0][1] / total
                if dominant_ratio < 0.70 or len(counts) > 2:
                    continue
        member_items = [items[i] for i in member_indices]
        family_text = build_semantic_document(
            family_name.replace("::", " "),
            " ".join(item["text"] for item in member_items),
        )
        coeff_accum = defaultdict(list)
        for item in member_items:
            for dim, val in item["coeffs"].items():
                coeff_accum[dim].append(val)
        family_coeffs = {dim: float(np.mean(vals)) for dim, vals in coeff_accum.items()}
        family_domains = unique_preserve([domain for item in member_items for domain in item["domains"]])
        family_response_centers = [item["response_center"] for item in member_items if item.get("response_center") is not None]
        families.append(
            {
                "name": family_name,
                "text": family_text,
                "coeffs": family_coeffs,
                "domains": family_domains,
                "response_center": float(np.mean(family_response_centers)) if family_response_centers else 0.0,
                "members": member_indices,
            }
        )

    if families:
        family_docs = [fam["text"] for fam in families]
        family_word_matrix = word_vectorizer.transform(family_docs)
        family_char_matrix = char_vectorizer.transform(family_docs)
    else:
        family_word_matrix = None
        family_char_matrix = None

    return {
        "items": items,
        "item_lookup": {(item["survey_file"], item["column"]): item for item in items},
        "idf": idf,
        "word_vectorizer": word_vectorizer,
        "char_vectorizer": char_vectorizer,
        "item_word_matrix": item_word_matrix,
        "item_char_matrix": item_char_matrix,
        "families": families,
        "family_word_matrix": family_word_matrix,
        "family_char_matrix": family_char_matrix,
    }


def retrieve_empirical_question_signal(question_text, context, response_type, item_bank):
    items = item_bank.get("items", [])
    if not items:
        return None

    full_text = build_semantic_document(question_text, question_text, context)
    if not full_text.strip():
        return None
    word_vectorizer = item_bank.get("word_vectorizer")
    char_vectorizer = item_bank.get("char_vectorizer")
    item_word_matrix = item_bank.get("item_word_matrix")
    item_char_matrix = item_bank.get("item_char_matrix")
    if word_vectorizer is None or char_vectorizer is None:
        return None
    query_word = word_vectorizer.transform([full_text])
    query_char = char_vectorizer.transform([full_text])
    item_scores = (
        0.45 * (item_word_matrix @ query_word.T).toarray().ravel()
        + 0.55 * (item_char_matrix @ query_char.T).toarray().ravel()
    )

    target_type = response_type.get("type")
    target_n = response_type.get("n_options")
    scored = []
    for idx, item in enumerate(items):
        similarity = float(item_scores[idx])
        if similarity <= 0:
            continue
        item_sig = item["response_signature"]
        if target_type in {"ordinal_likert", "ordinal_scale"} and item_sig["type"] == "ordinal_empirical":
            if target_n and item_sig.get("n_options") == target_n:
                similarity += 0.06
            else:
                similarity += 0.02
        elif target_type == "numeric_bounded" and item_sig["type"] == "numeric_bounded":
            similarity += 0.04
        elif target_type == "categorical_nominal":
            similarity -= 0.04
        scored.append((similarity, item))

    if not scored:
        return None

    scored.sort(key=lambda x: x[0], reverse=True)
    top = [(sim, item) for sim, item in scored[:8] if sim >= PATCH["empirical_similarity_floor"]]
    if not top:
        return None
    if len(top) > 1 and top[0][0] > 0.90:
        top = top[:1]

    family_scores = []
    families = item_bank.get("families", [])
    family_word_matrix = item_bank.get("family_word_matrix")
    family_char_matrix = item_bank.get("family_char_matrix")
    if families and family_word_matrix is not None and family_char_matrix is not None:
        fam_raw = (
            0.45 * (family_word_matrix @ query_word.T).toarray().ravel()
            + 0.55 * (family_char_matrix @ query_char.T).toarray().ravel()
        )
        for idx, fam in enumerate(families):
            sim = float(fam_raw[idx])
            if sim > PATCH["empirical_similarity_floor"] - 0.05:
                family_scores.append((sim, fam))
        family_scores.sort(key=lambda x: x[0], reverse=True)
        family_scores = family_scores[:4]

    coeff_accum = defaultdict(float)
    weight_sum = 0.0
    domain_weights = defaultdict(float)
    response_center_sum = 0.0
    for sim, item in top:
        weight = max(0.0, sim)
        weight_sum += weight
        for dim, val in item["coeffs"].items():
            coeff_accum[dim] += weight * val
        for domain in item.get("domains", []):
            domain_weights[domain] += 0.7 * weight
        response_center_sum += weight * float(item.get("response_center", 0.0))

    for sim, fam in family_scores:
        fam_weight = 0.65
        if fam["name"].startswith("domain::"):
            fam_weight = 0.72
        elif fam["name"].startswith("scale_domain::"):
            fam_weight = 0.68
        elif fam["name"].startswith("scale::"):
            fam_weight = 0.48
        weight = max(0.0, sim) * fam_weight
        weight_sum += weight
        for dim, val in fam["coeffs"].items():
            coeff_accum[dim] += weight * val
        for domain in fam.get("domains", []):
            domain_weights[domain] += weight
        response_center_sum += weight * float(fam.get("response_center", 0.0))

    if weight_sum <= 0:
        return None

    empirical_dims = {
        dim: max(-1.0, min(1.0, coeff_accum[dim] / weight_sum))
        for dim in coeff_accum
    }
    strength = float(np.mean([abs(v) for v in empirical_dims.values()])) if empirical_dims else 0.0
    retrieved_domains = [name for name, _ in sorted(domain_weights.items(), key=lambda x: -x[1]) if _ >= 0.14][:5]
    return {
        "dims": empirical_dims,
        "strength": strength,
        "domains": retrieved_domains,
        "response_center": response_center_sum / weight_sum,
        "match_refs": [
            {
                "survey_file": item["survey_file"],
                "column": item["column"],
                "similarity": float(sim),
            }
            for sim, item in top
        ],
        "top_matches": [
            {
                "survey_file": item["survey_file"],
                "column": item["column"],
                "scale_name": item["scale_name"],
                "text": item["text"][:180],
                "similarity": round(sim, 3),
            }
            for sim, item in top
        ],
        "top_families": [
            {
                "family": fam["name"],
                "similarity": round(sim, 3),
            }
            for sim, fam in family_scores
        ],
    }


def load_training_summary():
    latent = pd.read_csv(OUTPUT_DIR / "latent_trait_table.csv")
    assignments = pd.read_csv(OUTPUT_DIR / "person_type_assignments.csv")
    clean = pd.read_csv(OUTPUT_DIR / "clean_feature_table.csv")
    merged = latent.merge(assignments, on="person_id", how="left")
    dim_means = {d: float(latent[d].mean()) for d in LATENT_DIMS}
    dim_stds = {d: float(latent[d].std()) for d in LATENT_DIMS}
    dim_abs_means = {d: float(latent[d].abs().mean()) for d in LATENT_DIMS}
    profile_intensity_mean = float(latent[LATENT_DIMS].abs().mean(axis=1).mean())
    prototype_weights = assignments["primary_type"].value_counts(normalize=True).to_dict()
    prototype_centroids = {}
    prototype_stds = {}
    prototype_prior_vectors = {}
    for ptype, sub in merged.groupby("primary_type"):
        prototype_centroids[ptype] = {d: float(sub[d].mean()) for d in LATENT_DIMS}
        prototype_stds[ptype] = {
            d: float(max(sub[d].std(), 0.25)) for d in LATENT_DIMS
        }
        # Data-driven prototype priors come from the learned centroid itself.
        prototype_prior_vectors[ptype] = {
            d: float(sub[d].mean()) for d in LATENT_DIMS
        }
    return {
        "global_means": dim_means,
        "global_stds": dim_stds,
        "global_abs_means": dim_abs_means,
        "profile_intensity_mean": profile_intensity_mean,
        "prototype_weights": prototype_weights,
        "prototype_centroids": prototype_centroids,
        "prototype_stds": prototype_stds,
        "prototype_prior_vectors": prototype_prior_vectors,
        "clean_feature_table": clean,
    }


def _compute_neighbor_map(latent_df, k=5):
    neighbor_map = {}
    vecs = latent_df[LATENT_DIMS].astype(float)
    for pid in vecs.index:
        center = vecs.loc[pid].to_numpy(dtype=float)
        others = vecs.drop(index=pid)
        if others.empty:
            neighbor_map[pid] = {"neighbor_ids": [], "neighbor_mean_dims": vecs.loc[pid].to_dict()}
            continue
        dists = np.sqrt(((others - center) ** 2).sum(axis=1))
        nearest_ids = dists.nsmallest(min(k, len(dists))).index.tolist()
        neighbor_mean = vecs.loc[nearest_ids].mean().to_dict()
        neighbor_map[pid] = {"neighbor_ids": nearest_ids, "neighbor_mean_dims": neighbor_mean}
    return neighbor_map


def load_training_assets():
    summary = load_training_summary()
    latent_df = pd.read_csv(OUTPUT_DIR / "latent_trait_table.csv").set_index("person_id")
    clean_df = summary["clean_feature_table"].set_index("person_id")
    aux_cols = [c for c in AUX_TRAITS if c in clean_df.columns]
    if aux_cols:
        aux_std = clean_df[aux_cols].astype(float).copy()
        aux_std = (aux_std - aux_std.mean()) / aux_std.std(ddof=0).replace(0, 1.0)
        aux_std = aux_std.fillna(0.0)
    else:
        aux_std = pd.DataFrame(index=clean_df.index)
    neighbor_map = _compute_neighbor_map(latent_df, k=5)
    empirical_item_bank = build_empirical_item_bank(summary)
    known_profiles = {}

    with open(OUTPUT_DIR / "person_profiles.jsonl") as f:
        for line in f:
            obj = json.loads(line)
            pid = obj["person_id"]
            dims = {d: float(obj["latent_dimension_scores"][d]) for d in LATENT_DIMS}
            prototype_weights = {k: float(v) for k, v in obj.get("type_weights", {}).items()}
            total = sum(prototype_weights.values()) or 1.0
            prototype_weights = {k: v / total for k, v in prototype_weights.items()}
            dominant_prototype = max(prototype_weights, key=prototype_weights.get) if prototype_weights else obj["primary_type"]
            neighbor_info = neighbor_map.get(pid, {"neighbor_ids": [], "neighbor_mean_dims": dims})
            neighbor_mean_dims = neighbor_info["neighbor_mean_dims"]
            primary_centroid = summary["prototype_centroids"].get(obj["primary_type"], dims)
            primary_std = summary["prototype_stds"].get(obj["primary_type"], {d: 0.5 for d in LATENT_DIMS})
            signature_strength = {}
            for d in LATENT_DIMS:
                deviation = float(dims[d] - primary_centroid.get(d, 0.0))
                scaled_dev = deviation / max(primary_std.get(d, 0.5), 0.25)
                raw_strength = 0.55 * abs(dims[d]) + 0.45 * abs(scaled_dev)
                signature_strength[d] = float(min(1.5, raw_strength))
            scoring_dims = {}
            for d in LATENT_DIMS:
                self_weight = min(0.95, 0.78 + 0.08 * signature_strength[d])
                scoring_dims[d] = self_weight * dims[d] + (1.0 - self_weight) * float(neighbor_mean_dims.get(d, dims[d]))
            sorted_weights = sorted(prototype_weights.values(), reverse=True)
            prototype_clarity = float(sorted_weights[0] - sorted_weights[1]) if len(sorted_weights) > 1 else float(sorted_weights[0])
            profile_intensity = float(np.mean([abs(dims[d]) for d in LATENT_DIMS]))
            aux_traits = {c: float(aux_std.loc[pid, c]) for c in aux_cols if pid in aux_std.index}
            aux_composites = compute_aux_composites(dims, compute_derived(dims), aux_traits)
            known_profiles[pid] = {
                "person_id": pid,
                "dims": dims,
                "scoring_dims": scoring_dims,
                "aux_traits": aux_traits,
                "aux_composites": aux_composites,
                "primary_type": obj["primary_type"],
                "secondary_type": obj.get("secondary_type", obj["primary_type"]),
                "primary_weight": float(prototype_weights.get(obj["primary_type"], 0.0)),
                "dominant_prototype": dominant_prototype,
                "prototype_weights": prototype_weights,
                "prototype_prior_vectors": summary["prototype_prior_vectors"],
                "ambiguity": float(obj.get("confidence_or_ambiguity_score", 0.5)),
                "profile_source": "known_profile",
                "trait_summary": obj.get("trait_summary", ""),
                "persona_summary": obj.get("short_grounded_persona_summary", ""),
                "notable_deviations": obj.get("notable_deviations_from_type", {}),
                "neighbor_ids": neighbor_info["neighbor_ids"],
                "signature_strength": signature_strength,
                "profile_intensity": profile_intensity,
                "profile_intensity_centered": float(profile_intensity - summary["profile_intensity_mean"]),
                "prototype_clarity": prototype_clarity,
            }

    return {
        "summary": summary,
        "known_profiles": known_profiles,
        "empirical_item_bank": empirical_item_bank,
    }


def build_known_profile(person_id, training_assets):
    return dict(training_assets["known_profiles"][person_id])


PROFILE_HINT_RULES = [
    {
        "name": "analytical_profile",
        "pattern": r"\b(engineer|developer|analyst|scientist|researcher|data)\b",
        "dims": {"analytical_competence": 0.35, "deliberation_reflection": 0.25},
    },
    {
        "name": "creative_profile",
        "pattern": r"\b(artist|designer|writer|creative|musician)\b",
        "dims": {"openness_novelty_seeking": 0.35, "uniqueness_nonconformity": 0.20},
    },
    {
        "name": "social_profile",
        "pattern": r"\b(extrovert|outgoing|social|people person)\b",
        "dims": {"extraversion_expressiveness": 0.35, "self_presentation_image_awareness": 0.15},
    },
    {
        "name": "reserved_profile",
        "pattern": r"\b(introvert|reserved|private|quiet)\b",
        "dims": {"extraversion_expressiveness": -0.35, "uniqueness_nonconformity": -0.15},
    },
    {
        "name": "structured_profile",
        "pattern": r"\b(organized|planner|structured|disciplined|detail oriented)\b",
        "dims": {"conscientiousness_discipline": 0.35},
    },
    {
        "name": "adventurous_profile",
        "pattern": r"\b(adventurous|spontaneous|risk taker|curious)\b",
        "dims": {"openness_novelty_seeking": 0.3, "risk_tolerance": 0.25},
    },
]


def _softmax_from_scores(score_map):
    keys = list(score_map)
    vals = np.array([score_map[k] for k in keys], dtype=float)
    vals = vals - vals.max()
    ex = np.exp(vals)
    probs = ex / ex.sum()
    return {k: float(v) for k, v in zip(keys, probs)}


def _collect_person_hint_text(rows):
    hint_parts = []
    seen = set()
    for row in rows:
        for key, value in row.items():
            if key in QUESTION_KEYS:
                continue
            if value in (None, "", [], {}):
                continue
            pair = (key, str(value))
            if pair in seen:
                continue
            seen.add(pair)
            hint_parts.append(f"{key}: {value}")
    return " ".join(hint_parts).strip()


def build_unknown_profile(person_id, person_rows, training_summary):
    dims = dict(training_summary["global_means"])
    hint_text = _collect_person_hint_text(person_rows)
    hint_hits = []
    if hint_text:
        hint_lower = hint_text.lower()
        for rule in PROFILE_HINT_RULES:
            if re.search(rule["pattern"], hint_lower):
                hint_hits.append(rule["name"])
                for key, weight in rule["dims"].items():
                    if key in LATENT_DIMS:
                        dims[key] = dims.get(key, 0.0) + weight

    for key in LATENT_DIMS:
        dims[key] = max(-1.5, min(1.5, float(dims.get(key, 0.0))))

    if hint_hits:
        similarity_scores = {}
        for ptype, centroid in training_summary["prototype_centroids"].items():
            dist = np.sqrt(sum((dims[d] - centroid[d]) ** 2 for d in LATENT_DIMS))
            similarity_scores[ptype] = -dist
        centroid_mix = _softmax_from_scores(similarity_scores)
        base_mix = training_summary["prototype_weights"]
        prototype_weights = {
            p: 0.55 * centroid_mix.get(p, 0.0) + 0.45 * base_mix.get(p, 0.0)
            for p in training_summary["prototype_centroids"]
        }
    else:
        prototype_weights = dict(training_summary["prototype_weights"])

    total = sum(prototype_weights.values()) or 1.0
    prototype_weights = {k: v / total for k, v in prototype_weights.items()}
    ranked = sorted(prototype_weights.items(), key=lambda x: -x[1])
    dominant_prototype = ranked[0][0]
    if hint_hits:
        primary_type = ranked[0][0]
        secondary_type = ranked[1][0] if len(ranked) > 1 else primary_type
    else:
        primary_type = "population_blend"
        secondary_type = dominant_prototype
    ambiguity = 0.85 if not hint_hits else max(0.45, 0.85 - 0.1 * len(hint_hits))

    return {
        "person_id": person_id,
        "dims": dims,
        "scoring_dims": dict(dims),
        "aux_traits": {},
        "aux_composites": {},
        "primary_type": primary_type,
        "secondary_type": secondary_type,
        "primary_weight": float(prototype_weights.get(dominant_prototype, 0.0)),
        "dominant_prototype": dominant_prototype,
        "prototype_weights": prototype_weights,
        "prototype_prior_vectors": training_summary["prototype_prior_vectors"],
        "ambiguity": ambiguity,
        "profile_source": "unknown_profile",
        "hint_text": hint_text,
        "hint_hits": hint_hits,
    }


def get_person_profile(person_id, person_rows, training_assets):
    if person_id in training_assets["known_profiles"]:
        return build_known_profile(person_id, training_assets)
    return build_unknown_profile(person_id, person_rows, training_assets["summary"])


# ============================================================================
# MODULE 2: DERIVED BEHAVIORAL SIGNALS
# ============================================================================

DERIVED_SIGNALS = {
    "playfulness":           {"extraversion_expressiveness": 0.35, "openness_novelty_seeking": 0.30,
                              "uniqueness_nonconformity": 0.20, "conscientiousness_discipline": -0.15},
    "tech_openness":         {"openness_novelty_seeking": 0.35, "analytical_competence": 0.25,
                              "uniqueness_nonconformity": 0.10, "risk_tolerance": 0.10,
                              "agentic_status_drive": 0.20},
    "social_visibility":     {"extraversion_expressiveness": 0.40, "self_presentation_image_awareness": 0.35,
                              "agentic_status_drive": 0.25},
    "impulsive_casualness":  {"conscientiousness_discipline": -0.45, "frugality_spending_restraint": -0.30,
                              "risk_tolerance": 0.20, "control_need_structure": -0.20},
    "cooperative_warmth":    {"agreeableness_prosociality": 0.30, "fairness_economic_generosity": 0.25,
                              "communal_orientation": 0.45},
    "self_consciousness":    {"neuroticism_emotional_volatility": 0.50, "self_presentation_image_awareness": 0.30,
                              "risk_tolerance": -0.20, "control_need_structure": 0.15},
    "conventionality":       {"uniqueness_nonconformity": -0.35, "openness_novelty_seeking": -0.25,
                              "conscientiousness_discipline": 0.15, "control_need_structure": 0.35},
    "contrarian_style":      {"uniqueness_nonconformity": 0.40, "agreeableness_prosociality": -0.30,
                              "deliberation_reflection": 0.30},
    "confidence_assertiveness": {"extraversion_expressiveness": 0.25, "risk_tolerance": 0.25,
                                 "neuroticism_emotional_volatility": -0.20, "analytical_competence": 0.10,
                                 "agentic_status_drive": 0.30},
    "aesthetic_sensitivity": {"openness_novelty_seeking": 0.50, "self_presentation_image_awareness": 0.30,
                              "conscientiousness_discipline": 0.20},
    "thrill_seeking":        {"risk_tolerance": 0.40, "openness_novelty_seeking": 0.30,
                              "conscientiousness_discipline": -0.20, "neuroticism_emotional_volatility": -0.10,
                              "agentic_status_drive": 0.15},
    "social_conformity_pressure": {"agreeableness_prosociality": 0.30, "self_presentation_image_awareness": 0.35,
                                   "uniqueness_nonconformity": -0.25, "control_need_structure": 0.20},
}

ALL_SIGNAL_KEYS = set(LATENT_DIMS) | set(DERIVED_SIGNALS.keys())


def compute_derived(person_dims):
    return {sig: sum(person_dims.get(d, 0) * w for d, w in weights.items())
            for sig, weights in DERIVED_SIGNALS.items()}


# ============================================================================
# MODULE 3: BEHAVIORAL DOMAIN LAYER
# ============================================================================
# Two-level system: question text → domains → dimensions/signals
# Domains are human-readable; dimensions are the scoring currency.

DOMAIN_DEFINITIONS = {
    # ---- Social & Expressive ----
    "social_sharing": {
        "keywords": r"\bshare\b|\bpost\b|\bsharing\b|\bposting\b|\bpublish\b|\bannounce\b|\btell everyone\b|\bsend it to\b|\bforward it\b|\bsend.+article\b|\bsend.+to someone\b|\bforward this\b|\bsend this to\b|\bforward.+to someone\b|\bpass this along\b|\bpass it along\b|\bsend this to somebody\b|\bforward this to\b",
        "dims": {"social_visibility": 0.6, "extraversion_expressiveness": 0.3},
    },
    "message_self_monitoring": {
        "keywords": r"\brewrite\b.+\b(text|message|reply)\b|\brephrase\b.+\b(text|message|reply)\b|\bedit\b.+(before sending|reply)\b|\bdraft\b.+(message|reply)\b|\bpause and edit\b|\bdon.t like how it sounds\b|\bchange the wording\b|\bwording of a message\b|\bbefore you send it\b|\bsound(s)? better\b|\bhow it comes across\b|\blands? wrong\b|\bpolish a text\b|\bbefore it leaves your phone\b",
        "dims": {"self_consciousness": 0.5, "deliberation_reflection": 0.3, "self_presentation_image_awareness": 0.2},
    },
    "self_presentation": {
        # Tightened: bare "appear" and "date" over-fired in non-social contexts.
        "keywords": r"\boutfit\b|\bfashion\b|\bdress\b|\bfirst date\b|\bdate night\b|\bmake an impression\b|\blook(s|ing) good\b|\battract\b|\bcome across\b|\bpresent yourself\b|\bhow you look\b",
        "dims": {"self_presentation_image_awareness": 0.6, "self_consciousness": 0.4},
    },
    "self_search": {
        # Broad: any act of looking yourself up online / being curious about
        # your own image or footprint. Covers 'googled yourself', 'search your name', etc.
        "keywords": r"\bgoogled?\s+(yourself|my(self)?|your(self)?)\b|\bsearch.+(yourself|your name|my name)\b|\blook.+yourself\b|\bsearch.+online\b",
        "dims": {"self_presentation_image_awareness": 0.6, "self_consciousness": 0.5},
    },
    "social_media": {
        "keywords": r"\bsocial media\b|\binstagram\b|\btiktok\b|\btwitter\b|\breddit\b|\bfacebook\b|\bonline\b",
        "dims": {"social_visibility": 0.5, "self_presentation_image_awareness": 0.3},
    },
    "humor_playfulness": {
        "keywords": r"\bfunny\b|\bhumor\b|\bjoke\b|\blaugh\b|\bhilarious\b|\bmeme\b|\bsilly\b|\bplayful\b|\bchaos\b",
        "dims": {"playfulness": 0.6, "extraversion_expressiveness": 0.2},
    },
    "energy_sociability_direct": {
        "keywords": r"\bfull of energy\b|\boutgoing\b|\bsociable\b|\blively\b|\btalkative\b|\bhigh[- ]energy\b|\benergetic\b|\bsocializing comes naturally\b|\bnaturally outgoing\b|\bbring a lot of energy\b|\bgenerates? a lot of enthusiasm\b",
        "dims": {"extraversion_expressiveness": 0.8, "confidence_assertiveness": 0.2},
    },
    "organization_efficiency_direct": {
        "keywords": r"\bdoes things efficiently\b|\befficient\b|\borganized\b|\borderly\b|\bsystematic\b|\bproductive\b|\bhandles things efficiently\b",
        "dims": {"conscientiousness_discipline": 0.8, "neuroticism_emotional_volatility": -0.2},
    },
    "conformity": {
        "keywords": r"\bnormal\b|\bfit in\b|\bblend in\b|\bgo with the flow\b|\bmainstream\b|\bpopular\b",
        "dims": {"conventionality": 0.6, "social_conformity_pressure": 0.3},
    },
    "nonconformity": {
        "keywords": r"\bstand out\b|\bbe different\b|\bunique\b|\brebel\b|\bindependent thinker\b|\bnon.?conform\b",
        "dims": {"uniqueness_nonconformity": 0.6, "conventionality": -0.3},
    },
    # ---- Psychological / Emotional ----
    "apology_guilt_repair": {
        "keywords": r"\bsorry\b|\bapolog\w*\b|\bforgive\b|\bguilty\b|\bregret\b|\brepair\b|\bmake it right\b|\bmake amends\b",
        "dims": {"agreeableness_prosociality": 0.4, "self_consciousness": 0.4},
    },
    "affective_empathy_direct": {
        "keywords": r"\bdoesn.t make me feel anything\b|\bdoes not make me feel anything\b|\bfriend.?s unhappiness\b",
        "dims": {
            "agreeableness_prosociality": -0.60,
            "cooperative_warmth": -0.55,
            "fairness_economic_generosity": -0.15,
        },
    },
    "emotion_perception_difficulty_direct": {
        "keywords": r"\btrouble figuring out when my friends are happy\b|\bfiguring out when my friends are happy\b",
        "dims": {
            "cooperative_warmth": -0.30,
            "self_presentation_image_awareness": -0.20,
            "analytical_competence": -0.10,
        },
    },
    "social_perception_direct": {
        "keywords": r"\bread people.s true emotions\b|\btrue emotions correctly\b|\bthrough their eyes\b",
        "dims": {"cooperative_warmth": 0.45, "self_presentation_image_awareness": 0.2},
    },
    "ghosting_avoidance": {
        "keywords": r"\bghost(ed|ing)?\b|\bignored\b|\bleft on read\b|\bavoid.+contact\b",
        "dims": {"agreeableness_prosociality": -0.3, "self_consciousness": 0.3},
    },
    "anxiety_neuroticism": {
        "keywords": r"\banxi(ous|ety)\b|\bstress(ed)?\b|\bworr(y|ied)\b|\bburn.?out\b|\boverwhelm\b|\bscar(ed|y)\b",
        "dims": {"neuroticism_emotional_volatility": 0.7},
    },
    "confidence_bravado": {
        "keywords": r"\bconfiden(t|ce)\b|\bsurvive\b|\bsurvival\b|\bapocalypse\b|\bbi sure\b|\bnot afraid\b",
        "dims": {"confidence_assertiveness": 0.7, "risk_tolerance": 0.3},
    },
    "competition_direct": {
        "keywords": r"\bdo my job better than the others\b|\bbetter than the others\b|\bwinning is everything\b|\bcompetition is the law of nature\b|\boutperform others\b|\bcome out ahead\b|\bahead of the people around me\b",
        "dims": {"agentic_status_drive": 0.55, "agreeableness_prosociality": -0.2},
    },
    "communal_concern_direct": {
        "keywords": r"\bwell-being of my coworkers is important to me\b|\bwell being of my coworkers is important to me\b|\bcare about how my coworkers are doing\b|\bpeople i work with matters to me\b|\bcoworkers are doing well\b",
        "dims": {
            "agreeableness_prosociality": 0.38,
            "cooperative_warmth": 0.42,
            "extraversion_expressiveness": 0.14,
        },
    },
    "regret_remorse": {
        "keywords": r"\bregret(ted)?\b|\binstantly regretted\b|\bsent.+message\b|\bshouldn.t have sent\b|\bwish.+unsend\b",
        "dims": {"self_consciousness": 0.5, "neuroticism_emotional_volatility": 0.3, "impulsive_casualness": 0.2},
    },
    # ---- Cognitive & Work ----
    "routine_habits": {
        # Tightened: 'every day' alone fires on too many questions.
        # Now requires a habit/routine anchor word to also appear, or a strong compound phrase.
        "keywords": r"\broutine\b|\bmorning routine\b|\bdaily habit\b|\bhab(it|its)\b|\bwake up.+(first|every)\b|\bevery day\b.{0,20}\b(check|do|start)\b|\bdaily schedule\b|\bfirst thing.+morn\b|\bout of bed\b|\bfully wake\b|\bbefore.+bed\b",
        "dims": {"conscientiousness_discipline": 0.4, "conventionality": 0.2},
    },
    "work_discipline": {
        # Tightened: bare "work" and "busy" over-fire on generic sentences.
        "keywords": r"\bwork ethic\b|\bproductiv\b|\bdeadline\b|\btask\b|\bto.?do list\b|\bfinish work\b|\bon the job\b|\bworkday\b|\boffice work\b",
        "dims": {"conscientiousness_discipline": 0.5},
    },
    "procrastination": {
        "keywords": r"\bprocrastinat\b|\blazy\b|\bputting off\b|\bscrolling\b|\bpretend.+(work|busy)\b|\bfake.+work\b|\bpostpone\b.+(task|chore)\b|\buntil.+urgent\b|\bboring tasks?\b|\bdull chores?\b|\bimpossible to ignore\b|\bavoid it\b|\bleave.+alone until\b",
        "dims": {"impulsive_casualness": 0.6, "conscientiousness_discipline": -0.4},
    },
    "disorganization_direct": {
        "keywords": r"\bdisorganized\b|\binefficient\b|\bcareless\b|\bsloppy\b|\bwasteful\b|\bpoorly organized\b",
        "dims": {"conscientiousness_discipline": -0.8},
    },
    "analytical_thinking": {
        "keywords": r"\bmath\b|\blogic\b|\bpuzzle\b|\banalyze\b|\banalysi\b|\bproblem.solv\b|\bthink.+through\b",
        "dims": {"analytical_competence": 0.6, "deliberation_reflection": 0.4},
    },
    "debate_conflict": {
        "keywords": r"\bdebate\b|\bargue\b|\bargument\b|\bconflict\b|\bcontroversy\b|\bstrongly (argue|believe)\b",
        "dims": {"contrarian_style": 0.3, "extraversion_expressiveness": 0.3, "confidence_assertiveness": 0.2},
    },
    # ---- Risk & Adventure ----
    "novelty_adventure": {
        # Tightened: bare "new" and "unexpected" over-fire in generic contexts.
        "keywords": r"\bnovel\b|\badventur\b|\bexplor\b|\bdiscover\b|\btry something new\b|\bnew experience\b|\bout of (my|your|one's) comfort zone\b|\boffbeat\b",
        "dims": {"openness_novelty_seeking": 0.6, "thrill_seeking": 0.3},
    },
    "hobby_adoption": {
        "keywords": r"\bnew hobby\b|\bstart.+hobby\b|\bpick up.+hobby\b|\blearn.+skill\b",
        "dims": {"openness_novelty_seeking": 0.5, "conscientiousness_discipline": 0.1},
    },
    "curiosity_interest_pursuit": {
        "keywords": r"\bsounds interesting\b|\bsign up.+class\b|\btake a class\b|\bjoin a class\b|\bjust because\b",
        "dims": {"openness_novelty_seeking": 0.5, "deliberation_reflection": 0.1},
    },
    "risk_taking": {
        "keywords": r"\brisk\b|\bgamble\b|\bbet\b|\bchance\b|\bextreme\b|\bbungee\b|\bskydiv\b",
        "dims": {"risk_tolerance": 0.7, "thrill_seeking": 0.4},
    },
    "caution_safety": {
        "keywords": r"\bsafe\b|\bcautious\b|\bcareful\b|\bplay it safe\b|\bavoid.+risk\b",
        "dims": {"risk_tolerance": -0.6, "conventionality": 0.3},
    },
    # ---- Tech ----
    "tech_openness": {
        "keywords": r"\bai\b|\bartificial intelligence\b|\brobot\b|\btechnolog\b|\btech\b|\bdigital\b|\bapp\b|\bautomat\b|\balgorithm\b|\bsoftware\b|\btools?\b",
        "dims": {"tech_openness": 0.6, "openness_novelty_seeking": 0.3},
    },
    "planning_delegation": {
        "keywords": r"\bplan your\b|\bplan.+for you\b|\bitinerary\b|\bedit the plan\b|\badjust it\b|\bdelegate\b|\borganize.+for me\b|\bbuild.+for you\b|\bput together your\b|\bevening plans\b",
        "dims": {"conscientiousness_discipline": 0.3, "tech_openness": 0.2, "deliberation_reflection": 0.2},
    },
    "uncertainty_aversion_direct": {
        "keywords": r"\bdon.t like situations that are uncertain\b|\bdo not like situations that are uncertain\b|\bdon.t like to be with people who are capable of unexpected actions\b|\bcapable of unexpected actions\b|\buncertain situations make me uneasy\b|\bdo not feel at ease when .* uncertain\b|\bpeople who might do something unexpected\b|\buncomfortable when .* uncertain\b|\bfeels uncertain\b",
        "dims": {"conventionality": 0.55, "openness_novelty_seeking": -0.35, "deliberation_reflection": -0.15},
    },
    "opinion_closure_direct": {
        "keywords": r"\bdo not usually consult many different opinions before forming my own view\b|\bdon.t usually consult many different opinions before forming my own view\b|\bsettl(e|ing) on my own opinion without looking at many other viewpoints\b|\bseek out many different perspectives before deciding what i think\b|\breach my own conclusion before considering many alternative opinions\b",
        "dims": {
            "conventionality": 0.35,
            "openness_novelty_seeking": -0.30,
            "uniqueness_nonconformity": -0.22,
            "deliberation_reflection": -0.12,
        },
    },
    "rules_structure_direct": {
        "keywords": r"\brules and regulations are helpful and necessary for me\b|\brules and regulations are helpful\b|\bclear rules and formal structure are important\b|\bdo better when there are clear rules and structure\b|\brules and structure are important supports\b",
        "dims": {"conscientiousness_discipline": 0.35, "conventionality": 0.45, "control_need_structure": 0.3},
    },
    "novelty_direct_statement": {
        "keywords": r"\bi like to do things in a new way\b|\bdo things in a new way\b|\bfamiliar tasks in ways that feel new or different\b|\bfinding? a new way to handle things\b|\bdifferent approach\b",
        "dims": {"openness_novelty_seeking": 0.7, "uniqueness_nonconformity": 0.2},
    },
    "self_monitoring_difficulty_direct": {
        "keywords": r"\btrouble changing my behavior to suit different people\b|\bhave trouble changing my behavior\b|\bdifficulty putting up a good front\b|\bhave difficulty putting up a good front\b|\bhard to change my behavior to fit different people or settings\b|\bdo not easily shift how i present myself\b|\bshift how i present myself across social situations\b|\btrouble putting my best face forward\b|\bbest possible light\b|\bmake myself look as good as i could\b",
        "dims": {
            "self_presentation_image_awareness": -0.55,
            "self_consciousness": -0.08,
            "extraversion_expressiveness": -0.10,
        },
    },
    "self_monitoring_adaptability_direct": {
        "keywords": r"\bability to alter my behavior\b|\bcan adjust my behavior\b|\badapt myself across situations\b|\bchange my behavior to suit different people\b|\bmeet the requirements of any situation\b|\balter my behavior if\b",
        "dims": {
            "self_presentation_image_awareness": 0.48,
            "extraversion_expressiveness": 0.16,
            "self_consciousness": -0.06,
        },
    },
    "phone_usage": {
        "keywords": r"\bphone\b|\bsmartphone\b|\bscreen time\b|\bscrolling\b|\bcheck.+phone\b|\bnotif\b|\bcheck messages\b|\bmessages before\b",
        "dims": {"impulsive_casualness": 0.4, "social_visibility": 0.2},
    },
    # ---- Social Values ----
    "generosity_fairness": {
        # Tightened: bare 'give' and 'help' were too broad; require richer context.
        "keywords": r"\bdonat\b|\bcharity\b|\bgenerous\b|\bfairness\b|\bjustice\b|\bequal(ity)?\b|\bgive back\b|\bhelp others\b|\bhelping others\b|\bpay it forward\b",
        "dims": {"fairness_economic_generosity": 0.6, "cooperative_warmth": 0.4},
    },
    "competition": {
        # Tightened: bare 'best'/'win' fire on common phrases like 'best way to help'.
        # Now requires more specific competitive context.
        "keywords": r"\bwin.+(someone|them|the game|the race|the competition)\b|\bcompet\b|\bbeat.+(them|him|her|everyone)\b|\bchampion\b|\bnumber one\b|\bfirst place\b|\boutperform\b",
        "dims": {"confidence_assertiveness": 0.5, "agreeableness_prosociality": -0.3},
    },
    "judgment_evaluation": {
        "keywords": r"\bjudg(e|ing|ment)\b|\bcritici\b|\bevaluat\b|\brank\b|\bassess\b|\bfirst impression\b|\bsize.+up\b",
        "dims": {"self_presentation_image_awareness": 0.3, "contrarian_style": 0.3},
    },
    "taste_perception": {
        "keywords": r"\bmatches my vibe\b|\bmy vibe\b|\bwhether i will like\b|\bwithin a minute\b|\bfirst impression of a place\b|\bwhether a place\b|\bquick vibe check\b|\bnot a fit\b|\bmy kind of place\b|\bfeels like my kind of place\b|\bplace and i are probably not a fit\b",
        "dims": {"aesthetic_sensitivity": 0.5, "self_presentation_image_awareness": 0.2, "openness_novelty_seeking": 0.1},
    },
    # ---- New broad fallback domains ----
    "casual_social_judgment": {
        # Covers sentences like 'I judge people by X' — signals aesthetic sensitivity
        # and contrarian/evaluative tendencies, not routine.
        "keywords": r"\bjudge people\b|\bsize (them|someone) up\b|\bcan tell.+by\b|\btell a lot.+by\b|\bsays a lot about\b",
        "dims": {"aesthetic_sensitivity": 0.4, "contrarian_style": 0.4, "self_presentation_image_awareness": 0.3},
    },
    "hypothetical_confidence": {
        # Covers zombie apocalypse, would you survive, how confident that you could...
        # These are bravado/fantasy questions — risk + confidence + thrill.
        "keywords": r"\bhow confident\b|\bcould you survive\b|\bzombie\b|\bapocalypse\b|\bend of the world\b|\bdisaster\b|\bcould you (handle|make it|last)\b",
        "dims": {"confidence_assertiveness": 0.6, "risk_tolerance": 0.4, "thrill_seeking": 0.2},
    },
    "preference_choice_generic": {
        # Catch-all for 'if you could only X, what would you choose?' style questions
        # that express low-stakes taste/preference. Signals openness vs conventionality.
        "keywords": r"\bif you could only\b|\bfor the rest of your life\b|\bwhat would you choose\b|\bwhich would you pick\b|\bwhat.s your go.?to\b|\bhad to pick one\b|\bpick one .+ forever\b|\bkeep one kind of\b|\bcommit to one\b|\bwhat would you pick most often\b",
        "dims": {"openness_novelty_seeking": 0.3, "conventionality": -0.1},
    },
    "playful_group_debate": {
        "keywords": r"\bgroup chat\b|\bchat\b|\bargues? about whether\b|\bfor fun\b|\bmute chat\b|\bdebate\b.+(fun|joke)\b",
        "dims": {"contrarian_style": 0.4, "playfulness": 0.4, "extraversion_expressiveness": 0.2},
    },
    "weekend_leisure_choice": {
        "keywords": r"\bfree saturday\b|\bno obligations\b|\bwhat sounds best\b|\bfree weekend\b|\blong weekend\b|\bhalf a day free\b|\bmost appealing right away\b|\bright away\b|\bopen evening\b|\bnight is suddenly yours\b|\bwhat sounds most right\b|\bwhich pull feels strongest\b|\bwhich direction feels most natural\b|\bnothing is booked\b|\busable time\b",
        "dims": {"openness_novelty_seeking": 0.3, "extraversion_expressiveness": 0.2, "deliberation_reflection": 0.1},
    },
    "spontaneity_invite": {
        "keywords": r"\blast.minute invite\b|\blast minute\b|\bspur of the moment\b|\bshort notice\b|\bunplanned\b|\bno plans tonight\b|\blast second\b|\bcame together at the last second\b|\bgo along with a plan\b|\bvery little notice\b|\blittle notice\b|\bno lead time\b|\bjump into something\b|\broll with\b|\bcame together late\b|\bappealing with almost no lead time\b",
        "dims": {"risk_tolerance": 0.3, "openness_novelty_seeking": 0.3, "impulsive_casualness": 0.2},
    },
    "tool_exploration": {
        "keywords": r"\bapps? and tools?\b|\btesting new\b|\bstick with the same\b|\breliable default\b|\bdefault but try new\b|\bnew ones\b|\bapps? and software\b|\bapproach to apps\b|\bapproach to .+software\b|\bdependable choice\b|\bdigital tools\b|\bplatforms and systems\b|\bworkflows\b|\bsoftware habits\b|\bproven setup\b|\brotate experiments\b|\bconstantly experimenting\b|\bstable and repeatable\b",
        "dims": {"tech_openness": 0.5, "openness_novelty_seeking": 0.3, "deliberation_reflection": 0.1},
    },
    "appearance_perception": {
        "keywords": r"\bnotice\b.+\bappearance\b|\bchanges? something small\b|\bsmall.+appearance\b|\bhaircut\b|\bnew glasses\b|\bchanged.+look\b|\bpresent themselves\b|\bsmall changes in how people\b|\bpresentation changes\b|\bpresentation choices\b|\bclock little appearance shifts\b|\bsmall presentation changes\b|\bsubtle presentation choices\b",
        "dims": {"self_presentation_image_awareness": 0.5, "aesthetic_sensitivity": 0.3, "self_consciousness": 0.1},
    },
    "apology_guilt_repair": {
        "keywords": r"\bapolog\w*\b|\bsorry\b|\bforgive\b|\bguilty\b|\bregret\b|\bmake it right\b|\bmake amends\b|\brepair\b",
        "dims": {"agreeableness_prosociality": 0.4, "self_consciousness": 0.4, "neuroticism_emotional_volatility": 0.2},
    },
    # ---- Interpersonal awkwardness & social repair (ST21, ST27) ----
    "social_awkwardness": {
        # Apology reactions, heartfelt messages, awkward moments, social discomfort.
        "keywords": r"\bawkward\b|\buncomfort\b|\bheartfelt\b|\bembarrass\b|\bcringe\b|\bstrange.+message\b|\boverreact\b",
        "dims": {"self_consciousness": 0.5, "neuroticism_emotional_volatility": 0.3, "agreeableness_prosociality": 0.2},
    },
    # ---- Self-monitoring & interpersonal attention (ST03, ST07, ST17, ST23) ----
    "self_monitoring": {
        # Read receipts, anonymous compliments, how you come across, center of attention.
        "keywords": r"\bread.+without respond\b|\bseen.+not respond\b|\bread receipt\b|\banonymous.+compliment\b|\bhow.+(come across|perceived)\b|\bwhat.+(they|others) think\b|\bcenter of attention\b|\blook up.+artist\b|\bself.monitor\b",
        "dims": {"self_consciousness": 0.6, "self_presentation_image_awareness": 0.4, "neuroticism_emotional_volatility": 0.2},
    },
    # ---- Impulse/anxiety rehearsal (ST27) ----
    "anticipatory_anxiety": {
        # Rehearsing conversations, preparing for confrontations, overthinking before talking.
        "keywords": r"\brehearsed?\b|\bpracticed?.+(conversation|what.+say)\b|\brun.+through.+head\b|\bplay.+out.+mind\b|\boverthink\b|\bprepared?.+what.+say\b",
        "dims": {"neuroticism_emotional_volatility": 0.5, "self_consciousness": 0.4, "deliberation_reflection": 0.2},
    },
    # ---- Prosocial / favor response (ST34) ----
    "difficulty_refusing": {
        # Hard to say no, people-pleasing, over-committing.
        "keywords": r"\bhard to say no\b|\bsay no.+(when|if|to)\b|\bdifficult.+(refuse|decline)\b|\bpeople.?pleas\b|\bover.?commit\b",
        "dims": {"agreeableness_prosociality": 0.5, "self_consciousness": 0.3, "neuroticism_emotional_volatility": 0.2},
    },
    "favor_obligation": {
        "keywords": r"\bfriend asks for help\b|\bhelp moving\b|\bwanted to rest\b|\bday you wanted to rest\b|\basks for help\b|\bneeds a favor\b|\btake it easy\b|\bprotect your time\b|\bsomeone close\b|\bquiet time\b|\bsomeone you care about\b|\bdecompress\b|\breclaim your evening\b|\bkeep the boundary\b|\bneeds something small\b",
        "dims": {"agreeableness_prosociality": 0.4, "cooperative_warmth": 0.3, "difficulty_refusing": 0.2},
    },
    # ---- Implicit ethics / moral inconvenience (ST31) ----
    "implicit_fairness_ethics": {
        # Returning items that were undercharged, keeping found money ethically, small moral choices.
        "keywords": r"\bundercharg\b|\bovercharg\b|\bkept.+found\b|\breturn.+store\b|\bfound money\b|\benvelop.+money\b|\bunmarked\b|\bdishonest\b|\bhonest.+small\b|\btoo much change\b|\bcashier\b|\bforgets to add\b|\bforgot to add\b|\bto your bill\b|\bbill\b|\bmistake in your favor\b|\bbenefits you\b|\bfair move\b|\bmildly inconvenient\b|\bcosts you a little hassle\b|\bundercharge\b",
        "dims": {"fairness_economic_generosity": 0.6, "agreeableness_prosociality": 0.3, "uniqueness_nonconformity": -0.1},
    },
    # ---- Notification / inbox discipline (ST29, ST35) ----
    "notification_tolerance": {
        # Unread emails, notifications, inbox chaos — signals conscientiousness vs impulsiveness.
        "keywords": r"\bunread\b|\bnotif(ication)?\b|\binbox\b|\bemails?\b|\bmessages?.+(pile|backlog)\b|\btolerat.+(email|unread)\b",
        "dims": {"conscientiousness_discipline": 0.4, "impulsive_casualness": -0.2, "neuroticism_emotional_volatility": 0.2},
    },
    # ---- Social opinion expression (ST14) ----
    "opinion_expression": {
        # Expressing disagreement in group chats, saying what you think publicly.
        "keywords": r"\bdisagree.+(group|chat|public|openly)\b|\bsay so\b|\bspeak up\b|\bvoice.+(opinion|disagreement)\b|\bkeep.+to.+myself\b",
        "dims": {"extraversion_expressiveness": 0.4, "confidence_assertiveness": 0.3, "agreeableness_prosociality": -0.1},
    },
    # ---- Low-stakes prosocial (ST04, ST32) ----
    "low_stakes_prosocial": {
        # Helping strangers, reacting to minor social situations.
        "keywords": r"\bstranger\b|\btripped?\b|\bdropped?.+stuff\b|\bsomeone.+(fall|drop)\b|\bhelp.+(stranger|them out)\b|\bnoticed.+someone\b|\bwithout stopping\b",
        "dims": {"cooperative_warmth": 0.5, "agreeableness_prosociality": 0.3, "extraversion_expressiveness": 0.1},
    },
    # ---- Curiosity / following up on stimuli (ST19) ----
    "curiosity_followup": {
        # Looking up an artist, searching for something after a stimulus, curiosity-driven behavior.
        "keywords": r"\blook up.+(artist|song|book|author|movie)\b|\bsearch.+(heard|saw|watched)\b|\bfind out more\b|\bcatchy\b|\bfirst time.+(hear|watch|read)\b",
        "dims": {"openness_novelty_seeking": 0.4, "deliberation_reflection": 0.2},
    },
    # ---- Lifestyle ----
    "food_preference": {
        # Tightened: removed bare 'eat' to avoid firing on 'eat wherever' in conformity questions.
        "keywords": r"\bfood\b|\bcuisine\b|\bcooking\b|\bmeal\b|\bdiet\b|\bmenu\b",
        "dims": {"openness_novelty_seeking": 0.2, "aesthetic_sensitivity": 0.2},
    },
    "travel_preference": {
        "keywords": r"\btravel\b|\bvacation\b|\btrip\b|\bdestination\b|\bgetaway\b|\bholiday\b|\blong weekend\b|\bstaycation\b",
        "dims": {"openness_novelty_seeking": 0.3, "thrill_seeking": 0.2},
    },
    "spending_frugality": {
        # Tightened: 'spend' and 'buy' were too broad, firing on 'spend the weekend' and 'buy into'.
        "keywords": r"\bmoney\b|\bsav(e|ing)\b|\bbudget\b|\bcheap\b|\bfrugal\b|\bsplurge\b|\bpaycheck\b|\bpurchase\b|\bexpenses?\b",
        "dims": {"frugality_spending_restraint": 0.5},
    },
    "appearance_aesthetics": {
        "keywords": r"\boutfit\b|\baesthetic\b|\bbeautiful\b|\bpretty\b|\bvisual design\b|\bpersonal style\b|\blook and feel\b",
        "dims": {"aesthetic_sensitivity": 0.5, "self_presentation_image_awareness": 0.3},
    },
}


def detect_domains(text_lower):
    """Return list of (domain_name, domain_def) for all matching domains."""
    matched = []
    for domain_name, domain_def in DOMAIN_DEFINITIONS.items():
        if re.search(domain_def["keywords"], text_lower):
            matched.append((domain_name, domain_def))
    return matched


def apply_domain_polarity_overrides(text_lower, matched):
    names = [name for name, _ in matched]
    name_set = set(names)

    def ensure(domain_name):
        if domain_name not in name_set and domain_name in DOMAIN_DEFINITIONS:
            matched.append((domain_name, DOMAIN_DEFINITIONS[domain_name]))
            name_set.add(domain_name)

    negative_efficiency = re.search(
        r"\b(not very efficient|not especially efficient|inefficient|wasteful|poorly organized|disorganized|messy|order does not always)\b",
        text_lower,
    )
    if negative_efficiency:
        matched = [(name, d) for name, d in matched if name != "organization_efficiency_direct"]
        name_set.discard("organization_efficiency_direct")
        ensure("disorganization_direct")

    self_monitoring_difficulty = (
        re.search(r"\b(struggle|hard|trouble|difficulty|difficult|not easily)\b", text_lower)
        and re.search(r"\b(adjust|alter|adapt|change my behavior|fit different people|present myself|good front)\b", text_lower)
    )
    if self_monitoring_difficulty:
        matched = [(name, d) for name, d in matched if name != "self_monitoring_adaptability_direct"]
        name_set.discard("self_monitoring_adaptability_direct")
        ensure("self_monitoring_difficulty_direct")

    perception_difficulty = (
        re.search(r"\b(hard|trouble|miss|do not always|don't always|not always|cannot|can't)\b", text_lower)
        and re.search(r"\b(tell|pick up|read|know when|figure out)\b", text_lower)
    )
    if perception_difficulty:
        matched = [(name, d) for name, d in matched if name != "social_perception_direct"]
        name_set.discard("social_perception_direct")
        ensure("emotion_perception_difficulty_direct")

    return matched


# ============================================================================
# MODULE 4: RESPONSE-TYPE HANDLER
# ============================================================================

def detect_response_type(options):
    if isinstance(options, str):
        m = re.match(r"(\d+)\s*to\s*(\d+)", options, re.IGNORECASE)
        if m:
            return {"type": "numeric_bounded", "low": int(m.group(1)), "high": int(m.group(2)), "n_options": None}
        return {"type": "free_text", "n_options": None, "low": None, "high": None}

    if not isinstance(options, list) or not options:
        return {"type": "unknown", "n_options": 0, "low": None, "high": None}

    n = len(options)
    joined = " ".join(str(o).lower() for o in options)
    # Single option — this is a data error; return unknown rather than a wrong type
    if n == 1:
        return {"type": "unknown", "n_options": 1, "low": None, "high": None}

    if n == 2:
        return {"type": "binary", "n_options": 2, "low": None, "high": None}

    likert_markers = ["strongly agree", "strongly disagree", "agree", "disagree",
                      "extremely likely", "extremely unlikely", "very likely",
                      "very unlikely", "somewhat", "neutral", "almost never",
                      "rarely", "sometimes", "often", "very often", "almost always",
                      "never", "usually"]
    if sum(1 for m in likert_markers if m in joined) >= 2:
        return {"type": "ordinal_likert", "n_options": n, "low": 1, "high": n}

    # Endpoint-anchored scale: "1 - Unlikely", "2", "3", "4", "5 - Likely"
    middle_just_nums = all(re.match(r"^\d+$", str(o).strip()) for o in options[1:-1]) if n > 2 else False
    if middle_just_nums and n >= 5:
        return {"type": "ordinal_scale", "n_options": n, "low": 1, "high": n}

    # Numbered but with rich semantic labels → categorical
    all_start_num = all(re.match(r"^\d+", str(o).strip()) for o in options)
    if all_start_num:
        label_words = []
        for o in options:
            label = re.sub(r"^\d+\s*[-–—]?\s*", "", str(o).strip())
            label_words.append(len(label.split()) if label else 0)
        avg_words = sum(label_words) / len(label_words) if label_words else 0
        if avg_words < 1.0:
            return {"type": "ordinal_scale", "n_options": n, "low": 1, "high": n}
        return {"type": "categorical_nominal", "n_options": n, "low": None, "high": None}

    return {"type": "categorical_nominal", "n_options": n, "low": None, "high": None}


# ============================================================================
# MODULE 6: OPTION SEMANTIC CATEGORIES
# ============================================================================
# Broad behavioral categories applied to option text.
# These are NOT tied to specific entities — they are semantic archetypes.

OPTION_SEMANTIC_RULES = [
    # --- Behavioral stance in debate/conflict ---
    ("direct_assertive",
     r"\bstrongly argue\b|\bargue\b|\binsist\b|\bdefend\b|\bstand firm\b|\bdeclare\b|\bproclaim\b|\bpick a side\b|\btake over\b|\bjump in seriously\b|\bimmediately\b",
     {"confidence_assertiveness": 0.5, "extraversion_expressiveness": 0.3}),

    ("contrarian_playful",
     r"\bchaos\b|\bdevil.s advocate\b|\bstir\b|\bprovoke\b|\bjust to\b|\bfor fun\b|\bantagonize\b|\badd fuel\b|\bkeep.+going\b.+(funny|entertaining)\b|\bjoke about it\b|\bit is entertaining\b",
     {"playfulness": 0.6, "contrarian_style": 0.5}),

    ("quiet_avoidant",
     r"\bquietly\b|\bignore\b|\bwalk away\b|\bkeep to\b|\bstay out\b|\bno comment\b|\bback away\b|\bsay nothing\b|\btune it out\b|\blet it be\b|\bstep back\b",
     {"extraversion_expressiveness": -0.5, "conventionality": 0.4}),

    ("deescalate_support",
     r"\bdefuse\b|\bcalm it down\b|\bsettle it\b|\bsmooth it over\b|\bkeep the peace\b",
     {"cooperative_warmth": 0.45, "agreeableness_prosociality": 0.25, "confidence_assertiveness": 0.1}),

    # --- Social warmth ---
    ("warm_prosocial",
     r"\bfriend\b|\btogether\b|\bbond\b|\bhelp\b|\bsupport\b|\bkind\b|\bcare\b|\bnurtur\b|\bcheer\b",
     {"cooperative_warmth": 0.6, "agreeableness_prosociality": 0.3}),

    ("generous_giving",
     r"\bgive\b|\bdonat\b|\bshare equally\b|\bsplit\b|\bcontribut\b|\bcontribute\b",
     {"fairness_economic_generosity": 0.5, "cooperative_warmth": 0.3}),

    ("ethical_restitution",
     r"\breturn it\b|\bgive it back\b|\bhand it back\b|\breturn it immediately\b|\breturn it\b",
     {"fairness_economic_generosity": 0.6, "agreeableness_prosociality": 0.2}),

    ("opportunistic_keep",
     r"\bkeep quiet\b|\bcall it luck\b|\bmy lucky day\b|\bsay nothing\b|\blet it go\b|\bstay quiet\b|\btreat it like luck\b",
     {"fairness_economic_generosity": -0.5, "contrarian_style": 0.1}),

    # --- Image / appearance ---
    ("image_conscious",
     r"\blook(s|ing) good\b|\bimpression\b|\btaste\b|\baesthetic\b|\bfashion.?forward\b|\bstylish\b",
     {"self_presentation_image_awareness": 0.5, "aesthetic_sensitivity": 0.3}),

    # --- Novelty / adventure ---
    ("novelty_seeking",
     r"\bexotic\b|\bnew experience\b|\badventur\b|\bexplor\b|\bunknown\b|\buncharted\b|\bdiscov\b",
     {"openness_novelty_seeking": 0.6, "thrill_seeking": 0.3}),

    ("rugged_outdoor",
     r"\bhiking\b|\bwilderness\b|\bcamping\b|\bmountain\b|\bnational park\b|\bbackpack\b|\btrail\b",
     {"thrill_seeking": 0.6, "openness_novelty_seeking": 0.4, "frugality_spending_restraint": 0.1}),

    ("urban_stimulation",
     r"\bcity\b|\burban\b|\bmetropolis\b|\bnetwork\b|\bmuseum\b|\bgallery\b|\bnightlife\b",
     {"extraversion_expressiveness": 0.4, "openness_novelty_seeking": 0.3}),

    # --- Comfort / conventional ---
    ("comfort_familiar",
     r"\bsafe\b|\bfamiliar\b|\bclassic\b|\btraditional\b|\bcomfort\b|\busual\b|\bsimple\b|\bresort\b|\bpool\b|\bbeach\b|\btropical\b",
     {"conventionality": 0.5, "openness_novelty_seeking": -0.2}),

    # --- Analytical / clever ---
    ("analytical_strategic",
     r"\bclever\b|\bstrateg\b|\bcalculat\b|\boptimal\b|\befficient\b|\bsmarter\b|\boutmaneuver\b",
     {"analytical_competence": 0.5, "deliberation_reflection": 0.4}),

    # --- Humorous / self-deprecating ---
    ("humor_self_aware",
     r"\bbetter taste\b|\bwho am i\b|\blet.s be honest\b|\bwhy not\b|\bif it.s better\b|\bgiven the chance\b",
     {"playfulness": 0.4, "self_consciousness": -0.1}),

    ("conditional_control",
     r"\bonly if\b|\bif i can edit\b|\bif i can change\b|\bwith veto\b|\bwith final say\b|\bafter i review\b",
     {"deliberation_reflection": 0.35, "conscientiousness_discipline": 0.2, "risk_tolerance": -0.1}),

    ("begrudging_help",
     r"\bhelp but complain\b|\bcomplain a little\b|\bgrumble\b|\bhelp while annoyed\b|\bshow up but gripe\b|\bcomplain while helping\b",
     {"cooperative_warmth": 0.24, "agreeableness_prosociality": 0.18, "self_consciousness": 0.18, "conscientiousness_discipline": 0.1}),

    ("bounded_help",
     r"\bhelp another way\b|\btry to help another way\b|\bhelp later\b|\boffer another way\b|\bfind a workaround\b|\bsupport without doing it directly\b",
     {"deliberation_reflection": 0.25, "cooperative_warmth": 0.15, "conscientiousness_discipline": 0.1}),

    ("firm_boundary",
     r"\bprotect my time\b|\bkeep my time\b|\bstick to my plans\b|\bneed the downtime\b|\bhold the boundary\b|\bprotect my evening\b",
     {"conscientiousness_discipline": 0.2, "cooperative_warmth": -0.15, "agreeableness_prosociality": -0.15}),

    # --- Agree / openness tendency ---
    ("affirmative_open",
     r"\byes\b|\bof course\b|\bdefinitely\b|\babsolutely\b|\balready\b|\bwilling\b|\bopen to\b|\btrust it\b",
     {"extraversion_expressiveness": 0.2, "openness_novelty_seeking": 0.2}),

    # --- Decline / closed tendency ---
    ("declining_closed",
     r"\bnever\b|\babsolutely not\b|\bno way\b|\bnot a chance\b|\bpass\b|\bdecline\b|\b^\s*\d+\s*-\s*no\b",
     {"conventionality": 0.3, "risk_tolerance": -0.2}),

    # --- Comfort food / familiar cuisine ---
    ("comfort_cuisine",
     r"\bpasta\b|\bpizza\b|\bpot roast\b|\bstew\b|\bsandwich\b|\bgrilled cheese\b|\bburger\b",
     {"conventionality": 0.3, "aesthetic_sensitivity": -0.1}),

    # --- Bold / spicy cuisine ---
    ("bold_cuisine",
     r"\bspicy\b|\bcurry\b|\bchili\b|\bferment\b|\bsichuan\b|\bjerk\b|\bhabanero\b",
     {"openness_novelty_seeking": 0.3, "thrill_seeking": 0.1}),

    # --- Refined / East Asian cuisine style ---
    ("refined_cuisine",
     r"\bsashimi\b|\bdim sum\b|\btapas\b|\bsushi\b|\bramen\b|\bmediterranean\b|\bfusion\b",
     {"aesthetic_sensitivity": 0.4, "openness_novelty_seeking": 0.2}),

    # --- Road trip: spontaneous travel ---
    ("road_trip",
     r"\broad trip\b|\bcross.country\b|\bdrive.+across\b|\bopen road\b",
     {"thrill_seeking": 0.3, "openness_novelty_seeking": 0.3, "impulsive_casualness": 0.1}),

    ("social_recharge",
     r"\bcatch up with people\b|\bmeet friends\b|\bsee people\b|\bhang out\b|\bsocial plans\b|\bparty\b|\bgroup plans\b|\bbe around people\b",
     {"extraversion_expressiveness": 0.4, "cooperative_warmth": 0.2}),

    ("spontaneous_outing",
     r"\bwithout much planning\b|\blast minute\b|\bspur of the moment\b|\bgo out anyway\b",
     {"impulsive_casualness": 0.3, "openness_novelty_seeking": 0.2, "risk_tolerance": 0.1}),

    ("reliable_default",
     r"\bstick with the same\b|\breliable one\b|\breliable default\b|\bsame one\b|\bdependable choice\b|\bone dependable\b|\bstick to one\b|\bproven setup\b|\bstable and repeatable\b",
     {"conventionality": 0.4, "conscientiousness_discipline": 0.2}),

    ("tool_explorer_option",
     r"\btesting new ones\b|\blike testing new\b|\btry new ones\b|\balways trying new\b|\bnew tools all the time\b|\bconstantly experimenting\b|\bkeep sampling new ones\b",
     {"tech_openness": 0.5, "openness_novelty_seeking": 0.3}),

    ("balanced_experimenter",
     r"\bdefault but try new\b|\bdefault.+sometimes\b|\breliable default but try\b|\bfavorite but test alternatives\b|\bdependable favorite\b.+\bsometimes\b|\brotate experiments\b|\bmostly stable with occasional testing\b",
     {"tech_openness": 0.3, "deliberation_reflection": 0.2, "conventionality": 0.1}),

    ("delayed_honesty",
     r"\bmention it\b|\bif there is a good moment\b|\bwhen they come back\b|\bif there.s a good moment\b",
     {"fairness_economic_generosity": 0.35, "deliberation_reflection": 0.2}),

    ("firm_honesty",
     r"\bpoint it out immediately\b|\breturn it immediately\b|\btell them right away\b|\bbring it up immediately\b",
     {"fairness_economic_generosity": 0.55, "confidence_assertiveness": 0.15}),

    ("ethical_restitution",
     r"\bcorrect it immediately\b|\bfix it right then\b|\bbring it up right away\b|\breturn it\b|\bfix it if it is easy enough\b|\bgood moment\b",
     {"fairness_economic_generosity": 0.45, "deliberation_reflection": 0.15}),

    ("opportunistic_keep",
     r"\bstay quiet\b|\bquietly take the win\b|\blet it slide\b|\bkeep the upside\b|\bsay nothing\b",
     {"fairness_economic_generosity": -0.45, "risk_tolerance": 0.1}),

    # --- Broad lifestyle / preference option semantics ---
    ("caffeinated_drive",
     r"\bcoffee\b|\bespresso\b|\bcold brew\b",
     {"confidence_assertiveness": 0.2, "conscientiousness_discipline": 0.15, "analytical_competence": 0.1}),

    ("calm_refined",
     r"\btea\b|\bherbal\b|\bgreen tea\b|\bchai\b",
     {"deliberation_reflection": 0.15, "conventionality": 0.1, "aesthetic_sensitivity": 0.1}),

    ("fresh_health",
     r"\bjuice\b|\bsmoothie\b|\bfresh\b|\bcold.?pressed\b",
     {"aesthetic_sensitivity": 0.2, "self_presentation_image_awareness": 0.1, "openness_novelty_seeking": 0.1}),

    ("minimal_clean",
     r"\bsparkling water\b|\bstill water\b|\bwater\b",
     {"conventionality": 0.15, "frugality_spending_restraint": 0.1}),

    ("indulgent_stimulation",
     r"\bsoda\b|\bcola\b|\bsoft drink\b|\benergy drink\b",
     {"impulsive_casualness": 0.2, "playfulness": 0.15}),

    ("restorative_homebody",
     r"\bstaycation\b|\bbooks\b|\bmovies\b|\bsleep\b|\breset\b|\brest\b|\bstay in\b|\bquiet time at home\b|\bat home\b|\bquiet time\b|\bdowntime\b",
     {"conventionality": 0.2, "extraversion_expressiveness": -0.2, "deliberation_reflection": 0.1}),

    ("sensory_exploration",
     r"\bfood tour\b|\brestaurant hop\b|\bcafe crawl\b|\bmarket\b|\btry restaurants\b|\bnew restaurants\b|\btrying new restaurants\b",
     {"openness_novelty_seeking": 0.3, "aesthetic_sensitivity": 0.25, "extraversion_expressiveness": 0.1}),
]


def score_option_signature(option_text):
    """Score option against semantic archetype rules. Returns {signal: weight, ...} and tag list."""
    lower = str(option_text).lower()
    sig = defaultdict(float)
    tags = []
    for tag, pattern, weights in OPTION_SEMANTIC_RULES:
        if re.search(pattern, lower):
            tags.append(tag)
            for key, w in weights.items():
                sig[key] += w
    for k in sig:
        sig[k] = max(-1.0, min(1.0, sig[k]))
    return dict(sig), tags


def analyze_option_semantics(options):
    if not isinstance(options, list):
        return {"coverage": 0.0, "tag_counts": {}, "support_domains": []}

    tag_counts = defaultdict(int)
    tagged = 0
    for opt in options:
        _, tags = score_option_signature(opt)
        if tags:
            tagged += 1
        for tag in tags:
            tag_counts[tag] += 1

    coverage = tagged / len(options) if options else 0.0
    support_domains = []

    tag_set = set(tag_counts)
    conflict_tags = {"direct_assertive", "contrarian_playful", "quiet_avoidant", "deescalate_support"}
    leisure_tags = {"restorative_homebody", "spontaneous_outing", "social_recharge", "sensory_exploration",
                    "rugged_outdoor", "urban_stimulation"}
    ethics_tags = {"ethical_restitution", "opportunistic_keep"}
    tool_tags = {"reliable_default", "tool_explorer_option", "balanced_experimenter"}
    delegation_tags = {"conditional_control", "affirmative_open", "declining_closed"}
    favor_tags = {"warm_prosocial", "begrudging_help", "bounded_help", "firm_boundary"}

    if len(conflict_tags & tag_set) >= 2:
        support_domains.append(("conflict_response_style", {
            "extraversion_expressiveness": 0.2,
            "contrarian_style": 0.2,
            "playfulness": 0.15,
        }))
    if "deescalate_support" in tag_set:
        support_domains.append(("deescalation_structure", {
            "cooperative_warmth": 0.2,
            "agreeableness_prosociality": 0.15,
        }))
    if len(leisure_tags & tag_set) >= 2:
        support_domains.append(("leisure_orientation", {
            "openness_novelty_seeking": 0.2,
            "extraversion_expressiveness": 0.15,
            "deliberation_reflection": 0.1,
        }))
    if len(ethics_tags & tag_set) >= 2:
        support_domains.append(("ethics_choice_structure", {
            "fairness_economic_generosity": 0.2,
            "agreeableness_prosociality": 0.1,
        }))
    if len(tool_tags & tag_set) >= 2:
        support_domains.append(("tool_exploration_structure", {
            "tech_openness": 0.2,
            "deliberation_reflection": 0.1,
            "openness_novelty_seeking": 0.1,
        }))
    if len(delegation_tags & tag_set) >= 2:
        support_domains.append(("delegation_control_structure", {
            "deliberation_reflection": 0.2,
            "tech_openness": 0.15,
        }))
    if len(favor_tags & tag_set) >= 2:
        support_domains.append(("favor_boundary_structure", {
            "cooperative_warmth": 0.2,
            "agreeableness_prosociality": 0.15,
            "deliberation_reflection": 0.1,
        }))

    return {
        "coverage": coverage,
        "tag_counts": dict(tag_counts),
        "support_domains": support_domains,
    }


def detect_option_family(options):
    if not isinstance(options, list):
        return None
    tag_union = set()
    for opt in options:
        _, tags = score_option_signature(opt)
        tag_union.update(tags)

    if {"affirmative_open", "declining_closed", "conditional_control"} & tag_union and len(options) == 3:
        return "delegation_control"
    if {"reliable_default", "tool_explorer_option", "balanced_experimenter"} & tag_union:
        return "tool_style"
    if {"firm_honesty", "delayed_honesty", "opportunistic_keep"} & tag_union:
        return "ethics_restitution"
    if {"warm_prosocial", "begrudging_help", "bounded_help", "firm_boundary"} & tag_union:
        return "favor_boundary"
    if {"direct_assertive", "contrarian_playful", "quiet_avoidant", "deescalate_support"} & tag_union:
        return "conflict_style"
    if {"restorative_homebody", "social_recharge", "sensory_exploration", "rugged_outdoor", "spontaneous_outing"} & tag_union:
        return "weekend_style"
    return None


def compute_family_bonus(person_dims, person_derived, person_profile, option_tags, family_name):
    if not family_name:
        return 0.0
    aux = person_profile.get("aux_traits", {})
    comps = person_profile.get("aux_composites", {})
    dual_drive = min(max(aux.get("promotion_focus", 0.0), 0.0), max(aux.get("prevention_focus", 0.0), 0.0))
    prosocial_obligation = min(max(aux.get("communal_values", 0.0), 0.0), max(aux.get("need_for_closure", 0.0), 0.0))
    tech_moderation = max(0.0, 1.0 - abs(person_derived.get("tech_openness", 0.0)))
    openness_moderation = max(0.0, 1.0 - abs(person_dims.get("openness_novelty_seeking", 0.0)))

    if family_name == "delegation_control":
        if "affirmative_open" in option_tags:
            return (
                0.42 * person_derived.get("tech_openness", 0.0)
                + 0.24 * person_dims.get("openness_novelty_seeking", 0.0)
                + 0.12 * person_dims.get("risk_tolerance", 0.0)
                + 0.12 * aux.get("promotion_focus", 0.0)
                + 0.08 * aux.get("agentic_values", 0.0)
                - 0.22 * comps.get("conditional_control_preference", 0.0)
                - 0.10 * comps.get("compromise_orientation", 0.0)
                - 0.08 * comps.get("boundary_assertion", 0.0)
                - 0.08 * aux.get("prevention_focus", 0.0)
                - 0.08 * person_dims.get("deliberation_reflection", 0.0)
            )
        if "declining_closed" in option_tags:
            return (
                -0.34 * person_derived.get("tech_openness", 0.0)
                - 0.22 * person_dims.get("openness_novelty_seeking", 0.0)
                + 0.18 * person_dims.get("conscientiousness_discipline", 0.0)
                + 0.14 * person_derived.get("conventionality", 0.0)
                + 0.16 * aux.get("prevention_focus", 0.0)
                + 0.14 * aux.get("need_for_closure", 0.0)
                + 0.18 * comps.get("restorative_homebody", 0.0)
                + 0.16 * comps.get("boundary_assertion", 0.0)
                - 0.28 * comps.get("conditional_control_preference", 0.0)
                - 0.12 * comps.get("compromise_orientation", 0.0)
            )
        if "conditional_control" in option_tags:
            return (
                0.42 * person_dims.get("deliberation_reflection", 0.0)
                + 0.24 * person_dims.get("conscientiousness_discipline", 0.0)
                + 0.10 * person_derived.get("tech_openness", 0.0)
                + 0.16 * aux.get("prevention_focus", 0.0)
                + 0.12 * aux.get("adaptive_self_presentation", 0.0)
                + 0.22 * dual_drive
                + 0.08 * aux.get("social_desirability", 0.0)
                + 0.48 * comps.get("conditional_control_preference", 0.0)
                + 0.30 * comps.get("compromise_orientation", 0.0)
                + 0.10 * comps.get("obligation_tension", 0.0)
                + 0.12 * tech_moderation
                + 0.10 * openness_moderation
                - 0.10 * person_dims.get("risk_tolerance", 0.0)
            )

    if family_name == "weekend_style":
        if "restorative_homebody" in option_tags:
            return (
                0.34 * person_derived.get("conventionality", 0.0)
                - 0.24 * person_dims.get("extraversion_expressiveness", 0.0)
                - 0.14 * person_dims.get("openness_novelty_seeking", 0.0)
                + 0.10 * person_dims.get("deliberation_reflection", 0.0)
                + 0.10 * person_dims.get("control_need_structure", 0.0)
                + 0.22 * comps.get("restorative_homebody", 0.0)
            )
        if "rugged_outdoor" in option_tags:
            return (
                0.28 * person_dims.get("risk_tolerance", 0.0)
                + 0.24 * person_dims.get("openness_novelty_seeking", 0.0)
                - 0.10 * person_derived.get("conventionality", 0.0)
                + 0.14 * comps.get("adventurous_leisure", 0.0)
            )
        if "sensory_exploration" in option_tags:
            return (
                0.30 * person_dims.get("openness_novelty_seeking", 0.0)
                + 0.22 * person_derived.get("aesthetic_sensitivity", 0.0)
                + 0.08 * person_dims.get("extraversion_expressiveness", 0.0)
                + 0.16 * comps.get("adventurous_leisure", 0.0)
            )
        if "social_recharge" in option_tags or "spontaneous_outing" in option_tags:
            return (
                0.30 * person_dims.get("extraversion_expressiveness", 0.0)
                + 0.12 * person_derived.get("cooperative_warmth", 0.0)
                + 0.08 * person_dims.get("openness_novelty_seeking", 0.0)
                + 0.08 * person_dims.get("agentic_status_drive", 0.0)
                + 0.12 * comps.get("adventurous_leisure", 0.0)
            )

    if family_name == "favor_boundary":
        if "warm_prosocial" in option_tags and "begrudging_help" not in option_tags and "bounded_help" not in option_tags:
            return (
                0.34 * person_derived.get("cooperative_warmth", 0.0)
                + 0.20 * person_dims.get("agreeableness_prosociality", 0.0)
                + 0.16 * aux.get("communal_values", 0.0)
                + 0.12 * aux.get("empathy", 0.0)
                + 0.34 * comps.get("repair_orientation", 0.0)
                - 0.16 * comps.get("obligation_tension", 0.0)
                - 0.14 * comps.get("boundary_assertion", 0.0)
                - 0.10 * person_dims.get("deliberation_reflection", 0.0)
            )
        if "begrudging_help" in option_tags:
            return (
                0.26 * person_dims.get("agreeableness_prosociality", 0.0)
                + 0.20 * person_derived.get("self_consciousness", 0.0)
                + 0.16 * person_dims.get("neuroticism_emotional_volatility", 0.0)
                + 0.08 * person_dims.get("conscientiousness_discipline", 0.0)
                + 0.14 * aux.get("communal_values", 0.0)
                + 0.12 * aux.get("social_desirability", 0.0)
                + 0.10 * aux.get("need_for_closure", 0.0)
                + 0.18 * prosocial_obligation
                + 0.08 * aux.get("self_monitoring", 0.0)
                + 0.34 * comps.get("obligation_tension", 0.0)
                - 0.08 * comps.get("repair_orientation", 0.0)
                - 0.12 * comps.get("boundary_assertion", 0.0)
            )
        if "bounded_help" in option_tags:
            return (
                0.24 * person_dims.get("deliberation_reflection", 0.0)
                + 0.18 * person_derived.get("cooperative_warmth", 0.0)
                + 0.10 * person_dims.get("conscientiousness_discipline", 0.0)
                + 0.12 * aux.get("communal_values", 0.0)
                + 0.12 * aux.get("prevention_focus", 0.0)
                + 0.10 * aux.get("adaptive_self_presentation", 0.0)
                + 0.14 * prosocial_obligation
                + 0.34 * comps.get("compromise_orientation", 0.0)
                + 0.20 * comps.get("conditional_control_preference", 0.0)
                + 0.12 * comps.get("obligation_tension", 0.0)
                + 0.08 * comps.get("boundary_assertion", 0.0)
                - 0.08 * person_dims.get("impulsive_casualness", 0.0)
            )
        if "firm_boundary" in option_tags:
            return (
                0.22 * person_dims.get("conscientiousness_discipline", 0.0)
                + 0.14 * person_dims.get("deliberation_reflection", 0.0)
                + 0.18 * aux.get("prevention_focus", 0.0)
                + 0.12 * aux.get("maximization", 0.0)
                + 0.34 * comps.get("boundary_assertion", 0.0)
                + 0.14 * comps.get("restorative_homebody", 0.0)
                - 0.24 * person_derived.get("cooperative_warmth", 0.0)
                - 0.14 * aux.get("communal_values", 0.0)
                - 0.14 * comps.get("repair_orientation", 0.0)
                - 0.12 * comps.get("obligation_tension", 0.0)
                - 0.16 * person_dims.get("agreeableness_prosociality", 0.0)
            )

    if family_name == "tool_style":
        if "reliable_default" in option_tags:
            return (
                0.30 * person_dims.get("conscientiousness_discipline", 0.0)
                - 0.25 * person_dims.get("openness_novelty_seeking", 0.0)
                + 0.10 * person_dims.get("deliberation_reflection", 0.0)
            )
        if "tool_explorer_option" in option_tags:
            return (
                0.35 * person_derived.get("tech_openness", 0.0)
                + 0.25 * person_dims.get("openness_novelty_seeking", 0.0)
                - 0.10 * person_dims.get("conscientiousness_discipline", 0.0)
            )
        if "balanced_experimenter" in option_tags:
            return (
                0.25 * person_dims.get("deliberation_reflection", 0.0)
                + 0.10 * person_dims.get("conscientiousness_discipline", 0.0)
                + 0.10 * person_dims.get("openness_novelty_seeking", 0.0)
            )

    if family_name == "ethics_restitution":
        if "firm_honesty" in option_tags:
            return (
                0.35 * person_dims.get("fairness_economic_generosity", 0.0)
                + 0.15 * person_dims.get("agreeableness_prosociality", 0.0)
                + 0.10 * person_derived.get("confidence_assertiveness", 0.0)
            )
        if "delayed_honesty" in option_tags:
            return (
                0.25 * person_dims.get("fairness_economic_generosity", 0.0)
                + 0.20 * person_dims.get("deliberation_reflection", 0.0)
            )
        if "opportunistic_keep" in option_tags:
            return (
                -0.35 * person_dims.get("fairness_economic_generosity", 0.0)
                + 0.10 * person_dims.get("risk_tolerance", 0.0)
            )

    if family_name == "conflict_style":
        if "direct_assertive" in option_tags:
            return (
                0.26 * comps.get("conflict_assertiveness", 0.0)
                + 0.12 * person_derived.get("confidence_assertiveness", 0.0)
                + 0.08 * person_dims.get("agentic_status_drive", 0.0)
                - 0.10 * comps.get("conflict_deescalation", 0.0)
            )
        if "deescalate_support" in option_tags:
            return (
                0.28 * comps.get("conflict_deescalation", 0.0)
                + 0.10 * person_derived.get("cooperative_warmth", 0.0)
                - 0.08 * comps.get("conflict_assertiveness", 0.0)
            )
        if "contrarian_playful" in option_tags:
            return (
                0.28 * comps.get("playful_provocation", 0.0)
                + 0.12 * person_derived.get("contrarian_style", 0.0)
                + 0.08 * comps.get("conflict_assertiveness", 0.0)
                - 0.08 * comps.get("conflict_deescalation", 0.0)
            )
        if "quiet_avoidant" in option_tags:
            return (
                0.24 * comps.get("social_withdrawal", 0.0)
                + 0.10 * comps.get("restorative_homebody", 0.0)
                - 0.12 * comps.get("conflict_assertiveness", 0.0)
            )

    return 0.0


def synthesize_support_domains(full_lower, direct_domain_names, response_type, options, context):
    support_domains = []
    option_info = analyze_option_semantics(options)

    def add(name, dims):
        support_domains.append((name, dims))

    if "message_self_monitoring" in direct_domain_names or (
        re.search(r"\b(text|message|reply)\b", full_lower)
        and re.search(r"\b(edit|rewrite|rephrase|wording|sounds?)\b", full_lower)
    ):
        add("self_monitoring_support", {
            "self_consciousness": 0.2,
            "self_presentation_image_awareness": 0.15,
        })

    if (
        re.search(r"\b(comes? across|lands? wrong|perceived|slow you down|revise in your head)\b", full_lower)
        or (
            context
            and re.search(r"\bcomes? across\b|\blands? wrong\b", str(context).lower())
        )
    ):
        add("context_self_monitoring_support", {
            "self_consciousness": 0.25,
            "deliberation_reflection": 0.15,
            "self_presentation_image_awareness": 0.15,
        })

    if "spontaneity_invite" in direct_domain_names:
        add("novelty_spontaneity_support", {
            "openness_novelty_seeking": 0.2,
            "risk_tolerance": 0.15,
            "impulsive_casualness": 0.1,
        })

    if (
        "weekend_leisure_choice" in direct_domain_names
        or "preference_choice_generic" in direct_domain_names
        or re.search(r"\b(which pull feels strongest|what sounds most right|direction feels most natural)\b", full_lower)
    ):
        add("weak_anchor_preference_support", {
            "openness_novelty_seeking": 0.2,
            "extraversion_expressiveness": 0.1,
            "conventionality": -0.05,
        })

    if "weekend_leisure_choice" in direct_domain_names or "preference_choice_generic" in direct_domain_names:
        add("leisure_preference_support", {
            "openness_novelty_seeking": 0.15,
            "extraversion_expressiveness": 0.1,
        })

    if "taste_perception" in direct_domain_names or "appearance_perception" in direct_domain_names:
        add("perception_support", {
            "aesthetic_sensitivity": 0.2,
            "self_presentation_image_awareness": 0.1,
        })

    if re.search(r"\b(vibe check|not a fit|my kind of place|presentation choices|presentation changes)\b", full_lower):
        add("subtle_perception_support", {
            "aesthetic_sensitivity": 0.2,
            "self_presentation_image_awareness": 0.15,
        })

    if "tech_openness" in direct_domain_names and (
        "tool_exploration" in direct_domain_names or re.search(r"\b(tool|app|software)\b", full_lower)
    ):
        add("tool_support", {
            "tech_openness": 0.2,
            "deliberation_reflection": 0.1,
        })

    if re.search(r"\b(platforms and systems|workflows|software habits)\b", full_lower):
        add("tool_style_support", {
            "tech_openness": 0.2,
            "deliberation_reflection": 0.1,
            "conventionality": 0.05,
        })

    if "implicit_fairness_ethics" in direct_domain_names:
        add("ethics_support", {
            "deliberation_reflection": 0.15,
            "cooperative_warmth": 0.1,
        })

    if re.search(r"\b(mistake in your favor|benefits you|fair move|little hassle|mildly inconvenient)\b", full_lower):
        add("indirect_ethics_support", {
            "fairness_economic_generosity": 0.25,
            "deliberation_reflection": 0.15,
            "agreeableness_prosociality": 0.1,
        })

    if "favor_obligation" in direct_domain_names or "difficulty_refusing" in direct_domain_names:
        add("favor_support", {
            "cooperative_warmth": 0.15,
            "self_consciousness": 0.1,
        })

    if re.search(r"\b(decompress|reclaim your evening|keep the boundary)\b", full_lower):
        add("soft_boundary_support", {
            "cooperative_warmth": 0.15,
            "agreeableness_prosociality": 0.1,
            "self_consciousness": 0.05,
        })

    if "phone_usage" in direct_domain_names or (
        "routine_habits" in direct_domain_names and re.search(r"\b(message|notif|notification|phone)\b", full_lower)
    ):
        add("habit_impulse_support", {
            "impulsive_casualness": 0.2,
            "conscientiousness_discipline": -0.1,
        })

    if re.search(r"\b(not unusual|would not say|if i can avoid it|until avoidance is no longer an option)\b", full_lower):
        add("indirect_procrastination_support", {
            "impulsive_casualness": 0.2,
            "conscientiousness_discipline": -0.15,
        })

    if (
        context
        and re.search(r"\b(disagreement|taking sides|escalating|performance of caring|main event|spectacle)\b", str(context).lower())
        and re.search(r"\b(role|move|land|respond)\b", full_lower)
    ):
        add("context_conflict_support", {
            "extraversion_expressiveness": 0.2,
            "contrarian_style": 0.15,
            "playfulness": 0.1,
        })

    if (
        context
        and re.search(r"\b(absurd|smile|harmless|folk hero|dumb reason)\b", str(context).lower())
        and re.search(r"\b(pass|send|forward|share)\b", full_lower)
    ):
        add("absurdity_sharing_support", {
            "playfulness": 0.2,
            "social_visibility": 0.15,
            "extraversion_expressiveness": 0.1,
        })

    support_domains.extend(option_info["support_domains"])
    return support_domains, option_info


SEMANTIC_FRAME_PROTOTYPES = {
    "evidence_cue_usefulness": build_semantic_document(
        "judge whether a claim or article is accurate, credible, or reliable using some cue or signal"
    ),
    "source_trust": build_semantic_document(
        "how trustworthy, credible, or reliable a source, outlet, publisher, or institution is"
    ),
}


CUE_TYPE_PROTOTYPES = {
    "provenance_signal": build_semantic_document("source publisher outlet origin authority provenance institution website domain"),
    "social_signal": build_semantic_document("likes shares views followers popularity endorsement social proof crowd signal"),
    "surface_signal": build_semantic_document("headline title thumbnail framing style appearance packaging surface impression"),
    "worldview_signal": build_semantic_document("political lean partisan ideological bias worldview alignment orientation"),
    "format_signal": build_semantic_document("content type format category informative entertaining opinion op ed article mode"),
}


def prototype_overlap_score(text, prototype_text):
    text_tokens = set(tokenize_text(text))
    proto_tokens = set(tokenize_text(prototype_text))
    if not text_tokens or not proto_tokens:
        return 0.0
    intersection = len(text_tokens & proto_tokens)
    union = len(text_tokens | proto_tokens)
    return intersection / union if union else 0.0


def infer_semantic_frame(question_text, context, options):
    qtext = str(question_text or "")
    ctxt = str(context or "")
    opts = options if isinstance(options, list) else []
    full_text = build_semantic_document(ctxt, qtext, " ".join(str(o) for o in opts))

    frame = {
        "family": None,
        "cue_type": None,
    }

    family_scores = {
        name: prototype_overlap_score(full_text, proto_text)
        for name, proto_text in SEMANTIC_FRAME_PROTOTYPES.items()
    }
    family_name, family_score = max(family_scores.items(), key=lambda item: item[1])
    if family_name == "evidence_cue_usefulness" and family_score >= 0.06:
        frame["family"] = "evidence_cue_usefulness"
        cue_scores = {
            name: prototype_overlap_score(full_text, proto_text)
            for name, proto_text in CUE_TYPE_PROTOTYPES.items()
        }
        cue_name, cue_score = max(cue_scores.items(), key=lambda item: item[1])
        if cue_score >= 0.04:
            frame["cue_type"] = cue_name
        return frame

    if family_name == "source_trust" and family_score >= 0.05:
        frame["family"] = "source_trust"
        frame["cue_type"] = "provenance_signal"

    return frame


def compute_evidence_question_adjustment(person_dims, person_derived, person_profile, question_interp):
    frame = question_interp.get("semantic_frame") or {}
    family = frame.get("family")
    if family not in {"evidence_cue_usefulness", "source_trust"}:
        return 0.0, 1.0

    aux = person_profile.get("aux_traits", {})
    comps = person_profile.get("aux_composites", {})
    discernment = comps.get("evidence_discernment", 0.0)
    social_proof = comps.get("social_proof_susceptibility", 0.0)
    surface_weight = comps.get("surface_impression_weight", 0.0)
    ideological_filter = comps.get("ideological_filtering", 0.0)
    conventionality = person_derived.get("conventionality", 0.0)
    adjustment = 0.0
    spread_mult = 1.0

    if family == "evidence_cue_usefulness":
        cue_type = frame.get("cue_type")
        if cue_type == "provenance_signal":
            adjustment += (
                0.38 * discernment
                + 0.14 * person_dims.get("deliberation_reflection", 0.0)
                + 0.10 * aux.get("need_for_cognition", 0.0)
                + 0.06 * conventionality
                - 0.08 * social_proof
            )
            spread_mult *= 1.16
        elif cue_type == "social_signal":
            adjustment += (
                -0.26 * discernment
                + 0.30 * social_proof
                + 0.10 * person_derived.get("social_visibility", 0.0)
                + 0.08 * aux.get("social_desirability", 0.0)
            )
            spread_mult *= 1.14
        elif cue_type == "surface_signal":
            adjustment += (
                -0.18 * discernment
                + 0.24 * surface_weight
                + 0.10 * person_derived.get("aesthetic_sensitivity", 0.0)
                + 0.06 * person_dims.get("self_presentation_image_awareness", 0.0)
            )
            spread_mult *= 1.12
        elif cue_type == "worldview_signal":
            adjustment += (
                -0.20 * discernment
                + 0.28 * ideological_filter
                + 0.08 * conventionality
                + 0.06 * aux.get("need_for_closure", 0.0)
            )
            spread_mult *= 1.12
        elif cue_type == "format_signal":
            adjustment += (
                0.16 * discernment
                + 0.12 * person_dims.get("deliberation_reflection", 0.0)
                + 0.08 * aux.get("need_for_cognition", 0.0)
                - 0.08 * social_proof
            )
            spread_mult *= 1.10
        else:
            adjustment += 0.14 * discernment - 0.04 * social_proof
            spread_mult *= 1.08

    if family == "source_trust":
        adjustment += (
            0.26 * discernment
            + 0.12 * person_dims.get("deliberation_reflection", 0.0)
            + 0.08 * aux.get("need_for_cognition", 0.0)
            - 0.12 * social_proof
            + 0.06 * conventionality
        )
        spread_mult *= 1.16

    return adjustment, spread_mult


def compute_interpretation_confidence(direct_domains, support_domains, relevant_dims, relevant_derived, option_info, context,
                                      empirical_signal=None):
    confidence = 0.08
    confidence += 0.16 * min(len(direct_domains), 3)
    confidence += 0.08 * min(len(support_domains), 3)
    confidence += 0.05 * min(len(relevant_dims), 4)
    confidence += 0.04 * min(len(relevant_derived), 3)
    confidence += 0.12 * option_info["coverage"]
    if context:
        confidence += 0.05
    if empirical_signal:
        confidence += 0.20 * min(1.0, empirical_signal.get("strength", 0.0) / 0.30)
        confidence += 0.04 * min(3, len(empirical_signal.get("domains", [])))
        confidence += 0.03 * min(2, len(empirical_signal.get("top_families", [])))
    return round(min(0.85, confidence), 3)


# ============================================================================
# MODULE 5: QUESTION INTERPRETER
# ============================================================================

def interpret_question(question_text, context, options, empirical_item_bank=None):
    resp_type = detect_response_type(options)
    full_text = ((context or "") + " " + (question_text or "")).strip()
    full_lower = full_text.lower()
    semantic_frame = infer_semantic_frame(question_text, context, options)

    matched_domains = apply_domain_polarity_overrides(full_lower, detect_domains(full_lower))
    regex_direct_domains = [d for d, _ in matched_domains]
    empirical_signal = retrieve_empirical_question_signal(question_text, context, resp_type, empirical_item_bank or {})
    retrieved_domains = empirical_signal.get("domains", []) if empirical_signal else []
    if regex_direct_domains:
        direct_domain_names = unique_preserve(regex_direct_domains)
    else:
        direct_domain_names = unique_preserve(retrieved_domains)
    support_domains, option_info = synthesize_support_domains(
        full_lower, set(direct_domain_names), resp_type, options, context
    )
    semantic_support = []
    if semantic_frame.get("family") == "evidence_cue_usefulness":
        semantic_support.append(("epistemic_evaluation_support", {
            "analytical_competence": 0.22,
            "deliberation_reflection": 0.18,
            "social_visibility": -0.05,
        }))
        cue_type = semantic_frame.get("cue_type")
        cue_support_map = {
            "provenance_signal": ("provenance_signal_support", {
                "analytical_competence": 0.18,
                "deliberation_reflection": 0.12,
            }),
            "social_signal": ("social_signal_support", {
                "social_visibility": 0.16,
                "analytical_competence": -0.08,
            }),
            "surface_signal": ("surface_signal_support", {
                "self_presentation_image_awareness": 0.12,
                "aesthetic_sensitivity": 0.10,
                "analytical_competence": -0.05,
            }),
            "worldview_signal": ("worldview_signal_support", {
                "conventionality": 0.10,
                "analytical_competence": -0.08,
                "deliberation_reflection": 0.06,
            }),
            "format_signal": ("format_signal_support", {
                "analytical_competence": 0.12,
                "deliberation_reflection": 0.10,
                "openness_novelty_seeking": 0.06,
            }),
        }
        if cue_type in cue_support_map:
            semantic_support.append(cue_support_map[cue_type])
    elif semantic_frame.get("family") == "source_trust":
        semantic_support.append(("source_trust_support", {
            "analytical_competence": 0.20,
            "deliberation_reflection": 0.14,
            "social_visibility": -0.06,
        }))
    support_domains.extend(semantic_support)

    dim_accum = defaultdict(float)
    rule_scale = PATCH["semantic_rule_residual_weight"] if empirical_signal else 1.0
    direct_rule_seed = defaultdict(float)
    for _, domain_def in matched_domains:
        for key, w in domain_def["dims"].items():
            dim_accum[key] += rule_scale * w
            direct_rule_seed[key] += w
    for _, dims in support_domains:
        for key, w in dims.items():
            dim_accum[key] += w

    if empirical_signal:
        for key, w in empirical_signal["dims"].items():
            weight = PATCH["semantic_retrieval_weight"]
            if direct_rule_seed.get(key, 0.0) * w < 0:
                weight *= 0.35
            dim_accum[key] += weight * w

    for k in dim_accum:
        dim_accum[k] = max(-1.0, min(1.0, dim_accum[k]))

    relevant_dims = {k: v for k, v in dim_accum.items() if k in LATENT_DIMS}
    relevant_derived = {k: v for k, v in dim_accum.items() if k in DERIVED_SIGNALS}

    confidence = compute_interpretation_confidence(
        direct_domain_names, support_domains, relevant_dims, relevant_derived, option_info, context, empirical_signal
    )

    return {
        "question_text": question_text or "",
        "response_type": resp_type,
        "matched_domains": direct_domain_names + [name for name, _ in support_domains],
        "direct_domains": direct_domain_names,
        "support_domains": [name for name, _ in support_domains],
        "relevant_dimensions": relevant_dims,
        "relevant_derived": relevant_derived,
        "rule_hits": len(direct_domain_names) + len(support_domains),
        "option_semantic_coverage": round(option_info["coverage"], 3),
        "option_semantic_tags": option_info["tag_counts"],
        "empirical_signal_strength": round(empirical_signal["strength"], 3) if empirical_signal else 0.0,
        "empirical_response_center": round(empirical_signal.get("response_center", 0.0), 3) if empirical_signal else 0.0,
        "empirical_matches": empirical_signal["top_matches"] if empirical_signal else [],
        "empirical_match_refs": empirical_signal.get("match_refs", []) if empirical_signal else [],
        "empirical_families": empirical_signal["top_families"] if empirical_signal else [],
        "semantic_frame": semantic_frame,
        "confidence": confidence,
    }


# ============================================================================
# MODULE 7: PROTOTYPE PRIORS
# ============================================================================

# ============================================================================
# MODULE 8: SCORING ENGINE
# ============================================================================

def compute_signal(person_dims, person_derived, question_interp, option_sig=None):
    """Total behavioral signal for person × question × option."""
    score = 0.0
    signature_strength = question_interp.get("_signature_strength", {})
    for dim, w in question_interp["relevant_dimensions"].items():
        multiplier = 1.0 + PATCH["signature_dim_weight"] * min(1.5, signature_strength.get(dim, 0.0))
        score += person_dims.get(dim, 0) * w * multiplier
    for sig, w in question_interp["relevant_derived"].items():
        score += person_derived.get(sig, 0) * w
    if option_sig:
        opt_weight = PATCH["option_weight"]
        for key, w in option_sig.items():
            if key in person_dims:
                score += person_dims[key] * w * opt_weight
            elif key in person_derived:
                score += person_derived[key] * w * opt_weight
    return score


def compute_prior_shift(person_profile, question_interp, option_sig=None):
    """Prototype prior contribution — small additive shift from a weighted prototype mixture."""
    question_keys = (set(question_interp["relevant_dimensions"])
                     | set(question_interp["relevant_derived"])
                     | (set(option_sig) if option_sig else set()))

    active_priors = {}
    total_shift = 0.0
    proto_weights = person_profile.get("prototype_weights") or {
        person_profile.get("primary_type", "unknown"): person_profile.get("primary_weight", 1.0)
    }
    certainty = 0.4 + 0.6 * (1.0 - person_profile.get("ambiguity", 0.75))
    certainty *= 1.0 + PATCH["prototype_clarity_prior_weight"] * max(0.0, person_profile.get("prototype_clarity", 0.0))
    empirical_strength = float(question_interp.get("empirical_signal_strength", 0.0))
    attenuation = 1.0
    attenuation -= 0.55 * min(1.0, empirical_strength / 0.35)
    attenuation -= 0.10 * min(1.0, len(question_interp.get("direct_domains", [])) / 2)
    attenuation = max(0.25, attenuation)

    for ptype, pweight in proto_weights.items():
        priors = person_profile.get("prototype_prior_vectors", {}).get(ptype, {})
        if not priors:
            continue
        active = {k: v for k, v in priors.items() if k in question_keys and abs(v) >= 0.08}
        if active:
            active_priors[ptype] = active
            total_shift += sum(active.values()) * pweight

    total_shift *= PATCH["prior_strength"] * certainty * attenuation
    return total_shift, active_priors


def deterministic_noise(person_id, question_id, option_idx=0):
    """Stable cross-process noise via MD5 — not Python hash()."""
    h = hashlib.md5(f"{person_id}:{question_id}:{option_idx}".encode()).hexdigest()
    return (int(h[:8], 16) / 0xFFFFFFFF - 0.5) * PATCH["noise_amplitude"]


def select_person_dims(profile, question_interp):
    raw_dims = profile.get("dims", {})
    smoothed_dims = profile.get("scoring_dims", raw_dims)
    empirical_strength = float(question_interp.get("empirical_signal_strength", 0.0))
    direct_count = len(question_interp.get("direct_domains", []))
    confidence = float(question_interp.get("confidence", 0.0))

    raw_weight = 0.62
    raw_weight += PATCH["adaptive_raw_dim_bonus"] * min(1.0, empirical_strength / 0.35)
    raw_weight += 0.05 * min(1.0, direct_count / 2)
    raw_weight += 0.05 * max(0.0, min(1.0, (confidence - 0.35) / 0.35))
    raw_weight = max(0.55, min(0.94, raw_weight))

    return {
        dim: raw_weight * float(raw_dims.get(dim, 0.0)) + (1.0 - raw_weight) * float(smoothed_dims.get(dim, raw_dims.get(dim, 0.0)))
        for dim in LATENT_DIMS
    }, raw_weight


ROLE_MARKER_GROUPS = {
    "self": [r"\byou\b", r"\byour\b", r"\byourself\b", r"\bi\b", r"\bmy\b"],
    "father": [r"\bfather\b", r"\bdad\b", r"\bmale parent\b"],
    "mother": [r"\bmother\b", r"\bmom\b", r"\bfemale parent\b"],
    "family": [r"\bfamily\b", r"\bhousehold\b", r"\bhousehold members?\b"],
    "coworkers": [r"\bcoworkers?\b", r"\bpeople i work with\b"],
}


def extract_role_markers(text):
    text = normalize_free_text(text)
    roles = set()
    for role, patterns in ROLE_MARKER_GROUPS.items():
        if any(re.search(pattern, text) for pattern in patterns):
            roles.add(role)
    return roles


def roles_compatible(question_text, candidate_text):
    q_roles = extract_role_markers(question_text)
    c_roles = extract_role_markers(candidate_text)
    if not q_roles or not c_roles:
        return True
    if q_roles == c_roles:
        return True
    if "self" in q_roles and "self" in c_roles and len(q_roles - {"self"}) == 0 and len(c_roles - {"self"}) == 0:
        return True
    if (q_roles & {"father", "mother"}) and ("self" in c_roles and not (c_roles & {"father", "mother"})):
        return False
    if (c_roles & {"father", "mother"}) and ("self" in q_roles and not (q_roles & {"father", "mother"})):
        return False
    return bool(q_roles & c_roles)


def option_label_alignment_score(option_text, label_text):
    option_doc = build_semantic_document(option_text)
    label_doc = build_semantic_document(label_text)
    score = prototype_overlap_score(option_doc, label_doc)
    if normalize_free_text(option_text) == normalize_free_text(label_text):
        score += 0.35
    return score


def compute_direct_response_anchor(profile, question, question_interp, empirical_item_bank):
    if profile.get("profile_source") != "known_profile":
        return None
    item_lookup = empirical_item_bank.get("item_lookup", {})
    match_refs = question_interp.get("empirical_match_refs", []) or []
    if not item_lookup or not match_refs:
        return None

    pid = str(profile["person_id"])
    qtext = str(question.get("question_text", "") or "")
    context = str(question.get("context", "") or "")
    full_question_text = f"{context} {qtext}".strip()
    options = question.get("options", []) if isinstance(question.get("options"), list) else []
    rtype = question_interp["response_type"]["type"]

    option_bias = defaultdict(float)
    option_weight = 0.0
    center_sum = 0.0
    center_weight = 0.0
    debug = []

    for ref in match_refs[:5]:
        key = (ref["survey_file"], ref["column"])
        item = item_lookup.get(key)
        if not item:
            continue
        sim = float(ref.get("similarity", 0.0))
        if sim < 0.18:
            continue
        item_text = f"{item.get('prompt', '')} {item.get('text', '')}".strip()
        if not roles_compatible(full_question_text, item_text):
            continue
        response_values = item.get("response_values", {})
        response_labels = item.get("response_labels", {})
        if pid not in response_values:
            continue

        if rtype in {"ordinal_likert", "ordinal_scale", "numeric_bounded"}:
            sig = item.get("response_signature") or {}
            low = sig.get("low")
            high = sig.get("high")
            if low is None or high is None or high <= low:
                continue
            val = float(response_values[pid])
            normalized = ((val - low) / (high - low)) * 2.0 - 1.0
            weight = sim
            center_sum += weight * normalized
            center_weight += weight
            debug.append({"type": "numeric", "column": item["column"], "survey_file": item["survey_file"], "similarity": round(sim, 3)})
        elif rtype in {"categorical_nominal", "binary"} and options:
            label_text = str(response_labels.get(pid, "") or "").strip()
            if not label_text:
                continue
            scored = [(option_label_alignment_score(str(opt), label_text), str(opt)) for opt in options]
            best_score, best_option = max(scored, key=lambda x: x[0])
            if best_score < 0.22:
                continue
            weight = sim * best_score
            option_bias[best_option] += weight
            option_weight += weight
            debug.append({
                "type": "label",
                "column": item["column"],
                "survey_file": item["survey_file"],
                "similarity": round(sim, 3),
                "label": label_text[:80],
                "best_option": best_option,
                "alignment": round(best_score, 3),
            })

    if center_weight <= 0 and option_weight <= 0:
        return None

    return {
        "center_bias": center_sum / center_weight if center_weight > 0 else None,
        "option_bias": {k: v / max(option_weight, 1e-9) for k, v in option_bias.items()},
        "debug": debug[:4],
    }


def score_option_full(person_dims, person_derived, person_profile, question_interp,
                      opt, opt_idx, question_id, family_name=None):
    """Return (final_score, breakdown_dict) for one option."""
    opt_sig, opt_tags = score_option_signature(opt)
    base = compute_signal(person_dims, person_derived, question_interp, opt_sig)
    prior_shift, active_priors = compute_prior_shift(person_profile, question_interp, opt_sig)
    family_bonus = compute_family_bonus(person_dims, person_derived, person_profile, opt_tags, family_name)
    noise = deterministic_noise(person_profile["person_id"], question_id, opt_idx)
    total = base + prior_shift + family_bonus + noise
    return total, {
        "base_signal": round(base, 4),
        "prior_shift": round(prior_shift, 4),
        "family_bonus": round(family_bonus, 4),
        "family_name": family_name,
        "noise": round(noise, 4),
        "total": round(total, 4),
        "option_tags": opt_tags,
        "active_priors": active_priors,
    }


# ============================================================================
# MODULE 9: RESPONSE GENERATORS
# ============================================================================

def compute_ordinal_family_adjustment(person_dims, person_derived, person_profile, question_interp):
    """Broad family-aware adjustment for ordinal items to avoid generic midpoint collapse."""
    domains = set(question_interp.get("matched_domains", []))
    aux = person_profile.get("aux_traits", {})
    comps = person_profile.get("aux_composites", {})
    adjustment = 0.0
    spread_mult = 1.0

    if "phone_usage" in domains or "habit_impulse_support" in domains:
        adjustment += (
            0.30 * person_derived.get("impulsive_casualness", 0.0)
            + 0.10 * person_derived.get("social_visibility", 0.0)
            - 0.15 * person_dims.get("conscientiousness_discipline", 0.0)
        )
        spread_mult *= 1.20

    if "procrastination" in domains or "indirect_procrastination_support" in domains:
        adjustment += (
            0.30 * person_derived.get("impulsive_casualness", 0.0)
            - 0.28 * person_dims.get("conscientiousness_discipline", 0.0)
            - 0.06 * person_derived.get("conventionality", 0.0)
        )
        spread_mult *= 1.25

    if "procrastination" in domains and "routine_habits" in domains:
        adjustment += (
            0.10 * person_derived.get("impulsive_casualness", 0.0)
            - 0.10 * person_dims.get("conscientiousness_discipline", 0.0)
        )
        spread_mult *= 1.08

    if "spontaneity_invite" in domains or "novelty_spontaneity_support" in domains:
        adjustment += (
            0.20 * person_dims.get("openness_novelty_seeking", 0.0)
            + 0.15 * person_dims.get("risk_tolerance", 0.0)
        )
        spread_mult *= 1.10

    if "apology_guilt_repair" in domains or "ghosting_avoidance" in domains:
        adjustment += (
            0.26 * person_dims.get("agreeableness_prosociality", 0.0)
            + 0.22 * person_derived.get("self_consciousness", 0.0)
            + 0.14 * person_dims.get("neuroticism_emotional_volatility", 0.0)
            + 0.14 * aux.get("communal_values", 0.0)
            + 0.10 * aux.get("empathy", 0.0)
            + 0.10 * aux.get("social_desirability", 0.0)
            - 0.12 * person_derived.get("contrarian_style", 0.0)
        )
        spread_mult *= 1.12

    if "apology_guilt_repair" in domains and "ghosting_avoidance" in domains:
        adjustment += (
            0.10 * person_dims.get("deliberation_reflection", 0.0)
            + 0.08 * person_derived.get("cooperative_warmth", 0.0)
            + 0.08 * aux.get("need_for_closure", 0.0)
        )
        spread_mult *= 1.05

    if "message_self_monitoring" in domains or "self_monitoring_support" in domains:
        adjustment += (
            0.30 * comps.get("message_curation", 0.0)
            + 0.12 * person_derived.get("self_consciousness", 0.0)
            + 0.10 * aux.get("adaptive_self_presentation", 0.0)
            - 0.08 * person_dims.get("risk_tolerance", 0.0)
        )
        spread_mult *= 1.10

    if "social_sharing" in domains:
        adjustment += (
            0.20 * person_dims.get("extraversion_expressiveness", 0.0)
            + 0.15 * person_derived.get("playfulness", 0.0)
        )
        spread_mult *= 1.10

    if "taste_perception" in domains or "appearance_perception" in domains or "perception_support" in domains:
        adjustment += (
            0.15 * person_dims.get("self_presentation_image_awareness", 0.0)
            + 0.10 * person_derived.get("aesthetic_sensitivity", 0.0)
        )
        spread_mult *= 1.05

    if "energy_sociability_direct" in domains:
        adjustment += (
            0.42 * person_dims.get("extraversion_expressiveness", 0.0)
            + 0.18 * person_derived.get("confidence_assertiveness", 0.0)
        )
        spread_mult *= 1.12

    if "affective_empathy_direct" in domains:
        adjustment += (
            -0.26 * person_dims.get("agreeableness_prosociality", 0.0)
            - 0.18 * person_derived.get("cooperative_warmth", 0.0)
            - 0.34 * comps.get("empathic_resonance", 0.0)
            - 0.12 * aux.get("empathy", 0.0)
        )
        spread_mult *= 1.12

    if "emotion_perception_difficulty_direct" in domains:
        adjustment += (
            -0.30 * comps.get("emotion_attunement", 0.0)
            - 0.16 * aux.get("empathy", 0.0)
            - 0.14 * aux.get("social_perceptiveness", 0.0)
            - 0.10 * person_dims.get("agreeableness_prosociality", 0.0)
            - 0.08 * person_dims.get("openness_novelty_seeking", 0.0)
            - 0.12 * comps.get("impression_flexibility", 0.0)
            - 0.10 * person_derived.get("cooperative_warmth", 0.0)
        )
        spread_mult *= 1.10

    if "social_perception_direct" in domains:
        adjustment += (
            0.22 * aux.get("social_perceptiveness", 0.0)
            + 0.20 * comps.get("emotion_attunement", 0.0)
            + 0.14 * person_derived.get("cooperative_warmth", 0.0)
            + 0.12 * person_dims.get("self_presentation_image_awareness", 0.0)
        )
        spread_mult *= 1.08

    if "competition_direct" in domains:
        adjustment += (
            0.24 * aux.get("agentic_values", 0.0)
            + 0.18 * person_dims.get("extraversion_expressiveness", 0.0)
            + 0.16 * person_dims.get("uniqueness_nonconformity", 0.0)
            - 0.18 * aux.get("communal_values", 0.0)
        )
        spread_mult *= 1.08

    if "communal_concern_direct" in domains:
        adjustment += (
            0.24 * aux.get("communal_values", 0.0)
            + 0.18 * person_dims.get("agreeableness_prosociality", 0.0)
            + 0.18 * comps.get("communal_engagement", 0.0)
            + 0.10 * aux.get("social_perceptiveness", 0.0)
            + 0.08 * person_dims.get("extraversion_expressiveness", 0.0)
        )
        spread_mult *= 1.10

    if "disorganization_direct" in domains:
        adjustment += (
            -0.44 * person_dims.get("conscientiousness_discipline", 0.0)
            + 0.12 * person_derived.get("impulsive_casualness", 0.0)
        )
        spread_mult *= 1.12

    if "organization_efficiency_direct" in domains:
        adjustment += (
            0.42 * person_dims.get("conscientiousness_discipline", 0.0)
            - 0.12 * person_dims.get("neuroticism_emotional_volatility", 0.0)
            + 0.08 * person_derived.get("conventionality", 0.0)
        )
        spread_mult *= 1.10

    if "uncertainty_aversion_direct" in domains:
        adjustment += (
            0.24 * person_derived.get("conventionality", 0.0)
            + 0.18 * aux.get("prevention_focus", 0.0)
            + 0.16 * aux.get("need_for_closure", 0.0)
            - 0.18 * person_dims.get("openness_novelty_seeking", 0.0)
        )
        spread_mult *= 1.10

    if "opinion_closure_direct" in domains:
        adjustment += (
            0.28 * comps.get("opinion_certainty", 0.0)
            + 0.18 * aux.get("need_for_closure", 0.0)
            - 0.14 * aux.get("need_for_cognition", 0.0)
            - 0.16 * person_dims.get("openness_novelty_seeking", 0.0)
            - 0.12 * person_dims.get("uniqueness_nonconformity", 0.0)
            - 0.08 * person_dims.get("deliberation_reflection", 0.0)
        )
        spread_mult *= 1.08

    if "rules_structure_direct" in domains:
        adjustment += (
            0.22 * person_dims.get("conscientiousness_discipline", 0.0)
            + 0.20 * aux.get("prevention_focus", 0.0)
            + 0.18 * person_derived.get("conventionality", 0.0)
            + 0.12 * comps.get("conditional_control_preference", 0.0)
        )
        spread_mult *= 1.08

    if "novelty_direct_statement" in domains:
        adjustment += (
            0.34 * person_dims.get("openness_novelty_seeking", 0.0)
            + 0.16 * person_dims.get("uniqueness_nonconformity", 0.0)
            + 0.12 * aux.get("promotion_focus", 0.0)
        )
        spread_mult *= 1.08

    if "self_monitoring_difficulty_direct" in domains:
        adjustment += (
            -0.24 * person_dims.get("self_presentation_image_awareness", 0.0)
            - 0.28 * comps.get("impression_flexibility", 0.0)
            - 0.18 * aux.get("adaptive_self_presentation", 0.0)
            - 0.10 * aux.get("self_monitoring", 0.0)
            + 0.12 * aux.get("beck_anxiety", 0.0)
            + 0.10 * person_dims.get("neuroticism_emotional_volatility", 0.0)
        )
        spread_mult *= 1.10

    if "self_monitoring_adaptability_direct" in domains:
        adjustment += (
            0.22 * person_dims.get("self_presentation_image_awareness", 0.0)
            + 0.26 * comps.get("impression_flexibility", 0.0)
            + 0.16 * aux.get("adaptive_self_presentation", 0.0)
            + 0.10 * aux.get("self_monitoring", 0.0)
            - 0.10 * aux.get("beck_anxiety", 0.0)
            - 0.08 * person_dims.get("neuroticism_emotional_volatility", 0.0)
        )
        spread_mult *= 1.08

    evidence_adjustment, evidence_spread = compute_evidence_question_adjustment(
        person_dims, person_derived, person_profile, question_interp
    )
    adjustment += evidence_adjustment
    spread_mult *= evidence_spread

    return adjustment, spread_mult


def detect_yes_no_indices(options):
    yes_idx = None
    no_idx = None
    for i, opt in enumerate(options or []):
        text = str(opt).strip().lower()
        if yes_idx is None and (text.startswith("1 - yes") or text == "yes" or "would purchase the product" in text and "not" not in text):
            yes_idx = i
        if no_idx is None and (text.startswith("2 - no") or text == "no" or "would not purchase the product" in text):
            no_idx = i
    return yes_idx, no_idx


def is_agree_scale(options):
    if not isinstance(options, list) or len(options) < 4:
        return False
    joined = " ".join(str(o).lower() for o in options)
    return "strongly disagree" in joined and "strongly agree" in joined

def predict_binary(person_dims, person_derived, person_profile, question_interp, options, question_id):
    if not options or len(options) < 2:
        # Crash guard: binary needs exactly 2 options
        return str(options[0]) if options else "N/A", [], 0
    family_name = detect_option_family(options)
    scores_data = []
    for i, opt in enumerate(options):
        sc, bd = score_option_full(
            person_dims, person_derived, person_profile, question_interp,
            opt, i, question_id, family_name=family_name
        )
        anchor_bias = float((question_interp.get("_direct_anchor", {}) or {}).get("option_bias", {}).get(str(opt), 0.0) or 0.0)
        if anchor_bias:
            sc += PATCH["direct_response_anchor_weight"] * anchor_bias
            bd["direct_anchor_bias"] = round(PATCH["direct_response_anchor_weight"] * anchor_bias, 4)
        scores_data.append((sc, bd, opt))
    scores = [s for s, _, _ in scores_data]
    diff = scores[0] - scores[1]
    question_text = str(question_interp.get("question_text", "")).lower()
    if question_text.startswith("have you ever") and abs(diff) < 0.15:
        chosen = 0  # experiential self-report questions lean toward "yes" absent contrary signal
        decision_rule = "experiential_yes_bias"
    elif abs(diff) < 0.04 and question_interp["confidence"] < 0.25:
        chosen = 0  # mild acquiescence bias
        decision_rule = "low_confidence_acquiescence"
    else:
        chosen = int(np.argmax(scores))
        decision_rule = "argmax"
    scores_data[chosen][1]["decision_rule"] = decision_rule
    return str(options[chosen]), scores_data, chosen


def predict_ordinal(person_dims, person_derived, person_profile, question_interp, options, question_id):
    n = len(options)
    base = compute_signal(person_dims, person_derived, question_interp)
    prior_shift, active_priors = compute_prior_shift(person_profile, question_interp)
    family_adjustment, spread_mult = compute_ordinal_family_adjustment(
        person_dims, person_derived, person_profile, question_interp
    )
    intensity_centered = person_profile.get("profile_intensity_centered", 0.0)
    spread_mult *= 1.0 + PATCH["profile_intensity_spread_weight"] * max(-0.6, min(0.6, intensity_centered))
    noise = deterministic_noise(person_profile["person_id"], question_id, 0)
    total = base + prior_shift + family_adjustment + noise

    ambiguity = person_profile["ambiguity"]
    midpoint = (n + 1) / 2.0
    shrink = PATCH["ambiguity_shrink"] * ambiguity
    spread = PATCH["ordinal_spread"] * spread_mult
    empirical_center = float(question_interp.get("empirical_response_center", 0.0))
    if question_interp["response_type"]["type"] == "ordinal_scale":
        midpoint += empirical_center * PATCH["empirical_response_center_weight"] * (n - 1) / 2.0
    direct_anchor = (question_interp.get("_direct_anchor") or {}).get("center_bias")
    if direct_anchor is not None:
        midpoint += float(direct_anchor) * PATCH["direct_response_anchor_weight"] * (n - 1) / 2.0

    position = midpoint + total * (n - 1) / (4.0 / spread)
    position = position * (1 - shrink) + midpoint * shrink
    position = max(1, min(n, position))

    numeric_anchors = []
    all_numeric = True
    for opt in options:
        text = str(opt).strip()
        if not re.fullmatch(r"-?\d+(?:\.\d+)?", text):
            all_numeric = False
            break
        numeric_anchors.append(float(text))

    if all_numeric and len(numeric_anchors) == n:
        lower_idx = max(0, min(n - 1, int(math.floor(position)) - 1))
        upper_idx = max(0, min(n - 1, int(math.ceil(position)) - 1))
        if lower_idx == upper_idx:
            raw_numeric = numeric_anchors[lower_idx]
        else:
            frac = position - math.floor(position)
            raw_numeric = numeric_anchors[lower_idx] * (1.0 - frac) + numeric_anchors[upper_idx] * frac
        chosen_idx = min(range(n), key=lambda i: abs(numeric_anchors[i] - raw_numeric))
    else:
        raw_numeric = None
        chosen_idx = max(0, min(n - 1, int(round(position)) - 1))

    bd = {"base_signal": round(base, 4), "prior_shift": round(prior_shift, 4),
          "family_bonus": round(family_adjustment, 4), "family_name": "ordinal_behavior_family",
          "noise": round(noise, 4), "total": round(total, 4),
          "spread_multiplier": round(spread_mult, 3),
          "continuous_position": round(position, 3), "active_priors": active_priors,
          "direct_anchor_bias": round(float(direct_anchor) * PATCH["direct_response_anchor_weight"], 4) if direct_anchor is not None else None,
          "raw_numeric_anchor": round(raw_numeric, 3) if raw_numeric is not None else None,
          "option_tags": [], "decision_rule": "continuous_scale"}
    return str(options[chosen_idx]), [(total, bd, options[chosen_idx])], chosen_idx


def predict_categorical(person_dims, person_derived, person_profile, question_interp, options, question_id):
    if not options:
        # Crash guard: empty options should never happen but return gracefully
        return "N/A", [], 0
    if len(options) == 1:
        # Single option: nothing to choose
        return str(options[0]), [], 0
    family_name = detect_option_family(options)
    scores_data = []
    for i, opt in enumerate(options):
        sc, bd = score_option_full(
            person_dims, person_derived, person_profile, question_interp,
            opt, i, question_id, family_name=family_name
        )
        anchor_bias = float((question_interp.get("_direct_anchor", {}) or {}).get("option_bias", {}).get(str(opt), 0.0) or 0.0)
        if anchor_bias:
            sc += PATCH["direct_response_anchor_weight"] * anchor_bias
            bd["direct_anchor_bias"] = round(PATCH["direct_response_anchor_weight"] * anchor_bias, 4)
        scores_data.append((sc, bd, opt))
    chosen = int(np.argmax([s for s, _, _ in scores_data]))
    scores_data[chosen][1]["decision_rule"] = "argmax"
    return str(options[chosen]), scores_data, chosen


def predict_numeric(person_dims, person_derived, person_profile, question_interp, low, high, question_id):
    base = compute_signal(person_dims, person_derived, question_interp)
    prior_shift, active_priors = compute_prior_shift(person_profile, question_interp)
    evidence_adjustment, evidence_spread = compute_evidence_question_adjustment(
        person_dims, person_derived, person_profile, question_interp
    )
    noise = deterministic_noise(person_profile["person_id"], question_id, 0)
    total = base + prior_shift + evidence_adjustment + noise

    midpoint = (low + high) / 2.0
    ambiguity = person_profile["ambiguity"]
    shrink = PATCH["ambiguity_shrink"] * ambiguity
    spread = PATCH["numeric_spread"] * (1.0 + 0.20 * max(-0.6, min(0.6, person_profile.get("profile_intensity_centered", 0.0))))
    spread *= evidence_spread

    raw = midpoint + total * spread
    direct_anchor = (question_interp.get("_direct_anchor") or {}).get("center_bias")
    if direct_anchor is not None:
        raw += float(direct_anchor) * PATCH["direct_response_anchor_weight"] * (high - low) / 2.0
    raw = raw * (1 - shrink) + midpoint * shrink
    result = int(round(max(low, min(high, raw))))

    bd = {"base_signal": round(base, 4), "prior_shift": round(prior_shift, 4),
          "family_bonus": round(evidence_adjustment, 4),
          "family_name": "evidence_numeric_family" if question_interp.get("semantic_frame", {}).get("family") else None,
          "noise": round(noise, 4), "total": round(total, 4),
          "raw_continuous": round(raw, 2), "active_priors": active_priors,
          "spread_multiplier": round(evidence_spread, 3),
          "direct_anchor_bias": round(float(direct_anchor) * PATCH["direct_response_anchor_weight"], 4) if direct_anchor is not None else None,
          "option_tags": [], "decision_rule": "continuous_scale"}
    return str(result), [(total, bd, str(result))], 0


# ============================================================================
# MODULE 10: PREDICTION RUNNER + EXPLANATION BUILDER
# ============================================================================

def predict_one(profile, question, empirical_item_bank=None):
    qtext = question.get("question_text", "")
    context = question.get("context", "")
    options = question.get("options", [])
    qid = question.get("question_id", "?")

    interp = interpret_question(qtext, context, options, empirical_item_bank=empirical_item_bank)
    interp["_signature_strength"] = profile.get("signature_strength", {})
    dims, raw_dim_weight = select_person_dims(profile, interp)
    interp["_raw_dim_weight"] = round(raw_dim_weight, 3)
    interp["_direct_anchor"] = compute_direct_response_anchor(profile, question, interp, empirical_item_bank or {})
    derived = compute_derived(dims)
    rtype = interp["response_type"]["type"]

    if rtype == "binary":
        answer, scores_data, chosen_idx = predict_binary(dims, derived, profile, interp, options, qid)
    elif rtype in ("ordinal_likert", "ordinal_scale"):
        answer, scores_data, chosen_idx = predict_ordinal(dims, derived, profile, interp, options, qid)
    elif rtype == "numeric_bounded":
        lo = interp["response_type"]["low"]
        hi = interp["response_type"]["high"]
        answer, scores_data, chosen_idx = predict_numeric(dims, derived, profile, interp, lo, hi, qid)
    elif rtype == "categorical_nominal":
        answer, scores_data, chosen_idx = predict_categorical(dims, derived, profile, interp, options, qid)
    else:
        answer = str(options[0]) if isinstance(options, list) and options else "N/A"
        scores_data, chosen_idx = [], 0

    return answer, interp, scores_data, chosen_idx


def build_explanation(person_id, question_id, question_key, question_text, answer, interp, scores_data, chosen_idx, profile):
    """Build a human-readable explanation record."""
    # Top dimensions driving the question interpretation
    top_dims = sorted(interp["relevant_dimensions"].items(), key=lambda x: -abs(x[1]))[:3]
    top_derived = sorted(interp["relevant_derived"].items(), key=lambda x: -abs(x[1]))[:2]
    top_signals = [(k, v, "latent") for k, v in top_dims] + [(k, v, "derived") for k, v in top_derived]
    top_signals = sorted(top_signals, key=lambda x: -abs(x[1]))[:3]

    # Option scores
    option_scores = []
    for i, (sc, bd, opt) in enumerate(scores_data):
        option_scores.append({
            "option": str(opt),
            "total_score": round(sc, 4),
            "base_signal": bd.get("base_signal"),
            "prior_shift": bd.get("prior_shift"),
            "family_bonus": bd.get("family_bonus"),
            "family_name": bd.get("family_name"),
            "style_bonus": bd.get("style_bonus"),
            "spread_multiplier": bd.get("spread_multiplier"),
            "noise": bd.get("noise"),
            "tags": bd.get("option_tags", []),
            "chosen": (i == chosen_idx),
        })

    # Winning option breakdown
    winning_bd = scores_data[chosen_idx][1] if scores_data and chosen_idx < len(scores_data) else {}

    return {
        "person_id": person_id,
        "question_id": question_id,
        "question_key": question_key,
        "question_text": question_text[:80],
        "profile_source": profile.get("profile_source", "unknown"),
        "primary_type": profile["primary_type"],
        "dominant_prototype": profile.get("dominant_prototype"),
        "neighbor_ids": profile.get("neighbor_ids", [])[:3],
        "predicted_answer": answer,
        "response_type": interp["response_type"]["type"],
        "confidence": interp["confidence"],
        "matched_domains": interp["matched_domains"],
        "decision_rule": winning_bd.get("decision_rule", "argmax"),
        "top_signals": [{"key": k, "weight": round(v, 3), "kind": t} for k, v, t in top_signals],
        "prototype_prior_active": winning_bd.get("active_priors", {}),
        "raw_dim_weight": interp.get("_raw_dim_weight"),
        "empirical_matches": interp.get("empirical_matches", [])[:3],
        "direct_anchor_debug": (interp.get("_direct_anchor") or {}).get("debug", []),
        "option_scores": option_scores,
    }


def run_predictions(questions_file):
    print("=" * 70)
    print("BEHAVIORAL PREDICTION ENGINE  v3")
    print("=" * 70)

    training_assets = load_training_assets()
    print(f"\nLoaded training assets for {len(training_assets['known_profiles'])} known respondents")
    empirical_item_bank = training_assets.get("empirical_item_bank", {})

    with open(questions_file) as f:
        raw_questions = json.load(f)

    question_map = {}
    for q in raw_questions:
        qkey = question_signature_key(
            q.get("question_id"),
            q.get("question_text", ""),
            q.get("context", ""),
            q.get("options", []),
        )
        if qkey not in question_map:
            question_map[qkey] = q
    questions = list(question_map.values())
    print(f"Loaded {len(questions)} unique questions from {questions_file}")

    person_rows = defaultdict(list)
    for row in raw_questions:
        person_rows[str(row.get("person_id", "unknown_person"))].append(row)
    inferred_profiles = {
        pid: get_person_profile(pid, rows, training_assets)
        for pid, rows in person_rows.items()
    }
    known_count = sum(1 for p in inferred_profiles.values() if p["profile_source"] == "known_profile")
    unknown_count = len(inferred_profiles) - known_count
    print(f"Predicting for {len(raw_questions)} input rows across {len(inferred_profiles)} profiles")
    print(f"  known profiles: {known_count} | fallback unknown profiles: {unknown_count}")

    # --- Interpret all questions ---
    print("\nInterpreting questions...")
    interpretations = {}
    question_schemas = []
    for q in questions:
        qid = q["question_id"]
        qkey = question_signature_key(
            q.get("question_id"),
            q.get("question_text", ""),
            q.get("context", ""),
            q.get("options", []),
        )
        interp = interpret_question(
            q.get("question_text", ""),
            q.get("context", ""),
            q.get("options", []),
            empirical_item_bank=empirical_item_bank,
        )
        interpretations[qid] = interp

        # Option signatures for schema
        opt_sigs = []
        if isinstance(q.get("options"), list):
            for opt in q["options"]:
                sig, tags = score_option_signature(opt)
                opt_sigs.append({"option": str(opt), "semantic_tags": tags, "signature": sig})

        schema_entry = {
            "question_id": qid,
            "question_key": qkey,
            "question_text": q.get("question_text", ""),
            "context": q.get("context"),
            "response_type": interp["response_type"],
            "matched_domains": interp["matched_domains"],
            "relevant_dimensions": interp["relevant_dimensions"],
            "relevant_derived": interp["relevant_derived"],
            "confidence": interp["confidence"],
            "empirical_signal_strength": interp.get("empirical_signal_strength", 0.0),
            "empirical_matches": interp.get("empirical_matches", [])[:3],
            "option_signatures": opt_sigs,
            "calibration": {
                "ordinal_spread": PATCH["ordinal_spread"],
                "numeric_spread": PATCH["numeric_spread"],
                "ambiguity_shrink": PATCH["ambiguity_shrink"],
                "prior_strength": PATCH["prior_strength"],
                "option_weight": PATCH["option_weight"],
            },
        }
        question_schemas.append(schema_entry)

        dims_str = ", ".join(f"{k}={v:+.2f}" for k, v in sorted(interp["relevant_dimensions"].items(), key=lambda x: -abs(x[1]))[:3])
        print(f"  {qid}: type={interp['response_type']['type']}, domains={interp['matched_domains'][:3]}, conf={interp['confidence']:.2f}")
        if dims_str:
            print(f"       dims: {dims_str}")

    # --- Generate predictions ---
    print(f"\nGenerating predictions...")
    predictions = []
    explanations = []
    debug_rows = []

    for row in raw_questions:
        pid = str(row.get("person_id", "unknown_person"))
        profile = inferred_profiles[pid]
        qid = row["question_id"]
        qkey = question_signature_key(
            row.get("question_id"),
            row.get("question_text", ""),
            row.get("context", ""),
            row.get("options", []),
        )
        answer, interp, scores_data, chosen_idx = predict_one(profile, row, empirical_item_bank=empirical_item_bank)

        predictions.append({
            "person_id": pid,
            "question_id": qid,
            "context": row.get("context"),
            "question_text": row.get("question_text", ""),
            "options": row.get("options", []),
            "predicted_answer": answer,
        })

        explanations.append(build_explanation(
            pid, qid, qkey, row.get("question_text", ""), answer, interp, scores_data, chosen_idx, profile))

        debug_rows.append({
            "person_id": pid,
            "question_id": qid,
            "question_key": qkey,
            "primary_type": profile["primary_type"],
            "predicted_answer": answer,
            "confidence": interp["confidence"],
            "response_type": interp["response_type"]["type"],
        })

    print(f"  Generated {len(predictions)} predictions")

    # --- Write outputs ---
    print("\nWriting outputs...")

    pred_path = OUTPUT_DIR / "predictions.json"
    with open(pred_path, "w") as f:
        json.dump(predictions, f, indent=2)
    print(f"  predictions.json: {pred_path.stat().st_size:,} bytes")

    schema_path = OUTPUT_DIR / "question_schema.json"
    with open(schema_path, "w") as f:
        json.dump(question_schemas, f, indent=2)
    print(f"  question_schema.json: {schema_path.stat().st_size:,} bytes")

    expl_path = OUTPUT_DIR / "prediction_explanations.jsonl"
    with open(expl_path, "w") as f:
        for ex in explanations:
            f.write(json.dumps(ex) + "\n")
    print(f"  prediction_explanations.jsonl: {expl_path.stat().st_size:,} bytes")

    generate_diagnostics(predictions, debug_rows, question_schemas, questions)
    write_predictor_notes()

    print("\n" + "=" * 70)
    print("PREDICTION ENGINE v3 COMPLETE")
    print("=" * 70)
    return predictions


# ============================================================================
# MODULE 11: DIAGNOSTICS
# ============================================================================

def generate_diagnostics(predictions, debug_rows, question_schemas, questions):
    diag_path = OUTPUT_DIR / "prediction_diagnostics.md"
    debug_df = pd.DataFrame(debug_rows)
    schema_map = {s["question_id"]: s for s in question_schemas}
    n_people = debug_df["person_id"].nunique() if not debug_df.empty else 0

    with open(diag_path, "w") as f:
        f.write("# Prediction Diagnostics\n\n")
        f.write(f"**Total predictions**: {len(predictions)}  \n")
        f.write(f"**Unique persons**: {n_people}  \n")
        f.write(f"**Unique questions**: {debug_df['question_id'].nunique()}  \n\n")

        f.write("## Answer Distributions by Prototype Type\n\n")
        for qid in sorted(debug_df["question_id"].unique()):
            q_data = debug_df[debug_df["question_id"] == qid]
            s = schema_map.get(qid, {})
            q_text = s.get("question_text", "?")[:80]
            resp_type = s.get("response_type", {}).get("type", "?")
            domains = s.get("matched_domains", [])

            f.write(f"### `{qid}` — {q_text}\n\n")
            f.write(f"Response type: `{resp_type}` | Domains: {domains[:4]} | Confidence: {s.get('confidence', '?')}\n\n")
            f.write("| Type | Answer Distribution |\n|---|---|\n")

            for ptype in sorted(q_data["primary_type"].unique()):
                subset = q_data[q_data["primary_type"] == ptype]["predicted_answer"]
                counts = subset.value_counts()
                total = len(subset)
                dist = ", ".join(f"{a}: {c} ({c/total:.0%})" for a, c in counts.head(5).items())
                f.write(f"| `{ptype}` | {dist} |\n")

            overall = q_data["predicted_answer"].value_counts()
            total = len(q_data)
            f.write(f"| **All** | {', '.join(f'{a}: {c} ({c/total:.0%})' for a, c in overall.head(6).items())} |\n\n")

            top_pct = overall.iloc[0] / total if len(overall) > 0 else 0
            if n_people >= 5 and top_pct > 0.80:
                f.write(f"> ⚠️ **Warning**: {top_pct:.0%} top-answer concentration. Consider tuning PATCH['ordinal_spread'].\n\n")

        f.write("## Prototype Differentiation\n\n")
        if n_people < 2:
            f.write("Not applicable for single-person batches.\n")
        else:
            for qid in sorted(debug_df["question_id"].unique()):
                q_data = debug_df[debug_df["question_id"] == qid]
                modes = q_data.groupby("primary_type")["predicted_answer"].agg(
                    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "?")
                n_distinct = modes.nunique()
                status = "✅" if n_distinct >= 2 else "⚠️ low"
                f.write(f"- `{qid}`: {n_distinct}/{len(modes)} distinct modal answers {status}\n")

        f.write("\n## Format Validity\n\n")
        for qid in sorted(debug_df["question_id"].unique()):
            q_data = debug_df[debug_df["question_id"] == qid]
            s = schema_map.get(qid, {})
            rtype = s.get("response_type", {}).get("type", "?")
            valid = True
            if rtype == "numeric_bounded":
                lo = s["response_type"].get("low", 0)
                hi = s["response_type"].get("high", 100)
                for ans in q_data["predicted_answer"]:
                    try:
                        v = int(ans)
                        if v < lo or v > hi:
                            valid = False
                    except Exception:
                        valid = False
            f.write(f"- `{qid}` ({rtype}): {'✅' if valid else '⚠️ invalid'}\n")

        f.write("\n## Numeric Answer Spread\n\n")
        for qid in sorted(debug_df["question_id"].unique()):
            s = schema_map.get(qid, {})
            if s.get("response_type", {}).get("type") == "numeric_bounded":
                answers = pd.to_numeric(
                    debug_df[debug_df["question_id"] == qid]["predicted_answer"],
                    errors="coerce",
                ).dropna()
                if len(answers) == 0:
                    continue
                f.write(f"- `{qid}`: mean={answers.mean():.1f}, std={answers.std():.1f}, "
                        f"min={answers.min():.0f}, max={answers.max():.0f}\n")

        # ---- Patch Priority Section ----
        f.write("\n## Questions to Patch First\n\n")
        f.write("Ranked by severity: (1) no matched domains, (2) confidence < 0.3, "
                "(3) low prototype differentiation.\n\n")

        patch_items = []

        # Tier 1: no matched domains
        for s in question_schemas:
            if not s.get("matched_domains"):
                patch_items.append(("🔴 no matched domains", s["question_id"],
                                    s["question_text"][:60], s["confidence"]))

        # Tier 2: low confidence (but has some domains)
        for s in question_schemas:
            if s.get("matched_domains") and s.get("confidence", 1.0) < 0.30:
                patch_items.append(("🟡 low confidence", s["question_id"],
                                    s["question_text"][:60], s["confidence"]))

        # Tier 3: low differentiation (and not already flagged)
        if n_people >= 2:
            already_flagged = {p[1] for p in patch_items}
            for qid in sorted(debug_df["question_id"].unique()):
                if qid in already_flagged:
                    continue
                q_data = debug_df[debug_df["question_id"] == qid]
                modes = q_data.groupby("primary_type")["predicted_answer"].agg(
                    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "?")
                if modes.nunique() < 2:
                    s = schema_map.get(qid, {})
                    patch_items.append(("🟠 low differentiation", qid,
                                        s.get("question_text", "?")[:60], s.get("confidence", "?")))

        if patch_items:
            f.write("| Priority | Question ID | Text | Confidence |\n|---|---|---|---|\n")
            for tier, qid, text, conf in patch_items:
                f.write(f"| {tier} | `{qid}` | {text} | {conf} |\n")
            f.write("\n**How to fix**: Add keywords to `DOMAIN_DEFINITIONS` in `src/predictor.py`. "
                    "Check `question_schema.json` for the question's `matched_domains` field.\n")
        else:
            f.write("✅ No questions require immediate patching.\n")

    print(f"  prediction_diagnostics.md: {diag_path.stat().st_size:,} bytes")


# ============================================================================
# MODULE 12: PREDICTOR NOTES
# ============================================================================

def write_predictor_notes():
    notes_path = OUTPUT_DIR / "predictor_notes.md"
    with open(notes_path, "w") as f:
        f.write("""# Predictor Architecture & Patch Guide

## Architecture

```
Question JSON
    → Question Interpreter
        → Behavioral Domain Detection (DOMAIN_DEFINITIONS)
        → Response Type Detection (detect_response_type)
    → Option Semantic Scoring (OPTION_SEMANTIC_RULES)
    → Person Profile Resolver
        → known `person_id` → learned latent profile + prototype mixture + neighbor smoothing
        → unknown `person_id` → population baseline + optional sparse metadata nudges
    → Scoring Engine
        = base_signal (question dims × person dims)
        + option_signal (option sigs × person dims × PATCH.option_weight)
        + prior_shift (prototype prior × PATCH.prior_strength)
        + noise (MD5 deterministic jitter × PATCH.noise_amplitude)
    → Response Generator (binary / ordinal / categorical / numeric)
    → Calibration (ambiguity shrink, spread)
    → Output
```

## Patch Points — Edit These Under Time Pressure

### 1. PATCH constants (top of predictor.py)
| Key | Effect | Default |
|---|---|---|
| `ordinal_spread` | How extreme ordinal answers get | 2.0 |
| `numeric_spread` | How many 0-100 points a 1-SD person moves | 15 |
| `ambiguity_shrink` | Pull toward midpoint for uncertain profiles | 0.08 |
| `prior_strength` | How much prototype type biases the score | 0.20 |
| `option_weight` | Option-level vs question-level signal ratio | 0.5 |
| `noise_amplitude` | Per-person jitter for between-person variation | 0.30 |

### 2. DOMAIN_DEFINITIONS (Module 3)
Add new behavioral domains here. Each domain maps a regex → dimension weights.
Format: `{"keywords": r"regex", "dims": {"dim_or_signal": weight}}`

### 3. OPTION_SEMANTIC_RULES (Module 6)
Add or edit option semantic archetypes here. Each rule is:
`("tag_name", r"regex", {"dim_or_signal": weight})`

### 4. PROTOTYPE_PRIORS (Module 7)
Adjust the prior strength per prototype type. Valid keys are latent dims or derived signal names.

## Outputs

| File | Description |
|---|---|
| `predictions.json` | All predicted answers |
| `question_schema.json` | Per-question interpretation artifact |
| `prediction_explanations.jsonl` | Human-readable scoring trace per prediction |
| `prediction_diagnostics.md` | Distributional checks |
| `predictor_notes.md` | This file |

## Usage

```bash
python3 src/predictor.py path/to/test_questions.json
```

If the input rows include a known dataset `person_id`, the predictor uses that learned profile directly.

If the input rows include extra person metadata fields beyond:
`person_id`, `question_id`, `context`, `question_text`, `options`, `predicted_answer`
the predictor will use those fields as sparse profile hints for unknown IDs.

## When Real Test Questions Arrive

1. Run predictor on the test file — check `question_schema.json` immediately
2. For any question with `confidence < 0.3`, add domain keywords to `DOMAIN_DEFINITIONS`
3. For any categorical question with poor option spread, add rules to `OPTION_SEMANTIC_RULES`
4. If answers are too concentrated at midpoint, increase `PATCH["ordinal_spread"]`
5. Re-run — outputs overwrite in-place
""")
    print(f"  predictor_notes.md: {notes_path.stat().st_size:,} bytes")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 src/predictor.py <questions_file.json>")
        print("No default file — provide an explicit path.")
        sys.exit(1)

    qfile = Path(sys.argv[1])
    if not qfile.exists():
        print(f"Error: {qfile} not found")
        sys.exit(1)

    run_predictions(qfile)
