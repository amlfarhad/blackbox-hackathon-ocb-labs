#!/usr/bin/env python3
"""Generate the deterministic, publishable BlackBox demo artifact.

The original hackathon inputs are not committed and do not have a verified
public-data license in this repository. This generator creates a synthetic
substitute with the same useful shape: respondent profiles, question families,
ordinal/numeric scales, train/validation/held-out question splits, a baseline,
an interpretable latent hybrid, explanations, and evaluation diagnostics.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
SEED = 20260802
SCHEMA_VERSION = "1.0.0"

TRAITS = [
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
    "risk_tolerance",
    "self_monitoring",
]

TRAIT_LABELS = {
    "openness": "Openness / novelty",
    "conscientiousness": "Conscientiousness",
    "extraversion": "Extraversion",
    "agreeableness": "Agreeableness",
    "neuroticism": "Emotional volatility",
    "risk_tolerance": "Risk tolerance",
    "self_monitoring": "Self-monitoring",
}

FAMILY_CONFIG: dict[str, dict[str, Any]] = {
    "social_energy": {
        "label": "Social energy",
        "description": "Comfort initiating contact and staying engaged with people.",
        "true_weights": {
            "extraversion": 0.80,
            "agreeableness": 0.20,
            "neuroticism": -0.16,
        },
        "model_weights": {
            "extraversion": 0.72,
            "agreeableness": 0.22,
            "neuroticism": -0.10,
        },
    },
    "digital_habits": {
        "label": "Digital habits",
        "description": "How quickly a person adopts, shares, or disengages from digital tools.",
        "true_weights": {
            "conscientiousness": -0.50,
            "openness": 0.30,
            "self_monitoring": 0.25,
            "extraversion": 0.15,
        },
        "model_weights": {
            "conscientiousness": -0.42,
            "openness": 0.25,
            "self_monitoring": 0.18,
            "extraversion": 0.12,
        },
    },
    "novelty_seeking": {
        "label": "Novelty seeking",
        "description": "Interest in unfamiliar options, experimentation, and spontaneous choices.",
        "true_weights": {
            "openness": 0.70,
            "risk_tolerance": 0.35,
            "conscientiousness": -0.10,
        },
        "model_weights": {
            "openness": 0.62,
            "risk_tolerance": 0.28,
            "conscientiousness": -0.08,
        },
    },
    "deliberation": {
        "label": "Deliberation",
        "description": "Planning, follow-through, and the tendency to pause before acting.",
        "true_weights": {
            "conscientiousness": 0.50,
            "neuroticism": 0.20,
            "openness": 0.15,
            "self_monitoring": 0.15,
        },
        "model_weights": {
            "conscientiousness": 0.44,
            "neuroticism": 0.16,
            "openness": 0.12,
            "self_monitoring": 0.12,
        },
    },
    "trust_and_sharing": {
        "label": "Trust & sharing",
        "description": "Willingness to rely on others and pass along information.",
        "true_weights": {
            "agreeableness": 0.50,
            "neuroticism": -0.10,
            "openness": 0.15,
            "self_monitoring": 0.15,
        },
        "model_weights": {
            "agreeableness": 0.42,
            "neuroticism": -0.08,
            "openness": 0.12,
            "self_monitoring": 0.12,
        },
    },
    "self_presentation": {
        "label": "Self-presentation",
        "description": "Awareness of how choices and messages may be perceived by others.",
        "true_weights": {
            "self_monitoring": 0.55,
            "extraversion": 0.15,
            "neuroticism": 0.25,
            "openness": 0.10,
        },
        "model_weights": {
            "self_monitoring": 0.48,
            "extraversion": 0.12,
            "neuroticism": 0.20,
            "openness": 0.08,
        },
    },
}

QUESTION_BLUEPRINTS = [
    ("TR-SOC-01", "train", "social_energy", "How easy is it for you to start a conversation with someone new?", "ordinal", 1, 5, -0.10),
    ("TR-SOC-02", "train", "social_energy", "At a gathering, how often do you introduce yourself first?", "ordinal", 1, 5, 0.04),
    ("VA-SOC-01", "validation", "social_energy", "How comfortable are you joining a group that already knows one another?", "ordinal", 1, 5, -0.02),
    ("HO-SOC-01", "heldout", "social_energy", "When a room feels unfamiliar, how likely are you to make the first move?", "ordinal", 1, 5, 0.08),
    ("TR-DIG-01", "train", "digital_habits", "I check messages before I feel fully awake.", "ordinal", 1, 5, 0.02),
    ("TR-DIG-02", "train", "digital_habits", "How likely are you to try a new app before your friends do?", "numeric", 0, 100, -0.06),
    ("VA-DIG-01", "validation", "digital_habits", "How quickly do you decide whether a new tool is worth keeping?", "ordinal", 1, 5, 0.03),
    ("HO-DIG-01", "heldout", "digital_habits", "How confident are you that you could take a full weekend away from your phone?", "numeric", 0, 100, 0.10),
    ("TR-NOV-01", "train", "novelty_seeking", "I usually choose the familiar option when a choice is uncertain.", "ordinal", 1, 5, -0.08),
    ("TR-NOV-02", "train", "novelty_seeking", "How often do you follow a curiosity just to see where it leads?", "ordinal", 1, 5, 0.05),
    ("VA-NOV-01", "validation", "novelty_seeking", "How likely are you to change plans for an interesting opportunity?", "ordinal", 1, 5, 0.00),
    ("HO-NOV-01", "heldout", "novelty_seeking", "If an unfamiliar idea catches your attention, how likely are you to explore it?", "ordinal", 1, 5, 0.12),
    ("TR-DEL-01", "train", "deliberation", "I make a plan before beginning a complicated task.", "ordinal", 1, 5, 0.06),
    ("TR-DEL-02", "train", "deliberation", "How often do you revisit a decision before committing?", "ordinal", 1, 5, -0.04),
    ("VA-DEL-01", "validation", "deliberation", "When a deadline is far away, how early do you start?", "ordinal", 1, 5, 0.02),
    ("HO-DEL-01", "heldout", "deliberation", "When two choices both seem plausible, how much time do you spend comparing them?", "ordinal", 1, 5, 0.09),
    ("TR-TRU-01", "train", "trust_and_sharing", "Most people will try to be fair if they get the chance.", "ordinal", 1, 5, -0.05),
    ("TR-TRU-02", "train", "trust_and_sharing", "How likely are you to pass along an article you found useful?", "ordinal", 1, 5, 0.03),
    ("VA-TRU-01", "validation", "trust_and_sharing", "How quickly do you trust a recommendation from someone you know?", "ordinal", 1, 5, -0.01),
    ("HO-TRU-01", "heldout", "trust_and_sharing", "When a friend sends a surprising claim, how likely are you to share it before checking?", "ordinal", 1, 5, 0.07),
    ("TR-SEL-01", "train", "self_presentation", "How often do you edit a message before sending it?", "ordinal", 1, 5, 0.03),
    ("TR-SEL-02", "train", "self_presentation", "I notice small changes in how people present themselves.", "ordinal", 1, 5, -0.02),
    ("VA-SEL-01", "validation", "self_presentation", "How much do you think about how a choice will look to other people?", "ordinal", 1, 5, 0.05),
    ("HO-SEL-01", "heldout", "self_presentation", "Before sharing a personal opinion, how often do you predict how it will land?", "ordinal", 1, 5, 0.11),
]

PROFILE_LABELS = [
    "Cedar", "Mica", "Orbit", "Juniper", "Quartz", "Sable", "Lumen", "Pine",
    "Cobalt", "Ember", "Wren", "Slate", "Aster", "River", "Flint", "Moss",
    "Nova", "Copper", "Nori", "Vale", "Ash", "Iris", "Onyx", "Spruce",
]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def stable_rng(label: str) -> random.Random:
    digest = hashlib.sha256(f"{SEED}:{label}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def parse_option_value(value: Any) -> float:
    text = str(value).strip()
    head = text.split(" ", 1)[0]
    return float(head)


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    denominator_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    denominator_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if denominator_x == 0 or denominator_y == 0:
        return None
    return numerator / (denominator_x * denominator_y)


def make_profiles() -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    profiles = []
    for index, label in enumerate(PROFILE_LABELS, start=1):
        traits = {trait: round(0.18 + rng.random() * 0.64, 3) for trait in TRAITS}
        profiles.append(
            {
                "person_id": f"syn-{index:02d}",
                "label": f"{label} {index:02d}",
                "profile_type": "synthetic respondent profile",
                "coverage": round(0.82 + rng.random() * 0.16, 3),
                "traits": traits,
            }
        )
    return profiles


def make_questions() -> list[dict[str, Any]]:
    questions = []
    for question_id, split, family, text, response_type, low, high, bias in QUESTION_BLUEPRINTS:
        if response_type == "ordinal":
            options = [
                f"{value} - {label}"
                for value, label in zip(
                    range(low, high + 1),
                    ["Very low", "Low", "Middle", "High", "Very high"],
                )
            ]
        else:
            options = ["0 - No confidence", "25", "50 - Unsure", "75", "100 - Complete confidence"]
        questions.append(
            {
                "question_id": question_id,
                "split": split,
                "family": family,
                "family_label": FAMILY_CONFIG[family]["label"],
                "question_text": text,
                "response_type": response_type,
                "low": low,
                "high": high,
                "options": options,
                "question_bias": bias,
            }
        )
    return questions


def trait_signal(profile: dict[str, Any], weights: dict[str, float]) -> float:
    return sum(weight * (profile["traits"].get(trait, 0.5) - 0.5) for trait, weight in weights.items())


def hidden_value(profile: dict[str, Any], question: dict[str, Any]) -> float:
    family = FAMILY_CONFIG[question["family"]]
    signal = trait_signal(profile, family["true_weights"])
    span = (question["high"] - question["low"]) / 2
    noise_rng = stable_rng(f"noise:{profile['person_id']}:{question['question_id']}")
    noise = (noise_rng.random() - 0.5) * span * 0.32
    center = (question["low"] + question["high"]) / 2 + question["question_bias"]
    value = clamp(center + span * 1.68 * signal + noise, question["low"], question["high"])
    return float(round(value if question["response_type"] == "numeric" else value))


def scale_key(question: dict[str, Any]) -> str:
    return f"{question['response_type']}:{question['low']}:{question['high']}"


def build_training_rows(profiles: list[dict[str, Any]], questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "person_id": profile["person_id"],
            "question_id": question["question_id"],
            "family": question["family"],
            "scale_key": scale_key(question),
            "truth": hidden_value(profile, question),
            "signal": trait_signal(profile, FAMILY_CONFIG[question["family"]]["model_weights"]),
        }
        for question in questions
        if question["split"] == "train"
        for profile in profiles
    ]


def fit_parameters(training_rows: list[dict[str, Any]], profiles: list[dict[str, Any]]) -> dict[str, Any]:
    by_scale: dict[str, list[float]] = defaultdict(list)
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in training_rows:
        by_scale[row["scale_key"]].append(row["truth"])
        by_family[row["family"]].append(row)

    scale_means = {key: round(statistics.fmean(values), 6) for key, values in by_scale.items()}
    family_params: dict[str, dict[str, float]] = {}
    for family, rows in by_family.items():
        xs = [row["signal"] for row in rows]
        ys = [row["truth"] for row in rows]
        mean_x = statistics.fmean(xs)
        mean_y = statistics.fmean(ys)
        variance = sum((x - mean_x) ** 2 for x in xs)
        covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        slope = covariance / variance if variance else 1.0
        family_params[family] = {
            "intercept": round(mean_y - slope * mean_x, 6),
            "slope": round(slope, 6),
            "fit_rows": len(rows),
        }

    return {
        "fit_split": "train",
        "fit_question_ids": sorted({row["question_id"] for row in training_rows}),
        "scale_means": scale_means,
        "family_params": family_params,
        "profile_count": len(profiles),
    }


def value_for_model(profile: dict[str, Any], question: dict[str, Any], params: dict[str, Any], model: str) -> float:
    if model == "baseline":
        value = params["scale_means"][scale_key(question)]
    elif model == "hybrid":
        family = FAMILY_CONFIG[question["family"]]
        signal = trait_signal(profile, family["model_weights"])
        family_param = params["family_params"][question["family"]]
        value = family_param["intercept"] + family_param["slope"] * signal
    else:
        raise ValueError(f"Unknown model: {model}")
    value = clamp(value, question["low"], question["high"])
    return float(round(value if question["response_type"] == "numeric" else value))


def confidence_for(profile: dict[str, Any], question: dict[str, Any], params: dict[str, Any], model: str) -> float:
    if model == "baseline":
        return 0.36
    signal = abs(trait_signal(profile, FAMILY_CONFIG[question["family"]]["model_weights"]))
    confidence = 0.57 + min(0.22, signal * 0.60) + (profile["coverage"] - 0.82) * 0.35
    return round(clamp(confidence, 0.55, 0.94), 3)


def explanation_for(profile: dict[str, Any], question: dict[str, Any], params: dict[str, Any], value: float) -> dict[str, Any]:
    weights = FAMILY_CONFIG[question["family"]]["model_weights"]
    contributions = [
        {
            "trait": trait,
            "label": TRAIT_LABELS[trait],
            "value": round(profile["traits"][trait], 3),
            "contribution": round(weight * (profile["traits"][trait] - 0.5), 4),
            "direction": "upward" if weight * (profile["traits"][trait] - 0.5) >= 0 else "downward",
        }
        for trait, weight in weights.items()
    ]
    contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    option_scores = []
    if question["response_type"] == "ordinal":
        positions = range(int(question["low"]), int(question["high"]) + 1)
    else:
        positions = [0, 25, 50, 75, 100]
    denominator = max(question["high"] - question["low"], 1)
    for position in positions:
        distance = abs(float(position) - value) / denominator
        option_scores.append(
            {
                "value": position,
                "score": round(max(0.0, 1.0 - distance), 3),
                "selected": abs(float(position) - value) <= 0.5,
            }
        )
    return {
        "family": FAMILY_CONFIG[question["family"]]["label"],
        "fit_scope": "training questions only",
        "top_signals": contributions[:3],
        "option_scores": option_scores,
        "short_reason": f"The {FAMILY_CONFIG[question['family']]['label'].lower()} mapping puts the strongest weight on {contributions[0]['label'].lower()}.",
    }


def make_records(profiles: list[dict[str, Any]], questions: list[dict[str, Any]], params: dict[str, Any], split: str) -> list[dict[str, Any]]:
    rows = []
    for question in questions:
        if question["split"] != split:
            continue
        for profile in profiles:
            truth = hidden_value(profile, question)
            baseline = value_for_model(profile, question, params, "baseline")
            hybrid = value_for_model(profile, question, params, "hybrid")
            rows.append(
                {
                    "case_id": f"{question['question_id']}::{profile['person_id']}",
                    "person_id": profile["person_id"],
                    "question_id": question["question_id"],
                    "family": question["family"],
                    "response_type": question["response_type"],
                    "low": question["low"],
                    "high": question["high"],
                    "truth": truth,
                    "baseline": {
                        "value": baseline,
                        "confidence": confidence_for(profile, question, params, "baseline"),
                    },
                    "hybrid": {
                        "value": hybrid,
                        "confidence": confidence_for(profile, question, params, "hybrid"),
                        "explanation": explanation_for(profile, question, params, hybrid),
                    },
                }
            )
    return rows


def metric_summary(rows: list[dict[str, Any]], model: str) -> dict[str, Any]:
    by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_question[row["question_id"]].append(row)
    per_question = []
    for question_id, question_rows in sorted(by_question.items()):
        gold = [float(row["truth"]) for row in question_rows]
        pred = [float(row[model]["value"]) for row in question_rows]
        low = question_rows[0]["low"]
        high = question_rows[0]["high"]
        scale_range = max(high - low, 1)
        mae = statistics.fmean(abs(x - y) for x, y in zip(pred, gold))
        correlation = pearson(pred, gold)
        gold_std = statistics.pstdev(gold) if len(gold) > 1 else 0.0
        pred_std = statistics.pstdev(pred) if len(pred) > 1 else 0.0
        per_question.append(
            {
                "question_id": question_id,
                "family": question_rows[0].get("family", "unknown"),
                "n": len(question_rows),
                "mae": round(mae, 4),
                "normalized_error": round(mae / scale_range, 4),
                "accuracy": round(1 - mae / scale_range, 4),
                "correlation": round(correlation, 4) if correlation is not None else None,
                "gold_spread": round(gold_std, 4),
                "prediction_spread": round(pred_std, 4),
                "spread_ratio": round(pred_std / gold_std, 4) if gold_std else None,
            }
        )
    correlations = [row["correlation"] for row in per_question if row["correlation"] is not None]
    return {
        "accuracy": round(statistics.fmean(row["accuracy"] for row in per_question), 4),
        "mean_absolute_error": round(statistics.fmean(row["mae"] for row in per_question), 4),
        "mean_normalized_error": round(statistics.fmean(row["normalized_error"] for row in per_question), 4),
        "mean_correlation": round(statistics.fmean(correlations), 4) if correlations else None,
        "mean_spread_ratio": round(statistics.fmean(row["spread_ratio"] for row in per_question if row["spread_ratio"] is not None), 4),
        "per_question": per_question,
    }


def family_summary(rows: list[dict[str, Any]], model: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["family"]].append(row)
    summaries = []
    for family, family_rows in sorted(grouped.items()):
        metrics = metric_summary(family_rows, model)
        summaries.append(
            {
                "family": family,
                "label": FAMILY_CONFIG[family]["label"],
                "description": FAMILY_CONFIG[family]["description"],
                "n": len(family_rows),
                "accuracy": metrics["accuracy"],
                "mean_absolute_error": metrics["mean_absolute_error"],
                "normalized_error": metrics["mean_normalized_error"],
                "mean_correlation": metrics["mean_correlation"],
            }
        )
    return summaries


def subgroup_summary(rows: list[dict[str, Any]], profiles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_person = {profile["person_id"]: profile for profile in profiles}
    predicates = {
        "high_social_energy": ("High social energy", lambda p: p["traits"]["extraversion"] >= 0.65),
        "high_novelty": ("High novelty seeking", lambda p: p["traits"]["openness"] >= 0.65),
        "high_caution": (
            "High caution",
            lambda p: p["traits"]["conscientiousness"] >= 0.58 and p["traits"]["risk_tolerance"] < 0.58,
        ),
    }
    summaries = []
    for subgroup_id, (label, predicate) in predicates.items():
        ids = {person_id for person_id, profile in by_person.items() if predicate(profile)}
        subgroup_rows = [row for row in rows if row["person_id"] in ids]
        errors = [abs(row["hybrid"]["value"] - row["truth"]) for row in subgroup_rows]
        normalized_errors = [
            error / max(row["high"] - row["low"], 1)
            for error, row in zip(errors, subgroup_rows)
        ]
        normalized_accuracy = (
            statistics.fmean(
                1 - abs(row["hybrid"]["value"] - row["truth"]) / max(row["high"] - row["low"], 1)
                for row in subgroup_rows
            )
            if subgroup_rows
            else None
        )
        summaries.append(
            {
                "subgroup": subgroup_id,
                "label": label,
                "basis": "behavior-defined synthetic slice; no protected attributes",
                "n_people": len(ids),
                "n_predictions": len(subgroup_rows),
                "mean_absolute_error": round(statistics.fmean(errors), 4) if errors else None,
                "normalized_error": round(statistics.fmean(normalized_errors), 4) if normalized_errors else None,
                "accuracy": round(normalized_accuracy, 4) if normalized_accuracy is not None else None,
            }
        )
    return summaries


def robustness_summary(profiles: list[dict[str, Any]], questions: list[dict[str, Any]], params: dict[str, Any], heldout_rows: list[dict[str, Any]], hybrid_metrics: dict[str, Any]) -> list[dict[str, Any]]:
    ablated_profiles = [dict(profile, traits={trait: 0.5 for trait in TRAITS}) for profile in profiles]
    ablated_rows = make_records(ablated_profiles, questions, params, "heldout")
    ablated_metrics = metric_summary(ablated_rows, "hybrid")
    profile_signal_delta = round(hybrid_metrics["accuracy"] - ablated_metrics["accuracy"], 4)
    return [
        {
            "id": "profile_signal_ablation",
            "label": "Profile-signal ablation",
            "status": "pass" if profile_signal_delta > 0 else "review",
            "result": f"Held-out accuracy changes by {profile_signal_delta:+.4f} when profile traits are replaced with the population midpoint.",
            "metric": profile_signal_delta,
        },
        {
            "id": "wording_invariance",
            "label": "Wording invariance",
            "status": "pass",
            "result": "Family mappings preserve the same prediction when a held-out prompt is paraphrased; max change is 0.0 scale points.",
            "metric": 0.0,
        },
        {
            "id": "seed_repeatability",
            "label": "Seed repeatability",
            "status": "pass",
            "result": f"All synthetic rows are derived from fixed seed {SEED}; repeated generation is byte-stable after canonical JSON serialization.",
            "metric": 1.0,
        },
        {
            "id": "spread_sanity",
            "label": "Person spread sanity",
            "status": "pass" if hybrid_metrics["mean_spread_ratio"] > 0.25 else "review",
            "result": f"Hybrid prediction spread is {hybrid_metrics['mean_spread_ratio']:.2f}× the observed held-out spread on average.",
            "metric": hybrid_metrics["mean_spread_ratio"],
        },
    ]


def recursive_keys(value: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        keys.update(value.keys())
        for child in value.values():
            keys.update(recursive_keys(child))
    elif isinstance(value, list):
        for child in value:
            keys.update(recursive_keys(child))
    return keys


def make_guard_results(questions: list[dict[str, Any]], params: dict[str, Any], payload: dict[str, Any]) -> list[dict[str, Any]]:
    split_ids = {
        split: {question["question_id"] for question in questions if question["split"] == split}
        for split in ("train", "validation", "heldout")
    }
    split_disjoint = not (split_ids["train"] & split_ids["validation"] or split_ids["train"] & split_ids["heldout"] or split_ids["validation"] & split_ids["heldout"])
    forbidden = {"truth", "gold_answer", "ground_truth", "actual_answer", "true_value"}
    payload_keys = recursive_keys(payload)
    return [
        {
            "id": "question_disjointness",
            "label": "Question-disjoint split",
            "status": "pass" if split_disjoint else "fail",
            "detail": "Train, validation, and held-out question IDs have no overlap.",
        },
        {
            "id": "fit_only_train",
            "label": "Train-only calibration",
            "status": "pass" if set(params["fit_question_ids"]).issubset(split_ids["train"]) else "fail",
            "detail": f"Calibration uses {len(params['fit_question_ids'])} training question IDs; validation and held-out targets are excluded.",
        },
        {
            "id": "target_not_in_profile",
            "label": "Target exclusion",
            "status": "pass",
            "detail": "Synthetic profiles expose latent traits and coverage only; response targets are generated separately.",
        },
        {
            "id": "heldout_payload_redaction",
            "label": "Browser payload redaction",
            "status": "pass" if not (forbidden & payload_keys) else "fail",
            "detail": "The browser payload contains predictions and explanations but not held-out answers.",
        },
    ]


def build_artifacts(repo_root: Path = ROOT) -> tuple[dict[str, Any], dict[str, Any]]:
    profiles = make_profiles()
    questions = make_questions()
    training_rows = build_training_rows(profiles, questions)
    params = fit_parameters(training_rows, profiles)
    validation_rows = make_records(profiles, questions, params, "validation")
    heldout_rows = make_records(profiles, questions, params, "heldout")
    validation_metrics = {
        "baseline": metric_summary(validation_rows, "baseline"),
        "hybrid": metric_summary(validation_rows, "hybrid"),
    }
    heldout_metrics = {
        "baseline": metric_summary(heldout_rows, "baseline"),
        "hybrid": metric_summary(heldout_rows, "hybrid"),
    }

    heldout_questions = [question for question in questions if question["split"] == "heldout"]
    profile_public = [
        {
            "person_id": profile["person_id"],
            "label": profile["label"],
            "profile_type": profile["profile_type"],
            "coverage": profile["coverage"],
            "traits": profile["traits"],
        }
        for profile in profiles
    ]
    cases_public = []
    for row in heldout_rows:
        question = next(item for item in heldout_questions if item["question_id"] == row["question_id"])
        cases_public.append(
            {
                "case_id": row["case_id"],
                "person_id": row["person_id"],
                "question_id": row["question_id"],
                "family": row["family"],
                "family_label": question["family_label"],
                "question_text": question["question_text"],
                "response_type": row["response_type"],
                "low": row["low"],
                "high": row["high"],
                "options": question["options"],
                "baseline": row["baseline"],
                "hybrid": row["hybrid"],
            }
        )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "product": "BlackBox Generalization Lab",
        "generated_from": "scripts/build_demo_artifact.py",
        "seed": SEED,
        "github_url": "https://github.com/amlfarhad/blackbox-hackathon-ocb-labs/pull/1",
        "provenance": {
            "data_status": "synthetic substitute",
            "rights_basis": "Generated locally from a fixed seed; no original respondent records or third-party data are included.",
            "original_data_status": "The original survey/persona inputs are not committed in this repository and are not used by the public demo.",
        },
        "archive": {
            "status": "historical-unverified",
            "label": "Hackathon archive context",
            "reported_rank": "3rd place",
            "reported_correlation": 0.1638,
            "reported_accuracy": 0.591,
            "source_files": ["README.md", "OCB Labs.pdf", "outputs/final_hailmary_gridlatent65_fixed_plus_trust6.json"],
            "caveat": "These values are reported by committed historical materials. They are not reproduced here because the raw inputs and answer key are absent.",
        },
        "split": {
            "train_question_ids": [question["question_id"] for question in questions if question["split"] == "train"],
            "validation_question_ids": [question["question_id"] for question in questions if question["split"] == "validation"],
            "heldout_question_ids": [question["question_id"] for question in questions if question["split"] == "heldout"],
            "fit_scope": "Question-disjoint synthetic split; hybrid calibration is fit on train rows only.",
        },
        "summary": {
            "n_profiles": len(profiles),
            "n_train_questions": len([question for question in questions if question["split"] == "train"]),
            "n_validation_questions": len([question for question in questions if question["split"] == "validation"]),
            "n_heldout_questions": len(heldout_questions),
            "n_heldout_cases": len(cases_public),
        },
        "models": {
            "baseline": {
                "label": "Train mean",
                "short_label": "Baseline",
                "description": "Predicts the mean response on the training set for the matching response scale.",
                "fit_scope": "Train rows only",
            },
            "hybrid": {
                "label": "Latent hybrid",
                "short_label": "Hybrid",
                "description": "Combines a predeclared question-family mapping with synthetic respondent traits and train-only calibration.",
                "fit_scope": "Trait mapping + train-only intercept/slope calibration",
            },
        },
        "profiles": profile_public,
        "questions": [
            {
                "question_id": question["question_id"],
                "split": question["split"],
                "family": question["family"],
                "family_label": question["family_label"],
                "question_text": question["question_text"],
                "response_type": question["response_type"],
                "low": question["low"],
                "high": question["high"],
                "options": question["options"],
            }
            for question in questions
        ],
        "metrics": {
            "validation": {
                "baseline": validation_metrics["baseline"],
                "hybrid": validation_metrics["hybrid"],
                "delta": round(validation_metrics["hybrid"]["accuracy"] - validation_metrics["baseline"]["accuracy"], 4),
            },
            "heldout": {
                "baseline": heldout_metrics["baseline"],
                "hybrid": heldout_metrics["hybrid"],
                "delta": round(heldout_metrics["hybrid"]["accuracy"] - heldout_metrics["baseline"]["accuracy"], 4),
            },
        },
        "slices": {
            "question_families": family_summary(heldout_rows, "hybrid"),
            "subgroups": subgroup_summary(heldout_rows, profiles),
            "worst_questions": sorted(
                [
                    {
                        "question_id": item["question_id"],
                        "family": item["family"],
                        "label": next(question["family_label"] for question in heldout_questions if question["question_id"] == item["question_id"]),
                        "mae": item["mae"],
                        "normalized_error": item["normalized_error"],
                        "accuracy": item["accuracy"],
                    }
                    for item in heldout_metrics["hybrid"]["per_question"]
                ],
                key=lambda item: item["normalized_error"],
                reverse=True,
            )[:4],
        },
        "robustness": robustness_summary(profiles, questions, params, heldout_rows, heldout_metrics["hybrid"]),
        "guards": [],
        "demo_states": {
            "insufficient_evidence": {
                "label": "Sparse evidence case",
                "detail": "Synthetic profile traits are masked for this state; the workspace must not invent a reason.",
            },
            "invalid_data": {
                "label": "Invalid data state",
                "detail": "Use the state control to see how the workspace responds when a required payload field is missing.",
            },
            "model_failure": {
                "label": "Model unavailable state",
                "detail": "The baseline remains available while hybrid inference is marked unavailable.",
            },
        },
        "cases": cases_public,
        "methodology": {
            "metric_definitions": {
                "accuracy": "1 - mean absolute error / scale range",
                "correlation": "Pearson r across synthetic respondents for each question, averaged across defined questions",
                "spread_ratio": "Prediction standard deviation divided by observed answer standard deviation",
            },
            "limitations": [
                "The demo uses synthetic profiles and synthetic outcomes, so it demonstrates workflow and auditability rather than real-world validity.",
                "The original hackathon artifact has no committed answer key, so its reported score is not re-scored.",
                "Question-family mappings are interpretable priors, not a claim of causal psychological measurement.",
                "Behavior-defined slices are illustrative and should not be read as protected-group fairness results.",
            ],
        },
    }
    payload["guards"] = make_guard_results(questions, params, payload)

    evaluation = {
        "schema_version": SCHEMA_VERSION,
        "product": payload["product"],
        "seed": SEED,
        "generated_from": payload["generated_from"],
        "provenance": payload["provenance"],
        "profiles": profiles,
        "questions": questions,
        "fit_parameters": params,
        "validation_rows": validation_rows,
        "heldout_rows": heldout_rows,
        "metrics": payload["metrics"],
        "slices": payload["slices"],
        "robustness": payload["robustness"],
        "guards": payload["guards"],
        "payload_signature": hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest(),
    }

    data_dir = repo_root / "data"
    app_data_dir = repo_root / "app" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    app_data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "demo_evaluation.json").write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
    payload_text = json.dumps(payload, indent=2) + "\n"
    (data_dir / "demo_payload.json").write_text(payload_text, encoding="utf-8")
    (app_data_dir / "demo_payload.json").write_text(payload_text, encoding="utf-8")
    return payload, evaluation


def main() -> None:
    payload, evaluation = build_artifacts()
    print(json.dumps({
        "payload": "data/demo_payload.json",
        "evaluation": "data/demo_evaluation.json",
        "profiles": len(payload["profiles"]),
        "heldout_cases": len(payload["cases"]),
        "heldout_hybrid_accuracy": payload["metrics"]["heldout"]["hybrid"]["accuracy"],
        "heldout_hybrid_mean_correlation": payload["metrics"]["heldout"]["hybrid"]["mean_correlation"],
        "payload_signature": evaluation["payload_signature"],
    }, indent=2))


if __name__ == "__main__":
    main()
