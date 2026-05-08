from __future__ import annotations

import argparse
import json
from pathlib import Path

from compile_offline_semantic_payloads import compile_payload, question_signature_key


ROOT = Path(__file__).resolve().parent.parent


QUESTION_PROXY_COLUMNS = {
    "T2": [("survey_1_labels.csv", "Q21", "income_proxy"), ("survey_1_labels.csv", "Q24", "employment_proxy")],
    "T3": [("survey_1_labels.csv", "Q24", "self_employment_proxy"), ("survey_1_labels.csv", "Q11", "region_proxy")],
    "T4": [("survey_1_labels.csv", "Q24", "student_anchor"), ("survey_1_labels.csv", "Q13", "age_proxy")],
    "T5": [("survey_1_labels.csv", "Q24", "employment_anchor")],
    "T6": [("survey_1_labels.csv", "Q19", "religiosity_proxy"), ("survey_3_numbers.csv", "Empathy_1", "empathy_proxy")],
    "T7": [("survey_1_labels.csv", "Q13", "age_proxy"), ("survey_3_labels.csv", "D20_1", "health_worry_proxy")],
    "T8": [("survey_1_labels.csv", "Q15", "race_proxy"), ("survey_1_labels.csv", "Q12", "gender_proxy")],
    "T9": [("survey_1_labels.csv", "Q13", "age_proxy"), ("survey_1_labels.csv", "Q14", "education_proxy")],
    "T10": [("survey_1_labels.csv", "Q21", "income_anchor"), ("survey_1_labels.csv", "Q24", "employment_proxy")],
    "T11": [("survey_1_labels.csv", "Q24", "employment_anchor"), ("survey_1_labels.csv", "Q13", "age_proxy")],
    "T12": [("survey_1_labels.csv", "Q22", "ideology_proxy"), ("survey_1_numbers.csv", "Trust game - sender ", "trust_proxy")],
    "T13": [("survey_1_labels.csv", "Q22", "ideology_proxy"), ("survey_1_labels.csv", "Q21", "income_proxy")],
    "T14": [("survey_1_labels.csv", "Q22", "ideology_proxy"), ("survey_1_labels.csv", "Q20", "party_proxy")],
    "T15": [("survey_1_labels.csv", "Q22", "ideology_anchor"), ("survey_1_labels.csv", "Q19", "religiosity_proxy")],
    "T16": [("survey_1_labels.csv", "Q22", "ideology_anchor"), ("survey_1_labels.csv", "False Cons. self _6", "immigration_policy_anchor")],
    "T17": [("survey_1_labels.csv", "False Cons. self _6", "immigration_policy_proxy"), ("survey_1_labels.csv", "Q22", "ideology_anchor")],
    "T18": [("survey_1_labels.csv", "False Cons. self _4", "government_healthcare_anchor"), ("survey_1_labels.csv", "False Cons. self _8", "wealth_tax_anchor"), ("survey_1_labels.csv", "Q22", "ideology_anchor")],
    "T19": [("survey_1_labels.csv", "False Cons. self _4", "government_healthcare_anchor"), ("survey_1_labels.csv", "False Cons. self _8", "wealth_tax_anchor")],
    "T20": [("survey_1_labels.csv", "Q22", "ideology_anchor"), ("survey_1_labels.csv", "Q21", "income_proxy")],
    "T21": [("survey_1_numbers.csv", "Trust game - sender ", "trust_proxy"), ("survey_1_numbers.csv", "Trust game - receiver ", "fairness_proxy")],
    "T22": [("survey_1_labels.csv", "Q14", "education_proxy"), ("survey_1_labels.csv", "Q21", "income_proxy")],
    "T23": [("survey_1_labels.csv", "Q13", "age_proxy"), ("survey_1_labels.csv", "Q22", "ideology_proxy")],
    "T24": [("survey_1_labels.csv", "Q22", "ideology_anchor"), ("survey_1_labels.csv", "Q20", "party_anchor")],
    "T25": [("survey_1_labels.csv", "Q13", "age_anchor"), ("survey_1_labels.csv", "Q20", "party_proxy"), ("survey_1_labels.csv", "Q22", "ideology_proxy")],
    "T26": [("survey_1_labels.csv", "Q20", "party_anchor"), ("survey_1_labels.csv", "Q22", "ideology_anchor")],
}


QUESTION_CONSTRUCTS = {
    "T2": [("household_asset_stability", 0.85), ("life_stage_material_security", 0.58)],
    "T3": [("entrepreneurial_household_exposure", 0.78)],
    "T4": [("student_status", 0.92)],
    "T5": [("labor_force_status", 0.95)],
    "T6": [("communal_engagement", 0.78), ("religious_civic_participation", 0.42)],
    "T7": [("self_rated_health", 0.92)],
    "T8": [("perceived_discrimination_frequency", 0.88)],
    "T9": [("digital_health_information_seeking", 0.90)],
    "T10": [("financial_satisfaction", 0.92)],
    "T11": [("job_insecurity_expectation", 0.90)],
    "T12": [("social_trust", 0.95)],
    "T13": [("institutional_confidence_companies", 0.90)],
    "T14": [("institutional_confidence_press", 0.90)],
    "T15": [("traditional_gender_roles", 0.92)],
    "T16": [("immigration_threat_belief", 0.92)],
    "T17": [("affirmative_action_support", 0.94)],
    "T18": [("government_redistribution", 0.95)],
    "T19": [("willingness_to_pay_for_universal_healthcare", 0.92)],
    "T20": [("meritocracy_vs_structural_help", 0.90)],
    "T21": [("fairness_vs_exploitation", 0.90)],
    "T22": [("family_background_education", 0.92)],
    "T23": [("online_data_privacy_concern", 0.92)],
    "T24": [("china_platform_security_belief", 0.90)],
    "T25": [("electoral_participation", 0.96)],
    "T26": [("presidential_vote_choice", 0.96)],
}


FAMILY_EXPECTATIONS = {
    "background_structured": {"expected_spread": 0.42, "midpoint_risk": 0.18, "mode_collapse_risk": 0.38},
    "political_institutional": {"expected_spread": 0.64, "midpoint_risk": 0.16, "mode_collapse_risk": 0.18},
    "article_share": {"expected_spread": 0.56, "midpoint_risk": 0.10, "mode_collapse_risk": 0.18},
    "cue_importance": {"expected_spread": 0.48, "midpoint_risk": 0.22, "mode_collapse_risk": 0.16},
    "cue_accuracy": {"expected_spread": 0.52, "midpoint_risk": 0.26, "mode_collapse_risk": 0.18},
    "correctness_tradeoff": {"expected_spread": 0.46, "midpoint_risk": 0.18, "mode_collapse_risk": 0.12},
    "binary_share": {"expected_spread": 0.58, "midpoint_risk": 0.10, "mode_collapse_risk": 0.20},
    "humor": {"expected_spread": 0.62, "midpoint_risk": 0.08, "mode_collapse_risk": 0.10},
    "accuracy_norm": {"expected_spread": 0.34, "midpoint_risk": 0.26, "mode_collapse_risk": 0.28},
    "source_trust_numeric": {"expected_spread": 0.54, "midpoint_risk": 0.10, "mode_collapse_risk": 0.12},
}


def infer_family(question: dict) -> str:
    qid = str(question.get("question_id") or "")
    qtext = str(question.get("question_text") or "").lower()
    context = str(question.get("context") or "").lower()
    options = question.get("options")
    if isinstance(options, str) and "0 to 100" in options.lower():
        return "source_trust_numeric"
    if "if you were to see the above article on social media" in qtext:
        return "article_share"
    if qid in {"T45", "T46", "T47", "T48", "T49"}:
        return "cue_importance"
    if qid in {"T50", "T51", "T52", "T53", "T54"}:
        return "cue_accuracy"
    if qid in {"T55", "T75"}:
        return "correctness_tradeoff"
    if qid in {"T56", "T76"}:
        return "binary_share"
    if qid == "T57":
        return "humor"
    if qid == "T74":
        return "accuracy_norm"
    if qid in {f"T{i}" for i in range(1, 27)}:
        if qid in {"T15", "T16", "T17", "T18", "T19", "T20", "T21", "T24", "T25", "T26", "T13", "T14", "T12"}:
            return "political_institutional"
        return "background_structured"
    if "social media" in context or "social media" in qtext:
        return "article_share"
    return "background_structured"


def construct_agent(question: dict, row: dict, family: str) -> dict:
    qid = str(question.get("question_id") or "")
    constructs = [{"name": name, "weight": weight, "direction": 1} for name, weight in QUESTION_CONSTRUCTS.get(qid, [])]
    if not constructs:
        for dim, value in (row.get("relevant_dimensions", {}) or {}).items():
            constructs.append({"name": str(dim), "weight": round(min(1.0, abs(float(value)) * 2.0), 4), "direction": 1 if float(value) >= 0 else -1})
    return {
        "constructs": constructs[:5],
        "question_type": family,
        "semantic_confidence": round(float(row.get("confidence", 0.45) or 0.45), 4),
    }


def option_semantics_agent(question: dict, row: dict, payload: dict | None) -> dict:
    return {
        "option_affinities": dict((payload or {}).get("option_affinities", {}) or {}),
        "numeric_rule": (payload or {}).get("numeric_rule"),
        "ordered": isinstance(question.get("options"), list) and len(question.get("options", [])) > 2,
        "ambiguity_flags": [],
    }


def survey_retrieval_agent(question: dict, row: dict, family: str) -> dict:
    qid = str(question.get("question_id") or "")
    matched = []
    for item in (row.get("empirical_matches", []) or [])[:5]:
        matched.append(
            {
                "survey_file": item.get("survey_file"),
                "column": item.get("column"),
                "similarity": round(float(item.get("similarity", 0.0) or 0.0), 4),
                "relation": "empirical_text_match",
            }
        )
    for survey_file, column, relation in QUESTION_PROXY_COLUMNS.get(qid, []):
        matched.append(
            {
                "survey_file": survey_file,
                "column": column,
                "similarity": 0.72 if "anchor" in relation else 0.58,
                "relation": relation,
            }
        )
    anchor_strength = 0.0
    if matched:
        anchor_strength = max(item["similarity"] for item in matched)
    return {
        "matched_survey_items": matched[:8],
        "anchor_strength": round(anchor_strength, 4),
    }


def person_differentiation_agent(row: dict, payload: dict | None, family: str) -> dict:
    trait_weights = dict((payload or {}).get("trait_weights", {}) or {})
    if not trait_weights:
        for dim, value in (row.get("relevant_dimensions", {}) or {}).items():
            val = float(value)
            key = str(dim)
            if "openness" in key:
                trait_weights["openness"] = max(trait_weights.get("openness", 0.0), abs(val))
            if "extraversion" in key:
                trait_weights["extraversion"] = max(trait_weights.get("extraversion", 0.0), abs(val))
            if "conscientiousness" in key:
                trait_weights["conscientiousness"] = max(trait_weights.get("conscientiousness", 0.0), abs(val))
            if "agreeableness" in key:
                trait_weights["agreeableness"] = max(trait_weights.get("agreeableness", 0.0), abs(val))
            if "analytical" in key or "deliberation" in key:
                trait_weights["needforcognition"] = max(trait_weights.get("needforcognition", 0.0), abs(val))
            if "self_presentation" in key:
                trait_weights["selfmonitor"] = max(trait_weights.get("selfmonitor", 0.0), abs(val))
    if family == "political_institutional":
        trait_weights.setdefault("needforcognition", 0.18)
        trait_weights.setdefault("agreeableness", 0.12)
    return {
        "trait_weights": {k: round(min(1.0, float(v)), 4) for k, v in trait_weights.items()},
        "high_signal_axes": [{"axis": k, "effect": round(float(v), 4)} for k, v in sorted(trait_weights.items(), key=lambda kv: -abs(kv[1]))[:6]],
    }


def calibration_agent(family: str, retrieval: dict, option_agent: dict, row: dict) -> dict:
    base = dict(FAMILY_EXPECTATIONS.get(family, FAMILY_EXPECTATIONS["background_structured"]))
    if retrieval.get("anchor_strength", 0.0) >= 0.7:
        base["mode_collapse_risk"] = max(0.05, base["mode_collapse_risk"] - 0.08)
    if not option_agent.get("option_affinities") and not option_agent.get("numeric_rule"):
        base["mode_collapse_risk"] = min(0.6, base["mode_collapse_risk"] + 0.12)
    return {
        "expected_spread": round(base["expected_spread"], 4),
        "midpoint_risk": round(base["midpoint_risk"], 4),
        "mode_collapse_risk": round(base["mode_collapse_risk"], 4),
        "recommended_temperature": round(0.55 + 0.45 * base["expected_spread"], 4),
    }


def critic_agent(construct: dict, retrieval: dict, option_agent: dict, calibration: dict) -> dict:
    generic_penalty = 0.0 if construct.get("constructs") else 0.25
    weak_anchor = max(0.0, 0.45 - float(retrieval.get("anchor_strength", 0.0)))
    option_penalty = 0.0 if option_agent.get("option_affinities") or option_agent.get("numeric_rule") else 0.18
    total = generic_penalty + 0.5 * weak_anchor + option_penalty
    accept = total < 0.46
    return {
        "accept": accept,
        "penalties": {
            "generic_semantics": round(generic_penalty, 4),
            "weak_anchor": round(weak_anchor, 4),
            "option_incoherence": round(option_penalty, 4),
        },
        "critic_confidence": round(max(0.05, 0.9 - total), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile question-level swarm semantic packets.")
    ap.add_argument("--questions-json", type=Path, required=True)
    ap.add_argument("--question-schema-json", type=Path, required=True)
    ap.add_argument("--output-json", type=Path, required=True)
    args = ap.parse_args()

    questions = json.loads(args.questions_json.read_text())
    schema_rows = json.loads(args.question_schema_json.read_text())
    schema_map = {str(row.get("question_key") or ""): row for row in schema_rows}

    out_rows = []
    for q in questions:
        qkey = question_signature_key(q.get("question_id"), q.get("question_text"), q.get("context"), q.get("options"))
        if qkey in {str(r.get("question_key") or "") for r in out_rows}:
            continue
        row = dict(schema_map.get(qkey, {}))
        payload = compile_payload(q, row) if row else None
        family = infer_family(q)
        construct = construct_agent(q, row, family)
        retrieval = survey_retrieval_agent(q, row, family)
        option_agent = option_semantics_agent(q, row, payload)
        differentiate = person_differentiation_agent(row, payload, family)
        calibration = calibration_agent(family, retrieval, option_agent, row)
        critic = critic_agent(construct, retrieval, option_agent, calibration)
        semantic_conf = max(
            0.1,
            min(
                0.98,
                0.30 * float(construct.get("semantic_confidence", 0.4))
                + 0.25 * float((payload or {}).get("confidence", 0.45) or 0.45)
                + 0.25 * float(retrieval.get("anchor_strength", 0.0))
                + 0.20 * float(critic.get("critic_confidence", 0.5)),
            ),
        )
        disagreement = round(
            max(
                0.0,
                min(
                    1.0,
                    0.5 * critic["penalties"]["generic_semantics"]
                    + 0.3 * critic["penalties"]["weak_anchor"]
                    + 0.2 * critic["penalties"]["option_incoherence"],
                ),
            ),
            4,
        )

        merged = dict(row)
        merged.update(
            {
                "question_key": qkey,
                "question_id": q.get("question_id"),
                "question_text": q.get("question_text"),
                "context": q.get("context"),
                "question_family": family,
                "semantic_confidence": round(semantic_conf, 4),
                "disagreement_score": disagreement,
                "trait_weights": differentiate["trait_weights"],
                "option_affinities": option_agent["option_affinities"],
                "numeric_rule": option_agent["numeric_rule"],
                "empirical_anchor_candidates": retrieval["matched_survey_items"],
                "agent_votes": {
                    "construct": construct,
                    "options": option_agent,
                    "retrieval": retrieval,
                    "differentiation": differentiate,
                    "calibration": calibration,
                    "critic": critic,
                },
                "aggregation_notes": {
                    "accept": critic["accept"],
                    "primary_constructs": [item["name"] for item in construct.get("constructs", [])[:3]],
                },
                "offline_semantic_payload": payload,
            }
        )
        out_rows.append(merged)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out_rows, indent=2))
    print(json.dumps({"rows": len(out_rows), "output": str(args.output_json)}, indent=2))


if __name__ == "__main__":
    main()
