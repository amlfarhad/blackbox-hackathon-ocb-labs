from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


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


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def option_positions(options):
    if not isinstance(options, list) or len(options) <= 1:
        return {str(options[0]) if isinstance(options, list) and options else "": 0.5}
    return {str(opt): idx / (len(options) - 1) for idx, opt in enumerate(options)}


def make_scale_option_affinities(options, high_traits=None, low_traits=None, center_traits=None):
    high_traits = high_traits or {}
    low_traits = low_traits or {}
    center_traits = center_traits or {}
    pos_map = option_positions(options)
    out = {}
    for option, pos in pos_map.items():
        affinities = {}
        signed = 2.0 * pos - 1.0
        center = 1.0 - abs(signed)
        for trait, weight in high_traits.items():
            affinities[trait] = affinities.get(trait, 0.0) + weight * signed
        for trait, weight in low_traits.items():
            affinities[trait] = affinities.get(trait, 0.0) - weight * signed
        for trait, weight in center_traits.items():
            affinities[trait] = affinities.get(trait, 0.0) + weight * center
        out[option] = {k: round(clamp(v, -1.0, 1.0), 4) for k, v in affinities.items() if abs(v) > 1e-6}
    return out


def normalize_source_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def source_profile(source: str) -> dict[str, float]:
    s = normalize_source_name(source)
    if "bbc" in s:
        return {"credibility": 0.74, "entertainment": 0.35, "novelty": 0.38, "user_generated": 0.0}
    if "pbs" in s:
        return {"credibility": 0.72, "entertainment": 0.32, "novelty": 0.34, "user_generated": 0.0}
    if "wall street journal" in s:
        return {"credibility": 0.69, "entertainment": 0.30, "novelty": 0.28, "user_generated": 0.0}
    if "economist" in s:
        return {"credibility": 0.70, "entertainment": 0.28, "novelty": 0.32, "user_generated": 0.0}
    if "reddit" in s:
        return {"credibility": 0.42, "entertainment": 0.55, "novelty": 0.58, "user_generated": 1.0}
    if "quora" in s:
        return {"credibility": 0.38, "entertainment": 0.42, "novelty": 0.46, "user_generated": 1.0}
    if "national enquirer" in s:
        return {"credibility": 0.18, "entertainment": 0.72, "novelty": 0.64, "user_generated": 0.0}
    if "funny times" in s:
        return {"credibility": 0.12, "entertainment": 0.90, "novelty": 0.68, "user_generated": 0.0}
    if "apnews" in s or "ap news" in s:
        return {"credibility": 0.76, "entertainment": 0.30, "novelty": 0.30, "user_generated": 0.0}
    return {"credibility": 0.5, "entertainment": 0.45, "novelty": 0.45, "user_generated": 0.2}


def headline_profile(headline: str) -> dict[str, float]:
    h = str(headline or "").lower()
    novelty = 0.45
    entertainment = 0.35
    credibility = 0.45
    if any(term in h for term in ["stolen solid gold toilet", "sword fight", "bathroom", "heavy metal festival", "girlfriend have topped 20,000"]):
        novelty += 0.25
        entertainment += 0.30
        credibility -= 0.12
    if any(term in h for term in ["scientists discover", "researchers develop", "discovers rare new planet", "dolphins can be trained", "new species", "fossil", "dna", "glow-in-the-dark-bees", "singing spider"]):
        novelty += 0.20
        credibility += 0.12
    if any(term in h for term in ["cats share home", "dogs left home alone", "einstein sticking out tongue"]):
        entertainment += 0.18
        novelty += 0.10
    if any(term in h for term in ["rare pink bananas", "rat-sized elephants", "japanese billionaire", "bermuda triangle"]):
        novelty += 0.18
        entertainment += 0.16
        credibility -= 0.06
    if any(term in h for term in ["mystery", "surprising explanation", "real jurassic park", "cotton candy"]):
        credibility -= 0.12
        entertainment += 0.12
    return {
        "novelty": clamp(novelty, 0.0, 1.0),
        "entertainment": clamp(entertainment, 0.0, 1.0),
        "credibility": clamp(credibility, 0.0, 1.0),
    }


def likes_value(text: str) -> float:
    raw = str(text or "")
    if "2,000" in raw or "2000" in raw:
        return 0.82
    if "200 likes" in raw:
        return 0.50
    if "20 likes" in raw:
        return 0.22
    return 0.45


def parse_article_meta(text: str) -> dict[str, object]:
    out = {"headline": "", "source": "", "content_type": "", "political_lean": "", "likes": ""}
    for key in ["Headline", "Source", "Content Type", "Political Lean", "Number of Likes"]:
        m = re.search(rf"{re.escape(key)}:\s*\"?([^\"\.]+(?:\.[A-Za-z]+)?)\"?(?:\.|$)", str(text))
        if m:
            out[key.lower().replace(" ", "_")] = m.group(1).strip()
    if not out["headline"]:
        out["headline"] = str(text or "")
    return out


def make_trait_weights(*dicts: dict[str, float]) -> dict[str, float]:
    out = {}
    for d in dicts:
        for k, v in d.items():
            out[k] = out.get(k, 0.0) + float(v)
    return {k: round(clamp(v, 0.0, 1.0), 4) for k, v in out.items() if v > 1e-6}


def compile_article_share_payload(question: dict) -> dict:
    meta = parse_article_meta(question.get("question_text", ""))
    src = source_profile(meta.get("source", ""))
    head = headline_profile(meta.get("headline", ""))
    content_type = str(meta.get("content_type", "")).lower()
    entertaining = 1.0 if "entertaining" in content_type else 0.0
    informative = 1.0 if "informative" in content_type else 0.0
    likes = likes_value(str(meta.get("likes", "")))
    credibility = clamp(0.60 * src["credibility"] + 0.40 * head["credibility"] + 0.06 * informative - 0.04 * entertaining, 0.0, 1.0)
    entertainment = clamp(0.55 * src["entertainment"] + 0.45 * head["entertainment"] + 0.12 * entertaining, 0.0, 1.0)
    novelty = clamp(0.55 * src["novelty"] + 0.45 * head["novelty"], 0.0, 1.0)

    high_traits = {
        "extraversion": 0.28 + 0.26 * entertainment + 0.12 * likes,
        "openness": 0.24 + 0.22 * novelty + 0.10 * credibility,
        "selfmonitor": 0.12 + 0.24 * likes,
        "needforcognition": 0.08 + 0.24 * credibility,
    }
    low_traits = {
        "socialdesirability": 0.08 + 0.20 * max(0.0, 0.55 - credibility),
        "riskaversion": 0.08 + 0.16 * max(0.0, 0.50 - credibility),
    }
    if credibility < 0.4:
        high_traits["needforcognition"] = max(0.02, high_traits["needforcognition"] - 0.16)
    baseline = clamp(0.22 + 0.26 * entertainment + 0.18 * novelty + 0.16 * credibility + 0.12 * likes, 0.08, 0.82)
    option_affinities = make_scale_option_affinities(question["options"], high_traits=high_traits, low_traits=low_traits)
    return {
        "confidence": 0.82,
        "reasoning": f"Offline semantic interpretation: article shareability mixes source credibility ({credibility:.2f}), entertainment ({entertainment:.2f}), novelty ({novelty:.2f}), and social proof ({likes:.2f}).",
        "trait_weights": make_trait_weights(high_traits, low_traits),
        "option_affinities": option_affinities,
        "share_baseline": round(baseline, 4),
    }


def compile_cue_payload(question: dict, mode: str) -> dict:
    cue = str(question.get("question_text", "")).strip().lower()
    if "source" == cue:
        if mode == "accuracy":
            baseline = 0.78
            high_traits = {"needforcognition": 0.68, "conscientiousness": 0.34, "socialdesirability": 0.12}
            low_traits = {"extraversion": 0.06}
        else:
            baseline = 0.62
            high_traits = {"needforcognition": 0.42, "conscientiousness": 0.18, "selfmonitor": 0.18}
            low_traits = {}
    elif "headline" == cue:
        if mode == "accuracy":
            baseline = 0.34
            high_traits = {"selfmonitor": 0.16, "extraversion": 0.08}
            low_traits = {"needforcognition": 0.42, "conscientiousness": 0.18}
        else:
            baseline = 0.56
            high_traits = {"extraversion": 0.34, "openness": 0.24, "selfmonitor": 0.18}
            low_traits = {"needforcognition": 0.08}
    elif "content type" in cue:
        if mode == "accuracy":
            baseline = 0.56
            high_traits = {"needforcognition": 0.30, "selfmonitor": 0.16, "conscientiousness": 0.12}
            low_traits = {"extraversion": 0.05}
        else:
            baseline = 0.58
            high_traits = {"extraversion": 0.22, "openness": 0.24, "selfmonitor": 0.14}
            low_traits = {"needforcognition": 0.06}
    elif "political lean" in cue:
        if mode == "accuracy":
            baseline = 0.24
            high_traits = {"needforclosure": 0.28, "selfmonitor": 0.16, "socialdesirability": 0.08}
            low_traits = {"needforcognition": 0.36, "openness": 0.08}
        else:
            baseline = 0.38
            high_traits = {"needforclosure": 0.26, "selfmonitor": 0.18, "socialdesirability": 0.10}
            low_traits = {"needforcognition": 0.20}
    elif "number of likes" in cue:
        if mode == "accuracy":
            baseline = 0.18
            high_traits = {"selfmonitor": 0.22, "extraversion": 0.16}
            low_traits = {"needforcognition": 0.42, "conscientiousness": 0.14}
        else:
            baseline = 0.48
            high_traits = {"selfmonitor": 0.34, "extraversion": 0.24, "socialdesirability": 0.12}
            low_traits = {"needforcognition": 0.16}
    else:
        baseline = 0.50
        high_traits = {"openness": 0.12, "extraversion": 0.12}
        low_traits = {"needforcognition": 0.12}
    option_affinities = make_scale_option_affinities(question["options"], high_traits=high_traits, low_traits=low_traits)
    reason = "Offline semantic interpretation: "
    if mode == "accuracy":
        reason += f"'{question['question_text']}' is treated as an accuracy cue with baseline usefulness {baseline:.2f}."
    else:
        reason += f"'{question['question_text']}' is treated as a sharing-value cue with baseline importance {baseline:.2f}."
    return {
        "confidence": 0.84,
        "reasoning": reason,
        "trait_weights": make_trait_weights(high_traits, low_traits),
        "option_affinities": option_affinities,
        "share_baseline": round(baseline, 4),
    }


def compile_correctness_entertainment_payload(question: dict) -> dict:
    options = question["options"]
    high_traits = {"extraversion": 0.32, "openness": 0.28, "presentbias": 0.22}
    low_traits = {"needforcognition": 0.52, "conscientiousness": 0.28, "socialdesirability": 0.18}
    option_affinities = make_scale_option_affinities(options, high_traits=high_traits, low_traits=low_traits)
    return {
        "confidence": 0.88,
        "reasoning": "Offline semantic interpretation: this is a correctness-vs-entertainment tradeoff rather than a generic agreement scale.",
        "trait_weights": make_trait_weights(high_traits, low_traits),
        "option_affinities": option_affinities,
    }


def compile_binary_share_payload(question: dict) -> dict:
    option_affinities = {
        "1 - Yes": {"extraversion": 0.45, "openness": 0.22, "selfmonitor": 0.18},
        "2 - No": {"needforcognition": 0.20, "socialdesirability": 0.12, "riskaversion": 0.12},
        "3 - I don't use social media": {"extraversion": -0.35, "openness": -0.10, "selfmonitor": -0.12},
    }
    return {
        "confidence": 0.73,
        "reasoning": "Offline semantic interpretation: this asks for social-platform willingness rather than generic agreement.",
        "trait_weights": make_trait_weights(
            {"extraversion": 0.36, "openness": 0.18, "selfmonitor": 0.12},
            {"needforcognition": 0.14, "riskaversion": 0.10},
        ),
        "option_affinities": option_affinities,
    }


def compile_funny_payload(question: dict) -> dict:
    high_traits = {"extraversion": 0.34, "openness": 0.24, "presentbias": 0.16}
    low_traits = {"socialdesirability": 0.10, "needforcognition": 0.08}
    return {
        "confidence": 0.80,
        "reasoning": "Offline semantic interpretation: this is a humor/amusement judgment.",
        "trait_weights": make_trait_weights(high_traits, low_traits),
        "option_affinities": make_scale_option_affinities(question["options"], high_traits=high_traits, low_traits=low_traits),
    }


def compile_accuracy_norm_payload(question: dict) -> dict:
    high_traits = {"needforcognition": 0.46, "conscientiousness": 0.24, "socialdesirability": 0.22}
    low_traits = {"presentbias": 0.16, "extraversion": 0.08}
    return {
        "confidence": 0.84,
        "reasoning": "Offline semantic interpretation: this is a norm statement about valuing accurate and unbiased sharing.",
        "trait_weights": make_trait_weights(high_traits, low_traits),
        "option_affinities": make_scale_option_affinities(question["options"], high_traits=low_traits, low_traits=high_traits),
    }


def compile_source_trust_payload(question: dict) -> dict:
    text = str(question.get("question_text", ""))
    source = text.split(":", 1)[-1].strip()
    src = source_profile(source)
    baseline = src["credibility"]
    if src["user_generated"] > 0.5:
        slopes = {
            "needforcognition": -0.20,
            "selfmonitor": 0.04,
            "openness": 0.06,
            "riskaversion": -0.06,
        }
    else:
        slopes = {
            "needforcognition": 0.18 if baseline >= 0.6 else -0.12,
            "socialdesirability": 0.08 if baseline >= 0.6 else -0.06,
            "riskaversion": 0.06 if baseline >= 0.6 else -0.04,
            "openness": 0.04,
        }
    if baseline < 0.2:
        slopes["extraversion"] = 0.04
    return {
        "confidence": 0.86,
        "reasoning": f"Offline semantic interpretation: source trust is anchored by perceived source credibility for '{source}'.",
        "trait_weights": make_trait_weights({k: abs(v) * 1.8 for k, v in slopes.items()}),
        "option_affinities": {},
        "numeric_rule": {
            "baseline": round(clamp(baseline, 0.05, 0.95), 4),
            "trait_slopes": {k: round(v, 4) for k, v in slopes.items()},
        },
    }


def compile_generic_payload(question: dict, row: dict) -> dict:
    trait_weights = {}
    for dim, value in (row.get("relevant_dimensions", {}) or {}).items():
        magnitude = min(1.0, abs(float(value)) * 2.5)
        if "analytical" in dim or "deliberation" in dim:
            trait_weights["needforcognition"] = trait_weights.get("needforcognition", 0.0) + 0.65 * magnitude
        if "conscientiousness" in dim:
            trait_weights["conscientiousness"] = trait_weights.get("conscientiousness", 0.0) + 0.70 * magnitude
        if "openness" in dim:
            trait_weights["openness"] = trait_weights.get("openness", 0.0) + 0.70 * magnitude
        if "extraversion" in dim:
            trait_weights["extraversion"] = trait_weights.get("extraversion", 0.0) + 0.70 * magnitude
        if "self_presentation" in dim:
            trait_weights["selfmonitor"] = trait_weights.get("selfmonitor", 0.0) + 0.75 * magnitude
        if "agreeableness" in dim or "fairness" in dim:
            trait_weights["agreeableness"] = trait_weights.get("agreeableness", 0.0) + 0.60 * magnitude
    option_affinities = {}
    if isinstance(question.get("options"), list):
        option_affinities = make_scale_option_affinities(question["options"], high_traits=trait_weights)
    return {
        "confidence": max(0.45, min(0.75, float(row.get("confidence", 0.5) or 0.5))),
        "reasoning": "Offline semantic interpretation derived from survey-trained psychometric hints.",
        "trait_weights": {k: round(clamp(v, 0.0, 1.0), 4) for k, v in trait_weights.items()},
        "option_affinities": option_affinities,
    }


def compile_payload(question: dict, row: dict) -> dict | None:
    qid = str(question.get("question_id") or "")
    qtext = str(question.get("question_text") or "")
    context = str(question.get("context") or "")

    if qid in {"T27", "T28", "T29", "T30", "T31", "T32", "T33", "T34", "T35", "T36", "T37", "T38", "T39", "T40", "T41", "T42", "T43", "T44"}:
        return compile_article_share_payload(question)
    if qid in {"T45", "T46", "T47", "T48", "T49"}:
        return compile_cue_payload(question, mode="sharing")
    if qid in {"T50", "T51", "T52", "T53", "T54"}:
        return compile_cue_payload(question, mode="accuracy")
    if qid in {"T55", "T75"}:
        return compile_correctness_entertainment_payload(question)
    if qid in {"T56", "T76"}:
        return compile_binary_share_payload(question)
    if qid == "T57":
        return compile_funny_payload(question)
    if qid in {"T58", "T59", "T60", "T61", "T62", "T63", "T64", "T65", "T66", "T67", "T68", "T69", "T70", "T71", "T72", "T73"}:
        enriched = dict(question)
        enriched["question_text"] = context
        enriched["options"] = question["options"]
        return compile_article_share_payload(enriched)
    if qid == "T74":
        return compile_accuracy_norm_payload(question)
    if qid in {"T77", "T78", "T79", "T80", "T81", "T82", "T83", "T84"}:
        return compile_source_trust_payload(question)
    return compile_generic_payload(question, row)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile offline semantic payloads for Talha/blackbox.")
    ap.add_argument("--questions-json", type=Path, required=True)
    ap.add_argument("--question-schema-json", type=Path, required=True)
    ap.add_argument("--output-json", type=Path, required=True)
    args = ap.parse_args()

    questions = json.loads(args.questions_json.read_text())
    question_rows = {}
    for q in questions:
        qkey = question_signature_key(q.get("question_id"), q.get("question_text"), q.get("context"), q.get("options"))
        question_rows[qkey] = q

    schema_rows = json.loads(args.question_schema_json.read_text())
    enriched = []
    for row in schema_rows:
        qkey = str(row.get("question_key") or "").strip()
        question = question_rows.get(qkey)
        new_row = dict(row)
        if question is not None:
            new_row["offline_semantic_payload"] = compile_payload(question, row)
        enriched.append(new_row)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(enriched, indent=2))
    print(json.dumps({"rows": len(enriched), "output": str(args.output_json)}, indent=2))


if __name__ == "__main__":
    main()
