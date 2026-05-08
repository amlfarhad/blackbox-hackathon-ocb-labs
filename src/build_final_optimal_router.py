from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


SOCIAL_DOMAINS = {
    "social_sharing",
    "social_media",
    "humor_playfulness",
    "judgment_evaluation",
}

EVIDENCE_DOMAINS = {
    "epistemic_evaluation_support",
    "source_trust_support",
    "provenance_signal_support",
    "social_signal_support",
    "surface_signal_support",
    "worldview_signal_support",
    "format_signal_support",
}


def load_json(path: Path):
    return json.loads(path.read_text())


def key_for(row: dict) -> tuple[str, str, str]:
    return (
        str(row["person_id"]).strip().lower(),
        str(row["question_id"]).strip(),
        question_signature_key(
            row.get("question_id"),
            row.get("question_text", ""),
            row.get("context", ""),
            row.get("options", []),
        ),
    )


def build_prediction_map(rows: list[dict]) -> dict[tuple[str, str, str], dict]:
    return {key_for(row): row for row in rows}


def parse_numeric_answer(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if " - " in text:
        text = text.split(" - ", 1)[0]
    try:
        return float(text)
    except Exception:
        return None


def normalized_answer(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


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
    import hashlib
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def answers_agree(a, b, tol: float = 1.0) -> bool:
    if a is None or b is None:
        return False
    na = parse_numeric_answer(a)
    nb = parse_numeric_answer(b)
    if na is not None and nb is not None:
        return abs(na - nb) <= tol
    return normalized_answer(a) == normalized_answer(b)


def build_own_meta(
    questions: list[dict],
    own_predictions: list[dict],
    explanations: list[dict],
    question_schema: list[dict],
) -> dict[tuple[str, str, str], dict]:
    pred_map = build_prediction_map(own_predictions)
    exp_map = {
        (
            str(r["person_id"]).strip().lower(),
            str(r["question_id"]).strip(),
            str(r.get("question_key") or "").strip(),
        ): r
        for r in explanations
    }
    schema_map = {}
    for r in question_schema:
        qkey = str(r.get("question_key") or "").strip()
        if qkey:
            schema_map[qkey] = r

    out = {}
    for row in questions:
        k = key_for(row)
        pred = pred_map[k]
        qkey = k[2]
        exp = exp_map.get(k, {})
        schema = schema_map.get(
            qkey,
            {},
        )
        option_scores = exp.get("option_scores", []) or []
        sorted_scores = sorted(
            [float(opt.get("total_score", 0.0)) for opt in option_scores],
            reverse=True,
        )
        margin = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) >= 2 else 0.0
        out[k] = {
            "question_key": qkey,
            "prediction": pred.get("predicted_answer"),
            "prediction_numeric": parse_numeric_answer(pred.get("predicted_answer")),
            "confidence": float(exp.get("confidence", schema.get("confidence", 0.0)) or 0.0),
            "matched_domains": exp.get("matched_domains", schema.get("matched_domains", [])) or [],
            "margin": float(margin),
            "direct_anchor_count": len(exp.get("direct_anchor_debug", []) or []),
            "schema": schema,
        }
    return out


def summarize_answer_distribution(values):
    texts = [normalized_answer(v) for v in values if normalized_answer(v) is not None]
    if not texts:
        return {"unique": 0, "dominant_share": 1.0, "numeric_sd": None}
    counts = Counter(texts)
    dominant_share = counts.most_common(1)[0][1] / len(texts)
    nums = [parse_numeric_answer(v) for v in texts]
    numeric_vals = [v for v in nums if v is not None]
    numeric_sd = None
    if len(numeric_vals) == len(texts) and len(numeric_vals) > 1:
        mean = sum(numeric_vals) / len(numeric_vals)
        numeric_sd = (sum((v - mean) ** 2 for v in numeric_vals) / len(numeric_vals)) ** 0.5
    return {"unique": len(counts), "dominant_share": dominant_share, "numeric_sd": numeric_sd}


def build_batch_stats(questions, own_meta, ian_map, talha_map):
    grouped = defaultdict(lambda: {"ours_pred": [], "ours_conf": [], "ian_pred": [], "talha_pred": [], "talha_live": 0})
    for row in questions:
        k = key_for(row)
        qkey = k[2]
        own = own_meta[k]
        grouped[qkey]["ours_pred"].append(own.get("prediction"))
        grouped[qkey]["ours_conf"].append(float(own.get("confidence", 0.0) or 0.0))
        if k in ian_map:
            grouped[qkey]["ian_pred"].append(ian_map[k].get("predicted_answer"))
        if k in talha_map:
            grouped[qkey]["talha_pred"].append(talha_map[k].get("predicted_answer"))
            gemini_note = str((talha_map[k].get("agent_rationales") or {}).get("gemini", "") or "")
            if gemini_note and not any(marker in gemini_note.lower() for marker in ["failed", "fallback", "skipped", "too many requests", "429"]):
                grouped[qkey]["talha_live"] += 1

    stats = {}
    for qkey, payload in grouped.items():
        ours_dist = summarize_answer_distribution(payload["ours_pred"])
        ian_dist = summarize_answer_distribution(payload["ian_pred"])
        talha_dist = summarize_answer_distribution(payload["talha_pred"])
        ours_mean_conf = sum(payload["ours_conf"]) / len(payload["ours_conf"]) if payload["ours_conf"] else 0.0
        stats[qkey] = {
            "ours_unique": ours_dist["unique"],
            "ours_dominant_share": ours_dist["dominant_share"],
            "ours_numeric_sd": ours_dist["numeric_sd"],
            "ours_mean_conf": ours_mean_conf,
            "ian_unique": ian_dist["unique"],
            "ian_dominant_share": ian_dist["dominant_share"],
            "ian_numeric_sd": ian_dist["numeric_sd"],
            "talha_unique": talha_dist["unique"],
            "talha_dominant_share": talha_dist["dominant_share"],
            "talha_live_rows": payload["talha_live"],
        }
    return stats


def regime_flags(question: dict, schema: dict, ian_family: str | None) -> dict[str, bool]:
    text = " ".join(
        [
            str(question.get("context") or ""),
            str(question.get("question_text") or ""),
            " ".join(question.get("options") if isinstance(question.get("options"), list) else [str(question.get("options") or "")]),
        ]
    ).lower()
    qtext = str(question.get("question_text") or "").lower()
    context = str(question.get("context") or "").lower()
    domains = set(schema.get("matched_domains", []) or [])

    share_like = any(term in text for term in ["share", "sharing", "social media", "headline", "source", "likes"])
    trust_like = "how trustworthy" in qtext
    accuracy_attribute = "determine whether a news article is accurate" in context
    share_attribute = "when you are considering sharing news articles" in context
    humor_eval = any(term in text for term in ["funny", "amusing", "entertaining"])
    source_eval = "source is:" in qtext or "source" == str(question.get("question_text") or "").strip().lower()
    article_attribute = qtext in {
        "headline",
        "source",
        "content type (entertaining vs. informative)",
        "political lean",
        "number of likes",
    }
    strong_social = bool(domains & SOCIAL_DOMAINS)
    ian_specific = bool(ian_family and ian_family != "generic-scale-tendency")
    return {
        "share_like": share_like,
        "trust_like": trust_like,
        "accuracy_attribute": accuracy_attribute,
        "share_attribute": share_attribute,
        "humor_eval": humor_eval,
        "source_eval": source_eval,
        "article_attribute": article_attribute,
        "strong_social": strong_social,
        "ian_specific": ian_specific,
    }


def choose_route(question: dict, own: dict, talha: dict | None, ian: dict | None, batch_stat: dict | None = None) -> tuple[str, object, dict]:
    schema = own.get("schema", {}) or {}
    ian_family = ian.get("ian_family") if ian else None
    flags = regime_flags(question, schema, ian_family)

    own_pred = own.get("prediction")
    own_conf = float(own.get("confidence", 0.0) or 0.0)
    own_margin = float(own.get("margin", 0.0) or 0.0)
    own_domains = own.get("matched_domains", []) or []
    domain_count = len(own_domains)
    direct_anchor_count = int(own.get("direct_anchor_count", 0) or 0)
    empirical = float(schema.get("empirical_signal_strength", 0.0) or 0.0)

    ian_pred = ian.get("predicted_answer") if ian else None
    ian_conf = float(ian.get("ian_confidence", 0.0) or 0.0) if ian else 0.0

    talha_pred = talha.get("predicted_answer") if talha else None
    talha_conf = float(talha.get("prediction_confidence", 0.0) or 0.0) if talha else 0.0
    talha_gemini = float(talha.get("gemini_confidence", 0.0) or 0.0) if talha else 0.0
    talha_gemini_note = ""
    if talha:
        talha_gemini_note = str((talha.get("agent_rationales") or {}).get("gemini", "") or "")
    talha_live = bool(talha_gemini_note) and not any(
        marker in talha_gemini_note.lower()
        for marker in ["failed", "fallback", "skipped", "too many requests", "429"]
    )
    talha_usable = talha is not None and talha_pred is not None

    our_strong_social = flags["strong_social"] and own_conf >= 0.72 and domain_count >= 1
    our_very_strong = own_conf >= 0.82 and (domain_count >= 2 or empirical >= 0.12)
    talha_strong = talha_usable and talha_live and (talha_conf >= 0.44 or talha_gemini >= 0.55)
    talha_semantic_zone = flags["accuracy_attribute"] or flags["trust_like"] or flags["humor_eval"]
    evidence_zone = bool(set(own_domains) & EVIDENCE_DOMAINS)

    batch_stat = batch_stat or {}
    ours_mean_conf = float(batch_stat.get("ours_mean_conf", own_conf) or own_conf)
    ours_unique = int(batch_stat.get("ours_unique", 0) or 0)
    ian_unique = int(batch_stat.get("ian_unique", 0) or 0)
    ian_dominant_share = float(batch_stat.get("ian_dominant_share", 0.0) or 0.0)
    ours_dominant_share = float(batch_stat.get("ours_dominant_share", 0.0) or 0.0)
    ours_numeric_sd = batch_stat.get("ours_numeric_sd")
    ian_numeric_sd = batch_stat.get("ian_numeric_sd")

    ian_collapsed = ian_unique <= 2 or ian_dominant_share >= 0.82
    if ian_numeric_sd is not None and ian_numeric_sd < 5.0:
        ian_collapsed = True
    ours_richer = ours_unique >= max(ian_unique + 2, 4) or (ours_dominant_share + 0.18 < ian_dominant_share)
    if ours_numeric_sd is not None and ian_numeric_sd is not None and ours_numeric_sd > ian_numeric_sd + 2.5:
        ours_richer = True

    meta = {
        "own_confidence": own_conf,
        "own_margin": own_margin,
        "own_domains": own_domains,
        "direct_anchor_count": direct_anchor_count,
        "empirical_signal_strength": empirical,
        "ian_family": ian_family,
        "ian_confidence": ian_conf if ian else None,
        "talha_confidence": talha_conf if talha else None,
        "talha_gemini_confidence": talha_gemini if talha else None,
        "talha_live_gemini": talha_live if talha else None,
        "batch_stat": batch_stat,
        "flags": flags,
    }

    if evidence_zone and ours_mean_conf >= 0.35 and ours_richer:
        if talha_strong and answers_agree(own_pred, talha_pred):
            return "ours_evidence_validated_by_talha", own_pred, meta
        return "ours_evidence_direct", own_pred, meta

    if direct_anchor_count > 0 and ours_mean_conf >= 0.45 and ian_collapsed and ours_richer:
        return "ours_direct_anchor_override", own_pred, meta

    # 1. Ian gets first claim only where his learned family is specific and we do not
    # have a clearly stronger psychometric/media signal.
    if flags["ian_specific"] and not (our_strong_social or talha_semantic_zone or evidence_zone):
        return "ian_specialist", ian_pred, meta

    # 2. Your model owns strong social-sharing/media-importance regimes.
    if flags["share_attribute"] and our_strong_social:
        if talha_strong and answers_agree(own_pred, talha_pred):
            return "ours_social_validated_by_talha", own_pred, meta
        return "ours_social_direct", own_pred, meta

    if flags["share_like"] and flags["strong_social"] and own_conf >= 0.75:
        if talha_strong and answers_agree(own_pred, talha_pred):
            return "ours_share_validated_by_talha", own_pred, meta
        return "ours_share_direct", own_pred, meta

    # 3. Talha owns semantic interpretation pockets that neither of the other two
    # naturally anchor well: trustworthiness, accuracy-attribute judgment, humor.
    if talha_semantic_zone and talha_strong:
        if flags["trust_like"]:
            return "talha_source_trust_semantic", talha_pred, meta
        if flags["accuracy_attribute"]:
            return "talha_accuracy_attribute_semantic", talha_pred, meta
        if flags["humor_eval"]:
            return "talha_humor_semantic", talha_pred, meta

    # 4. Strong generic psychometric signal from your model can still win over Ian's
    # generic family.
    if our_very_strong and not flags["ian_specific"]:
        if talha_strong and answers_agree(own_pred, talha_pred):
            return "ours_generic_validated_by_talha", own_pred, meta
        return "ours_generic_direct", own_pred, meta

    if ian_collapsed and ours_mean_conf >= 0.40 and ours_richer and own_conf >= 0.35:
        return "ours_anti_collapse_direct", own_pred, meta

    # 5. If Ian has a specialist family and Talha agrees, let Ian close.
    if flags["ian_specific"] and talha_strong and answers_agree(ian_pred, talha_pred):
        return "ian_specialist_supported_by_talha", ian_pred, meta

    # 6. In generic semantic gray zones, Talha can break ties when your confidence is weak.
    if talha_strong and not flags["ian_specific"] and own_conf < 0.45:
        return "talha_generic_semantic_fallback", talha_pred, meta

    # 7. Conservative default closer.
    if ian is not None:
        return "ian_default_closer", ian_pred, meta
    if talha_usable and talha_live:
        return "talha_last_resort", talha_pred, meta
    return "ours_last_resort", own_pred, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the final routed prediction file from our model, Ian, and Talha.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--ours", type=Path, required=True)
    parser.add_argument("--ours-explanations", type=Path, required=True)
    parser.add_argument("--ours-schema", type=Path, required=True)
    parser.add_argument("--ian", type=Path, required=True)
    parser.add_argument("--talha", type=Path, required=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    questions = load_json(args.questions)
    our_predictions = load_json(args.ours)
    with args.ours_explanations.open() as fh:
        explanations = [json.loads(line) for line in fh if line.strip()]
    question_schema = load_json(args.ours_schema)
    ian_predictions = load_json(args.ian)
    talha_predictions = load_json(args.talha) if args.talha and args.talha.exists() else []

    own_meta = build_own_meta(questions, our_predictions, explanations, question_schema)
    ian_map = build_prediction_map(ian_predictions)
    talha_map = build_prediction_map(talha_predictions)
    batch_stats = build_batch_stats(questions, own_meta, ian_map, talha_map)

    routed = []
    route_counts = Counter()
    per_question_route = defaultdict(Counter)
    for row in questions:
        k = key_for(row)
        source, prediction, meta = choose_route(
            question=row,
            own=own_meta[k],
            talha=talha_map.get(k),
            ian=ian_map.get(k),
            batch_stat=batch_stats.get(k[2], {}),
        )
        out_row = dict(row)
        out_row["predicted_answer"] = prediction
        out_row["router_source"] = source
        out_row["router_meta"] = meta
        routed.append(out_row)
        route_counts[source] += 1
        per_question_route[row["question_id"]][source] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(routed, indent=2))
    report = {
        "rows": len(routed),
        "route_counts": dict(route_counts),
        "per_question_route": {qid: dict(counter) for qid, counter in sorted(per_question_route.items())},
    }
    args.report.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
