from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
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


def softmax(scores: list[float], temperature: float = 1.0) -> list[float]:
    if not scores:
        return []
    temperature = max(temperature, 1e-6)
    shifted = [s / temperature for s in scores]
    top = max(shifted)
    exps = [math.exp(s - top) for s in shifted]
    total = sum(exps)
    if total <= 0:
        return [1.0 / len(scores)] * len(scores)
    return [v / total for v in exps]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def leading_number(text: str) -> str | None:
    m = re.match(r"^\s*(\d+)\b", str(text or ""))
    return m.group(1) if m else None


def resolve_option_label(prediction, options: list[str]) -> str | None:
    pred = str(prediction).strip()
    if not pred or not options:
        return None
    for option in options:
        if pred == option:
            return option
    pred_norm = normalize_text(pred)
    by_norm = {normalize_text(opt): opt for opt in options}
    if pred_norm in by_norm:
        return by_norm[pred_norm]
    pred_num = leading_number(pred)
    if pred_num:
        for option in options:
            if leading_number(option) == pred_num:
                return option
    for option in options:
        opt_num = leading_number(option)
        if opt_num and pred_norm == normalize_text(opt_num):
            return option
    return None


def parse_numeric_prediction(value) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    m = re.search(r"-?\d+(?:\.\d+)?", text)
    if not m:
        return None
    return float(m.group(0))


def row_key(row: dict) -> tuple[str, str]:
    return str(row["person_id"]).strip().lower(), question_signature_key(
        row.get("question_id"),
        row.get("question_text"),
        row.get("context"),
        row.get("options"),
    )


def load_json_rows(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def load_ours_explanations(path: Path) -> dict[tuple[str, str], dict]:
    out = {}
    with path.open() as fh:
        for line in fh:
            row = json.loads(line)
            out[(str(row["person_id"]).strip().lower(), str(row["question_key"]).strip())] = row
    return out


def question_family(question: dict, hint_row: dict | None) -> str:
    qtext = str(question.get("question_text") or "").strip().lower()
    context = str(question.get("context") or "").strip().lower()
    options = question.get("options")
    if isinstance(options, str) and "0 to 100" in options.lower():
        return "source_trust_numeric"
    if "if you were to see the above article on social media" in qtext:
        return "article_share"
    if qtext in {"headline", "source"} or "content type" in qtext or "political lean" in qtext or "number of likes" in qtext:
        if isinstance(options, list) and options and "important" in str(options[0]).lower():
            return "cue_importance"
        return "cue_accuracy"
    if "would you ever consider sharing news like you saw in the study today on social media" in qtext:
        return "binary_share"
    if "funny, amusing, or entertaining" in qtext:
        return "humor"
    if "accurate and unbiased" in qtext:
        return "accuracy_norm"
    if "verifiably correct" in qtext and "entertaining" in qtext:
        return "correctness_tradeoff"
    if "headline:" in qtext or "headline:" in context:
        return "article_share"
    response_type = str((hint_row or {}).get("response_type") or "").strip().lower()
    if any(token in qtext for token in ["vote", "biden", "trump", "immigr", "black people", "government", "taxes", "major companies", "press in this country", "can trust", "can't be too careful"]):
        return "political_institutional"
    if any(token in qtext for token in ["health", "work", "student", "volunteer", "internet", "own your home", "business or a farm", "financially", "father completed", "area where you currently live"]):
        return "background_structured"
    if response_type in {"ordinal", "likert"}:
        return "background_ordered"
    return "background_structured"


BASE_WEIGHTS = {
    "background_structured": {"ours": 0.12, "ian": 0.88, "talha": 0.00},
    "background_ordered": {"ours": 0.16, "ian": 0.82, "talha": 0.02},
    "political_institutional": {"ours": 0.14, "ian": 0.82, "talha": 0.04},
    "article_share": {"ours": 0.20, "ian": 0.62, "talha": 0.18},
    "cue_importance": {"ours": 0.22, "ian": 0.60, "talha": 0.18},
    "cue_accuracy": {"ours": 0.22, "ian": 0.60, "talha": 0.18},
    "binary_share": {"ours": 0.20, "ian": 0.60, "talha": 0.20},
    "humor": {"ours": 0.18, "ian": 0.58, "talha": 0.24},
    "accuracy_norm": {"ours": 0.18, "ian": 0.62, "talha": 0.20},
    "correctness_tradeoff": {"ours": 0.18, "ian": 0.60, "talha": 0.22},
    "source_trust_numeric": {"ours": 0.18, "ian": 0.72, "talha": 0.10},
}


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, v) for v in weights.values())
    if total <= 0:
        return {k: 1.0 / len(weights) for k in weights}
    return {k: max(0.0, v) / total for k, v in weights.items()}


def adjusted_weights(
    family: str,
    our_expl: dict | None,
    ian_row: dict | None,
    talha_row: dict | None,
    hint_row: dict | None,
    talha_valid: bool,
) -> dict[str, float]:
    weights = dict(BASE_WEIGHTS[family])
    our_conf = float((our_expl or {}).get("confidence", 0.45) or 0.45)
    empirical = float((hint_row or {}).get("empirical_signal_strength", 0.0) or 0.0)
    ian_conf = float((ian_row or {}).get("ian_confidence", 0.55) or 0.55)
    talha_conf = float((talha_row or {}).get("prediction_confidence", 0.45) or 0.45)

    weights["ours"] *= 0.8 + 0.45 * our_conf + 0.35 * empirical
    weights["ian"] *= 0.9 + 0.35 * ian_conf
    if talha_valid:
        weights["talha"] *= 0.75 + 0.45 * talha_conf
    else:
        weights["talha"] = 0.0

    if empirical >= 0.12 and family in {"background_structured", "background_ordered", "political_institutional"}:
        weights["ours"] += 0.08
        weights["ian"] -= 0.04

    if family in {"cue_accuracy", "cue_importance", "article_share", "binary_share", "humor", "accuracy_norm", "correctness_tradeoff"} and talha_valid and talha_conf >= 0.52:
        weights["talha"] += 0.04
        weights["ian"] -= 0.04

    if family == "source_trust_numeric":
        weights["ian"] *= 1.06
        weights["talha"] *= 0.75

    if not talha_valid or talha_conf < 0.46:
        weights["ian"] += weights["talha"] * 0.8
        weights["ours"] += weights["talha"] * 0.2
        weights["talha"] = 0.0

    return normalize_weights(weights)


def our_option_distribution(our_expl: dict | None, options: list[str]) -> dict[str, float]:
    if not our_expl:
        return {}
    scores = our_expl.get("option_scores") or []
    if not isinstance(scores, list) or not scores:
        chosen = resolve_option_label(our_expl.get("predicted_answer"), options)
        return {chosen: 1.0} if chosen else {}
    option_to_score = {}
    for item in scores:
        option = str(item.get("option") or "")
        option_to_score[option] = float(item.get("total_score", 0.0) or 0.0)
    ordered_scores = [option_to_score.get(opt, -8.0) for opt in options]
    probs = softmax(ordered_scores, temperature=0.55)
    return {opt: prob for opt, prob in zip(options, probs)}


def peaked_distribution(chosen: str | None, options: list[str], confidence: float, ordered: bool) -> dict[str, float]:
    if not chosen or chosen not in options:
        return {}
    idx = options.index(chosen)
    if not ordered or len(options) <= 2:
        return {opt: (1.0 if opt == chosen else 0.0) for opt in options}
    spread = clamp(0.42 - 0.28 * confidence, 0.08, 0.35)
    out = {}
    for j, opt in enumerate(options):
        dist = abs(j - idx)
        out[opt] = math.exp(-((dist / max(spread * len(options), 0.65)) ** 2))
    total = sum(out.values()) or 1.0
    return {opt: val / total for opt, val in out.items()}


def combine_option_distributions(
    options: list[str],
    family: str,
    weights: dict[str, float],
    our_expl: dict | None,
    ian_row: dict | None,
    talha_row: dict | None,
):
    ordered = family not in {"background_structured"}
    final = {opt: 0.0 for opt in options}

    our_dist = our_option_distribution(our_expl, options)
    if our_dist:
        for opt, prob in our_dist.items():
            if opt in final:
                final[opt] += weights["ours"] * prob

    ian_choice = resolve_option_label((ian_row or {}).get("predicted_answer"), options)
    ian_conf = float((ian_row or {}).get("ian_confidence", 0.55) or 0.55)
    ian_dist = peaked_distribution(ian_choice, options, ian_conf, ordered)
    for opt, prob in ian_dist.items():
        final[opt] += weights["ian"] * prob

    talha_choice = resolve_option_label((talha_row or {}).get("predicted_answer"), options)
    talha_conf = float((talha_row or {}).get("prediction_confidence", 0.45) or 0.45)
    talha_dist = peaked_distribution(talha_choice, options, talha_conf, ordered)
    for opt, prob in talha_dist.items():
        final[opt] += weights["talha"] * prob

    ian_choice = resolve_option_label((ian_row or {}).get("predicted_answer"), options)
    our_choice = resolve_option_label((our_expl or {}).get("predicted_answer"), options)
    talha_choice = resolve_option_label((talha_row or {}).get("predicted_answer"), options)

    if ian_choice and our_choice == talha_choice and our_choice and our_choice != ian_choice:
        if family in {"article_share", "cue_importance", "cue_accuracy", "binary_share", "humor", "accuracy_norm", "correctness_tradeoff"}:
            final[our_choice] += 0.08
        else:
            final[ian_choice] += 0.04

    if ian_choice and our_choice == ian_choice:
        final[ian_choice] += 0.04
    if ian_choice and talha_choice == ian_choice:
        final[ian_choice] += 0.03

    winner = max(final.items(), key=lambda kv: kv[1])[0]
    sorted_votes = sorted(final.items(), key=lambda kv: kv[1], reverse=True)
    if ian_choice and winner != ian_choice and len(sorted_votes) > 1:
        margin = sorted_votes[0][1] - sorted_votes[1][1]
        if margin < 0.08:
            winner = ian_choice
    return winner, final


def combine_numeric(
    weights: dict[str, float],
    our_row: dict | None,
    ian_row: dict | None,
    talha_row: dict | None,
):
    values = []
    for name, row in [("ours", our_row), ("ian", ian_row), ("talha", talha_row)]:
        raw = None if row is None else row.get("predicted_answer")
        num = parse_numeric_prediction(raw)
        if num is None:
            continue
        values.append((name, clamp(num, 0.0, 100.0), weights[name]))
    if not values:
        return 50, {}
    value_map = {name: num for name, num, _ in values}
    if "ian" in value_map:
        pred = value_map["ian"]
        if "ours" in value_map:
            pred += 0.22 * (value_map["ours"] - value_map["ian"])
        if "talha" in value_map:
            pred += 0.12 * (value_map["talha"] - value_map["ian"])
        if "ours" in value_map and "talha" in value_map:
            same_direction = (value_map["ours"] - value_map["ian"]) * (value_map["talha"] - value_map["ian"]) > 0
            if same_direction:
                pred += 0.08 * ((value_map["ours"] + value_map["talha"]) / 2.0 - value_map["ian"])
        return int(round(clamp(pred, 0.0, 100.0))), value_map
    total_w = sum(w for _, _, w in values) or 1.0
    pred = sum(num * w for _, num, w in values) / total_w
    return int(round(clamp(pred, 0.0, 100.0))), value_map


def main() -> None:
    ap = argparse.ArgumentParser(description="Blend our model, Ian, and Talha into a hybrid beast.")
    ap.add_argument("--questions-json", type=Path, default=ROOT / "final_test_questions.json")
    ap.add_argument("--ours-predictions", type=Path, default=ROOT / "outputs/final_ours_main_v3/predictions.json")
    ap.add_argument("--ours-explanations", type=Path, default=ROOT / "outputs/final_ours_main_v3/prediction_explanations.jsonl")
    ap.add_argument("--question-schema-json", type=Path, default=ROOT / "outputs/final_ours_main_v3/question_schema.json")
    ap.add_argument("--ian-predictions", type=Path, default=ROOT / "outputs/final_ian_predictions_hinted.json")
    ap.add_argument("--talha-predictions", type=Path, default=ROOT / "outputs/final_talha_predictions_offline_semantic.json")
    ap.add_argument("--semantic-hints-json", type=Path, default=ROOT / "outputs/final_offline_semantic_hints.json")
    ap.add_argument("--output-json", type=Path, required=True)
    ap.add_argument("--report-json", type=Path, required=True)
    args = ap.parse_args()

    questions = load_json_rows(args.questions_json)
    ours_rows = load_json_rows(args.ours_predictions)
    ian_rows = load_json_rows(args.ian_predictions)
    talha_rows = load_json_rows(args.talha_predictions)
    schema_rows = load_json_rows(args.question_schema_json)
    hint_rows = load_json_rows(args.semantic_hints_json)
    our_expls = load_ours_explanations(args.ours_explanations)

    our_map = {row_key(r): r for r in ours_rows}
    ian_map = {row_key(r): r for r in ian_rows}
    talha_map = {row_key(r): r for r in talha_rows}
    schema_map = {str(r.get("question_key") or ""): r for r in schema_rows}
    hint_map = {str(r.get("question_key") or ""): r for r in hint_rows}

    out_rows = []
    family_counts = Counter()
    model_primary = Counter()
    talha_used = 0
    our_used = 0
    ian_used = 0

    for question in questions:
        key = row_key(question)
        pid, qkey = key
        our_row = our_map.get(key)
        ian_row = ian_map.get(key)
        talha_row = talha_map.get(key)
        our_expl = our_expls.get((pid, qkey))
        hint_row = hint_map.get(qkey) or schema_map.get(qkey)
        family = question_family(question, hint_row)
        family_counts[family] += 1

        talha_valid = True
        if talha_row is None:
            talha_valid = False
        elif isinstance(question.get("options"), list):
            talha_valid = resolve_option_label(talha_row.get("predicted_answer"), [str(opt) for opt in question["options"]]) is not None
        else:
            talha_valid = parse_numeric_prediction(talha_row.get("predicted_answer")) is not None

        weights = adjusted_weights(family, our_expl, ian_row, talha_row, hint_row, talha_valid)
        top_model = max(weights.items(), key=lambda kv: kv[1])[0]
        model_primary[top_model] += 1
        talha_used += int(weights["talha"] > 0.18)
        our_used += int(weights["ours"] > 0.18)
        ian_used += int(weights["ian"] > 0.18)

        if isinstance(question.get("options"), str):
            blended_answer, numeric_debug = combine_numeric(weights, our_row, ian_row, talha_row)
            debug = {
                "question_key": qkey,
                "family": family,
                "weights": weights,
                "numeric_inputs": numeric_debug,
                "top_model": top_model,
            }
            predicted_answer = blended_answer
        else:
            options = [str(opt) for opt in question["options"]]
            predicted_answer, option_votes = combine_option_distributions(options, family, weights, our_expl, ian_row, talha_row)
            debug = {
                "question_key": qkey,
                "family": family,
                "weights": weights,
                "option_votes": {k: round(v, 6) for k, v in sorted(option_votes.items(), key=lambda kv: kv[1], reverse=True)},
                "top_model": top_model,
            }

        row = dict(question)
        row["predicted_answer"] = predicted_answer
        row["hybrid_debug"] = debug
        out_rows.append(row)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out_rows, indent=2))
    report = {
        "rows": len(out_rows),
        "family_counts": dict(family_counts),
        "primary_weight_leader_counts": dict(model_primary),
        "rows_with_meaningful_our_weight": our_used,
        "rows_with_meaningful_ian_weight": ian_used,
        "rows_with_meaningful_talha_weight": talha_used,
        "files": {
            "questions": str(args.questions_json),
            "ours_predictions": str(args.ours_predictions),
            "ours_explanations": str(args.ours_explanations),
            "ian_predictions": str(args.ian_predictions),
            "talha_predictions": str(args.talha_predictions),
            "semantic_hints": str(args.semantic_hints_json),
        },
    }
    args.report_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
