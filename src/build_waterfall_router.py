from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
OURS_CONFIDENCE_TRUST = 0.70
OURS_MARGIN_TRUST = 0.0
IAN_VALIDATION_TOL = 1.0
TALHA_CONFIDENCE_FALLBACK = 0.75
TALHA_ALIGNMENT_TOL = 1.0
TALHA_TRIGGER_CONFIDENCE_MAX = 0.25
TALHA_TRIGGER_DOMAIN_COUNT_MAX = 1
OURS_DOMAIN_COUNT_TRUST = 2
OURS_VALIDATED_CONFIDENCE_TRUST = 0.78


def load_json(path: Path):
    return json.loads(path.read_text())


def key_for(row: dict) -> tuple[str, str]:
    return (str(row["person_id"]).strip().lower(), str(row["question_id"]).strip())


def build_prediction_map(rows: list[dict]) -> dict[tuple[str, str], dict]:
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


def build_own_meta(
    questions: list[dict],
    own_predictions: list[dict],
    explanations: list[dict],
    question_schema: list[dict],
) -> dict[tuple[str, str], dict]:
    pred_map = build_prediction_map(own_predictions)
    exp_map = {(str(r["person_id"]).strip().lower(), str(r["question_id"]).strip()): r for r in explanations}
    schema_map = {str(r["question_id"]).strip(): r for r in question_schema}

    out = {}
    for row in questions:
        k = key_for(row)
        pred = pred_map[k]
        exp = exp_map.get(k, {})
        schema = schema_map.get(k[1], {})
        option_scores = exp.get("option_scores", []) or []
        sorted_scores = sorted(
            [float(opt.get("total_score", 0.0)) for opt in option_scores],
            reverse=True,
        )
        margin = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) >= 2 else 0.0
        out[k] = {
            "prediction": pred.get("predicted_answer"),
            "prediction_numeric": parse_numeric_answer(pred.get("predicted_answer")),
            "confidence": float(exp.get("confidence", schema.get("confidence", 0.0)) or 0.0),
            "matched_domains": exp.get("matched_domains", schema.get("matched_domains", [])) or [],
            "margin": float(margin),
        }
    return out


def choose_route(own: dict, talha: dict | None, ian: dict | None) -> tuple[str, object, dict]:
    own_conf = float(own.get("confidence", 0.0))
    own_margin = float(own.get("margin", 0.0))
    own_domains = own.get("matched_domains", []) or []
    own_pred = own.get("prediction")
    own_numeric = own.get("prediction_numeric")
    talha_pred = talha.get("predicted_answer") if talha is not None else None
    talha_conf = float(talha.get("prediction_confidence", 0.0) or 0.0) if talha is not None else 0.0
    talha_numeric = parse_numeric_answer(talha_pred) if talha is not None else None
    ian_pred = ian.get("predicted_answer") if ian is not None else None
    ian_numeric = parse_numeric_answer(ian_pred) if ian is not None else None

    def close(a, b, tol):
        return a is not None and b is not None and abs(a - b) <= tol

    # Requested architecture:
    # 1. Our model answers first.
    # 2. Ian validates / overrides only when our signal is weak or meaningfully disagrees.
    # 3. Talha is the last semantic rescue path.
    own_domain_count = len(own_domains)

    if (
        own_conf >= OURS_CONFIDENCE_TRUST
        and own_margin >= OURS_MARGIN_TRUST
        and own_domain_count >= OURS_DOMAIN_COUNT_TRUST
    ):
        return (
            "ours_direct",
            own_pred,
            {
                "own_confidence": own_conf,
                "own_margin": own_margin,
                "own_domains": own_domains,
                "own_domain_count": own_domain_count,
            },
        )

    if (
        ian is not None
        and own_conf >= OURS_VALIDATED_CONFIDENCE_TRUST
        and own_domain_count >= OURS_DOMAIN_COUNT_TRUST
        and close(own_numeric, ian_numeric, IAN_VALIDATION_TOL)
    ):
        return (
            "ours_validated_by_ian",
            own_pred,
            {
                "own_confidence": own_conf,
                "own_margin": own_margin,
                "own_domains": own_domains,
                "own_domain_count": own_domain_count,
                "ian_prediction": ian_pred,
                "ian_gap": abs(own_numeric - ian_numeric) if own_numeric is not None and ian_numeric is not None else None,
            },
        )

    talha_eligible = own_conf < TALHA_TRIGGER_CONFIDENCE_MAX and len(own_domains) <= TALHA_TRIGGER_DOMAIN_COUNT_MAX
    if talha is not None and talha_eligible and talha_conf >= TALHA_CONFIDENCE_FALLBACK:
        if close(own_numeric, talha_numeric, TALHA_ALIGNMENT_TOL):
            return (
                "ours_supported_by_talha",
                own_pred,
                {
                    "own_confidence": own_conf,
                    "own_margin": own_margin,
                    "own_domains": own_domains,
                    "own_domain_count": own_domain_count,
                    "talha_eligible": talha_eligible,
                    "talha_confidence": talha_conf,
                    "talha_prediction": talha_pred,
                },
            )
        if ian is not None and close(ian_numeric, talha_numeric, TALHA_ALIGNMENT_TOL) and own_conf < OURS_CONFIDENCE_TRUST:
            return (
                "ian_supported_by_talha",
                ian_pred,
                {
                    "own_confidence": own_conf,
                    "own_margin": own_margin,
                    "own_domains": own_domains,
                    "own_domain_count": own_domain_count,
                    "talha_eligible": talha_eligible,
                    "talha_confidence": talha_conf,
                    "talha_prediction": talha_pred,
                    "ian_prediction": ian_pred,
                },
            )

    if ian is not None:
        return (
            "ian_validator_override",
            ian_pred,
            {
                "own_confidence": own_conf,
                "own_margin": own_margin,
                "own_domains": own_domains,
                "own_domain_count": own_domain_count,
                "talha_eligible": talha_eligible,
                "talha_confidence": talha_conf if talha else None,
                "ian_prediction": ian_pred,
                "ian_gap": abs(own_numeric - ian_numeric) if own_numeric is not None and ian_numeric is not None else None,
            },
        )

    if talha is not None:
        return (
            "talha_last_fallback",
            talha_pred,
            {
                "own_confidence": own_conf,
                "own_margin": own_margin,
                "own_domains": own_domains,
                "own_domain_count": own_domain_count,
                "talha_eligible": talha_eligible,
                "talha_confidence": talha_conf,
            },
        )

    return (
        "ours_last_resort",
        own_pred,
        {
            "own_confidence": own_conf,
            "own_margin": own_margin,
            "own_domains": own_domains,
            "own_domain_count": own_domain_count,
            "talha_eligible": talha_eligible,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build waterfall router predictions from the three hackathon models.")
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

    routed = []
    route_counts = Counter()
    per_question_route = {}
    for row in questions:
        k = key_for(row)
        source, prediction, meta = choose_route(
            own=own_meta[k],
            talha=talha_map.get(k),
            ian=ian_map.get(k),
        )
        out_row = dict(row)
        out_row["predicted_answer"] = prediction
        out_row["router_source"] = source
        out_row["router_meta"] = meta
        routed.append(out_row)
        route_counts[source] += 1
        per_question_route.setdefault(row["question_id"], Counter())[source] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(routed, indent=2))
    report = {
        "rows": len(routed),
        "route_counts": dict(route_counts),
        "per_question_route": {qid: dict(counter) for qid, counter in sorted(per_question_route.items())},
    }
    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
