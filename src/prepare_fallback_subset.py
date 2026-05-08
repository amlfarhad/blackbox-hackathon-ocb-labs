from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load_json(path: Path):
    return json.loads(path.read_text())


def key_for(row: dict) -> tuple[str, str]:
    return (str(row["person_id"]).strip().lower(), str(row["question_id"]).strip())


def build_prediction_map(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {key_for(row): row for row in rows}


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
            "confidence": float(exp.get("confidence", schema.get("confidence", 0.0)) or 0.0),
            "margin": float(margin),
            "matched_domains": exp.get("matched_domains", schema.get("matched_domains", [])) or [],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the uncertain-row subset for Ian/Talha fallback scoring.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--ours", type=Path, required=True)
    parser.add_argument("--ours-explanations", type=Path, required=True)
    parser.add_argument("--ours-schema", type=Path, required=True)
    parser.add_argument("--confidence-threshold", type=float, default=0.70)
    parser.add_argument("--margin-threshold", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    questions = load_json(args.questions)
    own_predictions = load_json(args.ours)
    with args.ours_explanations.open() as fh:
        explanations = [json.loads(line) for line in fh if line.strip()]
    question_schema = load_json(args.ours_schema)

    own_meta = build_own_meta(questions, own_predictions, explanations, question_schema)
    subset = []
    route_reasons = Counter()
    per_question = Counter()
    for row in questions:
        meta = own_meta[key_for(row)]
        if meta["confidence"] < args.confidence_threshold:
            subset.append(row)
            route_reasons["low_confidence"] += 1
            per_question[row["question_id"]] += 1
            continue
        if meta["margin"] < args.margin_threshold:
            subset.append(row)
            route_reasons["low_margin"] += 1
            per_question[row["question_id"]] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(subset, indent=2))
    args.report.write_text(
        json.dumps(
            {
                "rows_total": len(questions),
                "rows_subset": len(subset),
                "share_subset": round(len(subset) / len(questions), 4) if questions else 0.0,
                "thresholds": {
                    "confidence": args.confidence_threshold,
                    "margin": args.margin_threshold,
                },
                "reasons": dict(route_reasons),
                "per_question": dict(sorted(per_question.items())),
            },
            indent=2,
        )
    )
    print(
        json.dumps(
            {
                "rows_total": len(questions),
                "rows_subset": len(subset),
                "share_subset": round(len(subset) / len(questions), 4) if questions else 0.0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
