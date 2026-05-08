#!/usr/bin/env python3
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__import__("os").environ.get("HACKATHON_OUTPUT_DIR", str(BASE_DIR / "outputs")))

ORDINAL_5 = {"L01", "L05", "L06", "L07", "L12"}
ORDINAL_6 = {"L04"}
ORDINAL_7 = {"L09"}
NUMERIC = {"L08"}


def parse_choice(ans):
    text = str(ans).strip()
    if text and text[0].isdigit():
        return int(text.split()[0])
    return None


def main():
    preds = json.load(open(OUTPUT_DIR / "benchmark_predictions.json"))
    gold = json.load(open(OUTPUT_DIR / "labeled_benchmark_answer_key.json"))
    pred_map = {(r["person_id"], r["question_id"]): r["predicted_answer"] for r in preds}

    total = 0
    exact = 0
    within1_total = 0
    within1_hit = 0
    numeric_mae = []
    per_question = {}

    for row in gold:
        key = (row["person_id"], row["question_id"])
        pred = pred_map.get(key)
        gold_ans = row["gold_answer"]
        qid = row["question_id"]
        total += 1
        qstats = per_question.setdefault(qid, {"n": 0, "exact": 0})
        qstats["n"] += 1

        if str(pred) == str(gold_ans) or parse_choice(pred) == parse_choice(gold_ans):
            exact += 1
            qstats["exact"] += 1

        if qid in ORDINAL_5 | ORDINAL_6 | ORDINAL_7:
            p = parse_choice(pred)
            g = parse_choice(gold_ans)
            if p is not None and g is not None:
                within1_total += 1
                if abs(p - g) <= 1:
                    within1_hit += 1
        elif qid in NUMERIC:
            if pred is not None:
                numeric_mae.append(abs(float(pred) - float(gold_ans)))

    report = {
        "total_items": total,
        "exact_match_accuracy": exact / total if total else 0.0,
        "ordinal_within_1_accuracy": within1_hit / within1_total if within1_total else 0.0,
        "numeric_mae": sum(numeric_mae) / len(numeric_mae) if numeric_mae else None,
        "per_question_exact_accuracy": {
            q: stats["exact"] / stats["n"] for q, stats in sorted(per_question.items())
        },
    }

    out = OUTPUT_DIR / "benchmark_metrics.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
