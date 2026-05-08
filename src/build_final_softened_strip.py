from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def qkey(row: dict) -> tuple:
    return (
        row.get("person_id"),
        row.get("question_id"),
        row.get("context"),
        row.get("question_text"),
        tuple(str(x) for x in row.get("options", [])),
    )


def answer_num(answer: str) -> int:
    return int(str(answer).split(" - ", 1)[0])


def answer_side(answer: str) -> str:
    return "low" if answer_num(answer) <= 3 else "high"


def should_replace(base_answer: str, donor_answer: str, mode: str) -> bool:
    if base_answer == donor_answer:
        return False
    if answer_side(base_answer) != answer_side(donor_answer):
        return False
    if mode == "same-side":
        return True
    if mode == "tail-soften":
        return answer_num(base_answer) in {1, 6}
    raise ValueError(f"Unsupported mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-predictions", required=True)
    parser.add_argument("--replacement-predictions", required=True)
    parser.add_argument("--qids", nargs="+", required=True)
    parser.add_argument("--mode", choices=["same-side", "tail-soften"], default="tail-soften")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-json", required=True)
    args = parser.parse_args()

    qids = set(args.qids)
    base_rows = json.loads(Path(args.base_predictions).read_text())
    repl_rows = json.loads(Path(args.replacement_predictions).read_text())
    repl_by_key = {qkey(row): row for row in repl_rows}

    changed = 0
    changed_by_qid = Counter()
    changed_examples: list[dict] = []
    out_rows = []
    for row in base_rows:
        if row.get("question_id") not in qids:
            out_rows.append(row)
            continue

        repl = repl_by_key.get(qkey(row))
        if repl is None:
            out_rows.append(row)
            continue

        base_answer = row.get("predicted_answer")
        donor_answer = repl.get("predicted_answer")
        if should_replace(base_answer, donor_answer, args.mode):
            new_row = dict(row)
            new_row["predicted_answer"] = donor_answer
            out_rows.append(new_row)
            changed += 1
            changed_by_qid[row["question_id"]] += 1
            if len(changed_examples) < 25:
                changed_examples.append(
                    {
                        "person_id": row.get("person_id"),
                        "question_id": row.get("question_id"),
                        "base_answer": base_answer,
                        "replacement_answer": donor_answer,
                    }
                )
            continue

        out_rows.append(row)

    Path(args.output_json).write_text(json.dumps(out_rows, indent=2))
    Path(args.report_json).write_text(
        json.dumps(
            {
                "base_predictions": args.base_predictions,
                "replacement_predictions": args.replacement_predictions,
                "mode": args.mode,
                "qids": sorted(qids),
                "changed_rows": changed,
                "changed_by_qid": dict(changed_by_qid),
                "changed_examples": changed_examples,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
