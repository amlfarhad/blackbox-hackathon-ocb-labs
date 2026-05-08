from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from build_final_anchor_overlay import (
    ROOT,
    label_value,
    load_label_rows,
)


INCOME_PENALTY = {
    "Less than $30,000": 0.0,
    "$30,000-$50,000": 0.03,
    "$50,000-$75,000": 0.06,
    "$75,000-$100,000": 0.09,
    "$100,000 or more": 0.12,
}


def support_score(label: str) -> float:
    mapping = {
        "Strongly support": 1.0,
        "Somewhat support": 0.75,
        "Neither oppose nor support": 0.5,
        "Somewhat oppose": 0.25,
        "Strongly oppose": 0.0,
    }
    return mapping.get(str(label or "").strip(), 0.5)


def map_five_point(score: float, labels: list[str]) -> str:
    if score >= 0.875:
        return labels[0]
    if score >= 0.625:
        return labels[1]
    if score >= 0.375:
        return labels[2]
    if score >= 0.125:
        return labels[3]
    return labels[4]


def t16_answer(labels: dict[str, str]) -> str:
    value = support_score(label_value(labels, "False Cons. self _6"))
    return {
        1.0: "5 - Strongly disagree",
        0.75: "4 - Disagree",
        0.5: "3 - Neither agree nor disagree",
        0.25: "2 - Agree",
        0.0: "1 - Strongly agree",
    }.get(value, "3 - Neither agree nor disagree")


def t18_answer(labels: dict[str, str], mode: str) -> str:
    score = (
        support_score(label_value(labels, "False Cons. self _4"))
        + support_score(label_value(labels, "False Cons. self _8"))
    ) / 2.0
    if mode == "balanced":
        score -= INCOME_PENALTY.get(label_value(labels, "Q21"), 0.04) * 0.67
    return map_five_point(
        score,
        [
            "1 - I strongly agree the government should improve living standards",
            "2",
            "3 - I agree with both answers",
            "4",
            "5 - I strongly agree that people should take care of themselves",
        ],
    )


def t19_answer(labels: dict[str, str], mode: str) -> str:
    score = (
        support_score(label_value(labels, "False Cons. self _4"))
        + support_score(label_value(labels, "False Cons. self _5"))
        + support_score(label_value(labels, "False Cons. self _8"))
    ) / 3.0
    if mode == "balanced":
        score -= INCOME_PENALTY.get(label_value(labels, "Q21"), 0.04)
    return map_five_point(
        score,
        [
            "1 - Very willing",
            "2 - Fairly willing",
            "3 - Neither willing nor unwilling",
            "4 - Fairly unwilling",
            "5 - Very unwilling",
        ],
    )


def policy_answer(qid: str, labels: dict[str, str], mode: str) -> str | None:
    if qid == "T16":
        return t16_answer(labels)
    if qid == "T18":
        return t18_answer(labels, mode)
    if qid == "T19":
        return t19_answer(labels, mode)
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-predictions", required=True)
    parser.add_argument("--mode", choices=["balanced", "aggressive"], default="balanced")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-json", required=True)
    args = parser.parse_args()

    base_rows = json.loads(Path(args.base_predictions).read_text())
    labels_by_person = load_label_rows(ROOT / "survey_1_labels.csv")

    changed = 0
    changed_by_qid = Counter()
    out_rows = []
    for row in base_rows:
        qid = row["question_id"]
        if qid not in {"T16", "T18", "T19"}:
            out_rows.append(row)
            continue

        pid = str(row["person_id"]).strip().lower()
        labels = labels_by_person.get(pid, {})
        new_answer = policy_answer(qid, labels, args.mode)
        if new_answer is None:
            out_rows.append(row)
            continue

        new_row = dict(row)
        if new_answer != row["predicted_answer"]:
            changed += 1
            changed_by_qid[qid] += 1
        new_row["predicted_answer"] = new_answer
        out_rows.append(new_row)

    Path(args.output_json).write_text(json.dumps(out_rows, indent=2))
    report = {
        "base_predictions": args.base_predictions,
        "mode": args.mode,
        "output_json": args.output_json,
        "changed_rows": changed,
        "changed_by_qid": dict(changed_by_qid),
        "distributions": {
            qid: dict(Counter(r["predicted_answer"] for r in out_rows if r["question_id"] == qid))
            for qid in ("T16", "T18", "T19")
        },
    }
    Path(args.report_json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
