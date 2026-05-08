from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from build_final_anchor_overlay import (
    ROOT,
    age_score,
    attendance_score,
    clamp,
    education_score,
    ideology_score,
    income_score,
    label_value,
    load_label_rows,
    load_profile_rows,
    party_score,
    profile_value,
)


def trust_score(labels: dict[str, str], profile: dict[str, str]) -> float:
    agree = profile_value(profile, "pct__agreeableness")
    neuro = profile_value(profile, "pct__neuroticism")
    risk = profile_value(profile, "pct__riskaversion")
    desir = profile_value(profile, "pct__socialdesirability")
    trust_sender = profile_value(profile, "pct__trustgame_sender")
    trust_receiver = profile_value(profile, "pct__trustgame_receiver")
    cons = profile_value(profile, "pct__conscientiousness")
    open_ = profile_value(profile, "pct__openness")
    ideology = ideology_score(label_value(labels, "Q22"))
    party = party_score(label_value(labels, "Q20"))
    religion = attendance_score(label_value(labels, "Q19"))
    income = income_score(label_value(labels, "Q21"))
    education = education_score(label_value(labels, "Q14"))
    age = age_score(label_value(labels, "Q13"))

    return clamp(
        0.30 * agree
        + 0.18 * trust_sender
        + 0.12 * trust_receiver
        + 0.08 * desir
        + 0.06 * cons
        + 0.04 * open_
        + 0.04 * ideology
        + 0.03 * party
        + 0.03 * education
        + 0.02 * income
        + 0.02 * age
        + 0.01 * religion
        - 0.18 * risk
        - 0.15 * neuro,
        0.0,
        1.0,
    )


def map_trust(score: float) -> str:
    if score < 0.35:
        return "2 - Can't be too careful"
    if score < 0.55:
        return "3 - Depends"
    return "1 - Can trust"


def map_fairness(score: float) -> str:
    if score < 0.32:
        return "1 - Would take advantage of you"
    if score < 0.52:
        return "3 - It depends"
    return "2 - Would try to be fair"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-predictions", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-json", required=True)
    args = parser.parse_args()

    base_rows = json.loads(Path(args.base_predictions).read_text())
    labels_by_person = load_label_rows(ROOT / "survey_1_labels.csv")
    profiles_by_person = load_profile_rows(ROOT / "outputs/final_ian_profiles_hinted.csv")

    changed = 0
    by_qid = Counter()
    out_rows = []
    for row in base_rows:
        qid = row["question_id"]
        if qid not in {"T12", "T21"}:
            out_rows.append(row)
            continue
        pid = str(row["person_id"]).strip().lower()
        labels = labels_by_person.get(pid, {})
        profile = profiles_by_person.get(pid, {})
        score = trust_score(labels, profile)
        new_answer = map_trust(score) if qid == "T12" else map_fairness(score)
        new_row = dict(row)
        if new_answer != row["predicted_answer"]:
            changed += 1
            by_qid[qid] += 1
        new_row["predicted_answer"] = new_answer
        out_rows.append(new_row)

    Path(args.output_json).write_text(json.dumps(out_rows, indent=2))
    report = {
        "base_predictions": args.base_predictions,
        "output_json": args.output_json,
        "changed_rows": changed,
        "changed_by_qid": dict(by_qid),
        "distributions": {
            qid: dict(Counter(r["predicted_answer"] for r in out_rows if r["question_id"] == qid))
            for qid in ("T12", "T21")
        },
    }
    Path(args.report_json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
