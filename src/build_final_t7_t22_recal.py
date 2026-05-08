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
    support_score,
)


def recal_t7(labels: dict[str, str], profile: dict[str, str]) -> str:
    age = age_score(label_value(labels, "Q13"))
    income = income_score(label_value(labels, "Q21"))
    neuro = profile_value(profile, "pct__neuroticism")
    cons = profile_value(profile, "pct__conscientiousness")
    employment = label_value(labels, "Q24")
    score = clamp(
        0.62
        - 0.28 * age
        - 0.30 * neuro
        + 0.16 * cons
        + 0.10 * (employment in {"Full-time employment", "Self-employed"})
        + 0.06 * (income >= 0.75),
        0.0,
        1.0,
    )
    if score >= 0.82:
        return "1 - Excellent"
    if score >= 0.62:
        return "2 - Good"
    if score >= 0.36:
        return "3 - Fair"
    return "4 - Poor"


def recal_t22(labels: dict[str, str]) -> str:
    age = age_score(label_value(labels, "Q13"))
    income = income_score(label_value(labels, "Q21"))
    education = education_score(label_value(labels, "Q14"))
    score = clamp(
        0.72 * education
        + 0.18 * income
        + 0.06 * (label_value(labels, "Q17") == "Married")
        + 0.04 * (age >= 0.7),
        0.0,
        1.0,
    )
    if score >= 0.90:
        return "6 - Postgraduate degree"
    if score >= 0.74:
        return "5 - College graduate / some postgraduate"
    if score >= 0.54:
        return "4 - Associate's degree"
    if score >= 0.36:
        return "3 - Some college, no degree"
    if score >= 0.18:
        return "2 - High school graduate"
    return "1 - Less than high school"


def recal_t20(labels: dict[str, str], profile: dict[str, str]) -> str:
    ideology = ideology_score(label_value(labels, "Q22"))
    party = party_score(label_value(labels, "Q20"))
    religion = attendance_score(label_value(labels, "Q19"))
    income = income_score(label_value(labels, "Q21"))
    cons = profile_value(profile, "pct__conscientiousness")
    agree = profile_value(profile, "pct__agreeableness")
    neuro = profile_value(profile, "pct__neuroticism")
    risk = profile_value(profile, "pct__riskaversion")
    trust_sender = profile_value(profile, "pct__trustgame_sender")
    trust_receiver = profile_value(profile, "pct__trustgame_receiver")
    med4 = support_score(label_value(labels, "False Cons. self _4"))
    med5 = support_score(label_value(labels, "False Cons. self _5"))
    fam7 = support_score(label_value(labels, "False Cons. self _7"))
    tax8 = support_score(label_value(labels, "False Cons. self _8"))
    welfare = clamp((med4 + med5 + fam7 + tax8 + ideology) / 5.0, 0.0, 1.0)
    conservative = clamp((1.0 - ideology + 1.0 - party + religion) / 3.0, 0.0, 1.0)
    trust_people = clamp((agree + trust_sender + trust_receiver - risk * 0.35 - neuro * 0.15), 0.0, 1.0)
    score = clamp(
        0.40 * conservative
        + 0.20 * cons
        + 0.15 * income
        + 0.10 * (1.0 - welfare)
        + 0.15 * (1.0 - trust_people),
        0.0,
        1.0,
    )
    if score >= 0.64:
        return "1 - Hard work most important"
    if score >= 0.36:
        return "2 - Hard work and luck are equally important"
    return "3 - Luck or help from other people most important"


def recal_t24(labels: dict[str, str], profile: dict[str, str]) -> str:
    ideology = ideology_score(label_value(labels, "Q22"))
    party = party_score(label_value(labels, "Q20"))
    religion = attendance_score(label_value(labels, "Q19"))
    age = age_score(label_value(labels, "Q13"))
    risk = profile_value(profile, "pct__riskaversion")
    desir = profile_value(profile, "pct__socialdesirability")
    selfmon = profile_value(profile, "pct__selfmonitor")
    open_ = profile_value(profile, "pct__openness")
    conservative = clamp((1.0 - ideology + 1.0 - party + religion) / 3.0, 0.0, 1.0)
    score = clamp(
        0.35 * conservative
        + 0.20 * age
        + 0.15 * risk
        + 0.10 * selfmon
        + 0.10 * desir
        - 0.10 * open_,
        0.0,
        1.0,
    )
    if score >= 0.70:
        return "1 - Strongly agree"
    if score >= 0.55:
        return "2 - Agree"
    if score >= 0.38:
        return "3 - Neither agree or disagree"
    if score >= 0.18:
        return "4 - Disagree"
    return "5 - Strongly disagree"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-predictions", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-json", required=True)
    args = parser.parse_args()

    base_rows = json.loads(Path(args.base_predictions).read_text())
    labels_by_person = load_label_rows(ROOT / "survey_1_labels.csv")
    profiles_by_person = load_profile_rows(ROOT / "outputs/final_ian_profiles_hinted.csv")

    out_rows = []
    changed = 0
    changed_by_qid = Counter()
    for row in base_rows:
        qid = row["question_id"]
        if qid not in {"T7", "T20", "T22", "T24"}:
            out_rows.append(row)
            continue
        pid = str(row["person_id"]).strip().lower()
        labels = labels_by_person.get(pid, {})
        profile = profiles_by_person.get(pid, {})
        if not labels:
            out_rows.append(row)
            continue
        if qid == "T7":
            new_answer = recal_t7(labels, profile)
        elif qid == "T20":
            new_answer = recal_t20(labels, profile)
        elif qid == "T22":
            new_answer = recal_t22(labels)
        else:
            new_answer = recal_t24(labels, profile)
        new_row = dict(row)
        if new_answer != row["predicted_answer"]:
            changed += 1
            changed_by_qid[qid] += 1
        new_row["predicted_answer"] = new_answer
        out_rows.append(new_row)

    Path(args.output_json).write_text(json.dumps(out_rows, indent=2))
    report = {
        "base_predictions": args.base_predictions,
        "output_json": args.output_json,
        "changed_rows": changed,
        "changed_by_qid": dict(changed_by_qid),
        "distributions": {
            qid: dict(Counter(r["predicted_answer"] for r in out_rows if r["question_id"] == qid))
            for qid in ("T7", "T20", "T22", "T24")
        },
    }
    Path(args.report_json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
