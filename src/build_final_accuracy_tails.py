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


def recal_t8(labels: dict[str, str], profile: dict[str, str], mode: str) -> str:
    age = age_score(label_value(labels, "Q13"))
    neuro = profile_value(profile, "pct__neuroticism")
    score = clamp(
        0.50 * (label_value(labels, "Q15") != "White")
        + 0.15 * (label_value(labels, "Q12") == "Female")
        + 0.15 * (age < 0.5)
        + 0.20 * neuro,
        0.0,
        1.0,
    )
    top = 0.90 if mode == "light" else 0.86
    if score >= top:
        return "1 - Almost every day"
    if score >= 0.78:
        return "2 - At least once a week"
    if score >= 0.60:
        return "3 - A few times a month"
    if score >= 0.42:
        return "4 - A few times a year"
    if score >= 0.22:
        return "5 - Less than once a year"
    return "6 - Never"


def recal_t13(labels: dict[str, str], profile: dict[str, str], mode: str) -> str:
    ideology = ideology_score(label_value(labels, "Q22"))
    party = party_score(label_value(labels, "Q20"))
    income = income_score(label_value(labels, "Q21"))
    cons = profile_value(profile, "pct__conscientiousness")
    desir = profile_value(profile, "pct__socialdesirability")
    score = clamp(0.35 * (1.0 - ideology) + 0.25 * income + 0.15 * cons + 0.10 * desir + 0.15 * party, 0.0, 1.0)
    top = 0.66 if mode == "light" else 0.62
    if score >= top:
        return "1 - A great deal"
    if score >= 0.36:
        return "2 - Only some"
    return "3 - Hardly any"


def recal_t14(labels: dict[str, str], profile: dict[str, str], mode: str) -> str:
    ideology = ideology_score(label_value(labels, "Q22"))
    party = party_score(label_value(labels, "Q20"))
    education = education_score(label_value(labels, "Q14"))
    open_ = profile_value(profile, "pct__openness")
    selfmon = profile_value(profile, "pct__selfmonitor")
    score = clamp(0.45 * ideology + 0.20 * education + 0.10 * open_ + 0.10 * selfmon - 0.20 * (1.0 - party), 0.0, 1.0)
    top = 0.66 if mode == "light" else 0.62
    if score >= top:
        return "1 - A great deal"
    if score >= 0.36:
        return "2 - Only some"
    return "3 - Hardly any"


def recal_t15(labels: dict[str, str], profile: dict[str, str], mode: str) -> str:
    ideology = ideology_score(label_value(labels, "Q22"))
    party = party_score(label_value(labels, "Q20"))
    religion = attendance_score(label_value(labels, "Q19"))
    age = age_score(label_value(labels, "Q13"))
    open_ = profile_value(profile, "pct__openness")
    conservative = clamp((1.0 - ideology + 1.0 - party + religion) / 3.0, 0.0, 1.0)
    score = clamp(
        0.45 * conservative
        + 0.20 * religion
        + 0.10 * age
        + 0.10 * (label_value(labels, "Q12") == "Male")
        - 0.10 * open_,
        0.0,
        1.0,
    )
    top = 0.75 if mode == "light" else 0.70
    agree = 0.62 if mode == "light" else 0.58
    if score >= top:
        return "1 - Strongly agree"
    if score >= agree:
        return "2 - Agree"
    if score >= 0.42:
        return "3 - Neither agree or disagree"
    if score >= 0.20:
        return "4 - Disagree"
    return "5 - Strongly disagree"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-predictions", required=True)
    parser.add_argument("--mode", choices=["light", "aggressive"], required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-json", required=True)
    args = parser.parse_args()

    mode = "light" if args.mode == "light" else "aggressive"
    base_rows = json.loads(Path(args.base_predictions).read_text())
    labels_by_person = load_label_rows(ROOT / "survey_1_labels.csv")
    profiles_by_person = load_profile_rows(ROOT / "outputs/final_ian_profiles_hinted.csv")

    out_rows = []
    changed = 0
    changed_by_qid = Counter()
    for row in base_rows:
        qid = row["question_id"]
        if qid not in {"T8", "T13", "T14", "T15"}:
            out_rows.append(row)
            continue
        pid = str(row["person_id"]).strip().lower()
        labels = labels_by_person.get(pid, {})
        profile = profiles_by_person.get(pid, {})
        if qid == "T8":
            new_answer = recal_t8(labels, profile, mode)
        elif qid == "T13":
            new_answer = recal_t13(labels, profile, mode)
        elif qid == "T14":
            new_answer = recal_t14(labels, profile, mode)
        else:
            new_answer = recal_t15(labels, profile, mode)
        new_row = dict(row)
        if new_answer != row["predicted_answer"]:
            changed += 1
            changed_by_qid[qid] += 1
        new_row["predicted_answer"] = new_answer
        out_rows.append(new_row)

    Path(args.output_json).write_text(json.dumps(out_rows, indent=2))
    report = {
        "base_predictions": args.base_predictions,
        "mode": mode,
        "output_json": args.output_json,
        "changed_rows": changed,
        "changed_by_qid": dict(changed_by_qid),
        "distributions": {
            qid: dict(Counter(r["predicted_answer"] for r in out_rows if r["question_id"] == qid))
            for qid in ("T8", "T13", "T14", "T15")
        },
    }
    Path(args.report_json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
