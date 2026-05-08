from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def load_label_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    out = {}
    for row in rows[3:]:
        if not row:
            continue
        pid = str(row[0]).strip().lower()
        out[pid] = {header[i]: row[i] for i in range(len(header))}
    return out


def load_profile_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return {str(row["person_id"]).strip().lower(): row for row in rows}


def label_value(row: dict[str, str], key: str, default: str = "") -> str:
    return str(row.get(key, default) or default).strip()


def profile_value(row: dict[str, str], key: str, default: float = 0.5) -> float:
    try:
        value = row.get(key)
        if value in (None, ""):
            return default
        return float(value)
    except Exception:
        return default


def ideology_score(label: str) -> float:
    mapping = {
        "very liberal": 1.0,
        "liberal": 0.8,
        "moderate": 0.5,
        "conservative": 0.2,
        "very conservative": 0.0,
    }
    return mapping.get(label.lower(), 0.5)


def party_score(label: str) -> float:
    mapping = {
        "democrat": 1.0,
        "independent": 0.5,
        "something else": 0.5,
        "republican": 0.0,
    }
    return mapping.get(label.lower(), 0.5)


def income_score(label: str) -> float:
    mapping = {
        "less than $30,000": 0.0,
        "$30,000-$50,000": 0.25,
        "$50,000-$75,000": 0.5,
        "$75,000-$100,000": 0.75,
        "$100,000 or more": 1.0,
    }
    return mapping.get(label.lower(), 0.5)


def age_score(label: str) -> float:
    mapping = {
        "18-29": 0.0,
        "30-49": 0.35,
        "50-64": 0.7,
        "65+": 1.0,
    }
    return mapping.get(label.lower(), 0.5)


def education_score(label: str) -> float:
    mapping = {
        "less than high school": 0.0,
        "high school graduate": 0.2,
        "some college, no degree": 0.4,
        "associate's degree": 0.5,
        "college graduate/some postgrad": 0.75,
        "postgraduate": 1.0,
    }
    return mapping.get(label.lower(), 0.5)


def attendance_score(label: str) -> float:
    mapping = {
        "never": 0.0,
        "seldom": 0.2,
        "a few times a year": 0.35,
        "once or twice a month": 0.55,
        "once a week": 0.8,
        "more than once a week": 1.0,
    }
    return mapping.get(label.lower(), 0.3)


def support_score(label: str) -> float:
    mapping = {
        "strongly support": 1.0,
        "somewhat support": 0.75,
        "neither oppose nor support": 0.5,
        "somewhat oppose": 0.25,
        "strongly oppose": 0.0,
    }
    return mapping.get(label.lower(), 0.5)


def choose_bin(score: float, bins: list[tuple[float, str]], default: str) -> str:
    for threshold, label in bins:
        if score >= threshold:
            return label
    return default


def anchor_prediction(question_id: str, options: list[str], labels: dict[str, str], profile: dict[str, str], base_pred: str) -> tuple[str | None, str]:
    age = age_score(label_value(labels, "Q13"))
    income = income_score(label_value(labels, "Q21"))
    ideology = ideology_score(label_value(labels, "Q22"))
    party = party_score(label_value(labels, "Q20"))
    education = education_score(label_value(labels, "Q14"))
    religion = attendance_score(label_value(labels, "Q19"))
    employment = label_value(labels, "Q24")
    marital = label_value(labels, "Q17")
    race = label_value(labels, "Q15").lower()
    citizen = label_value(labels, "Q16")
    household = label_value(labels, "Q23")

    extr = profile_value(profile, "pct__extraversion")
    open_ = profile_value(profile, "pct__openness")
    agree = profile_value(profile, "pct__agreeableness")
    cons = profile_value(profile, "pct__conscientiousness")
    neuro = profile_value(profile, "pct__neuroticism")
    risk = profile_value(profile, "pct__riskaversion")
    selfmon = profile_value(profile, "pct__selfmonitor")
    desir = profile_value(profile, "pct__socialdesirability")
    trust_sender = profile_value(profile, "pct__trustgame_sender")
    trust_receiver = profile_value(profile, "pct__trustgame_receiver")

    med4 = support_score(label_value(labels, "False Cons. self _4"))
    med5 = support_score(label_value(labels, "False Cons. self _5"))
    imm6 = support_score(label_value(labels, "False Cons. self _6"))
    fam7 = support_score(label_value(labels, "False Cons. self _7"))
    tax8 = support_score(label_value(labels, "False Cons. self _8"))
    health10 = 1.0 - support_score(label_value(labels, "False Cons. self _10"))

    welfare = clamp((med4 + med5 + fam7 + tax8 + ideology) / 5.0, 0.0, 1.0)
    conservative = clamp((1.0 - ideology + 1.0 - party + religion) / 3.0, 0.0, 1.0)
    trust_people = clamp((agree + trust_sender + trust_receiver - risk * 0.35 - neuro * 0.15), 0.0, 1.0)

    own_label = "1 - Own or is buying"
    rent_label = "2 - Paying rent"

    if question_id == "T1":
        homeowner = clamp(0.45 * income + 0.25 * age + 0.15 * (marital == "Married") + 0.15 * (employment in {"Full-time employment", "Self-employed", "Retired"}), 0.0, 1.0)
        urban_core = clamp(
            0.26 * (label_value(labels, "Q11").startswith("Northeast") or label_value(labels, "Q11").startswith("West"))
            + 0.20 * education
            + 0.16 * (1.0 - homeowner)
            + 0.12 * (age <= 0.35)
            + 0.10 * (employment in {"Student", "Part-time employment", "Unemployed"})
            + 0.08 * (race != "white")
            + 0.08 * open_,
            0.0,
            1.0,
        )
        suburb = clamp(
            0.34 * homeowner
            + 0.18 * income
            + 0.14 * (marital == "Married")
            + 0.12 * (household in {"3", "4", "More than 4"})
            + 0.12 * (0.25 <= age <= 0.8)
            + 0.10 * (education >= 0.4),
            0.0,
            1.0,
        )
        rural = clamp(
            0.26 * homeowner
            + 0.18 * age
            + 0.16 * conservative
            + 0.10 * religion
            + 0.10 * (label_value(labels, "Q11").startswith("South") or label_value(labels, "Q11").startswith("Midwest"))
            + 0.10 * (household in {"3", "4", "More than 4"})
            + 0.10 * (education <= 0.4),
            0.0,
            1.0,
        )

        if urban_core >= 0.72:
            return ("1 - A large city (population over 1 million)", "direct_area_anchor")
        if suburb >= 0.70 and urban_core < 0.64:
            return ("4 - A suburb near a large or medium city", "direct_area_anchor")
        if rural >= 0.74:
            return ("5 - A village or rural area", "direct_area_anchor")
        if urban_core >= 0.54:
            return ("2 - A medium-sized city (population 100,000 to 1 million)", "direct_area_anchor")
        return ("3 - A small city or town (population under 100,000)", "direct_area_anchor")

    if question_id == "T2":
        own_score = 0.35 * income + 0.20 * age + 0.15 * education + 0.15 * (employment in {"Full-time employment", "Self-employed", "Retired"}) + 0.15 * (marital == "Married")
        return (own_label if own_score >= 0.52 else rent_label, "direct_home_anchor")

    if question_id == "T3":
        yes_score = 0.70 * (employment == "Self-employed") + 0.20 * (label_value(labels, "Q11").startswith("South") or label_value(labels, "Q11").startswith("Midwest")) + 0.10 * (household in {"4", "More than 4"})
        return ("1 - Yes" if yes_score >= 0.45 else "2 - No", "direct_business_anchor")

    if question_id == "T4":
        yes = employment == "Student" or (label_value(labels, "Q13") == "18-29" and employment in {"Part-time employment", "Unemployed"})
        return ("1 - Yes" if yes else "2 - No", "direct_student_anchor")

    if question_id == "T5":
        if employment in {"Full-time employment", "Part-time employment", "Self-employed"}:
            return ("1 - Yes", "direct_work_anchor")
        if employment == "Retired":
            return ("3 - Retired", "direct_work_anchor")
        return ("2 - No", "direct_work_anchor")

    if question_id == "T6":
        volunteer_score = clamp(0.45 * religion + 0.35 * agree + 0.20 * desir, 0.0, 1.0)
        return ("1 - Yes" if volunteer_score >= 0.58 else "2 - No", "direct_volunteer_anchor")

    if question_id == "T7":
        health_score = clamp(0.55 - 0.35 * age - 0.35 * neuro + 0.15 * cons + 0.10 * (employment in {"Full-time employment", "Self-employed"}), 0.0, 1.0)
        return (
            choose_bin(
                health_score,
                [
                    (0.82, "1 - Excellent"),
                    (0.58, "2 - Good"),
                    (0.32, "3 - Fair"),
                ],
                "4 - Poor",
            ),
            "direct_health_anchor",
        )

    if question_id == "T8":
        discrim = clamp(0.50 * (race != "white") + 0.15 * (label_value(labels, "Q12") == "Female") + 0.15 * (age < 0.5) + 0.20 * neuro, 0.0, 1.0)
        return (
            choose_bin(
                discrim,
                [
                    (0.78, "2 - At least once a week"),
                    (0.60, "3 - A few times a month"),
                    (0.42, "4 - A few times a year"),
                    (0.22, "5 - Less than once a year"),
                ],
                "6 - Never",
            ),
            "direct_discrimination_anchor",
        )

    if question_id == "T9":
        health_info = clamp(0.25 + 0.25 * education + 0.20 * age + 0.15 * cons + 0.10 * open_ - 0.10 * (age > 0.9), 0.0, 1.0)
        return (
            choose_bin(
                health_info,
                [
                    (0.82, "2 - Once a day"),
                    (0.62, "3 - Several times a week"),
                    (0.42, "4 - Several times a month"),
                    (0.24, "5 - Several times a year"),
                ],
                "6 - Never or almost never",
            ),
            "direct_internet_health_anchor",
        )

    if question_id == "T10":
        finance = clamp(0.55 * income + 0.20 * (employment in {"Full-time employment", "Self-employed", "Retired"}) + 0.10 * education - 0.20 * neuro, 0.0, 1.0)
        return (
            choose_bin(
                finance,
                [
                    (0.72, "1 - Pretty well satisfied"),
                    (0.36, "2 - More or less satisfied"),
                ],
                "3 - Not satisfied at all",
            ),
            "direct_finance_anchor",
        )

    if question_id == "T11":
        if employment in {"Retired", "Home-maker"}:
            return ("4 - Not at all likely", "direct_job_risk_anchor")
        if employment == "Unemployed":
            return ("4 - Not at all likely", "direct_job_risk_anchor")
        if employment == "Student":
            return ("3 - Not too likely", "direct_job_risk_anchor")

        layoff_risk = clamp(
            0.28 * (1.0 - income)
            + 0.18 * (education <= 0.4)
            + 0.16 * (age <= 0.35)
            + 0.10 * neuro
            + 0.10 * (employment in {"Part-time employment", "Self-employed"})
            + 0.08 * (marital == "Never been married")
            + 0.06 * (label_value(labels, "Q11").startswith("South"))
            + 0.04 * (1.0 - cons),
            0.0,
            1.0,
        )
        return (
            choose_bin(
                layoff_risk,
                [
                    (0.72, "1 - Very likely"),
                    (0.54, "2 - Fairly likely"),
                    (0.26, "3 - Not too likely"),
                ],
                "4 - Not at all likely",
            ),
            "direct_job_risk_anchor",
        )

    if question_id == "T12":
        return ("1 - Can trust" if trust_people >= 0.56 else "2 - Can't be too careful", "direct_trust_anchor")

    if question_id == "T13":
        company_conf = clamp(0.35 * (1.0 - ideology) + 0.25 * income + 0.15 * cons + 0.10 * desir + 0.15 * party, 0.0, 1.0)
        return (
            choose_bin(
                company_conf,
                [
                    (0.72, "1 - A great deal"),
                    (0.36, "2 - Only some"),
                ],
                "3 - Hardly any",
            ),
            "direct_company_conf_anchor",
        )

    if question_id == "T14":
        press_conf = clamp(0.45 * ideology + 0.20 * education + 0.10 * open_ + 0.10 * selfmon - 0.20 * (1.0 - party), 0.0, 1.0)
        return (
            choose_bin(
                press_conf,
                [
                    (0.72, "1 - A great deal"),
                    (0.36, "2 - Only some"),
                ],
                "3 - Hardly any",
            ),
            "direct_press_conf_anchor",
        )

    if question_id == "T15":
        traditional = clamp(0.45 * conservative + 0.20 * religion + 0.10 * age + 0.10 * (label_value(labels, "Q12") == "Male") - 0.10 * open_, 0.0, 1.0)
        return (
            choose_bin(
                traditional,
                [
                    (0.84, "1 - Strongly agree"),
                    (0.66, "2 - Agree"),
                    (0.42, "3 - Neither agree or disagree"),
                    (0.20, "4 - Disagree"),
                ],
                "5 - Strongly disagree",
            ),
            "direct_gender_roles_anchor",
        )

    if question_id == "T16":
        anti_imm = clamp(0.55 * (1.0 - imm6) + 0.25 * conservative + 0.10 * religion - 0.05 * open_, 0.0, 1.0)
        return (
            choose_bin(
                anti_imm,
                [
                    (0.84, "1 - Strongly agree"),
                    (0.66, "2 - Agree"),
                    (0.42, "3 - Neither agree nor disagree"),
                    (0.20, "4 - Disagree"),
                ],
                "5 - Strongly disagree",
            ),
            "direct_immigration_anchor",
        )

    if question_id == "T17":
        favor = clamp(0.35 * ideology + 0.25 * imm6 + 0.15 * welfare + 0.15 * (race == "black") + 0.10 * agree, 0.0, 1.0)
        return (
            choose_bin(
                favor,
                [
                    (0.82, "1 - Strongly favor"),
                    (0.62, "2 - Favor"),
                    (0.34, "3 - Oppose"),
                ],
                "4 - Strongly oppose",
            ),
            "direct_affirmative_action_anchor",
        )

    if question_id == "T18":
        govt = clamp(welfare, 0.0, 1.0)
        return (
            choose_bin(
                govt,
                [
                    (0.84, "1 - I strongly agree the government should improve living standards"),
                    (0.66, "2"),
                    (0.42, "3 - I agree with both answers"),
                    (0.20, "4"),
                ],
                "5 - I strongly agree that people should take care of themselves",
            ),
            "direct_govt_role_anchor",
        )

    if question_id == "T19":
        willing = clamp(0.40 * med4 + 0.20 * med5 + 0.20 * tax8 + 0.10 * ideology - 0.10 * income, 0.0, 1.0)
        return (
            choose_bin(
                willing,
                [
                    (0.82, "1 - Very willing"),
                    (0.62, "2 - Fairly willing"),
                    (0.38, "3 - Neither willing nor unwilling"),
                    (0.18, "4 - Fairly unwilling"),
                ],
                "5 - Very unwilling",
            ),
            "direct_healthcare_tax_anchor",
        )

    if question_id == "T20":
        hard_work = clamp(0.40 * conservative + 0.20 * cons + 0.15 * income + 0.10 * (1.0 - welfare) + 0.15 * (1.0 - trust_people), 0.0, 1.0)
        return (
            choose_bin(
                hard_work,
                [
                    (0.72, "1 - Hard work most important"),
                    (0.36, "2 - Hard work and luck are equally important"),
                ],
                "3 - Luck or help from other people most important",
            ),
            "direct_hardwork_anchor",
        )

    if question_id == "T21":
        return ("2 - Would try to be fair" if trust_people >= 0.56 else "1 - Would take advantage of you", "direct_fairness_anchor")

    if question_id == "T22":
        father_edu = clamp(0.80 * education + 0.20 * income - 0.10, 0.0, 1.0)
        return (
            choose_bin(
                father_edu,
                [
                    (0.92, "6 - Postgraduate degree"),
                    (0.74, "5 - College graduate / some postgraduate"),
                    (0.52, "4 - Associate's degree"),
                    (0.34, "3 - Some college, no degree"),
                    (0.18, "2 - High school graduate"),
                ],
                "1 - Less than high school",
            ),
            "direct_parent_education_anchor",
        )

    if question_id == "T23":
        concern = clamp(0.30 * age + 0.20 * risk + 0.20 * selfmon + 0.10 * desir + 0.10 * (1.0 - party) + 0.10 * (1.0 - open_), 0.0, 1.0)
        return (
            choose_bin(
                concern,
                [
                    (0.74, "1 - Very concerned"),
                    (0.48, "2 - Somewhat concerned"),
                    (0.22, "3 - Not too concerned"),
                ],
                "4 - Not at all concerned",
            ),
            "direct_privacy_anchor",
        )

    if question_id == "T24":
        ban = clamp(0.35 * conservative + 0.20 * age + 0.15 * risk + 0.10 * selfmon + 0.10 * desir - 0.10 * open_, 0.0, 1.0)
        return (
            choose_bin(
                ban,
                [
                    (0.82, "1 - Strongly agree"),
                    (0.62, "2 - Agree"),
                    (0.38, "3 - Neither agree or disagree"),
                    (0.18, "4 - Disagree"),
                ],
                "5 - Strongly disagree",
            ),
            "direct_tiktok_anchor",
        )

    if question_id == "T25":
        if citizen != "Yes":
            return ("3 - Ineligible", "direct_turnout_anchor")
        turnout = clamp(0.30 * age + 0.20 * abs(ideology - 0.5) * 2.0 + 0.20 * (party != 0.5) + 0.10 * religion + 0.10 * education + 0.10 * (employment in {"Full-time employment", "Self-employed", "Retired"}), 0.0, 1.0)
        return ("1 - Voted" if turnout >= 0.42 else "2 - Did not vote", "direct_turnout_anchor")

    if question_id == "T26":
        voted, _ = anchor_prediction("T25", [], labels, profile, base_pred)
        if voted == "3 - Ineligible":
            return ("4 - Didn't vote for president", "direct_vote_choice_anchor")
        if voted != "1 - Voted":
            return ("4 - Didn't vote for president", "direct_vote_choice_anchor")
        biden = clamp(0.32 * party + 0.28 * ideology + 0.15 * imm6 + 0.10 * med4 + 0.08 * tax8 + 0.07 * fam7, 0.0, 1.0)
        trump = clamp(1.0 - biden, 0.0, 1.0)
        if abs(biden - trump) < 0.10 and party == 0.5:
            return ("3 - Other candidate", "direct_vote_choice_anchor")
        return ("1 - Joe Biden" if biden >= trump else "2 - Donald Trump", "direct_vote_choice_anchor")

    return (None, "")


AGGRESSIVE_QIDS = {
        "T1",
        "T2",
        "T3",
        "T4",
        "T5",
        "T6",
        "T7",
        "T8",
        "T9",
        "T10",
        "T11",
        "T12",
        "T13",
        "T14",
        "T15",
        "T16",
        "T17",
        "T18",
        "T19",
        "T20",
        "T21",
        "T22",
        "T23",
        "T24",
        "T25",
        "T26",
    }

CONSERVATIVE_QIDS = {
    "T4",
    "T5",
    "T10",
    "T15",
    "T16",
    "T17",
    "T18",
    "T19",
    "T20",
    "T22",
    "T23",
    "T24",
    "T25",
    "T26",
}


def should_override(question_id: str, mode: str) -> bool:
    if mode == "conservative":
        return question_id in CONSERVATIVE_QIDS
    return question_id in AGGRESSIVE_QIDS


def main() -> None:
    ap = argparse.ArgumentParser(description="Overlay direct survey-label anchors on the best final candidate.")
    ap.add_argument("--base-predictions", type=Path, default=ROOT / "outputs/final_router_predictions_v2.json")
    ap.add_argument("--survey1-labels", type=Path, default=ROOT / "survey_1_labels.csv")
    ap.add_argument("--profiles-csv", type=Path, default=ROOT / "outputs/final_ian_profiles_hinted.csv")
    ap.add_argument("--mode", choices=["aggressive", "conservative"], default="aggressive")
    ap.add_argument("--output-json", type=Path, required=True)
    ap.add_argument("--report-json", type=Path, required=True)
    args = ap.parse_args()

    base_rows = json.loads(args.base_predictions.read_text())
    survey1 = load_label_rows(args.survey1_labels)
    profiles = load_profile_rows(args.profiles_csv)

    changed = 0
    by_qid: dict[str, int] = {}
    out_rows = []
    for row in base_rows:
        pid = str(row["person_id"]).strip().lower()
        qid = str(row["question_id"]).strip()
        labels = survey1.get(pid, {})
        profile = profiles.get(pid, {})
        new_row = dict(row)
        if should_override(qid, args.mode) and labels and profile:
            pred, reason = anchor_prediction(qid, row.get("options") or [], labels, profile, str(row.get("predicted_answer", "")))
            if pred and pred != row.get("predicted_answer"):
                new_row["predicted_answer"] = pred
                new_row["router_source"] = reason
                meta = dict(new_row.get("router_meta") or {})
                meta["anchor_overlay"] = True
                meta["anchor_reason"] = reason
                new_row["router_meta"] = meta
                changed += 1
                by_qid[qid] = by_qid.get(qid, 0) + 1
        out_rows.append(new_row)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out_rows, indent=2))
    report = {
        "base_predictions": str(args.base_predictions),
        "mode": args.mode,
        "rows": len(out_rows),
        "changed_rows": changed,
        "changed_by_qid": by_qid,
    }
    args.report_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
