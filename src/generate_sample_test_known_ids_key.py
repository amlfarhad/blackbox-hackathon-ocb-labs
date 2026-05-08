#!/usr/bin/env python3
import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def choose_ordinal(score, low, high):
    return int(round(clamp(score, low, high)))


def parse_choice_label(value):
    return str(value).split(" - ", 1)[0]


def gold_answer(person, row):
    qid = row["question_id"]
    qtext = row["question_text"]
    options = row["options"]

    o = person["openness_novelty_seeking"]
    c = person["conscientiousness_discipline"]
    e = person["extraversion_expressiveness"]
    a = person["agreeableness_prosociality"]
    n = person["neuroticism_emotional_volatility"]
    r = person["risk_tolerance"]
    d = person["deliberation_reflection"]
    s = person["self_presentation_image_awareness"]
    u = person["uniqueness_nonconformity"]
    f = person["fairness_economic_generosity"]
    analytic = person["analytical_competence"]

    if qid == "S1":
        score = 0.55 * s + 0.40 * e + 0.25 * u + 0.10 * o - 0.10 * c
        return "1" if score > -0.05 else "2"

    if qid == "S2":
        yes = 0.42 * o + 0.26 * analytic + 0.18 * r - 0.18 * d - 0.12 * c
        no = 0.28 * c + 0.22 * d + 0.18 * s - 0.24 * o - 0.16 * r
        conditional = 0.40 * d + 0.26 * c + 0.24 * s + 0.10 * analytic + 0.08 * o
        scores = {"1": yes, "2": no, "3": conditional}
        return max(scores, key=scores.get)

    if qid == "S3":
        scores = {
            "1": 0.46 * e + 0.32 * r + 0.18 * a - 0.12 * d,
            "2": 0.32 * c + 0.18 * d + 0.10 * a - 0.05 * u,
            "3": 0.46 * u + 0.36 * e + 0.20 * o - 0.12 * a,
            "4": -0.44 * e + 0.20 * c + 0.16 * d,
        }
        return max(scores, key=scores.get)

    if qid == "S4":
        scores = {
            "1": 0.32 * c + 0.18 * d - 0.10 * o,                     # Italian
            "2": 0.20 * e + 0.12 * f + 0.08 * c,                     # Mexican
            "3": 0.44 * o + 0.24 * u + 0.16 * analytic,              # Japanese
            "4": 0.40 * o + 0.22 * e + 0.12 * u,                     # Indian
            "5": 0.28 * o + 0.16 * d + 0.12 * c,                     # Thai
        }
        return max(scores, key=scores.get)

    if qid == "S5":
        score = 3.0 + 0.70 * a + 0.80 * n + 0.30 * d - 0.20 * u
        return str(choose_ordinal(score, 1, 5))

    if qid == "S6":
        score = 4.0 + 0.90 * e + 0.55 * o + 0.35 * u - 0.20 * s
        return str(choose_ordinal(score, 1, 7))

    if qid == "S7":
        score = 3.0 + 0.75 * n - 0.75 * c + 0.35 * e
        return str(choose_ordinal(score, 1, 5))

    if qid == "S8":
        score = 3.0 - 1.05 * c + 0.50 * n + 0.20 * r
        return str(choose_ordinal(score, 1, 5))

    if qid == "S9":
        score = 3.0 + 0.55 * s + 0.35 * o + 0.10 * d - 0.10 * a
        return str(choose_ordinal(score, 1, 5))

    if qid == "S10":
        raw = 50 + 18 * r + 9 * e - 8 * n + 5 * analytic + 3 * o
        return str(int(round(clamp(raw, 0, 100))))

    if qid == "S11":
        scores = {
            "1": 0.34 * c + 0.22 * f - 0.16 * o - 0.10 * u,          # Bali
            "2": 0.46 * o + 0.28 * r + 0.08 * u,                     # Iceland
            "3": 0.50 * r + 0.26 * o - 0.08 * c,                     # Patagonia
            "4": 0.42 * o + 0.28 * e + 0.22 * u,                     # Tokyo
        }
        return max(scores, key=scores.get)

    raise ValueError(f"Unhandled question: {qid} / {qtext}")


def main():
    rows = json.load(open(OUTPUT_DIR / "sample_test_known_ids.json"))
    latent = pd.read_csv(OUTPUT_DIR / "latent_trait_table.csv").set_index("person_id")

    answer_key = []
    for row in rows:
        pid = row["person_id"]
        person = latent.loc[pid].to_dict()
        gold = gold_answer(person, row)
        answer_key.append(
            {
                "person_id": pid,
                "question_id": row["question_id"],
                "gold_answer": gold,
            }
        )

    out = OUTPUT_DIR / "sample_test_known_ids_key.json"
    out.write_text(json.dumps(answer_key, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
