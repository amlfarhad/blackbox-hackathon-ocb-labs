#!/usr/bin/env python3
import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__import__("os").environ.get("HACKATHON_OUTPUT_DIR", str(BASE_DIR / "outputs")))

PERSON_IDS = [
    "iueq4",
    "kww3y",
    "bbrrv",
    "ek9iq",
    "j8yub",
    "nhhpr",
    "ssiwx",
    "56vwl",
]

LATENT_DIMS = [
    "openness_novelty_seeking",
    "conscientiousness_discipline",
    "extraversion_expressiveness",
    "agreeableness_prosociality",
    "neuroticism_emotional_volatility",
    "risk_tolerance",
    "deliberation_reflection",
    "self_presentation_image_awareness",
    "uniqueness_nonconformity",
    "frugality_spending_restraint",
    "fairness_economic_generosity",
    "analytical_competence",
]


QUESTIONS = [
    {
        "question_id": "L01",
        "context": None,
        "question_text": "How often do you change the wording of a message before sending it?",
        "options": ["1 - Almost never", "2 - Rarely", "3 - Sometimes", "4 - Often", "5 - Very often"],
        "scorer": "message_rewrite",
    },
    {
        "question_id": "L02",
        "context": None,
        "question_text": "Would you trust software to put together your evening plans?",
        "options": ["1 - Yes", "2 - No", "3 - Only if I can adjust it"],
        "scorer": "ai_planning",
    },
    {
        "question_id": "L03",
        "context": "A conversation turns silly and people start taking sides.",
        "question_text": "What do you do?",
        "options": ["1 - Jump in seriously", "2 - Try to calm it down", "3 - Keep it going because it is entertaining", "4 - Step back from it"],
        "scorer": "social_conflict",
    },
    {
        "question_id": "L04",
        "context": None,
        "question_text": "How likely are you to follow up on a new interest just because it caught your attention?",
        "options": ["1 - Extremely unlikely", "2 - Unlikely", "3 - Somewhat unlikely", "4 - Somewhat likely", "5 - Likely", "6 - Extremely likely"],
        "scorer": "curiosity",
    },
    {
        "question_id": "L05",
        "context": None,
        "question_text": "I check messages before I feel fully awake.",
        "options": ["1 - Strongly disagree", "2 - Disagree", "3 - Neutral", "4 - Agree", "5 - Strongly agree"],
        "scorer": "morning_messages",
    },
    {
        "question_id": "L06",
        "context": None,
        "question_text": "I let dull chores pile up until I really have to deal with them.",
        "options": ["1 - Strongly disagree", "2 - Disagree", "3 - Neutral", "4 - Agree", "5 - Strongly agree"],
        "scorer": "procrastination",
    },
    {
        "question_id": "L07",
        "context": None,
        "question_text": "I get a fast read on whether a place matches my taste.",
        "options": ["1 - Strongly disagree", "2 - Disagree", "3 - Neutral", "4 - Agree", "5 - Strongly agree"],
        "scorer": "taste_perception",
    },
    {
        "question_id": "L08",
        "context": None,
        "question_text": "On a scale of 0 to 100, how confident are you that you could improvise a short speech?",
        "options": "0 to 100",
        "scorer": "confidence_numeric",
    },
    {
        "question_id": "L09",
        "context": None,
        "question_text": "How likely are you to say yes when something fun comes together with very little notice?",
        "options": ["1 - Very unlikely", "2", "3", "4", "5", "6", "7 - Very likely"],
        "scorer": "spontaneity",
    },
    {
        "question_id": "L10",
        "context": None,
        "question_text": "Which sounds more like your approach to apps and software?",
        "options": ["1 - I stick to one dependable choice", "2 - I am always trying new ones", "3 - I keep a dependable favorite but test alternatives sometimes"],
        "scorer": "tool_exploration",
    },
    {
        "question_id": "L11",
        "context": None,
        "question_text": "Part of your order is missing from the bill. What do you do?",
        "options": ["1 - Point it out immediately", "2 - Mention it if there is a good moment", "3 - Stay quiet", "4 - Treat it like luck"],
        "scorer": "ethics",
    },
    {
        "question_id": "L12",
        "context": None,
        "question_text": "I usually notice small changes in how people look or present themselves.",
        "options": ["1 - Strongly disagree", "2 - Disagree", "3 - Neutral", "4 - Agree", "5 - Strongly agree"],
        "scorer": "appearance_perception",
    },
]


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def choose_ordinal(score, low, high):
    return int(round(clamp(score, low, high)))


def gold_answer(person, scorer):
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

    if scorer == "message_rewrite":
        return str(choose_ordinal(3 + 0.9*n + 0.6*s + 0.5*d - 0.4*r, 1, 5))
    if scorer == "ai_planning":
        if d + c > 0.7:
            return "3"
        if o + analytic > 0.5:
            return "1"
        return "2"
    if scorer == "social_conflict":
        scores = {
            "1": 0.5*e + 0.4*r + 0.3*u - 0.2*a,
            "2": 0.5*a + 0.3*d - 0.1*u,
            "3": 0.4*u + 0.4*e + 0.2*o - 0.2*a,
            "4": -0.5*e + 0.2*c,
        }
        return max(scores, key=scores.get)
    if scorer == "curiosity":
        return str(choose_ordinal(3.5 + 1.0*o + 0.3*r + 0.2*d, 1, 6))
    if scorer == "morning_messages":
        return str(choose_ordinal(3 + 0.8*n - 0.8*c + 0.4*e, 1, 5))
    if scorer == "procrastination":
        return str(choose_ordinal(3 - 1.0*c + 0.5*n + 0.3*r, 1, 5))
    if scorer == "taste_perception":
        return str(choose_ordinal(3 + 0.7*s + 0.5*o + 0.2*d, 1, 5))
    if scorer == "confidence_numeric":
        raw = 50 + 15*r + 10*e - 8*n + 5*analytic
        return str(int(round(clamp(raw, 0, 100))))
    if scorer == "spontaneity":
        return str(choose_ordinal(4 + 0.8*o + 0.6*r - 0.5*c, 1, 7))
    if scorer == "tool_exploration":
        scores = {
            "1": 0.6*c - 0.5*o,
            "2": 0.7*o + 0.4*u - 0.3*c,
            "3": 0.5*d + 0.2*o + 0.2*c,
        }
        return max(scores, key=scores.get)
    if scorer == "ethics":
        scores = {
            "1": 0.8*f + 0.3*a + 0.2*d,
            "2": 0.5*f + 0.2*d,
            "3": -0.5*f + 0.2*u,
            "4": -0.6*f + 0.3*u + 0.2*r,
        }
        return max(scores, key=scores.get)
    if scorer == "appearance_perception":
        return str(choose_ordinal(3 + 0.9*s + 0.4*o, 1, 5))
    raise ValueError(scorer)


def main():
    latent = pd.read_csv(OUTPUT_DIR / "latent_trait_table.csv").set_index("person_id")
    rows = []
    answer_key = []

    for pid in PERSON_IDS:
        person = latent.loc[pid].to_dict()
        for q in QUESTIONS:
            gold = gold_answer(person, q["scorer"])
            rows.append(
                {
                    "person_id": pid,
                    "question_id": q["question_id"],
                    "context": q["context"],
                    "question_text": q["question_text"],
                    "options": q["options"],
                    "predicted_answer": None,
                }
            )
            answer_key.append(
                {
                    "person_id": pid,
                    "question_id": q["question_id"],
                    "gold_answer": gold,
                    "scorer": q["scorer"],
                }
            )

    (OUTPUT_DIR / "labeled_benchmark.json").write_text(json.dumps(rows, indent=2))
    (OUTPUT_DIR / "labeled_benchmark_answer_key.json").write_text(json.dumps(answer_key, indent=2))
    print("Wrote labeled benchmark and answer key")


if __name__ == "__main__":
    main()
