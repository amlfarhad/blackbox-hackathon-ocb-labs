#!/usr/bin/env python3
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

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

QUESTIONS = [
    {
        "question_id": "U01",
        "context": None,
        "question_text": "How often do you rewrite a text message before sending it?",
        "options": [
            "1 - Almost never",
            "2 - Rarely",
            "3 - Sometimes",
            "4 - Often",
            "5 - Almost always",
        ],
    },
    {
        "question_id": "U02",
        "context": None,
        "question_text": "Would you let an app choose the restaurant for your group dinner?",
        "options": [
            "1 - Yes",
            "2 - No",
            "3 - Only if everyone can veto",
        ],
    },
    {
        "question_id": "U03",
        "context": "A party playlist starts going downhill and everyone notices.",
        "question_text": "What do you do?",
        "options": [
            "1 - Take over and fix it",
            "2 - Suggest one song and back off",
            "3 - Joke about it and keep the chaos going",
            "4 - Let it be",
        ],
    },
    {
        "question_id": "U04",
        "context": None,
        "question_text": "If you could only keep one kind of weekend plan for the next year, what are you choosing?",
        "options": [
            "1 - Quiet time at home",
            "2 - Outdoor day trip",
            "3 - Trying new restaurants",
            "4 - Big social plans",
        ],
    },
    {
        "question_id": "U05",
        "context": None,
        "question_text": "How likely are you to sign up for a class just because it sounds interesting?",
        "options": [
            "1 - Extremely unlikely",
            "2 - Unlikely",
            "3 - Somewhat unlikely",
            "4 - Somewhat likely",
            "5 - Likely",
            "6 - Extremely likely",
        ],
    },
    {
        "question_id": "U06",
        "context": "Headline: City pilots quiet subway cars for commuters who want less noise.",
        "question_text": "If you saw this article, how likely would you be to send it to someone?",
        "options": [
            "1 - Very unlikely to send",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7 - Very likely to send",
        ],
    },
    {
        "question_id": "U07",
        "context": "Rate how much you agree with the following statements about your habits.",
        "question_text": "I check notifications before I fully wake up.",
        "options": [
            "1 - Strongly disagree",
            "2 - Disagree",
            "3 - Neutral",
            "4 - Agree",
            "5 - Strongly agree",
        ],
    },
    {
        "question_id": "U08",
        "context": "Rate how much you agree with the following statements about your habits.",
        "question_text": "I postpone boring tasks until they feel urgent.",
        "options": [
            "1 - Strongly disagree",
            "2 - Disagree",
            "3 - Neutral",
            "4 - Agree",
            "5 - Strongly agree",
        ],
    },
    {
        "question_id": "U09",
        "context": "Rate how much you agree with the following statements about your habits.",
        "question_text": "I can usually tell within a minute whether I will like a cafe.",
        "options": [
            "1 - Strongly disagree",
            "2 - Disagree",
            "3 - Neutral",
            "4 - Agree",
            "5 - Strongly agree",
        ],
    },
    {
        "question_id": "U10",
        "context": None,
        "question_text": "On a scale of 0 to 100, how confident are you that you could host an unexpected overnight guest?",
        "options": "0 to 100",
    },
    {
        "question_id": "U11",
        "context": "You get a free Saturday with no obligations.",
        "question_text": "What sounds best?",
        "options": [
            "1 - Stay in and recharge",
            "2 - Drive somewhere without much planning",
            "3 - Try a place you have never been",
            "4 - Catch up with people",
        ],
    },
    {
        "question_id": "U12",
        "context": None,
        "question_text": "A cashier accidentally gives you too much change. What do you do?",
        "options": [
            "1 - Return it immediately",
            "2 - Pause, then return it",
            "3 - Keep quiet",
            "4 - Laugh and call it luck",
        ],
    },
    {
        "question_id": "U13",
        "context": None,
        "question_text": "How likely are you to say yes to a last-minute invite?",
        "options": [
            "1 - Very unlikely",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7 - Very likely",
        ],
    },
    {
        "question_id": "U14",
        "context": None,
        "question_text": "Which sounds more like you with apps and tools?",
        "options": [
            "1 - I stick with the same reliable one",
            "2 - I like testing new ones",
            "3 - I keep a reliable default but try new ones sometimes",
        ],
    },
    {
        "question_id": "U15",
        "context": "A friend asks for help moving on a day you wanted to rest.",
        "question_text": "What do you do?",
        "options": [
            "1 - Help without hesitation",
            "2 - Help but complain a little",
            "3 - Try to help another way",
            "4 - Say no",
        ],
    },
    {
        "question_id": "U16",
        "context": "Rate how much you agree with the following statements about yourself.",
        "question_text": "I notice when someone changes something small about their appearance.",
        "options": [
            "1 - Strongly disagree",
            "2 - Disagree",
            "3 - Neutral",
            "4 - Agree",
            "5 - Strongly agree",
        ],
    },
]


def main():
    rows = []
    for pid in PERSON_IDS:
        for q in QUESTIONS:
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

    out_path = OUTPUT_DIR / "unseen_probe_test.json"
    out_path.write_text(json.dumps(rows, indent=2))
    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
