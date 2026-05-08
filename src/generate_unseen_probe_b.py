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
        "question_id": "V01",
        "context": None,
        "question_text": "How often do you pause and edit a reply because you do not like how it sounds?",
        "options": [
            "1 - Almost never",
            "2 - Rarely",
            "3 - Sometimes",
            "4 - Often",
            "5 - Very often",
        ],
    },
    {
        "question_id": "V02",
        "context": None,
        "question_text": "Would you use a planning app to build an evening out for you?",
        "options": [
            "1 - Yes",
            "2 - No",
            "3 - Only if I can adjust it",
        ],
    },
    {
        "question_id": "V03",
        "context": "Two people start a pointless argument at dinner and everyone starts listening.",
        "question_text": "What do you do?",
        "options": [
            "1 - Pick a side immediately",
            "2 - Defuse it",
            "3 - Add fuel because it is funny",
            "4 - Tune it out",
        ],
    },
    {
        "question_id": "V04",
        "context": None,
        "question_text": "If you had to keep one type of social plan for a while, what would you choose?",
        "options": [
            "1 - Small familiar hangouts",
            "2 - Spontaneous adventures",
            "3 - Trying stylish new places",
            "4 - Big lively gatherings",
        ],
    },
    {
        "question_id": "V05",
        "context": None,
        "question_text": "How likely are you to try something new just because it caught your attention?",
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
        "question_id": "V06",
        "context": "Headline: Local library launches late-night silent reading hours for adults.",
        "question_text": "How likely would you be to send this to someone you know?",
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
        "question_id": "V07",
        "context": "Rate how much you agree with the following statements about your routines.",
        "question_text": "I check messages before I am fully out of bed.",
        "options": [
            "1 - Strongly disagree",
            "2 - Disagree",
            "3 - Neutral",
            "4 - Agree",
            "5 - Strongly agree",
        ],
    },
    {
        "question_id": "V08",
        "context": "Rate how much you agree with the following statements about your routines.",
        "question_text": "I delay dull chores until they become impossible to ignore.",
        "options": [
            "1 - Strongly disagree",
            "2 - Disagree",
            "3 - Neutral",
            "4 - Agree",
            "5 - Strongly agree",
        ],
    },
    {
        "question_id": "V09",
        "context": "Rate how much you agree with the following statements about yourself.",
        "question_text": "I can usually tell quickly whether a place matches my vibe.",
        "options": [
            "1 - Strongly disagree",
            "2 - Disagree",
            "3 - Neutral",
            "4 - Agree",
            "5 - Strongly agree",
        ],
    },
    {
        "question_id": "V10",
        "context": None,
        "question_text": "On a scale of 0 to 100, how confident are you that you could improvise a good toast at an event?",
        "options": "0 to 100",
    },
    {
        "question_id": "V11",
        "context": "You suddenly have half a day free.",
        "question_text": "What sounds most appealing right away?",
        "options": [
            "1 - Stay home and reset",
            "2 - Wander somewhere with no plan",
            "3 - Try a place you have been curious about",
            "4 - See who is around",
        ],
    },
    {
        "question_id": "V12",
        "context": None,
        "question_text": "A server forgets to add one item to your bill. What do you do?",
        "options": [
            "1 - Point it out right away",
            "2 - Mention it if they come back",
            "3 - Let it go",
            "4 - Treat it like a lucky break",
        ],
    },
    {
        "question_id": "V13",
        "context": None,
        "question_text": "How likely are you to go along with a plan that came together at the last second?",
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
        "question_id": "V14",
        "context": None,
        "question_text": "Which sounds more like your style with digital tools?",
        "options": [
            "1 - I use one dependable option and stick to it",
            "2 - I like trying new tools all the time",
            "3 - I keep a dependable favorite but test alternatives sometimes",
        ],
    },
    {
        "question_id": "V15",
        "context": "Someone close to you needs a favor when you were planning to take it easy.",
        "question_text": "What do you do?",
        "options": [
            "1 - Help immediately",
            "2 - Help, but reluctantly",
            "3 - Offer a partial workaround",
            "4 - Protect your time",
        ],
    },
    {
        "question_id": "V16",
        "context": None,
        "question_text": "I usually notice small changes in how people present themselves.",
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

    out_path = OUTPUT_DIR / "unseen_probe_b_test.json"
    out_path.write_text(json.dumps(rows, indent=2))
    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
