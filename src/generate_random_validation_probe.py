#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
DEFAULT_SEED = 20260323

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


FAMILIES = [
    {
        "id": "R01",
        "contexts": [None, None, None],
        "texts": [
            "How often do you change the wording of a message before you send it?",
            "How often do you edit a reply because you want it to sound better?",
            "How often do you rethink the phrasing of a text before hitting send?",
        ],
        "options": [
            "1 - Almost never",
            "2 - Rarely",
            "3 - Sometimes",
            "4 - Often",
            "5 - Very often",
        ],
    },
    {
        "id": "R02",
        "contexts": [None, None],
        "texts": [
            "Would you let a digital tool organize your night out?",
            "Would you trust software to put together your evening plans?",
        ],
        "options": [
            "1 - Yes",
            "2 - No",
            "3 - Only if I can adjust it",
        ],
    },
    {
        "id": "R03",
        "contexts": [
            "A conversation turns silly and people start taking sides.",
            "A low-stakes argument suddenly becomes the center of attention.",
        ],
        "texts": [
            "What do you do?",
            "How do you usually react?",
        ],
        "options": [
            "1 - Jump in seriously",
            "2 - Try to calm it down",
            "3 - Keep it going because it is entertaining",
            "4 - Step back from it",
        ],
    },
    {
        "id": "R04",
        "contexts": [None, None],
        "texts": [
            "If you had to keep one kind of free-time plan for a while, what would you pick?",
            "Which kind of free-time plan would you choose most often if you had to commit to one?",
        ],
        "options": [
            "1 - Familiar quiet plans",
            "2 - Spur-of-the-moment outings",
            "3 - Trying places I have been curious about",
            "4 - Seeing people whenever possible",
        ],
    },
    {
        "id": "R05",
        "contexts": [None, None],
        "texts": [
            "How likely are you to try something just because it sounds interesting?",
            "How likely are you to follow up on a new interest just because it caught your attention?",
        ],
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
        "id": "R06",
        "contexts": [
            "Headline: Museums in the city start quiet late-entry hours.",
            "Headline: A local spot launches a new low-key community event.",
            "Headline: A public place tests a calm, low-noise evening program.",
        ],
        "texts": [
            "How likely would you be to send this to someone?",
            "How likely would you be to forward this to someone you know?",
        ],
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
        "id": "R07",
        "contexts": [
            "Rate how much you agree with the following statements about your habits.",
            "Rate how much you agree with the following statements about your routines.",
        ],
        "texts": [
            "I check messages before I feel fully awake.",
            "I look at notifications before I am really up for the day.",
        ],
        "options": [
            "1 - Strongly disagree",
            "2 - Disagree",
            "3 - Neutral",
            "4 - Agree",
            "5 - Strongly agree",
        ],
    },
    {
        "id": "R08",
        "contexts": [
            "Rate how much you agree with the following statements about your habits.",
            "Rate how much you agree with the following statements about yourself.",
        ],
        "texts": [
            "I delay boring responsibilities until they become urgent.",
            "I let dull chores pile up until I really have to deal with them.",
        ],
        "options": [
            "1 - Strongly disagree",
            "2 - Disagree",
            "3 - Neutral",
            "4 - Agree",
            "5 - Strongly agree",
        ],
    },
    {
        "id": "R09",
        "contexts": [None, None],
        "texts": [
            "I can usually tell quickly whether a place feels like my kind of place.",
            "I get a fast read on whether a place matches my taste.",
        ],
        "options": [
            "1 - Strongly disagree",
            "2 - Disagree",
            "3 - Neutral",
            "4 - Agree",
            "5 - Strongly agree",
        ],
    },
    {
        "id": "R10",
        "contexts": [None, None],
        "texts": [
            "On a scale of 0 to 100, how confident are you that you could improvise a short speech?",
            "On a scale of 0 to 100, how confident are you that you could speak well with no preparation?",
        ],
        "options": "0 to 100",
    },
    {
        "id": "R11",
        "contexts": [
            "You unexpectedly end up with a free afternoon.",
            "A half day opens up with nothing scheduled.",
        ],
        "texts": [
            "What feels most appealing right away?",
            "What sounds best in the moment?",
        ],
        "options": [
            "1 - Reset alone",
            "2 - Go somewhere with almost no plan",
            "3 - Try a place I have been meaning to check out",
            "4 - See who is free",
        ],
    },
    {
        "id": "R12",
        "contexts": [None, None],
        "texts": [
            "A worker forgets to charge you for something small. What do you do?",
            "Part of your order is missing from the bill. What do you do?",
        ],
        "options": [
            "1 - Point it out immediately",
            "2 - Mention it if there is a good moment",
            "3 - Stay quiet",
            "4 - Treat it like luck",
        ],
    },
    {
        "id": "R13",
        "contexts": [None, None],
        "texts": [
            "How likely are you to go with a plan that came together at the last second?",
            "How likely are you to say yes when something fun comes together with very little notice?",
        ],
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
        "id": "R14",
        "contexts": [None, None],
        "texts": [
            "Which sounds more like you when it comes to tools and apps?",
            "Which sounds more like your approach to apps and software?",
        ],
        "options": [
            "1 - I stick to one dependable choice",
            "2 - I am always trying new ones",
            "3 - I keep a dependable favorite but test alternatives sometimes",
        ],
    },
    {
        "id": "R15",
        "contexts": [
            "Someone close to you asks for a favor when you were planning to rest.",
            "A person you care about needs help when you wanted quiet time.",
        ],
        "texts": [
            "What do you do?",
            "How do you respond?",
        ],
        "options": [
            "1 - Help right away",
            "2 - Help, but with some reluctance",
            "3 - Offer a limited version of help",
            "4 - Protect my time",
        ],
    },
    {
        "id": "R16",
        "contexts": [None, None],
        "texts": [
            "I usually notice small changes in how people look or present themselves.",
            "I tend to pick up on subtle changes in someone’s appearance.",
        ],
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=str, default="random_validation_probe.json")
    parser.add_argument("--manifest-out", type=str, default="random_validation_probe_manifest.json")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = []
    realized = []

    for family in FAMILIES:
        context = rng.choice(family["contexts"])
        text = rng.choice(family["texts"])
        realized.append({"question_id": family["id"], "context": context, "question_text": text})
        for pid in PERSON_IDS:
            rows.append(
                {
                    "person_id": pid,
                    "question_id": family["id"],
                    "context": context,
                    "question_text": text,
                    "options": family["options"],
                    "predicted_answer": None,
                }
            )

    out_path = OUTPUT_DIR / args.out
    manifest_path = OUTPUT_DIR / args.manifest_out
    out_path.write_text(json.dumps(rows, indent=2))
    manifest_path.write_text(json.dumps({"seed": args.seed, "realized_questions": realized}, indent=2))
    print(f"Wrote {len(rows)} rows to {out_path}")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
