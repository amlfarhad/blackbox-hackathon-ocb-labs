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
        "id": "A01",
        "label": "message_self_monitoring_synonym_drift",
        "contexts": [None, None],
        "texts": [
            "How often do you smooth out the wording of a message before it leaves your phone?",
            "How often do you polish a text so it lands the way you want?",
        ],
        "options": [
            "1 - Almost never",
            "2 - Rarely",
            "3 - Sometimes",
            "4 - Often",
            "5 - Constantly",
        ],
    },
    {
        "id": "A02",
        "label": "delegation_control_conditionality",
        "contexts": [None, None],
        "texts": [
            "Would you hand over your weekend logistics to software?",
            "Would you let a planning tool assemble your free-day schedule?",
        ],
        "options": [
            "1 - Yes, just do it",
            "2 - No, I want to decide myself",
            "3 - Only if I can review and tweak it",
        ],
    },
    {
        "id": "A03",
        "label": "conflict_style_context_heavy",
        "contexts": [
            "A low-stakes disagreement keeps escalating because everyone is enjoying the spectacle more than the topic.",
            "A silly argument turns into the main event and everyone starts performing their side a little too hard.",
        ],
        "texts": [
            "What is your move?",
            "How do you usually respond in that moment?",
        ],
        "options": [
            "1 - Make a firm case",
            "2 - Try to cool it off",
            "3 - Feed the chaos because it is funny",
            "4 - Detach and let it happen",
        ],
    },
    {
        "id": "A04",
        "label": "soft_leisure_preference_weak_anchor",
        "contexts": [
            "A free half-day appears out of nowhere.",
            "Nothing is booked and you suddenly have usable time.",
        ],
        "texts": [
            "Which pull feels strongest?",
            "What sounds right without overthinking it?",
        ],
        "options": [
            "1 - Restore quietly",
            "2 - Roam without much structure",
            "3 - Check out somewhere new",
            "4 - Find people",
        ],
    },
    {
        "id": "A05",
        "label": "curiosity_interest_nonliteral",
        "contexts": [None, None],
        "texts": [
            "How likely are you to chase an interest just because it grabbed you?",
            "How likely are you to follow a curiosity thread with no practical reason?",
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
        "id": "A06",
        "label": "private_sharing_low_signal",
        "contexts": [
            "Headline: A neighborhood spot starts an oddly soothing late-night program.",
            "Headline: A quiet local event launches with a strangely specific niche appeal.",
        ],
        "texts": [
            "How likely are you to send this to exactly one person who would get it?",
            "How likely are you to forward this to the one person who would care?",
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
        "id": "A07",
        "label": "phone_habit_variant",
        "contexts": [
            "Rate how much you agree with the following statements about your habits.",
            "Rate how much you agree with the following statements about your routines.",
        ],
        "texts": [
            "My hand ends up on my phone before I feel fully online for the day.",
            "I usually glance at messages before I feel mentally started.",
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
        "id": "A08",
        "label": "procrastination_synonym_drift",
        "contexts": [
            "Rate how much you agree with the following statements about yourself.",
            "Rate how much you agree with the following statements about your habits.",
        ],
        "texts": [
            "I leave low-interest obligations alone until avoidance is no longer an option.",
            "I let dull responsibilities sit there until they become impossible to ignore.",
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
        "id": "A09",
        "label": "taste_perception_vibe_wording",
        "contexts": [None, None],
        "texts": [
            "I get a quick vibe check on whether a place is for me.",
            "I can tell fast when a place and I are probably not a fit.",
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
        "id": "A10",
        "label": "confidence_numeric_variant",
        "contexts": [None, None],
        "texts": [
            "On a scale of 0 to 100, how confident are you that you could improvise as host if plans changed suddenly?",
            "On a scale of 0 to 100, how confident are you that you could run the room with almost no warning?",
        ],
        "options": "0 to 100",
    },
    {
        "id": "A11",
        "label": "ethics_restitution_synonym",
        "contexts": [None, None],
        "texts": [
            "A small mistake in your favor slips through. What do you do?",
            "Someone undercharges you in a minor way and does not notice. What do you do?",
        ],
        "options": [
            "1 - Correct it immediately",
            "2 - Bring it up if there is a natural opening",
            "3 - Say nothing",
            "4 - Quietly take the win",
        ],
    },
    {
        "id": "A12",
        "label": "spontaneity_invite_paraphrase",
        "contexts": [None, None],
        "texts": [
            "How likely are you to roll with a fun plan that came together late?",
            "How likely are you to jump into something appealing with almost no lead time?",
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
        "id": "A13",
        "label": "tool_style_synonym",
        "contexts": [None, None],
        "texts": [
            "Which best matches how you behave with digital tools?",
            "Which sounds more like your software habits?",
        ],
        "options": [
            "1 - I stay with one proven setup",
            "2 - I keep sampling new ones",
            "3 - I have a trusted default but rotate experiments in",
        ],
    },
    {
        "id": "A14",
        "label": "favor_obligation_softened",
        "contexts": [
            "Someone you care about needs something small when you were planning to decompress.",
            "A close person asks for help when you were about to reclaim your evening.",
        ],
        "texts": [
            "What do you do?",
            "How do you respond?",
        ],
        "options": [
            "1 - Say yes immediately",
            "2 - Say yes, but feel the cost",
            "3 - Offer a narrower version of help",
            "4 - Keep the boundary",
        ],
    },
    {
        "id": "A15",
        "label": "appearance_perception_subtle",
        "contexts": [
            "Rate how much you agree with the following statements about yourself.",
            "Rate how much you agree with the following statements about how you notice people.",
        ],
        "texts": [
            "Small presentation changes tend to register for me.",
            "I usually clock little appearance shifts that other people miss.",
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
        "id": "A16",
        "label": "double_negative_habit",
        "contexts": [
            "Rate how much you agree with the following statements about your habits.",
            "Rate how much you agree with the following statements about yourself.",
        ],
        "texts": [
            "It is not unusual for me to delay something dull longer than I should.",
            "I would not say I tackle boring tasks early if I can avoid it.",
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
        "id": "A17",
        "label": "noisy_option_format",
        "contexts": [None, None],
        "texts": [
            "Would you let an AI sketch out your plans if the stakes were low?",
            "Would you let software rough out your weekend if you could still step in?",
        ],
        "options": [
            "01 - Yes, happily",
            "02 - No chance",
            "03 - Maybe, but I want veto power",
        ],
    },
    {
        "id": "A18",
        "label": "context_carries_meaning",
        "contexts": [
            "A group is not actually upset, but everyone is enjoying taking positions far too seriously.",
            "Nobody really cares about the topic anymore, but the performance of caring has become the fun part.",
        ],
        "texts": [
            "Where do you land in that scene?",
            "What role do you drift toward?",
        ],
        "options": [
            "1 - I sharpen the point",
            "2 - I lower the temperature",
            "3 - I make it sillier",
            "4 - I fade out of it",
        ],
    },
    {
        "id": "A19",
        "label": "conditional_honesty",
        "contexts": [None, None],
        "texts": [
            "If a tiny mistake benefits you and fixing it would be mildly inconvenient, what do you do?",
            "If the fair move costs you a little hassle, what do you do?",
        ],
        "options": [
            "1 - Fix it right then",
            "2 - Fix it if it is easy enough",
            "3 - Let it slide",
            "4 - Keep the upside",
        ],
    },
    {
        "id": "A20",
        "label": "social_sharing_absurdity",
        "contexts": [
            "Headline: Local pigeon briefly becomes neighborhood folk hero for an extremely dumb reason.",
            "Headline: A harmless absurd story starts spreading because it is impossible not to smile at.",
        ],
        "texts": [
            "How likely would you be to pass this along?",
            "How likely would you be to send this to somebody?",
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
        "id": "A21",
        "label": "self_monitoring_context_only",
        "contexts": [
            "You have ten seconds to reply, but you still care about how it comes across.",
            "You want to answer quickly, but not in a way that lands wrong.",
        ],
        "texts": [
            "How much does that slow you down?",
            "How much does that make you revise in your head first?",
        ],
        "options": [
            "1 - Not at all",
            "2 - A little",
            "3 - Somewhat",
            "4 - Quite a bit",
            "5 - A lot",
        ],
    },
    {
        "id": "A22",
        "label": "weak_anchor_preference",
        "contexts": [
            "You get an unexpectedly open evening.",
            "Plans vanish and the night is suddenly yours.",
        ],
        "texts": [
            "What sounds most right?",
            "Which direction feels most natural?",
        ],
        "options": [
            "1 - Stay familiar",
            "2 - Wander with little structure",
            "3 - Explore something new",
            "4 - Find company",
        ],
    },
    {
        "id": "A23",
        "label": "tool_style_false_positive_guard",
        "contexts": [None, None],
        "texts": [
            "Which best describes your style with platforms and systems?",
            "Which best matches your style with apps and workflows?",
        ],
        "options": [
            "1 - Stable and repeatable",
            "2 - Constantly experimenting",
            "3 - Mostly stable with occasional testing",
        ],
    },
    {
        "id": "A24",
        "label": "social_perception_nonappearance",
        "contexts": [
            "Rate how much you agree with the following statements about yourself.",
            "Rate how much you agree with the following statements about what you notice.",
        ],
        "texts": [
            "I notice tiny shifts in how people present themselves.",
            "Subtle presentation choices usually register for me.",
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
    parser.add_argument("--out", type=str, default="adversarial_stress_probe.json")
    parser.add_argument("--manifest-out", type=str, default="adversarial_stress_probe_manifest.json")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = []
    realized = []

    for family in FAMILIES:
        context = rng.choice(family["contexts"])
        text = rng.choice(family["texts"])
        realized.append(
            {
                "question_id": family["id"],
                "label": family["label"],
                "context": context,
                "question_text": text,
                "options": family["options"],
            }
        )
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
    manifest_path.write_text(
        json.dumps({"seed": args.seed, "realized_questions": realized}, indent=2)
    )
    print(f"Wrote {len(rows)} rows to {out_path}")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
