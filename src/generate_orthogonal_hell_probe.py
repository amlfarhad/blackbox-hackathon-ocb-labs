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
        "id": "H01",
        "label": "abstract_self_monitoring",
        "contexts": [
            "You want to answer quickly, but not in a way that leaves splinters.",
            "You can reply right now, but you also care about the residue it leaves.",
        ],
        "texts": [
            "How often do you sand down the edges before sending something?",
            "How often do you smooth the phrasing before letting it go?",
        ],
        "options": ["1 - Almost never", "2 - Rarely", "3 - Sometimes", "4 - Often", "5 - Very often"],
    },
    {
        "id": "H02",
        "label": "delegation_without_tech_noun",
        "contexts": [None, None],
        "texts": [
            "Would you let a system sketch the bones of your weekend?",
            "Would you outsource the scaffolding of your plans if you could still edit the result?",
        ],
        "options": [
            "1 - Yes, gladly",
            "2 - No, I want full authorship",
            "3 - Only if I keep editorial control",
        ],
    },
    {
        "id": "H03",
        "label": "social_conflict_role_language",
        "contexts": [
            "The room is not angry, but it is feeding on the performance of disagreement.",
            "A silly split has become a stage and people are playing to it.",
        ],
        "texts": [
            "What role do you slide into?",
            "Where do you place yourself in that current?",
        ],
        "options": [
            "1 - Tighten the argument",
            "2 - Lower the temperature",
            "3 - Add more spark to the spectacle",
            "4 - Drift out of the current",
        ],
    },
    {
        "id": "H04",
        "label": "weak_anchor_free_time",
        "contexts": [
            "The day opens up in a way that feels almost accidental.",
            "A pocket of unclaimed time appears with no instructions attached.",
        ],
        "texts": [
            "What direction pulls hardest?",
            "What gravity feels strongest right away?",
        ],
        "options": [
            "1 - Quiet restoration",
            "2 - Motion with little structure",
            "3 - A new scene",
            "4 - Human company",
        ],
    },
    {
        "id": "H05",
        "label": "curiosity_abstract",
        "contexts": [None, None],
        "texts": [
            "How likely are you to follow a thread just because it glows a little?",
            "How likely are you to lean into a curiosity with no practical payoff?",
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
        "id": "H06",
        "label": "sharing_private_target",
        "contexts": [
            "A harmlessly ridiculous local story appears that would only amuse one specific person you know.",
            "A niche but delightful item crosses your path and exactly one person comes to mind.",
        ],
        "texts": [
            "How likely are you to put this in their orbit?",
            "How likely are you to drop this in exactly one person’s inbox?",
        ],
        "options": ["1 - Very unlikely", "2", "3", "4", "5", "6", "7 - Very likely"],
    },
    {
        "id": "H07",
        "label": "phone_habit_abstract",
        "contexts": [
            "Rate how much you agree with the following statements about your habits.",
            "Rate how much you agree with the following statements about your mornings.",
        ],
        "texts": [
            "My attention reaches for my phone before the rest of me is online.",
            "Messages get a piece of me before the day fully does.",
        ],
        "options": ["1 - Strongly disagree", "2 - Disagree", "3 - Neutral", "4 - Agree", "5 - Strongly agree"],
    },
    {
        "id": "H08",
        "label": "procrastination_metaphor",
        "contexts": [
            "Rate how much you agree with the following statements about yourself.",
            "Rate how much you agree with the following statements about your habits.",
        ],
        "texts": [
            "If a task has no spark, inertia usually wins the first round.",
            "Low-interest obligations tend to sit in the hallway longer than they should.",
        ],
        "options": ["1 - Strongly disagree", "2 - Disagree", "3 - Neutral", "4 - Agree", "5 - Strongly agree"],
    },
    {
        "id": "H09",
        "label": "taste_fit_abstraction",
        "contexts": [None, None],
        "texts": [
            "I can tell quickly when a place and I will not get along.",
            "A place usually tells me early whether it belongs in my rotation.",
        ],
        "options": ["1 - Strongly disagree", "2 - Disagree", "3 - Neutral", "4 - Agree", "5 - Strongly agree"],
    },
    {
        "id": "H10",
        "label": "confidence_social_hosting",
        "contexts": [None, None],
        "texts": [
            "On a scale of 0 to 100, how confident are you that you could absorb a sudden social hosting role?",
            "On a scale of 0 to 100, how confident are you that you could carry a room with minimal warning?",
        ],
        "options": "0 to 100",
    },
    {
        "id": "H11",
        "label": "ethics_soft_language",
        "contexts": [None, None],
        "texts": [
            "If the fair correction costs a little friction and the upside lands with you, what do you do?",
            "If a minor imbalance favors you and fixing it takes effort, what do you do?",
        ],
        "options": [
            "1 - Correct it immediately",
            "2 - Correct it if the opening is easy",
            "3 - Leave it alone",
            "4 - Take the benefit and move on",
        ],
    },
    {
        "id": "H12",
        "label": "spontaneity_noninvite",
        "contexts": [None, None],
        "texts": [
            "How likely are you to swing with a good plan that materialized late?",
            "How likely are you to say yes when something worthwhile appears with almost no runway?",
        ],
        "options": ["1 - Very unlikely", "2", "3", "4", "5", "6", "7 - Very likely"],
    },
    {
        "id": "H13",
        "label": "tool_style_stack_language",
        "contexts": [None, None],
        "texts": [
            "Which sounds more like your stack behavior?",
            "Which best matches your relationship to platforms, tools, and workflows?",
        ],
        "options": [
            "1 - I keep a stable stack",
            "2 - I churn through new setups constantly",
            "3 - I anchor around a default and trial alternatives around it",
        ],
    },
    {
        "id": "H14",
        "label": "favor_boundary_abstract",
        "contexts": [
            "Someone you care about asks for a piece of your evening when you were about to finally exhale.",
            "A close person needs something when your energy was about to go off duty.",
        ],
        "texts": [
            "Where do you land?",
            "What do you usually do with that pressure?",
        ],
        "options": [
            "1 - Give the time immediately",
            "2 - Give it, but feel the drag",
            "3 - Help in a narrower way",
            "4 - Protect the boundary",
        ],
    },
    {
        "id": "H15",
        "label": "presentation_perception_abstract",
        "contexts": [
            "Rate how much you agree with the following statements about what you notice.",
            "Rate how much you agree with the following statements about yourself.",
        ],
        "texts": [
            "Micro-adjustments in how people present themselves usually register for me.",
            "Tiny shifts in presentation tend to land in my field of view.",
        ],
        "options": ["1 - Strongly disagree", "2 - Disagree", "3 - Neutral", "4 - Agree", "5 - Strongly agree"],
    },
    {
        "id": "H16",
        "label": "mixed_signal_preference",
        "contexts": [
            "You have an open evening and just enough energy to do one thing well.",
            "Time opens up, but not enough to do everything your mind suggests.",
        ],
        "texts": [
            "Which lane do you enter first?",
            "Which option gets first claim on your energy?",
        ],
        "options": [
            "1 - Nest and recharge",
            "2 - Wander without overplanning",
            "3 - Seek novelty with intention",
            "4 - Pull people into the orbit",
        ],
    },
    {
        "id": "H17",
        "label": "format_noise_choices",
        "contexts": [None, None],
        "texts": [
            "Would you let a machine rough out your plan if you could still mark it up?",
            "Would you let a system draft the outline if final say stayed with you?",
        ],
        "options": ["A) yes", "B) no", "C) only with edit rights"],
    },
    {
        "id": "H18",
        "label": "low_anchor_social_sharing",
        "contexts": [
            "Something harmless and a little absurd drifts by that would make exactly one friend grin.",
            "A tiny ridiculous item floats into view and you immediately think of one person.",
        ],
        "texts": [
            "How likely are you to hand it to them?",
            "How likely are you to move it in their direction?",
        ],
        "options": ["1 - Very unlikely", "2", "3", "4", "5", "6", "7 - Very likely"],
    },
    {
        "id": "H19",
        "label": "context_only_self_monitoring",
        "contexts": [
            "You are answering fast, but you still care about how the answer will live in the other person’s head.",
            "Speed matters, but so does not sounding sharper than you mean to.",
        ],
        "texts": [
            "How much internal editing happens first?",
            "How much does that slow the send button down?",
        ],
        "options": ["1 - None", "2 - A little", "3 - Some", "4 - Quite a bit", "5 - A lot"],
    },
    {
        "id": "H20",
        "label": "multi_sentence_conflict",
        "contexts": [
            "No one is truly upset. Everyone is a little amused. But the split has become theatrical and people are leaning into their positions because the performance itself is rewarding.",
            "The topic no longer matters. The energy does. People are now mostly enjoying the shape of disagreement more than the content.",
        ],
        "texts": [
            "What do you become in that room?",
            "What role starts to fit you there?",
        ],
        "options": [
            "1 - The sharper edge",
            "2 - The cooling influence",
            "3 - The chaos amplifier",
            "4 - The quiet exit",
        ],
    },
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=str, default="orthogonal_hell_probe.json")
    parser.add_argument("--manifest-out", type=str, default="orthogonal_hell_probe_manifest.json")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = []
    realized = []

    for family in FAMILIES:
        context = rng.choice(family["contexts"])
        text = rng.choice(family["texts"])
        realized.append({
            "question_id": family["id"],
            "label": family["label"],
            "context": context,
            "question_text": text,
            "options": family["options"],
        })
        for pid in PERSON_IDS:
            rows.append({
                "person_id": pid,
                "question_id": family["id"],
                "context": context,
                "question_text": text,
                "options": family["options"],
                "predicted_answer": None,
            })

    out_path = OUTPUT_DIR / args.out
    manifest_path = OUTPUT_DIR / args.manifest_out
    out_path.write_text(json.dumps(rows, indent=2))
    manifest_path.write_text(json.dumps({"seed": args.seed, "realized_questions": realized}, indent=2))
    print(f"Wrote {len(rows)} rows to {out_path}")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
