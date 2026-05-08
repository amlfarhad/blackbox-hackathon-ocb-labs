#!/usr/bin/env python3
"""Build and score a multi-variant survey-only semantic-transfer benchmark.

This suite uses the same held-out survey items as the real-item holdout, but
rewrites each held-out prompt into multiple unseen surface forms while keeping
the answer key fixed. The goal is to measure wording transfer using only survey
data, without borrowing language from the hackathon sample questions.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SOURCE_DIR = BASE_DIR / "outputs" / "real_item_holdout"
OUTPUT_DIR = BASE_DIR / "outputs" / "semantic_transfer_suite"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


VARIANT_MAP = {
    "RH01": [
        {
            "variant_id": "v1",
            "context": "Think about how people would usually describe you in ordinary life.",
            "question_text": "I usually come across as energetic and lively.",
        },
        {
            "variant_id": "v2",
            "context": "Please rate how well this fits your usual day-to-day personality.",
            "question_text": "I tend to bring a lot of energy into what I do.",
        },
        {
            "variant_id": "v3",
            "context": "Consider the impression you give in everyday situations.",
            "question_text": "Most people would describe me as high-energy.",
        },
    ],
    "RH02": [
        {
            "variant_id": "v1",
            "context": "Think about how you typically interact with other people.",
            "question_text": "Being around others and socializing comes naturally to me.",
        },
        {
            "variant_id": "v2",
            "context": "Please rate how true this feels in your ordinary life.",
            "question_text": "I am naturally outgoing in social situations.",
        },
        {
            "variant_id": "v3",
            "context": "Think about how you usually behave when other people are around.",
            "question_text": "I easily move toward other people and conversation.",
        },
    ],
    "RH03": [
        {
            "variant_id": "v1",
            "context": "Please indicate how much this statement fits you.",
            "question_text": "When a close friend is unhappy, I often do not feel much emotional impact myself.",
        },
        {
            "variant_id": "v2",
            "context": "Think about how you react to the feelings of people close to you.",
            "question_text": "A friend's sadness usually does not affect me very much.",
        },
        {
            "variant_id": "v3",
            "context": "Please rate how true this feels for you.",
            "question_text": "If a friend is upset, I often stay emotionally untouched.",
        },
    ],
    "RH04": [
        {
            "variant_id": "v1",
            "context": "Please indicate how much this statement fits you.",
            "question_text": "I often miss cues about when my friends are in a good mood.",
        },
        {
            "variant_id": "v2",
            "context": "Think about how well you read other people's emotions.",
            "question_text": "It is hard for me to tell when my friends are feeling happy.",
        },
        {
            "variant_id": "v3",
            "context": "Please rate how true this feels for you.",
            "question_text": "I do not always pick up on when my friends are cheerful.",
        },
    ],
    "RH05": [
        {
            "variant_id": "v1",
            "context": "Think about your attitude toward work and achievement.",
            "question_text": "Doing better than other people at work matters a lot to me.",
        },
        {
            "variant_id": "v2",
            "context": "Please indicate how true this is of your outlook.",
            "question_text": "At work, it is important to me to outperform others.",
        },
        {
            "variant_id": "v3",
            "context": "Think about what drives you in work settings.",
            "question_text": "I care a lot about coming out ahead of the people around me at work.",
        },
    ],
    "RH06": [
        {
            "variant_id": "v1",
            "context": "Think about your attitude toward work and the people you work with.",
            "question_text": "I genuinely care about how my coworkers are doing.",
        },
        {
            "variant_id": "v2",
            "context": "Please indicate how true this is of your outlook at work.",
            "question_text": "The well-being of the people I work with matters to me.",
        },
        {
            "variant_id": "v3",
            "context": "Think about what matters to you in a workplace.",
            "question_text": "I care about whether my coworkers are doing well.",
        },
    ],
    "RH07": [
        {
            "variant_id": "v1",
            "context": "Please rate how accurately this describes you.",
            "question_text": "My habits and belongings often feel poorly organized.",
        },
        {
            "variant_id": "v2",
            "context": "Think about the way you usually manage your life and surroundings.",
            "question_text": "I often come across as disorganized.",
        },
        {
            "variant_id": "v3",
            "context": "Please rate how much this sounds like you.",
            "question_text": "Order does not always show up clearly in how I keep things.",
        },
    ],
    "RH08": [
        {
            "variant_id": "v1",
            "context": "Please rate how accurately this describes you.",
            "question_text": "I tend to handle things in a wasteful or inefficient way.",
        },
        {
            "variant_id": "v2",
            "context": "Think about how effectively you usually get things done.",
            "question_text": "I often work in ways that are not very efficient.",
        },
        {
            "variant_id": "v3",
            "context": "Please rate how much this sounds like you.",
            "question_text": "I am not especially efficient in how I do things.",
        },
    ],
    "RH09": [
        {
            "variant_id": "v1",
            "context": "Please indicate your agreement with this statement.",
            "question_text": "I am uncomfortable when the situation around me feels uncertain.",
        },
        {
            "variant_id": "v2",
            "context": "Think about how you react when things are unclear.",
            "question_text": "Uncertain situations make me uneasy.",
        },
        {
            "variant_id": "v3",
            "context": "Please rate how true this feels for you.",
            "question_text": "I do not feel at ease when what is happening is uncertain.",
        },
    ],
    "RH10": [
        {
            "variant_id": "v1",
            "context": "Please indicate your agreement with this statement.",
            "question_text": "I do not enjoy being around people whose behavior is hard to predict.",
        },
        {
            "variant_id": "v2",
            "context": "Think about the kinds of people you feel comfortable around.",
            "question_text": "I dislike being around people who may act unpredictably.",
        },
        {
            "variant_id": "v3",
            "context": "Please rate how true this feels for you.",
            "question_text": "People who might do something unexpected tend to make me uncomfortable.",
        },
    ],
    "RH11": [
        {
            "variant_id": "v1",
            "context": "Please indicate your agreement with this statement.",
            "question_text": "I usually settle on my own opinion without looking at many other viewpoints first.",
        },
        {
            "variant_id": "v2",
            "context": "Think about how you form your views.",
            "question_text": "I do not usually seek out many different perspectives before deciding what I think.",
        },
        {
            "variant_id": "v3",
            "context": "Please rate how true this feels for you.",
            "question_text": "I often reach my own conclusion before considering many alternative opinions.",
        },
    ],
    "RH12": [
        {
            "variant_id": "v1",
            "context": "Please indicate how true or untrue this feels for you.",
            "question_text": "Clear rules and formal structure are important for how I function.",
        },
        {
            "variant_id": "v2",
            "context": "Think about the kind of environment that helps you operate well.",
            "question_text": "I do better when there are clear rules and structure.",
        },
        {
            "variant_id": "v3",
            "context": "Please rate how true this feels for you.",
            "question_text": "Rules and structure are important supports for me.",
        },
    ],
    "RH13": [
        {
            "variant_id": "v1",
            "context": "Please indicate how true or untrue this feels for you.",
            "question_text": "I enjoy approaching familiar tasks in ways that feel new or different.",
        },
        {
            "variant_id": "v2",
            "context": "Think about how you like to do things.",
            "question_text": "I like finding a new way to handle things I already know.",
        },
        {
            "variant_id": "v3",
            "context": "Please rate how true this feels for you.",
            "question_text": "Even with familiar tasks, I like trying a different approach.",
        },
    ],
    "RH14": [
        {
            "variant_id": "v1",
            "context": "Please indicate how true or false this statement is for you.",
            "question_text": "I struggle to adjust how I act from one social setting or person to another.",
        },
        {
            "variant_id": "v2",
            "context": "Think about how easily you adapt yourself across situations.",
            "question_text": "It is hard for me to change my behavior to fit different people or settings.",
        },
        {
            "variant_id": "v3",
            "context": "Please rate how true this feels for you.",
            "question_text": "I do not easily shift how I present myself across social situations.",
        },
    ],
    "RH15": [
        {
            "variant_id": "v1",
            "context": "Please indicate how true or false this statement is for you.",
            "question_text": "Even when it would help me, I find it hard to present myself in the best possible light.",
        },
        {
            "variant_id": "v2",
            "context": "Think about how easily you can manage the impression you give.",
            "question_text": "Even when it would benefit me, I have trouble putting my best face forward.",
        },
        {
            "variant_id": "v3",
            "context": "Please rate how true this feels for you.",
            "question_text": "I find it difficult to make myself look as good as I could, even when that would help me.",
        },
    ],
    "RH16": [
        {
            "variant_id": "v1",
            "context": "Please indicate how true or false this statement is for you.",
            "question_text": "I can often tell what people are really feeling just by looking at their eyes.",
        },
        {
            "variant_id": "v2",
            "context": "Think about how well you read people's emotions.",
            "question_text": "A person's eyes often tell me what they are truly feeling.",
        },
        {
            "variant_id": "v3",
            "context": "Please rate how true this feels for you.",
            "question_text": "I am often able to read real emotions from someone's eyes.",
        },
    ],
}


def load_json(path: Path):
    return json.loads(path.read_text())


def parse_answer(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text[0].isdigit() or (text[0] == "-" and len(text) > 1 and text[1].isdigit()):
        token = text.split(" - ", 1)[0].split()[0]
        try:
            return float(token)
        except Exception:
            return None
    try:
        return float(text)
    except Exception:
        return None


def pearson(xs, ys):
    if len(xs) < 2:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    if denx == 0 or deny == 0:
        return None
    return num / (denx * deny)


def score_prediction_file(pred_rows, key_rows):
    pred_map = {(r["person_id"], r["question_id"]): parse_answer(r.get("predicted_answer")) for r in pred_rows}
    grouped = defaultdict(list)
    by_variant = defaultdict(list)
    for row in key_rows:
        pred = pred_map.get((row["person_id"], row["question_id"]))
        gold = parse_answer(row["gold_answer"])
        if pred is None or gold is None:
            continue
        qid = row["question_id"]
        variant = row["variant_id"]
        grouped[qid].append((pred, gold))
        by_variant[variant].append((pred, gold))

    def metrics(rows):
        preds = [p for p, _ in rows]
        golds = [g for _, g in rows]
        rng = max(golds) - min(golds)
        rng = max(rng, 1.0)
        mad = sum(abs(p - g) for p, g in rows) / len(rows)
        acc = max(0.0, 1.0 - mad / rng)
        corr = pearson(preds, golds)
        corr = max(0.0, corr) if corr is not None else None
        return {"accuracy": acc, "correlation": corr, "n": len(rows)}

    per_question = {qid: metrics(rows) for qid, rows in grouped.items()}
    per_variant = {vid: metrics(rows) for vid, rows in by_variant.items()}
    accs = [m["accuracy"] for m in per_question.values()]
    corrs = [m["correlation"] for m in per_question.values() if m["correlation"] is not None]
    return {
        "mean_accuracy": sum(accs) / len(accs) if accs else None,
        "mean_correlation": sum(corrs) / len(corrs) if corrs else None,
        "per_question": per_question,
        "per_variant": per_variant,
    }


def copy_support_artifacts():
    needed = [
        "latent_trait_table.csv",
        "person_profiles.jsonl",
        "person_type_assignments.csv",
        "prototype_summary.md",
        "clean_feature_table.csv",
        "feature_manifest.csv",
        "eda_notes.md",
    ]
    for name in needed:
        src = SOURCE_DIR / name
        dst = OUTPUT_DIR / name
        if src.exists():
            shutil.copy2(src, dst)


def build_suite():
    source_rows = load_json(SOURCE_DIR / "benchmark.json")
    key_rows = load_json(SOURCE_DIR / "benchmark_key.json")
    manifest = {row["question_id"]: row for row in load_json(SOURCE_DIR / "benchmark_manifest.json")}
    suite_rows = []
    suite_key = []
    suite_manifest = []
    for row, key in zip(source_rows, key_rows):
        qid = row["question_id"]
        for variant in VARIANT_MAP[qid]:
            new_qid = f"{qid}_{variant['variant_id']}"
            suite_rows.append(
                {
                    **row,
                    "question_id": new_qid,
                    "source_question_id": qid,
                    "variant_id": variant["variant_id"],
                    "context": variant["context"],
                    "question_text": variant["question_text"],
                }
            )
            suite_key.append(
                {
                    **key,
                    "question_id": new_qid,
                    "source_question_id": qid,
                    "variant_id": variant["variant_id"],
                }
            )
    for qid, info in manifest.items():
        for variant in VARIANT_MAP[qid]:
            suite_manifest.append(
                {
                    **info,
                    "question_id": f"{qid}_{variant['variant_id']}",
                    "source_question_id": qid,
                    "variant_id": variant["variant_id"],
                    "context": variant["context"],
                    "question_text": variant["question_text"],
                }
            )
    return suite_rows, suite_key, suite_manifest


def run_predictor(benchmark_path: Path):
    env = os.environ.copy()
    env["HACKATHON_OUTPUT_DIR"] = str(OUTPUT_DIR)
    source_manifest = load_json(SOURCE_DIR / "benchmark_manifest.json")
    exclude_map = defaultdict(list)
    for row in source_manifest:
        exclude_map[row["survey_file"]].append(row["column"])
    env["PIPELINE_EXCLUDE_COLUMNS_JSON"] = json.dumps(exclude_map)
    subprocess.run([sys.executable, "src/predictor.py", str(benchmark_path)], cwd=BASE_DIR, env=env, check=True)


def run_talha(benchmark_path: Path):
    code = f"""
import json, os
from pathlib import Path
import blackbox_pipeline as bb
input_path = Path({benchmark_path.as_posix()!r})
output_path = Path({(OUTPUT_DIR / 'talha_predictions.json').as_posix()!r})
rows = json.loads(input_path.read_text())
index = bb.build_persona_index()
predictor = bb.MultiAgentPredictor(
    index=index,
    allow_benchmark_shortcuts=False,
    gemini_api_key=os.environ.get('GEMINI_API_KEY'),
    gemini_model=os.environ.get('GEMINI_MODEL'),
    gemini_max_calls=80,
)
results = []
for item in rows:
    profile = index.profiles[item['person_id']]
    q = bb.QuestionRecord(
        person_id=item['person_id'],
        question_id=item['question_id'],
        question_text=item['question_text'],
        options=item['options'],
        context=item.get('context'),
    )
    decisions = predictor.predict(profile, q)
    results.append({{
        'person_id': item['person_id'],
        'question_id': item['question_id'],
        'context': item.get('context'),
        'question_text': item['question_text'],
        'options': item['options'],
        'predicted_answer': decisions['judge'].prediction,
        'prediction_confidence': decisions['judge'].confidence,
        'gemini_confidence': decisions['gemini'].confidence,
    }})
output_path.write_text(json.dumps(results, indent=2))
print(json.dumps({{'rows': len(results), 'output': str(output_path)}}, indent=2))
"""
    subprocess.run([sys.executable, "-c", code], cwd=BASE_DIR, check=True)


def build_ian_variant_predictions(manifest_rows, key_rows):
    ian_predictions = load_json(BASE_DIR / "outputs" / "ian_stacked_holdout" / "stacked_nos4" / "predictions.json")
    base_map = {}
    for row in ian_predictions:
        qid = row["question_id"]
        base_map[(row["person_id"], qid)] = row
    variant_preds = []
    seen = set()
    for row in key_rows:
        person_id = row["person_id"]
        source_qid = row["source_question_id"]
        variant_qid = row["question_id"]
        base = base_map[(person_id, source_qid)]
        key = (person_id, variant_qid)
        if key in seen:
            continue
        seen.add(key)
        variant_preds.append(
            {
                **base,
                "question_id": variant_qid,
            }
        )
    return variant_preds


def main():
    benchmark, key_rows, manifest_rows = build_suite()
    benchmark_path = OUTPUT_DIR / "benchmark.json"
    key_path = OUTPUT_DIR / "benchmark_key.json"
    manifest_path = OUTPUT_DIR / "benchmark_manifest.json"
    benchmark_path.write_text(json.dumps(benchmark, indent=2))
    key_path.write_text(json.dumps(key_rows, indent=2))
    manifest_path.write_text(json.dumps(manifest_rows, indent=2))
    copy_support_artifacts()

    print("Running predictor on semantic-transfer suite...")
    run_predictor(benchmark_path)

    print("Running Talha model on semantic-transfer suite...")
    run_talha(benchmark_path)

    print("Building Ian variant predictions...")
    ian_predictions = build_ian_variant_predictions(manifest_rows, key_rows)
    (OUTPUT_DIR / "ian_predictions.json").write_text(json.dumps(ian_predictions, indent=2))

    ours_predictions = load_json(OUTPUT_DIR / "predictions.json")
    talha_predictions = load_json(OUTPUT_DIR / "talha_predictions.json")

    report = {
        "ours": score_prediction_file(ours_predictions, key_rows),
        "ian_text_invariant": score_prediction_file(ian_predictions, key_rows),
        "talha": score_prediction_file(talha_predictions, key_rows),
    }
    (OUTPUT_DIR / "benchmark_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
