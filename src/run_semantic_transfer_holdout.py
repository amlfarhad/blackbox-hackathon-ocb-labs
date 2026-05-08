#!/usr/bin/env python3
"""Build and score a survey-only semantic-transfer holdout.

This benchmark reuses the real held-out items from Surveys 1-3, but rewrites
their surface form into unseen wording while keeping the underlying target and
options fixed. That lets us evaluate wording transfer without looking at the
hackathon sample questions.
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
OUTPUT_DIR = BASE_DIR / "outputs" / "semantic_transfer_holdout"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


PARAPHRASE_MAP = {
    "RH01": {
        "context": "Think about how people would usually describe you in ordinary life.",
        "question_text": "I usually come across as energetic and lively.",
    },
    "RH02": {
        "context": "Think about how you typically interact with other people.",
        "question_text": "Being around others and socializing comes naturally to me.",
    },
    "RH03": {
        "context": "Please indicate how much this statement fits you.",
        "question_text": "When a close friend is unhappy, I often do not feel much emotional impact myself.",
    },
    "RH04": {
        "context": "Please indicate how much this statement fits you.",
        "question_text": "I often miss cues about when my friends are in a good mood.",
    },
    "RH05": {
        "context": "Think about your attitude toward work and achievement.",
        "question_text": "Doing better than other people at work matters a lot to me.",
    },
    "RH06": {
        "context": "Think about your attitude toward work and the people you work with.",
        "question_text": "I genuinely care about how my coworkers are doing.",
    },
    "RH07": {
        "context": "Please rate how accurately this describes you.",
        "question_text": "My habits and belongings often feel poorly organized.",
    },
    "RH08": {
        "context": "Please rate how accurately this describes you.",
        "question_text": "I tend to handle things in a wasteful or inefficient way.",
    },
    "RH09": {
        "context": "Please indicate your agreement with this statement.",
        "question_text": "I am uncomfortable when the situation around me feels uncertain.",
    },
    "RH10": {
        "context": "Please indicate your agreement with this statement.",
        "question_text": "I do not enjoy being around people whose behavior is hard to predict.",
    },
    "RH11": {
        "context": "Please indicate your agreement with this statement.",
        "question_text": "I usually settle on my own opinion without looking at many other viewpoints first.",
    },
    "RH12": {
        "context": "Please indicate how true or untrue this feels for you.",
        "question_text": "Clear rules and formal structure are important for how I function.",
    },
    "RH13": {
        "context": "Please indicate how true or untrue this feels for you.",
        "question_text": "I enjoy approaching familiar tasks in ways that feel new or different.",
    },
    "RH14": {
        "context": "Please indicate how true or false this statement is for you.",
        "question_text": "I struggle to adjust how I act from one social setting or person to another.",
    },
    "RH15": {
        "context": "Please indicate how true or false this statement is for you.",
        "question_text": "Even when it would help me, I find it hard to present myself in the best possible light.",
    },
    "RH16": {
        "context": "Please indicate how true or false this statement is for you.",
        "question_text": "I can often tell what people are really feeling just by looking at their eyes.",
    },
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
    for row in key_rows:
        pred = pred_map.get((row["person_id"], row["question_id"]))
        gold = parse_answer(row["gold_answer"])
        if pred is None or gold is None:
            continue
        grouped[row["question_id"]].append((pred, gold))

    per_question = {}
    accs = []
    corrs = []
    for qid, rows in grouped.items():
        preds = [p for p, _ in rows]
        golds = [g for _, g in rows]
        rng = max(golds) - min(golds)
        rng = max(rng, 1.0)
        mad = sum(abs(p - g) for p, g in rows) / len(rows)
        acc = max(0.0, 1.0 - mad / rng)
        corr = pearson(preds, golds)
        corr = max(0.0, corr) if corr is not None else None
        per_question[qid] = {
            "accuracy": acc,
            "correlation": corr,
            "n": len(rows),
        }
        accs.append(acc)
        if corr is not None:
            corrs.append(corr)
    return {
        "mean_accuracy": sum(accs) / len(accs) if accs else None,
        "mean_correlation": sum(corrs) / len(corrs) if corrs else None,
        "per_question": per_question,
    }


def build_benchmark():
    source_rows = load_json(SOURCE_DIR / "benchmark.json")
    rewritten = []
    for row in source_rows:
        spec = PARAPHRASE_MAP[row["question_id"]]
        out = dict(row)
        out["context"] = spec["context"]
        out["question_text"] = spec["question_text"]
        rewritten.append(out)
    return rewritten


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


def run_predictor(benchmark_path: Path):
    env = os.environ.copy()
    env["HACKATHON_OUTPUT_DIR"] = str(OUTPUT_DIR)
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
    gemini_max_calls=60,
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


def main():
    benchmark = build_benchmark()
    benchmark_path = OUTPUT_DIR / "benchmark.json"
    key_path = OUTPUT_DIR / "benchmark_key.json"
    manifest_path = OUTPUT_DIR / "benchmark_manifest.json"
    benchmark_path.write_text(json.dumps(benchmark, indent=2))
    shutil.copy2(SOURCE_DIR / "benchmark_key.json", key_path)
    shutil.copy2(SOURCE_DIR / "benchmark_manifest.json", manifest_path)
    copy_support_artifacts()

    print("Running predictor on semantic-transfer holdout...")
    run_predictor(benchmark_path)

    print("Running Talha model on semantic-transfer holdout...")
    run_talha(benchmark_path)

    ian_predictions = load_json(BASE_DIR / "outputs" / "ian_stacked_holdout" / "stacked_nos4" / "predictions.json")
    ours_predictions = load_json(OUTPUT_DIR / "predictions.json")
    talha_predictions = load_json(OUTPUT_DIR / "talha_predictions.json")
    key_rows = load_json(key_path)

    report = {
        "ours": score_prediction_file(ours_predictions, key_rows),
        "ian_text_invariant": score_prediction_file(ian_predictions, key_rows),
        "talha": score_prediction_file(talha_predictions, key_rows),
    }
    (OUTPUT_DIR / "benchmark_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
