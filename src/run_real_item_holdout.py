#!/usr/bin/env python3
"""Build and score a real held-out benchmark from Surveys 1-3.

This script creates a benchmark from actual survey items, excludes those items
from pipeline trait construction, rebuilds the latent profiles in an isolated
output directory, runs the predictor on the held-out items, and computes
scoring-guide-style metrics.
"""

import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = BASE_DIR / "outputs" / "real_item_holdout"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

HOLDOUT_ITEMS = [
    {"survey_file": "survey_1_numbers.csv", "survey_key": "s1", "column": "Big Five _11", "question_id": "RH01"},
    {"survey_file": "survey_1_numbers.csv", "survey_key": "s1", "column": "Big Five _36", "question_id": "RH02"},
    {"survey_file": "survey_1_numbers.csv", "survey_key": "s1", "column": "Empathy_18", "question_id": "RH03"},
    {"survey_file": "survey_1_numbers.csv", "survey_key": "s1", "column": "Empathy_20", "question_id": "RH04"},
    {"survey_file": "survey_2_numbers.csv", "survey_key": "s2", "column": "Individualism_5", "question_id": "RH05"},
    {"survey_file": "survey_2_numbers.csv", "survey_key": "s2", "column": "Individualism_10", "question_id": "RH06"},
    {"survey_file": "survey_2_numbers.csv", "survey_key": "s2", "column": "Conscientiousness_5", "question_id": "RH07"},
    {"survey_file": "survey_2_numbers.csv", "survey_key": "s2", "column": "Conscientiousness_7", "question_id": "RH08"},
    {"survey_file": "survey_3_numbers.csv", "survey_key": "s3", "column": "Need for closure _1", "question_id": "RH09"},
    {"survey_file": "survey_3_numbers.csv", "survey_key": "s3", "column": "Need for closure _10", "question_id": "RH10"},
    {"survey_file": "survey_3_numbers.csv", "survey_key": "s3", "column": "Need for closure _14", "question_id": "RH11"},
    {"survey_file": "survey_3_numbers.csv", "survey_key": "s3", "column": "Regulatory Focus _2", "question_id": "RH12"},
    {"survey_file": "survey_3_numbers.csv", "survey_key": "s3", "column": "Regulatory Focus _6", "question_id": "RH13"},
    {"survey_file": "survey_3_numbers.csv", "survey_key": "s3", "column": "Self-Monitoring_4", "question_id": "RH14"},
    {"survey_file": "survey_3_numbers.csv", "survey_key": "s3", "column": "Self-Monitoring_6", "question_id": "RH15"},
    {"survey_file": "survey_3_numbers.csv", "survey_key": "s3", "column": "Self-Monitoring_8", "question_id": "RH16"},
]


def load_clean_rows(survey_file: str) -> pd.DataFrame:
    df = pd.read_csv(BASE_DIR / survey_file)
    return df[df["person_id"].astype(str).str.fullmatch(r"[A-Za-z0-9]{5}", na=False)].reset_index(drop=True)


def load_question_lookup(survey_file: str):
    raw = pd.read_csv(BASE_DIR / survey_file, header=None)
    header = raw.iloc[0].tolist()
    question = raw.iloc[1].tolist()
    return {h: q for h, q in zip(header, question)}


def split_prompt(text: str):
    text = str(text).replace("\n", " ").strip()
    if " - " in text:
        head, tail = text.rsplit(" - ", 1)
        return head.strip(), tail.strip()
    return None, text


def build_likert_options(unique_values):
    unique_values = sorted(int(v) for v in unique_values)
    min_val = unique_values[0]
    max_val = unique_values[-1]
    if unique_values == list(range(min_val, max_val + 1)) and max_val - min_val + 1 == 5:
        return [
            f"{min_val} - Strongly disagree",
            f"{min_val + 1} - Disagree",
            f"{min_val + 2} - Neutral",
            f"{min_val + 3} - Agree",
            f"{max_val} - Strongly agree",
        ]
    if unique_values == list(range(min_val, max_val + 1)) and max_val - min_val + 1 == 7:
        return [
            f"{min_val} - Very untrue",
            f"{min_val + 1}",
            f"{min_val + 2}",
            f"{min_val + 3} - Neutral",
            f"{min_val + 4}",
            f"{min_val + 5}",
            f"{max_val} - Very true",
        ]
    return [str(v) for v in unique_values]


def build_benchmark():
    grouped = defaultdict(list)
    for item in HOLDOUT_ITEMS:
        grouped[item["survey_file"]].append(item)

    benchmark_rows = []
    answer_key = []
    manifest = []

    for survey_file, items in grouped.items():
        df = load_clean_rows(survey_file)
        lookup = load_question_lookup(survey_file)
        for item in items:
            col = item["column"]
            vals = pd.to_numeric(df[col], errors="coerce")
            valid = vals.notna()
            unique_values = sorted(vals[valid].astype(int).unique().tolist())
            min_val = int(vals[valid].min())
            max_val = int(vals[valid].max())
            options = build_likert_options(unique_values)
            context, question_text = split_prompt(lookup[col])
            manifest.append({
                "question_id": item["question_id"],
                "survey_file": survey_file,
                "column": col,
                "context": context,
                "question_text": question_text,
                "min_value": min_val,
                "max_value": max_val,
                "unique_values": unique_values,
                "n_valid": int(valid.sum()),
            })
            for _, row in df.loc[valid, ["person_id", col]].iterrows():
                gold = str(int(pd.to_numeric(row[col], errors="coerce")))
                benchmark_rows.append({
                    "person_id": row["person_id"],
                    "question_id": item["question_id"],
                    "context": context,
                    "question_text": question_text,
                    "options": options,
                    "predicted_answer": None,
                })
                answer_key.append({
                    "person_id": row["person_id"],
                    "question_id": item["question_id"],
                    "gold_answer": gold,
                })
    return benchmark_rows, answer_key, manifest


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


def score_predictions(pred_path: Path, key_path: Path):
    preds = json.loads(pred_path.read_text())
    key = {(r["person_id"], r["question_id"]): r["gold_answer"] for r in json.loads(key_path.read_text())}
    grouped = defaultdict(list)
    for row in preds:
        gold = key[(row["person_id"], row["question_id"])]
        grouped[row["question_id"]].append((int(str(row["predicted_answer"]).split(" - ", 1)[0]), int(gold), row["question_text"]))

    per_question = []
    accs = []
    corrs = []
    for qid, rows in grouped.items():
        xs = [x for x, _, _ in rows]
        ys = [y for _, y, _ in rows]
        rng = max(ys) - min(ys) or 1
        mad = sum(abs(x - y) for x, y in zip(xs, ys)) / len(xs)
        acc = 1 - mad / rng
        corr = pearson(xs, ys)
        accs.append(acc)
        if corr is not None:
            corrs.append(corr)
        per_question.append({
            "question_id": qid,
            "accuracy": acc,
            "correlation": corr,
            "question_text": rows[0][2],
            "n": len(rows),
        })
    return {
        "metrics": {
            "mean_accuracy": sum(accs) / len(accs),
            "mean_correlation": sum(corrs) / len(corrs) if corrs else None,
            "questions_with_corr": len(corrs),
        },
        "per_question": per_question,
    }


def main():
    benchmark_rows, answer_key, manifest = build_benchmark()
    benchmark_path = OUTPUT_ROOT / "benchmark.json"
    key_path = OUTPUT_ROOT / "benchmark_key.json"
    manifest_path = OUTPUT_ROOT / "benchmark_manifest.json"
    benchmark_path.write_text(json.dumps(benchmark_rows, indent=2))
    key_path.write_text(json.dumps(answer_key, indent=2))
    manifest_path.write_text(json.dumps(manifest, indent=2))

    exclude_map = defaultdict(list)
    for item in HOLDOUT_ITEMS:
        exclude_map[item["survey_key"]].append(item["column"])

    env = os.environ.copy()
    env["HACKATHON_OUTPUT_DIR"] = str(OUTPUT_ROOT)
    env["PIPELINE_EXCLUDE_COLUMNS_JSON"] = json.dumps(exclude_map)

    print("Running holdout pipeline...")
    subprocess.run([sys.executable, "src/pipeline.py"], cwd=BASE_DIR, env=env, check=True)

    print("Running holdout predictor...")
    subprocess.run([sys.executable, "src/predictor.py", str(benchmark_path)], cwd=BASE_DIR, env=env, check=True)

    metrics = score_predictions(OUTPUT_ROOT / "predictions.json", key_path)
    metrics_path = OUTPUT_ROOT / "benchmark_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
