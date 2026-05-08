#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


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


def compare_models(model_scores):
    qids = sorted({qid for score in model_scores.values() for qid in score["per_question"]})
    winners = {}
    for qid in qids:
        ranked = []
        for model_name, score in model_scores.items():
            q = score["per_question"].get(qid)
            if not q:
                continue
            ranked.append(
                (
                    model_name,
                    q["accuracy"] if q["accuracy"] is not None else -1.0,
                    q["correlation"] if q["correlation"] is not None else -1.0,
                )
            )
        ranked.sort(key=lambda item: (item[2], item[1]), reverse=True)
        winners[qid] = ranked
    return winners


def main():
    ap = argparse.ArgumentParser(description="Compare multiple model prediction files on a shared holdout key.")
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--model", action="append", nargs=2, metavar=("NAME", "PATH"), required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    key_rows = load_json(args.key)
    model_scores = {}
    for name, path_str in args.model:
        path = Path(path_str)
        model_scores[name] = score_prediction_file(load_json(path), key_rows)

    winners = compare_models(model_scores)
    report = {
        "models": model_scores,
        "per_question_ranking": winners,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
