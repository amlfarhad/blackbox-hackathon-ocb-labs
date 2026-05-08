from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def family(question_text: str) -> str:
    text = str(question_text or "").lower()
    if "funny, amusing, or entertaining" in text:
        return "humor"
    if "is the above headline accurate?" in text:
        return "headline_accuracy"
    if "important to only share news content on social media that is accurate and unbiased" in text:
        return "accuracy_norm"
    if "verifiably correct" in text:
        return "correctness_tradeoff"
    if "would you ever consider sharing news like you saw in the study today on social media" in text:
        return "binary_share"
    if "how likely would you be to share it" in text:
        return "article_share"
    if "how trustworthy (from 0-100%) do you think this source is:" in text:
        return "source_trust_numeric"
    return "other"


def qkey(row: dict) -> tuple:
    return (
        row.get("person_id"),
        row.get("question_id"),
        row.get("context"),
        row.get("question_text"),
        tuple(str(x) for x in row.get("options", [])),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-predictions", required=True)
    parser.add_argument("--replacement-predictions", required=True)
    parser.add_argument("--families", nargs="+", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-json", required=True)
    args = parser.parse_args()

    base_rows = json.loads(Path(args.base_predictions).read_text())
    repl_rows = json.loads(Path(args.replacement_predictions).read_text())
    repl_by_key = {qkey(row): row for row in repl_rows}
    families = set(args.families)

    out_rows = []
    changed = 0
    changed_by_family = Counter()
    for row in base_rows:
        fam = family(row.get("question_text", ""))
        if fam in families:
            repl = repl_by_key.get(qkey(row))
            if repl is not None:
                new_answer = repl.get("predicted_answer")
                if new_answer != row.get("predicted_answer"):
                    changed += 1
                    changed_by_family[fam] += 1
                new_row = dict(row)
                new_row["predicted_answer"] = new_answer
                out_rows.append(new_row)
                continue
        out_rows.append(row)

    Path(args.output_json).write_text(json.dumps(out_rows, indent=2))
    report = {
        "base_predictions": args.base_predictions,
        "replacement_predictions": args.replacement_predictions,
        "families": sorted(families),
        "changed_rows": changed,
        "changed_by_family": dict(changed_by_family),
    }
    Path(args.report_json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
