"""
Generate a test-question JSON in the sample format, but using the real dataset
person_id values.

Input:
    sample_test_questions.json

Output:
    outputs/sample_test_questions_dataset_person_ids.json
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
CSV_DIR = ROOT / "hackathon_dataset" / "personas_csv"
SAMPLE_PATH = ROOT / "sample_test_questions.json"
OUT_PATH = ROOT / "outputs" / "sample_test_questions_dataset_person_ids.json"


def load_common_person_ids() -> list[str]:
    """Return person_ids shared across Surveys 1-4."""
    ids = None
    for name in [
        "survey_1_numbers.csv",
        "survey_2_numbers.csv",
        "survey_3_numbers.csv",
        "survey_4_numbers.csv",
    ]:
        df = pd.read_csv(CSV_DIR / name, skiprows=[1, 2], low_memory=False)
        df.columns = df.columns.str.strip()
        cur = set(df["person_id"].astype(str).str.strip().str.lower())
        ids = cur if ids is None else ids & cur
    return sorted(ids) if ids is not None else []


def main():
    sample_questions = json.loads(SAMPLE_PATH.read_text())
    person_ids = load_common_person_ids()

    expanded = []
    for pid in person_ids:
        for item in sample_questions:
            row = deepcopy(item)
            row["person_id"] = pid
            expanded.append(row)

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(expanded, indent=2))

    print(f"Sample questions loaded : {len(sample_questions)}")
    print(f"Dataset person_ids used : {len(person_ids)}")
    print(f"Rows written           : {len(expanded)}")
    print(f"Output                 : {OUT_PATH}")


if __name__ == "__main__":
    main()
