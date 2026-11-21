#!/usr/bin/env python3
"""Validate the publishable BlackBox demo artifact without running model code."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAYLOAD_PATH = ROOT / "data" / "demo_payload.json"
EVALUATION_PATH = ROOT / "data" / "demo_evaluation.json"


FORBIDDEN_PUBLIC_KEYS = {"truth", "gold_answer", "ground_truth", "actual_answer", "true_value"}
LEGACY_PUBLIC_ARTIFACTS = (
    ROOT / "outputs" / "final_hailmary_gridlatent65_fixed_plus_trust6.json",
    ROOT / "outputs" / "final_hailmary_gridlatent65_fixed_plus_trust6_report.json",
    ROOT / "outputs" / "swarm_semantic_hints.json",
)


def recursive_keys(value):
    keys = set()
    if isinstance(value, dict):
        keys.update(value)
        for child in value.values():
            keys.update(recursive_keys(child))
    elif isinstance(value, list):
        for child in value:
            keys.update(recursive_keys(child))
    return keys


def fail(message: str) -> None:
    raise AssertionError(message)


def main() -> int:
    legacy_present = [path.relative_to(ROOT).as_posix() for path in LEGACY_PUBLIC_ARTIFACTS if path.exists()]
    assert not legacy_present, f"legacy artifacts must remain outside the current public release: {legacy_present}"
    payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))
    evaluation = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0.0"
    assert evaluation["schema_version"] == payload["schema_version"]
    assert payload["seed"] == evaluation["seed"] == 20260802
    assert len(payload["profiles"]) == 24
    assert len(payload["cases"]) == 144

    split = payload["split"]
    train = set(split["train_question_ids"])
    validation = set(split["validation_question_ids"])
    heldout = set(split["heldout_question_ids"])
    assert train and validation and heldout
    assert not (train & validation or train & heldout or validation & heldout)
    question_ids = {question["question_id"] for question in payload["questions"]}
    assert train | validation | heldout == question_ids

    case_keys = {(case["question_id"], case["person_id"]) for case in payload["cases"]}
    assert len(case_keys) == len(payload["cases"])
    assert not (recursive_keys(payload) & FORBIDDEN_PUBLIC_KEYS)
    assert all(guard["status"] == "pass" for guard in payload["guards"])
    assert all(row["question_id"] in heldout for row in evaluation["heldout_rows"])
    assert all(row["question_id"] not in train for row in evaluation["validation_rows"])
    assert set(evaluation["fit_parameters"]["fit_question_ids"]).issubset(train)

    print("demo artifact checks: PASS")
    print(f"profiles={len(payload['profiles'])} questions={len(payload['questions'])} heldout_cases={len(payload['cases'])}")
    print(f"heldout_hybrid_accuracy={payload['metrics']['heldout']['hybrid']['accuracy']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (AssertionError, KeyError, json.JSONDecodeError) as exc:
        print(f"demo artifact checks: FAIL — {exc}", file=sys.stderr)
        raise SystemExit(1)
