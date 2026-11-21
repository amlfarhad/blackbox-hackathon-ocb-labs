from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_demo_artifact import (
    SEED,
    build_artifacts,
    metric_summary,
    pearson,
)


class DemoArtifactTests(unittest.TestCase):
    def test_pearson_perfect_and_constant(self):
        self.assertAlmostEqual(pearson([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertIsNone(pearson([1, 1, 1], [2, 3, 4]))

    def test_metric_summary_uses_scale_range(self):
        rows = [
            {"question_id": "Q1", "low": 1, "high": 5, "truth": 1, "baseline": {"value": 2}, "hybrid": {"value": 1}},
            {"question_id": "Q1", "low": 1, "high": 5, "truth": 5, "baseline": {"value": 4}, "hybrid": {"value": 4}},
        ]
        metrics = metric_summary(rows, "hybrid")
        self.assertEqual(metrics["mean_absolute_error"], 0.5)
        self.assertEqual(metrics["accuracy"], 0.875)

    def test_generation_is_deterministic_and_redacts_targets(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            first_payload, first_eval = build_artifacts(Path(first))
            second_payload, second_eval = build_artifacts(Path(second))
            self.assertEqual(first_payload, second_payload)
            self.assertEqual(first_eval, second_eval)
            self.assertEqual(first_payload["seed"], SEED)
            self.assertNotIn("truth", json.dumps(first_payload))

    def test_split_guard_is_question_disjoint(self):
        payload, evaluation = build_artifacts(Path(tempfile.mkdtemp()))
        split = payload["split"]
        self.assertTrue(set(split["train_question_ids"]).isdisjoint(split["validation_question_ids"]))
        self.assertTrue(set(split["train_question_ids"]).isdisjoint(split["heldout_question_ids"]))
        self.assertTrue(set(evaluation["fit_parameters"]["fit_question_ids"]).issubset(split["train_question_ids"]))


if __name__ == "__main__":
    unittest.main()

