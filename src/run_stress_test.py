#!/usr/bin/env python3
"""
Stress Test Runner
==================
Runs the predictor on the synthetic battery and prints a concise diagnostic summary.
Can also run on any other question file.

Usage:
    python3 src/run_stress_test.py                          # default: synthetic battery
    python3 src/run_stress_test.py path/to/questions.json   # custom file
"""

import json, re, sys, subprocess
from pathlib import Path
from collections import defaultdict

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
DEFAULT_BATTERY = OUTPUT_DIR / "synthetic_stress_test_questions.json"


def run_predictor(question_file):
    print(f"Running predictor on: {question_file}")
    result = subprocess.run(
        ["python3", str(BASE_DIR / "src" / "predictor.py"), str(question_file)],
        capture_output=True, text=True, cwd=str(BASE_DIR)
    )
    if result.returncode != 0:
        print("ERROR:", result.stderr[:500])
        sys.exit(1)
    print(result.stdout)


def summarize(schema_path, diag_path):
    with open(schema_path) as f:
        schemas = json.load(f)
    with open(diag_path) as f:
        diag = f.read()

    print("=" * 60)
    print("STRESS TEST SUMMARY")
    print("=" * 60)

    no_domain = [s for s in schemas if not s.get("matched_domains")]
    low_conf = [s for s in schemas if s.get("confidence", 1.0) < 0.30]
    warnings = [l.strip() for l in diag.split("\n") if "Warning" in l]

    print(f"\nTotal questions:      {len(schemas)}")
    print(f"No domain match:      {len(no_domain)}")
    print(f"Low confidence (<0.3):{len(low_conf)}")
    print(f"Concentration warns:  {len(warnings)}")

    if no_domain:
        print(f"\n🔴 NO DOMAIN MATCH — patch these first:")
        for s in no_domain:
            print(f"   {s['question_id']}: {s['question_text'][:60]}")

    if warnings:
        print(f"\n⚠️  CONCENTRATION WARNINGS:")
        for w in warnings[:5]:
            print(f"   {w[:80]}")

    # Pull patch priority table
    patch_sec = re.search(r"## Questions to Patch First\n\n(.+?)(?:\n##|\Z)", diag, re.DOTALL)
    if patch_sec:
        lines = patch_sec.group(0).split("\n")
        table_lines = [l for l in lines if l.startswith("|")]
        if table_lines:
            print(f"\n📋 PATCH PRIORITY TABLE:")
            for l in table_lines[:10]:
                print(f"  {l[:90]}")

    print("\n" + "=" * 60)
    print("FILES WRITTEN (standard predictor outputs):")
    for f in ["predictions.json", "question_schema.json",
              "prediction_explanations.jsonl", "prediction_diagnostics.md"]:
        p = OUTPUT_DIR / f
        if p.exists():
            print(f"  {f}: {p.stat().st_size:,} bytes")
    print("=" * 60)


if __name__ == "__main__":
    qfile = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_BATTERY

    if not qfile.exists():
        print(f"Error: {qfile} not found")
        sys.exit(1)

    run_predictor(qfile)
    summarize(OUTPUT_DIR / "question_schema.json", OUTPUT_DIR / "prediction_diagnostics.md")
