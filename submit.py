"""
BlackBox Hackathon — Scoring API Starter
==========================================
Use this script to submit your predictions and get your score.

Setup:
    pip install requests

Usage:
    1. Fill in your TEAM_TOKEN below
    2. Load test_questions.json
    3. Fill in predicted_answer for each question
    4. Submit the whole thing — extra fields are ignored
    5. Run: python3 submit.py
"""

import json
from pathlib import Path
import requests

# ── YOUR TEAM TOKEN (replace with your actual token) ──────────────────
TEAM_TOKEN = "ocb_labs_7k2m"

# ── API URL ───────────────────────────────────────────────────────────
API_URL = "https://blackboxhackathon-production.up.railway.app"
DEFAULT_PREDICTIONS_FILE = Path("outputs/final_hailmary_gridlatent65_fixed_plus_trust6.json")


def submit_predictions(predictions):
    """
    Submit predictions and get your score report.

    Just load test_questions.json, fill in predicted_answer, and submit.
    Extra fields (context, options, question_text) are ignored by the API.

    Each prediction needs at minimum:
        - person_id: str
        - question_id: str
        - predicted_answer: number (option number or 0-100)
    """
    resp = requests.post(
        f"{API_URL}/score",
        headers={"Authorization": f"Bearer {TEAM_TOKEN}"},
        json=predictions,
    )


    if resp.status_code == 200:
        print(resp.text)
    elif resp.status_code == 401:
        print("ERROR: Invalid team token. Check your TEAM_TOKEN.")
    elif resp.status_code == 429:
        print("ERROR: Submission limit reached. Contact organizers.")
    else:
        # print(f"ERROR ({resp.status_code}): {resp.text}")
        print(f"ERROR ({resp.status_code}):")


def check_submissions():
    """View your submission history."""
    resp = requests.get(
        f"{API_URL}/submissions",
        headers={"Authorization": f"Bearer {TEAM_TOKEN}"},
    )
    print(resp.text)


# ── EXAMPLE USAGE ─────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── Recommended workflow ──────────────────────────────────────────
    # 1. Load the test questions file
    # with open("test_questions.json") as f:
    #     questions = json.load(f)
    #
    # 2. Fill in predicted_answer using your model
    # for q in questions:
    #     q["predicted_answer"] = your_model_predict(q)
    #
    # 3. Submit the whole thing
    # submit_predictions(questions)

    # ── Or load from your own predictions file ────────────────────────
    # with open("my_predictions.json") as f:
    #     predictions = json.load(f)
    # submit_predictions(predictions)

    if not DEFAULT_PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Expected routed predictions file at {DEFAULT_PREDICTIONS_FILE}. "
            "Build router predictions first."
        )

    predictions = json.loads(DEFAULT_PREDICTIONS_FILE.read_text())
    print(f"Submitting {len(predictions)} routed predictions from {DEFAULT_PREDICTIONS_FILE}...\n")
    submit_predictions(predictions)

    print("\nSubmission history:\n")
    check_submissions()
