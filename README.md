# BlackBox / Generalization Lab

BlackBox is a no-login sample workspace for evaluating whether a respondent-answer prediction approach generalizes beyond seen question wording.

The product compares a train-mean baseline with an interpretable latent hybrid, then lets an analyst inspect held-out cases, error slices, robustness checks, leakage guards, and a cautious deployment recommendation.

## Evidence boundary

The original hackathon repository did not commit the raw survey/persona inputs or a hidden-answer key. The public workspace therefore uses a fixed-seed synthetic substitute. Its metrics are reproducible demo evidence, not claims about real respondents or the original leaderboard.

The historical materials report a 0.1638 correlation, 59.1% accuracy, and a 3rd-place result. Those values are shown in the UI as archive context only; they are not independently re-scored because the required inputs are absent.

## Run locally

```bash
python3 scripts/build_demo_artifact.py
python3 scripts/check_demo_artifact.py
python3 server.py
```

Open <http://127.0.0.1:4173>.

Public deployment: <https://blackbox-generalization-lab.vercel.app>.

Source release for review: <https://github.com/amlfarhad/blackbox-hackathon-ocb-labs/pull/1>.

The generator writes:

- `data/demo_evaluation.json` — synthetic ground truth, predictions, metrics, and audit material used by tests;
- `data/demo_payload.json` — redacted public payload;
- `app/data/demo_payload.json` — the payload served to the browser.

The local server intentionally does not serve `data/demo_evaluation.json`.

## Verification

```bash
python3 -m unittest discover -s tests -v
python3 scripts/check_demo_artifact.py
node --check app/app.js
python3 -m py_compile server.py scripts/build_demo_artifact.py scripts/check_demo_artifact.py
```

Browser coverage is documented in [`tests/browser/README.md`](tests/browser/README.md). It exercises the readout → compare → inspect → slices → method → readiness journey, all intentional failure states, responsive layout, console errors, and failed network requests.

## Repository map

- `app/` — static analysis workspace;
- `server.py` — local standard-library server with a narrow public file surface;
- `scripts/build_demo_artifact.py` — deterministic synthetic data and evaluation builder;
- `scripts/check_demo_artifact.py` — schema, split, target-redaction, and guard validator;
- `docs/audit/blackbox-audit.md` — audit of the original 48-file pipeline and committed artifacts;
- `docs/audit/repository_inventory.md` — generated file-by-file source and artifact inventory;
- `docs/methodology.md` — evaluation design, baselines, limitations, and leakage controls;
- `docs/data-provenance.md` — data rights and publishing boundary;
- `docs/deployment.md` — static preview deployment notes.

The original modeling scripts and presentation files remain as historical context. The current release tree intentionally omits the old prediction dump and semantic-hint artifacts because their data rights and respondent-linkability cannot be established. The audit records that boundary against the initial commit; it does not turn those historical files into validated evidence.
