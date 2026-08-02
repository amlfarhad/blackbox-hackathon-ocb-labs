# BlackBox Generalization Lab Implementation Plan

**Goal:** Build a reproducible, no-login workspace for evaluating generalization of a hybrid respondent-answer predictor.

**Architecture:** Generate a fixed-seed synthetic evaluation artifact with an explicit baseline, hybrid model, split manifest, explanations, slices, and guard results. Serve a static, accessible frontend from a tiny Python server; keep held-out ground truth in the evaluation artifact and out of the browser payload.

**Tech Stack:** Python 3 standard library, JSON, vanilla HTML/CSS/JavaScript, Chromium-based browser smoke tests, Vercel-compatible static deployment.

---

### Task 1: Establish the evidence contract

**Files:**
- Create: `docs/audit/blackbox-audit.md`
- Create: `docs/superpowers/specs/2026-08-02-blackbox-generalization-lab-design.md`

- [x] Record the committed file inventory, artifact shape, missing raw inputs, historical-only claims, and leakage risks.
- [x] Define the synthetic data boundary, product journey, UI states, and release gates.

### Task 2: Build the deterministic demo artifact

**Files:**
- Create: `scripts/build_demo_artifact.py`
- Create: `scripts/check_demo_artifact.py`
- Create: `tests/test_demo_artifact.py`
- Create: `data/demo_payload.json`
- Create: `data/demo_evaluation.json`

- [ ] Generate synthetic profiles and questions from seed `20260802`.
- [ ] Compute train-only baseline and hybrid predictions, then write metrics, error slices, subgroup slices, explanations, and guard results.
- [ ] Validate schemas, split disjointness, target exclusion, and browser-payload redaction.
- [ ] Test metric edge cases and deterministic regeneration.

### Task 3: Build the analysis workspace

**Files:**
- Create: `app/index.html`
- Create: `app/styles.css`
- Create: `app/app.js`
- Create: `server.py`

- [ ] Implement overview, model comparison, case inspector, error slices, methodology, and readiness sections.
- [ ] Add accessible controls, keyboard focus states, responsive layout, and visible GitHub link.
- [ ] Implement empty, insufficient-evidence, invalid-data, and model-failure states.
- [ ] Keep the browser payload local, deterministic, and free of held-out answers.

### Task 4: Add browser coverage and evidence capture

**Files:**
- Create: `tests/browser/test_workspace.mjs`
- Create: `tests/browser/README.md`

- [ ] Start the local server and exercise the full comparison journey in Chromium.
- [ ] Assert console/network cleanliness and capture desktop/mobile screenshots.
- [ ] Exercise each intentional failure state.

### Task 5: Document and release

**Files:**
- Modify: `README.md`
- Create: `docs/methodology.md`
- Create: `docs/data-provenance.md`
- Create: `docs/deployment.md`

- [ ] Replace the stale project entry point with the BlackBox product entry point while preserving the original archive context.
- [ ] Document setup, reproducibility, licensing, limitations, evaluation design, and deployment.
- [ ] Run the full verification matrix and report only evidence-backed status.
