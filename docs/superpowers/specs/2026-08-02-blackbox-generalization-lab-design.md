# BlackBox Generalization Lab Design

## Outcome

Turn the BlackBox Hackathon repository into a no-login, reproducible sample workspace where an analyst can assess whether a person-conditioned prediction approach generalizes beyond seen question wording. The UI must make evidence boundaries visible: historical hackathon claims are archive context; current demo metrics come only from a reproducible synthetic artifact.

## Product journey

1. **Orient** — the overview states the question, data boundary, split, and current readiness verdict in one scan.
2. **Compare** — the analyst switches between a train-mean baseline and the hybrid predictor, then compares accuracy, mean per-question correlation, and rank-spread behavior.
3. **Inspect** — the analyst selects a held-out question and synthetic respondent to see the prediction, confidence, latent signals, option scores, and the exact evidence chain used.
4. **Slice** — the analyst explores question-family errors and behavior-defined subgroups. No protected-attribute subgroup claims are made.
5. **Challenge** — the workspace exposes robustness checks, leakage guards, invalid/empty/insufficient/model-failure states, limitations, and a cautious deployment recommendation.

## Architecture

The product is a static frontend served by a small Python standard-library server. `scripts/build_demo_artifact.py` is the only generator of the public demo artifact. It creates synthetic profiles, training/validation/held-out question partitions, model predictions, metrics, slices, explanations, and guard results from a fixed seed. `scripts/check_demo_artifact.py` validates the artifact without executing model code. The browser consumes only `data/demo_payload.json`, which excludes held-out ground truth.

The synthetic model has two clearly named paths:

- **Baseline:** training-set mean by question scale, which tests whether a person-specific model adds value beyond a generic prior.
- **Hybrid:** a fixed, interpretable latent-dimension scorer using profile signals plus a calibrated question-family mapping. It is deliberately local and deterministic; it is not presented as a retrained replacement for the original hackathon pipeline.

## Visual thesis

An observatory for model behavior: deep ink surfaces, warm paper panels, acid-lime evidence accents, and a thin chart-like grid that makes uncertainty feel measurable rather than decorative. The first view is a working analysis surface, not a marketing hero. Motion is restrained: staged data arrival, selected-row transitions, and an animated confidence bar.

## State model

- **Normal:** all required payloads load and a case has been selected.
- **Empty:** no case selected; explain the next action and keep the rest of the workspace usable.
- **Insufficient evidence:** the selected question has an intentionally sparse evidence profile; show a low-confidence warning and avoid fabricated explanation text.
- **Invalid data:** the payload schema check fails; show a recoverable error state with the failed check name.
- **Model failure:** a demo control simulates an unavailable model; preserve previously loaded metrics and provide a baseline-only fallback.

## Verification

- Python unit tests cover metric formulas, split leakage guards, ordinal parsing, missing-evidence behavior, and schema validation.
- An integration test generates an artifact in a temporary directory and validates that the browser payload excludes held-out answers.
- A browser smoke suite uses the local server and a real Chromium session to exercise overview → compare → inspect → slices, plus empty, sparse, invalid, and model-failure states. It records console errors and failed network requests.
- A visual review checks the desktop and mobile layouts for overflow, contrast, focus visibility, and responsive hierarchy.

## Deployment

The app is deployable as a static-compatible Vercel preview with the Python server retained for local development. The visible UI includes the public GitHub repository link. A deployment URL is only reported if the deployment command returns one; local verification is the authoritative functional check when external deployment access is unavailable.

