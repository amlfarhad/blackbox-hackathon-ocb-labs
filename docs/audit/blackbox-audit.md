# BlackBox Hackathon Audit

## Scope

This audit covers the initial repository at commit `0c9730f`, including its 48 Python source files, committed prediction artifacts, documentation, PDFs, slide decks, and Word files. It is a repository audit, not a claim that the original hackathon score can be reproduced.

The complete file-by-file inventory is generated at [`repository_inventory.md`](repository_inventory.md) with machine-readable source at [`repository_inventory.json`](repository_inventory.json).

## Evidence boundary

| Evidence tier | What is available | What it supports |
| --- | --- | --- |
| Reproducible from the repository | 48 Python files; 77 tracked files; three committed JSON artifacts; 84 question IDs; 150 opaque person IDs; 12,513 prediction rows; 1,144 overlay changes across T76–T84 | Artifact shape, code structure, and deterministic file-level checks |
| Historical but not reproducible here | README/deck report 0.1638 correlation, 59.1% accuracy, and a 3rd-place result | Context only; not a validated product metric |
| Missing | Raw survey/persona inputs, hidden-answer key, generated feature tables, test suite, deployment configuration | Full pipeline rerun, independent score verification, rights review of the original respondent data |

The final prediction JSON contains `predicted_answer` but no ground-truth field. Its companion report contains absolute paths into a separate local `Downloads/Hackathon` workspace. Those facts prevent an honest re-score from the committed repository alone.

## Source and pipeline findings

1. The repository is a single initial commit. The modeling code is split across a large root script, `src/`, and `Ian's Stuff/`; there are no package boundaries or committed tests.
2. Most runnable modeling scripts expect ignored files such as `survey_1_numbers.csv`, `survey_1_labels.csv`, `hackathon_dataset/personas_*`, and generated `outputs/` subdirectories. A clean clone cannot execute the end-to-end real-data path.
   A direct clean-clone run of `HACKATHON_OUTPUT_DIR=/tmp/blackbox-original-audit python3 src/pipeline.py` stops at `FileNotFoundError` for `survey_1_numbers.csv` before feature generation.
3. `src/run_real_item_holdout.py` has a sound intent: it builds an answer key, masks selected survey columns through `PIPELINE_EXCLUDE_COLUMNS_JSON`, rebuilds features in an isolated output directory, and then scores predictions. This is a useful pattern, but it is unexecuted here because the source surveys are absent.
4. The overlay builders and semantic reranking scripts select or rewrite rows after the base prediction stage. Without the source predictions, semantic payloads, labels, and a pre-registered split in the repository, their selection process is a reproducibility and evaluation-selection risk rather than verified leakage.
5. `blackbox_pipeline.py` can call a Gemini endpoint when credentials are present. The public demo must not require credentials or make hidden network calls, so the demo path is fully local and deterministic.
6. The top-level `ARCHITECTURE.md`, `RUNBOOKS.md`, and `IMPLEMENTATION_PLAN.md` describe a separate “BranchArena” system. They are retained as historical repository contents, but are not used as the architecture for this product.

## Data and rights decision

The original repository does not contain a machine-readable license or a publishable copy of the respondent data. The product therefore uses a structurally faithful, locally generated synthetic substitute. The substitute contains no real respondent records, no imported identifiers, no protected attributes, and no external API calls. Every visible metric is generated from the synthetic evaluation artifact and labeled accordingly.

## Release guardrails

The product implementation must:

- validate schema and split disjointness before the UI is served;
- fit baseline and hybrid parameters on training rows only;
- keep held-out answers out of the browser payload;
- compute accuracy and per-question Pearson correlation from the same artifact shown in the UI;
- expose error slices and uncertainty rather than presenting one score as proof of generalization;
- show a visible warning that the hackathon score is historical, unverified, and separate from the synthetic demo evidence;
- remain usable with empty selections, insufficient evidence, invalid data, and model failure states.
