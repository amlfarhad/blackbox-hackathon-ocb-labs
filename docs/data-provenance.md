# Data provenance and publishing boundary

## Public demo data

The published workspace uses numeric values generated locally by `scripts/build_demo_artifact.py` with fixed seed `20260802`. It does not import the original surveys, persona text, opaque respondent IDs, answer keys, or third-party datasets. The generated labels (`Cedar 01`, `Mica 02`, and so on) are synthetic handles, not real people.

The demo artifact is suitable for public inspection as generated toy data. No external license or personal-data permission is being inferred for the original challenge materials.

## Original repository materials

The initial repository commit contained historical source code, presentation files, and prediction artifacts from the hackathon. The current release tree intentionally omits those prediction and semantic-hint JSON files: the raw survey/persona inputs are absent, the answer key is absent, and the repository does not establish that opaque respondent IDs are non-linkable. The audit records the initial files and their limitations without republishing them in the product release.

Those files are retained for provenance and methodology context. The UI labels the reported correlation, accuracy, and placement as historical and unverified. They are not joined to the synthetic people or used to produce current demo metrics.

## Operational rules

- Do not add raw respondent data, answer keys, API keys, or local `.env` files to the public app.
- Do not attach the historical score to the synthetic metrics.
- Do not treat behavior-defined synthetic slices as protected-group fairness results.
- Re-run the artifact validator after any change to the generator or browser payload.
