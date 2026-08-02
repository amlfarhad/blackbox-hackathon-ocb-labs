# Methodology

## Product question

Can a person-conditioned model preserve useful respondent differences when the question wording changes? The workspace answers this as an evaluation workflow, not as a claim of psychological measurement.

## Synthetic evaluation design

The demo uses 24 generated profiles, 24 question definitions, and seven bounded latent signals. Questions are assigned to six behavior families: social energy, digital habits, novelty seeking, deliberation, trust & sharing, and self-presentation.

The question split is disjoint:

- 12 training questions for scale means and hybrid calibration;
- 6 validation questions for development-time checks;
- 6 held-out questions for the primary readout.

The profiles are reused across question splits because this demo evaluates question generalization. A future study should add a separate person-disjoint split if respondent transfer is a product requirement.

## Models

### Train mean baseline

For each response scale, the baseline predicts the mean target value on training rows only. It is intentionally hard to beat on closeness and provides a useful check against a person model that merely adds complexity.

### Latent hybrid

The hybrid maps each question family to a small, predeclared set of profile signals. A family-specific intercept and slope are fitted from training rows only. The held-out prediction uses those fitted parameters and the profile signals; held-out answers never enter the fit.

The model is deliberately transparent. It is not a reimplementation of the original hackathon's 48-file pipeline and does not call an LLM or an external service.

## Metrics

- **Accuracy:** `1 - mean absolute error / scale range`, matching the scoring-guide shape.
- **Correlation:** Pearson correlation between predicted and synthetic answers across respondents for each question, averaged over defined questions.
- **Spread ratio:** prediction standard deviation divided by observed answer standard deviation. This reveals midpoint collapse that accuracy can hide.
- **MAE:** mean absolute error on the response scale.
- **Normalized MAE:** mean absolute error divided by the response scale range; this is the comparable error value used in cross-scale UI tables.

The UI reports validation and held-out summaries, with held-out cases as the primary decision surface.

## Leakage controls

The generator and validator enforce four release guards:

1. question IDs are disjoint across train, validation, and held-out splits;
2. hybrid calibration question IDs are a subset of train IDs;
3. profile payloads contain traits and coverage, not response targets;
4. the browser payload contains predictions and explanations, not held-out answers.

These guards reduce known risks; they do not prove that a real-world dataset has no semantic leakage or sampling bias.

## Robustness checks

- Profile-signal ablation replaces traits with the midpoint and compares held-out accuracy.
- Wording invariance holds the family mapping constant under a paraphrase, checking that the sample model is not a literal string lookup.
- Fixed-seed repeatability checks that regeneration is byte-stable after canonical serialization.
- Spread sanity checks whether the hybrid retains person-level variation instead of collapsing to the mean.

## Limitations

Synthetic outcomes can demonstrate an inspectable workflow, but they cannot establish real-world validity, fairness, calibration, or business value. The historical hackathon score remains an unverified archive claim because raw inputs and the answer key are not committed.
