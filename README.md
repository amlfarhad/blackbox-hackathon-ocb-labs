# BlackBox Hackathon - OCB Labs

Lightweight hybrid pipeline for predicting how respondents would answer unseen questions.

## Final Result

- Final rank: 3rd place
- Best score: 0.1638 correlation
- Accuracy: 59.1%

## Approach

The final system was a hybrid pipeline rather than one monolithic model.

It combined:

- Survey-grounded respondent profiles built from direct survey signals and engineered summary features.
- GPT-assisted question interpretation and feature-design reasoning.
- Classical/statistical prediction and targeted reranking for weak question families.

The main lesson was that broad global changes usually hurt. The strongest gains came from fixing structural issues, grounding predictions in survey signals, and selectively improving weak question families such as article-sharing behavior and source trust.

## Key Files

- `blackbox_pipeline.py` - early/full prediction pipeline.
- `src/predictor.py` - main structured respondent-profile and option-scoring engine.
- `src/compile_swarm_semantics.py` - question-level semantic packet compiler.
- `Ian's Stuff/pipeline.py` - statistical closer / stacked modeling path.
- `submit.py` - final submission helper.
- `outputs/final_hailmary_gridlatent65_fixed_plus_trust6.json` - best final prediction file.
- `outputs/final_hailmary_gridlatent65_fixed_plus_trust6_report.json` - report for the best final artifact.
- `A-Lightweight-Hybrid-System-for-Doppelganger-Prediction.pptx` - final presentation deck.
- `professor_safe_qa.md` and `methodology_breakdown.txt` - presentation defense notes.

## Notes

Raw survey/persona files and most generated outputs are intentionally excluded from git. The repository keeps the implementation, final artifact, final report, and presentation materials while avoiding local secrets and bulky intermediate files.

