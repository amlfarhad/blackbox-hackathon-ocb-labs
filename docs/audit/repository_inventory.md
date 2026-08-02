# Repository inventory

Baseline commit: `0c9730f`
Baseline tracked files: **77**
Baseline Python sources: **48**
Initial committed tests: **0**

## Python source inventory

| File | Lines | Data dependency | Network/secret surface | CLI |
| --- | ---: | :---: | :---: | :---: |
| `Ian's Stuff/benchmark_regularized_models.py` | 256 | yes | no | yes |
| `Ian's Stuff/evaluate.py` | 284 | yes | no | yes |
| `Ian's Stuff/fresh_unseen_test_inference.py` | 274 | yes | no | yes |
| `Ian's Stuff/generate_dataset_person_test_json.py` | 64 | yes | no | yes |
| `Ian's Stuff/individual_target_hybrid_holdout.py` | 250 | no | no | yes |
| `Ian's Stuff/latent_profile_holdout_validation.py` | 292 | no | no | yes |
| `Ian's Stuff/persona_cv_validation.py` | 230 | no | no | yes |
| `Ian's Stuff/persona_holdout_validation.py` | 343 | yes | no | yes |
| `Ian's Stuff/pipeline.py` | 1394 | yes | no | yes |
| `Ian's Stuff/stage1_ml.py` | 224 | yes | no | yes |
| `Ian's Stuff/stage1_ridge.py` | 123 | yes | no | yes |
| `Ian's Stuff/stage2_llm.py` | 312 | yes | yes | yes |
| `Ian's Stuff/subset_survey_experiments.py` | 163 | yes | no | yes |
| `Ian's Stuff/validate_stage1_ml_cv.py` | 178 | yes | no | yes |
| `Ian's Stuff/visualize_outputs.py` | 251 | no | no | yes |
| `blackbox_pipeline.py` | 3336 | yes | yes | yes |
| `mega_scripts_all_in_one.py` | 2099 | yes | yes | yes |
| `src/build_final_accuracy_tails.py` | 164 | yes | no | yes |
| `src/build_final_anchor_overlay.py` | 633 | yes | no | yes |
| `src/build_final_direct_policy_overlay.py` | 158 | yes | no | yes |
| `src/build_final_mixed_qid_rowfix.py` | 83 | no | no | yes |
| `src/build_final_optimal_router.py` | 425 | no | yes | yes |
| `src/build_final_qid_splice.py` | 63 | no | no | yes |
| `src/build_final_softened_strip.py` | 108 | no | no | yes |
| `src/build_final_t7_t22_recal.py` | 196 | yes | no | yes |
| `src/build_final_trust_recal.py` | 123 | yes | no | yes |
| `src/build_hybrid_beast.py` | 434 | yes | no | yes |
| `src/build_waterfall_router.py` | 266 | no | no | yes |
| `src/compare_models_on_holdout.py` | 129 | no | no | yes |
| `src/compile_offline_semantic_payloads.py` | 418 | no | no | yes |
| `src/compile_swarm_semantics.py` | 311 | yes | no | yes |
| `src/evaluate_benchmark.py` | 76 | no | no | yes |
| `src/generate_adversarial_stress_probe.py` | 484 | no | no | yes |
| `src/generate_labeled_benchmark.py` | 231 | no | no | yes |
| `src/generate_orthogonal_hell_probe.py` | 350 | no | no | yes |
| `src/generate_random_validation_probe.py` | 315 | no | no | yes |
| `src/generate_sample_test_known_ids_key.py` | 131 | no | no | yes |
| `src/generate_unseen_probe.py` | 228 | no | no | yes |
| `src/generate_unseen_probe_b.py` | 228 | no | no | yes |
| `src/pipeline.py` | 994 | yes | yes | no |
| `src/predictor.py` | 3630 | yes | yes | yes |
| `src/prepare_fallback_subset.py` | 119 | no | no | yes |
| `src/run_real_item_holdout.py` | 221 | yes | yes | yes |
| `src/run_semantic_transfer_holdout.py` | 277 | no | yes | yes |
| `src/run_semantic_transfer_suite.py` | 550 | yes | yes | yes |
| `src/run_stress_test.py` | 92 | no | no | yes |
| `submit.py` | 101 | no | yes | yes |
| `update_best_deck.py` | 447 | no | no | yes |

## Committed binary and JSON artifacts

| File | Shape | Details |
| --- | --- | --- |
| `A-Lightweight-Hybrid-System-for-Doppelganger-Prediction.pptx` | office-zip | slides=10 |
| `Blackbox Hackathon Brief.pdf` | pdf | bytes=133807, page_markers=4 |
| `OCB Labs.pdf` | pdf | bytes=1340943, page_markers=0 |
| `OCB Labs.pptx` | office-zip | slides=10 |
| `Scoring_guide.pdf` | pdf | bytes=516826, page_markers=4 |
| `approach_bold.docx` | office-zip | document_xml_parts=8 |
| `approach_mid.docx` | office-zip | document_xml_parts=8 |
| `approach_sureshot.docx` | office-zip | document_xml_parts=8 |
| `outputs/final_hailmary_gridlatent65_fixed_plus_trust6.json` | json | top_level=list, rows=12513, keys=['context', 'options', 'person_id', 'predicted_answer', 'question_id', 'question_text', 'router_meta', 'router_source'], unique_questions=84, unique_people=150 |
| `outputs/final_hailmary_gridlatent65_fixed_plus_trust6_report.json` | json | top_level=dict, keys=['base_predictions', 'changed_rows', 'changes_by_qid', 'output_json', 'trust_donor'] |
| `outputs/swarm_semantic_hints.json` | json | top_level=list, rows=413, keys=['agent_votes', 'aggregation_notes', 'calibration', 'confidence', 'context', 'disagreement_score', 'empirical_anchor_candidates', 'empirical_matches', 'empirical_signal_strength', 'matched_domains', 'numeric_rule', 'offline_semantic_payload', 'option_affinities', 'option_signatures', 'question_family', 'question_id', 'question_key', 'question_text', 'relevant_derived', 'relevant_dimensions', 'response_type', 'semantic_confidence', 'trait_weights'], unique_questions=84 |
| `professor_safe_qa.docx` | office-zip | document_xml_parts=8 |

## Audit findings

- Raw survey/persona inputs are absent from the baseline commit and ignored by .gitignore.
- The committed prediction JSON has predictions but no answer key.
- The committed reranking report contains absolute paths outside the repository.
- Original top-level BranchArena documents are unrelated historical material.
