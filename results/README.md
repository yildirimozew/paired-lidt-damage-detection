# Result tables

These tables contain development and independent evaluation results. Development calibration uses two inner grouped folds entirely within each outer training split.

- `architecture_comparison.csv`: three-run session-held-out neural architecture comparison.
- `baseline_and_scratch_controls.csv`: scalar, logistic-regression, and scratch-training controls.
- `independent_evaluation.csv`: fixed-model results on the separately collected 203-pair evaluation set.
- `fluence_response_sites.csv`: source data for Figure 6, covering all 139 pairs from evaluation sessions E2 and E3 with matched fluence records. Each `sequence_id` matches `sample_id` in `data/independent_evaluation.csv` and the folder `data/independent_evaluation/pairs/<sequence_id>/`, containing `before.png` and `after.png`. Experimental `row` and `spot` identify positions within each run; `spol2` and `spol3` correspond to E2 and E3. `workbook_fluence` is in J/cm^2, and `legacy_baseline_*` contains the calibrated variance baseline results. E1 lacks matched fluence records but remains in the overall evaluation.
- `discoloration_observability.csv`: direct discoloration versus no-damage analysis.
- `sampling_policies.csv`: matched three-run natural and morphology-balanced results.
- `augmentation.csv`: one-run comparison for each augmentation policy.
- `annotation_controls.csv`: one-run annotation and mask controls.
- `channel_representations.csv`: three-run input-channel comparison.
- `partition_shuffled_runs.csv`: three shuffled runs using the same seeds as the grouped runs.
- `development_primary_crossfit.json`: primary-run development metrics with calibration and threshold fitted without the scored fold.
- `final_model_calibration.json`: parameters fitted on all development out-of-fold logits and transferred to the final refit. Its fit diagnostics are not the fold-excluded development evaluation.
- `source_provenance.json`: checksums identifying the experiment result sources.
- `training_duration_by_run.csv` and `training_duration_paired_intervals.csv`: 22/44/88-epoch comparisons and paired utility intervals.
- `paired_method_intervals.csv`: paired session/run intervals, including utility intervals adjusted for four comparisons.
- `independent_session_metrics.csv` and `independent_session_intervals.csv`: session results, subtype counts, and Wilson intervals.
- `artifact_input_controls.csv`: corrected rescoring of annotation-region and mask-geometry inputs.
- `release_validation.json`: dataset hash, protocol parity, test, and baseline reproduction checks for this code release.
- `cpu_latency_e2_standard_4_2026-10-19.json`: CPU timing of approximately 310 ms per pair; the benchmark script is included under scripts/.

annotation_controls.csv contains the matched primary run for both trained models. partition_shuffled_runs.csv contains three individual shuffled runs. baseline_and_scratch_controls.csv contains deterministic baseline rows and seed-specific scratch rows.

The prediction archive linked from data/assets.json provides results for individual pairs. Original internal morphology labels in predictions are CD, DIS, and NO; data manifests use descriptive names. Calibration-fit diagnostics in final_model_calibration.json are not outer evaluation results and must not be substituted for them.

discoloration_observability.csv reports a separate exploratory analysis using only discoloration and no-damage pairs. It was not part of the general-damage calibration correction and should not be mixed with those comparisons.

All main development comparisons include 1,161 pairs (598 clear damage, 153 discoloration, 410 no damage). Independent evaluation includes 203 pairs (74 clear damage, 26 discoloration, 103 no damage). Standard deviations describe variation across training runs, not confidence intervals. Utility is 0.60 times damage recall plus 0.40 times specificity.

