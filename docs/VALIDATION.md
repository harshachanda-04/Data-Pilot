# Validation, Testing and Acceptance Plan

## 1. Validation philosophy

A high score is not proof of a good AutoML system. Validate data integrity, leakage prevention, reproducibility, artifact usability, safety and explanation accuracy as well as model metrics.

## 2. Test layers

### Unit tests
- File type and size validation.
- Dataset profiling calculations.
- Target/task inference edge cases.
- Preprocessing transformer construction.
- Metric calculations.
- Model ranking logic.
- Event creation and explanation rendering.
- Artifact manifest generation.

### Integration tests
- Upload → profile → experiment → results → export.
- CSV and XLSX parsing.
- Classification and regression training.
- Failed candidate model does not discard successful results.
- Experiment cancellation and timeout behavior.
- Downloaded pipeline predicts on raw-schema input.

### Frontend tests
- Upload validation and progress.
- Target selection is required.
- Guided/custom mode switching.
- Validation settings and metric labels.
- Error, loading, empty and completed states.
- Keyboard navigation and responsive layout.

### End-to-end tests
Use a small fixed classification dataset and a regression dataset to verify the full browser journey.

## 3. Required test datasets

1. Balanced binary classification.
2. Imbalanced binary classification.
3. Multiclass classification.
4. Regression with numeric features.
5. Mixed numeric and categorical features.
6. Missing values in numeric and categorical columns.
7. Duplicate rows.
8. Constant and high-cardinality columns.
9. Small dataset where cross-validation must be reduced or rejected.
10. Dataset with an identifier-like column and a possible leakage column.

Use synthetic or public datasets with known licenses. Never put private user data in test fixtures.

## 4. Critical correctness tests

### Leakage prevention
- Split data before fitting learned preprocessing.
- Verify imputers, scalers and encoders are fitted inside each CV training fold.
- Verify the holdout set is not used for model selection.
- Add a deliberately leaky fixture and ensure the pipeline architecture prevents leakage.

### Metric correctness
- Compare platform metrics against direct scikit-learn calculations.
- Confirm positive class definition for precision/recall.
- Confirm multiclass averaging method.
- Confirm ROC-AUC behavior when a class is missing from a fold.
- Confirm regression metric units and handling of zero values for percentage metrics.

### Reproducibility
- Same dataset, configuration, seed and dependency versions should produce equivalent split and scores within expected tolerances.
- Record package versions and seed in the experiment manifest.
- Do not promise bit-for-bit reproducibility across different hardware or library versions.

### Export correctness
- Load only artifacts produced by the application in controlled tests.
- Pipeline accepts a DataFrame with original input columns.
- Predictions match predictions made before export.
- Manifest records feature order, target, task, metrics, preprocessing and model configuration.
- Test unknown categories at inference time.

### Explanation integrity
- Every applied operation has a corresponding event.
- Event parameters match actual transformer parameters.
- No explanation claims a transformation was applied if it was only suggested or skipped.
- Numeric counts in explanation match event payloads.
- Failed operations are labelled failed and are not described as completed.

## 5. Security tests

- Reject oversized uploads.
- Reject unsupported formats and malformed files.
- Prevent path traversal via filenames.
- Treat uploaded cell values as untrusted content.
- Do not execute macros, formulas, scripts or notebooks.
- Do not deserialize user-supplied pickle/joblib files.
- Ensure one user's dataset/artifact cannot be accessed by another user after authentication is added.
- Check CSV export against spreadsheet formula injection.
- Verify deletion removes raw and derived artifacts according to retention policy.

## 6. MVP acceptance criteria

The MVP is acceptable only when:

- A user can upload a valid CSV/XLSX file and see a profile.
- A user must explicitly select and confirm the target.
- Both classification and regression workflows complete on sample fixtures.
- At least three suitable baseline algorithms can be compared for each task.
- The leaderboard clearly identifies metric, CV strategy and holdout results.
- The selected complete pipeline can be exported and used on new raw rows.
- The cleaned dataset export is documented and traceable.
- Explanations are based on actual structured events.
- Core tests pass and unsafe uploads are rejected.
- No claim of guaranteed best accuracy is made.

## 7. Release checklist

- [ ] README setup works from a clean clone.
- [ ] Dependencies are pinned or constrained.
- [ ] `.env` secrets are excluded from Git.
- [ ] Upload and training limits are configured.
- [ ] Error messages do not expose stack traces or raw data.
- [ ] Privacy and data-retention policy is published.
- [ ] License and contribution guide are present.
- [ ] Security contact and vulnerability reporting process exist.
- [ ] CI runs backend and frontend tests.
- [ ] Public deployment has authentication, authorization, rate limits and isolated job execution.
