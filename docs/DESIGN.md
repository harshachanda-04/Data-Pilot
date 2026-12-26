# Product Design and UX Specification

## 1. Design direction

DataPilot AI should feel like a serious data workbench: calm, precise, readable and trustworthy. Avoid a generic "AI gradient" landing page. The interface should prioritize dataset structure, experiment state, model evidence and explanations.

## 2. Visual principles

- Neutral, low-noise application canvas.
- One restrained accent color for primary actions and selected states.
- Use semantic status colors only: success, warning, error.
- Use tabular numerals for metrics and row/column counts.
- Prefer clear labels and concise explanations over decorative cards.
- Keep charts accessible with labels, legends and text summaries.
- Support light and dark themes, but implement one theme completely before adding the second.

## 3. Typography

- UI font: Inter or system sans-serif.
- Code, column names and technical identifiers: JetBrains Mono or system monospace.
- Page title: 24–28 px, semibold.
- Section title: 16–18 px, semibold.
- Body: 14–16 px.
- Supporting labels: 12–13 px; never use low contrast for essential information.

## 4. Application navigation

Primary navigation:
- Overview
- Datasets
- Experiments
- Documentation

Within a dataset workspace:
- Overview
- Data preview
- Data quality
- Preparation
- Experiments
- Exports

## 5. Main screens

### A. Landing / workspace
- Clear product statement: "Prepare, train and understand tabular ML experiments."
- Primary action: Upload dataset.
- Recent datasets and experiments.
- Explicit supported formats and current limits.
- No fake performance claims or invented testimonials.

### B. Upload
- Drag-and-drop plus file picker.
- Accepted file types, maximum file size and privacy note visible before upload.
- Upload progress and parse errors.
- Do not begin model training automatically on upload.

### C. Dataset profile
- Summary strip: rows, columns, missing cells, duplicate rows.
- Column table: name, inferred type, missing %, unique count.
- Preview grid with horizontal scrolling.
- Warnings for possible IDs, high cardinality, target leakage candidates and constant columns.
- Warnings are advisory; don't silently remove columns.

### D. Preparation
- Left: column list and transformation controls.
- Center: before/after preview.
- Right: explanation panel describing selected transformation, reason, parameters and impact.
- Include reset and undo/reconfigure affordances.
- Distinguish proposed transformations from transformations actually applied.

### E. Experiment setup
- Guided / Custom mode switch.
- Target column selection is mandatory.
- Task type and metric recommendation with explanation.
- Validation settings and compute budget visible.
- Custom mode exposes algorithms and per-column preparation options.

### F. Training progress
- Job state and progress stage.
- Current model and elapsed time where available.
- Cancel action.
- Warnings and failures shown without hiding successful model results.
- Avoid fake percentage progress when exact progress is unavailable; show named stages instead.

### G. Results
- Leaderboard with primary metric, secondary metrics, fit time and validation details.
- Highlight selected model without implying universal superiority.
- Confusion matrix for classification; residual plot and actual-vs-predicted plot for regression.
- Feature importance / explanation only when supported.
- Show holdout results separately from cross-validation results.

### H. Explanation panel
Each event should show:
- What happened.
- Why it was performed.
- Which columns were affected.
- Exact method and parameters.
- Before/after counts or measurable impact.
- Whether it was proposed, applied, skipped or failed.

### I. Exports
- Cleaned data.
- Complete fitted pipeline.
- Experiment manifest.
- Metrics and report.
- Warning: pickle/joblib files are executable serialization formats and should only be loaded from trusted sources.

## 6. Interaction rules

- Never silently choose the target column.
- Preview destructive transformations before applying them.
- Default to preserving rows and columns unless a documented transformation is selected.
- Show confirmation before expensive training.
- Keep automatic and custom modes available from the same experiment setup.
- Use plain-language descriptions with optional technical detail.
- Empty states should explain the next action.
- Errors should include a cause and a recovery step.

## 7. Responsive behavior

- Desktop: full multi-panel workspace.
- Tablet: collapsible side navigation and stacked panels.
- Mobile: prioritize upload, status and summary; complex data grids may require horizontal scrolling.
- All essential actions must remain keyboard accessible.

## 8. Example explanation copy

**Median imputation**
"12 values were missing in Age. The median was calculated from the training data and used to fill missing values. Median is less affected by extreme values than the mean. During cross-validation, the median is recalculated inside each training fold to avoid leakage."

The counts and method in this text must come from the actual event payload, not hard-coded example values.
