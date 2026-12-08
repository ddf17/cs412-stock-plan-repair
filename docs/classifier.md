# Sanhorn's classifier handoff

The checked-in example under `artifacts/toy/` uses random prices from `planrepair.toy`. Dadi can exercise the policy interface with this artifact. Historical-data results are pending Dadi's fixed cohort and Shu's labels. Run commands and the single-Episode example are in the root README.

## Observation-time features, schema version 1

`planrepair.features.extract_features(ep)` calls `validate(ep, ep.orders)` once and returns one row. The model uses an explicit allowlist. The CSV also contains `episode_id`, `base_task_id`, `date`, `seed`, `split`, `original_valid` and `original_violations` for auditing. Only the ten columns below are candidates. The fitted artifact stores the ordered subset available in training.

Let V₀ be the validator's fixed portfolio value in dollars, computed from current cash and the current holdings at updated prices. Let rₜ = ordersₜ − executedₜ be the remaining signed shares. Dollar notionals use the updated price rounded to integer cents as in the validator. Ratios are fractions (0.01 represents 1%).

| Group | CSV column | Computation and units |
| --- | --- | --- |
| Market | `mean_abs_price_change` | Unweighted mean of abs(updated price / pre-update price − 1) across distinct `plan_tickers`, a fractional return magnitude. |
| Market | `max_abs_price_change` | Maximum of the same individual magnitudes, a fraction. |
| Constraints | `cash_shortfall_ratio` | max(0, −validator final cash) / V₀. Final cash includes the per-remaining-order fee rounded up to cents. |
| Constraints | `concentration_excess` | max(0, validator max_weight − 0.35), measured as a fraction of V₀ above the cap. |
| Constraints | `investment_shortfall` | max(0, 0.90 − validator invested_ratio), measured as a fraction of V₀ below the floor. |
| Constraints | `blocked_tickers` | Count of distinct tickers with rₜ ≠ 0 for which `ep.is_tradable(t)` is false (unavailable or outside the universe). |
| Plan | `remaining_buy_ratio` | Sum of updated price × rₜ over positive rₜ, divided by V₀. Gross notional before fees. |
| Plan | `remaining_sell_ratio` | Sum of updated price × abs(rₜ) over negative rₜ, divided by V₀. Gross notional before fees. |
| Plan | `remaining_orders` | Number of distinct tickers with rₜ ≠ 0. |
| Plan | `executed_share_ratio` | Sum of absolute filled shares / sum of absolute full original order shares, across tickers. Undefined for an empty original plan. |

The current generator supplies only updated prices. Both market columns are empty in every toy row. Dadi can supply `meta["prices_before"]` as a ticker-to-USD mapping of prices immediately before the update, known by the observation time. Both aggregates require finite positive before/after prices for every plan ticker. Partial coverage leaves both missing. Volume fields have no agreed observation window or units in this checkout. Adding volume changes requires Dadi's field names, units and observation-time definition. The extractor reads only the specified price key from metadata.

Undefined quantities are missing in the CSV. Validator early exits or V₀ ≤ 0 leave portfolio-normalized values missing. Integer-share failures leave order-based features missing. Identifiers, split, validation flags, future observations, repaired orders and tool outputs are outside the model allowlist.

## Cohort and evaluation

- Features and labels must have exactly matching, unique episode IDs. Shared base IDs, dates, seeds and populated split fields must agree. The extractor can merge a separate split manifest keyed by episode ID, base task ID or observation date, in that priority order. Each key must appear once and cover the input file. Empty embedded splits can also be resolved from the aligned label metadata.
- The formal run consumes the supplied chronological 60/20/20 assignment. It checks whole calendar weeks (Monday through Sunday), integer-week rounding and base-task separation before excluding valid plans. Pilot and generalization rows are outside the formal experiment. In toy mode only, sorted distinct weeks are divided at floor(0.6 × weeks) and floor(0.8 × weeks). `split_audit.csv` retains both the input and experiment split.
- Original validator validity and the labeler's `original_valid` must agree with `no_action`. Only originally invalid episodes enter CV, validation and test. The four targets follow Shu's first-success labels. `no_success` means all tools failed to deliver a valid plan under the labeling conditions. A timeout remains recorded separately in the source labels.
- Three expanding folds are formed over sorted distinct training weeks containing invalid plans. Each fold then takes **all** invalid episodes from its weeks. Hyperparameters maximize mean fold Macro-F1. Every fit drops columns with no training observations and estimates remaining medians on that fit's training rows. kNN also fits its standardizer there. An infeasible k cannot win on a partial set of folds.
- The five all-feature methods are compared on validation after refitting on the full invalid training set. For the winning method, the hyperparameters stay fixed across all seven feature subsets. The best validation subset is frozen for test. Exact ties use the order shown in the README for methods and the order in the grid for hyperparameters. Feature ties prefer all, then each single group, then each group removed (market, constraints, plan order). Forests use 100 trees, the tree and forest seed is 0, and the forest and kNN use one job each.
- Macro-F1 weights R1, R2, R3 and no_success equally in every fold and split. Undefined precision, recall or F1 is recorded as 0. Zero-support targets are identified explicitly. A subset with no training features is N/A. The saved pipeline retains its train-only fit. The test evaluation reloads it and predicts once on held-out invalid episodes.

## Output files

| File | Contents |
| --- | --- |
| `features.csv` | One observation-time row per input episode, including valid plans. |
| `classifier/classifier.joblib`, `classifier/run.json` | Fitted preprocessing, estimator and ordered columns. The manifest records cohort type, settings, package versions, selected validation/test scores, missing test classes and labeling time limit when present. |
| `classifier/split_audit.csv`, `split_counts.csv`, `cv_weeks.csv` | Episode assignments, class counts including excluded valid plans, and actual week membership/row counts for each fold. Unprefixed filenames in this and subsequent rows are also under `classifier/`. |
| `classifier/cv_scores.csv`, `model_comparison.csv` | Every candidate's fold scores and columns, followed by each method's selected setting, mean CV score and validation score. |
| `classifier/ablation.csv`, `ablation.png` | Validation comparison for the selected classifier with each subset. The table identifies fitted columns and unavailable subsets. |
| `classifier/per_class.csv`, `confusion_matrices.csv` | Counts, precision, recall and F1 for each target, plus confusion counts with actual classes on rows and predicted classes on columns. Filter the stage for model comparison, ablation or final test. |
| `classifier/tree_rules.txt` | Rules of the validation-comparison decision tree fitted on all training rows and available columns, including its tuned depth. |
| `classifier/test_predictions.csv`, `error_examples.csv` | All held-out predictions and one example per observed confusion direction within validation or test. Examples are earliest by date and ID and include original violations, feature values and the frequency of that error direction. A header-only file means there were no errors in those splits. |
| `classifier/results.md` | English Results paragraph generated only for a formal run, using its frozen model, actual sample sizes and scores. |

Load the model once per strategy run. To measure the per-case selector latency, start timing immediately before `model.predict(ep)` and stop when it returns. This call includes feature extraction, original-plan validation, preprocessing and inference. Dadi's strategy code consumes the returned label and handles budgets and fallback.
