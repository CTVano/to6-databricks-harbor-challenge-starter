# Plan: Harbor examination group challenge

Source: `CHALLENGE.md` and `START_HERE.md` in this folder. Work in the `notebook` in this Git folder, one section at a time. The judgment calls (which error costs more, which features to keep, which candidate and threshold, which technique for each task) are yours: this plan says what to decide and why, not what to decide.

## The big picture (read once)

Harbor can open about 4 of every 100 returns. You build a model that scores each 2024 return by how likely its exam would end in a change, then hand Harbor the top 4% as an ordered list. The grader checks three things:

* The rules were followed: no future information, nothing that identifies the filer, no use of group A/B as a feature, and the 2020-2022 / 2023 / 2024 split.
* The numbers agree everywhere: MLflow runs, the three CSV exports, the check table and `SUBMISSION.md`.
* The reasons are yours, written in full, and someone else can rerun your work and get the same result.

## How the notebook is laid out

| Cell(s) | What it is | What you do |
| --- | --- | --- |
| Intro, runtime check, `%pip install shap`, restart, setup | Given | Run them in order every time. Setup defines `CLOSED_TABLE`, `NEW_TABLE`, `EXPERIMENT`, `TASK_ROOT`, `OUTPUTS`. |
| SQL `COUNT(*)` cell and the connection-practice cell | Your practice from START_HERE | Delete both before the final commit (START_HERE: do not turn in the practice result). Also delete `outputs/connection-practice.json`. |
| Section 1 work cell | Empty | Stage 0 and Stage 1 below |
| Section 2 work cell | Empty | Stage 2 |
| Section 3 work cell | Empty | Stage 3 |
| Section 3 export helper | Given | Defines `export_candidate_runs(run_id_1, run_id_2)`. You call it later; do not edit it. |
| Section 4 work cell | Empty | Stage 4 |
| Section 5 `pushes` cell | Given | Defines `pushes(model, X_train, X_return)`. Do not edit it. |
| Section 5 work cell | Empty | Stage 5 |
| Section 6 work cell | Empty | Stages 6 and 7 (check table, re-checking the exports, writing `SUBMISSION.md`) |

You may add more cells under any heading if one cell gets long. Keep markdown cells for your written reasons where it helps.

## What the data shows (profiled 2026-12-04, read-only)

Use these as expected values to check your notebook against. If your numbers differ, find out why before moving on.

| Fact | closed_returns | new_returns |
| --- | --- | --- |
| Current Delta version (DESCRIBE HISTORY) | 34 | 13 |
| Rows / unique `return_id` | 3,210 / all unique | 500 / all unique, none shared with closed_returns |
| Empty `exam_result` | 210 (50 each in 2020-2022, 60 in 2023) | n/a |
| Eligible rows (closed result) | 2020-2022: 2,000 (1,808 no change, 192 change); 2023: 1,000 (905 no change, 95 change) | 500 to score |
| Empty `withholding_amt` | 272 | 49 |
| True zero `withholding_amt` | 147 | 28 |
| `posted_adjustment_amt` not zero | 285 rows, all with `change`; 0 for every no change and every empty result | 0 on all 500 rows |
| `filer_zip` codes | 40; most codes hold only group A or only group B | 40 |
| `synthetic_group` | eligible A 1,957, B 1,043; 2023 eligible A 663, B 337 | A 324, B 176 |
| Other empty values | none | none |

What these facts change in the plan:

* `change` is rare: about 9.6% of eligible past returns, 9.5% in 2023. Always guessing "no change" scores 90.5% accuracy on 2023. That is the bar from outcome 1.
* Capacity is a whole number in both batches: 1,000 eligible 2023 returns give 40, and 500 new returns give 20. You do not need a rounding rule, but say so in the report.
* With 40 flagged out of 1,000, a candidate only beats 90.5% accuracy if more than 20 of its 40 flags are true changes (precision above 50%). Expect accuracy at capacity to be close to, or below, the baseline. Plan to report accuracy honestly beside precision and recall and explain why accuracy is the wrong single measure for a 4% list.
* `posted_adjustment_amt` is almost a copy of the label in the past data, and it is 0 for every new return because no case has closed. See Stage 2.
* `filer_zip` is nearly a stand-in for group A/B. See Stages 2 and 5.
* Empty withholding happens more often on change returns (about 16% change rate when empty versus 9% when present). The missing flag from Stage 2 may carry real signal.

## Decide these up front

* Your two model types: use a logistic regression and a decision tree. Why: the given `pushes` cell only supports `LogisticRegression` or `DecisionTreeClassifier` (or a pipeline ending in one), and rule 6 requires two different types.
* If you scale features for the logistic regression, use a pipeline step that keeps feature names and order (the `pushes` docstring names `StandardScaler`).
* One fixed random seed, used everywhere.
* Your tie rule for equal scores at the cutoff (for example, sort by score descending, then by `return_id`). Why: rule 7 says the list may never exceed capacity, so ties must be broken in a written, repeatable way.
* Expect ties with the decision tree. A tree gives every return in the same leaf the same score, so many returns can share the score at position 40 (2023) or 20 (2024). Limiting depth or leaf size changes how many distinct scores there are. The check table must show how many returns are strictly above the cutoff and how many equal it, so plan for this.

---

## Stage 0: Pin the inputs (top of the Section 1 work cell)

Steps:

1. In Catalog Explorer, open each input table (`closed_returns`, `new_returns`), go to History, and write down the current version number. On 2026-12-04 these were 34 and 13. `closed_returns` changed on 2026-12-01 and 2026-12-03 (statistics and properties only), so confirm the version on the day of your evidence run. If History is not available, ask the trainer for the snapshot identifier.
2. In the work cell, read each table at that version (time travel by version), not the plain table.
3. Sort each loaded table by `return_id` and convert to pandas.
4. Print the row counts and the Python, scikit-learn, MLflow, pandas and SHAP versions.

Why: "Reproduce the submitted results" requires a replay to get the same rows in the same order. If the table changes later, an unpinned read would give different numbers than your report. You will copy the versions into `SUBMISSION.md` under Files and limits.

Done when: the cell prints both versions, both row counts (`new_returns` = 500) and the package versions.

## Stage 1: Know the group's result (Section 1 work cell, outcome 1, rule 4)

Steps:

1. Count `exam_result` values in `closed_returns` by `tax_year`, including empty values. Show change, no change and empty separately.
2. Write down in a markdown cell, in one sentence, what the label records: the result of a closed examination, `change` or `no change`.
3. Keep only rows where `exam_result` is not empty. Call these eligible rows.
4. Make a 0/1 label: 1 = change, 0 = no change.
5. Baseline: find the majority class on eligible 2020-2022 rows. Then measure its accuracy on eligible 2023 rows (the share of 2023 rows that have that class).
6. Print the years and eligible row counts used for learning and for measuring the baseline.

Why:

* Rule 4: an empty result is an exam that has not closed, not a "no change". Treating it as 0 would teach the model false outcomes.
* The baseline is the accuracy you would get by always guessing the most common result. Every candidate must beat it, or the model adds nothing. The check table needs these exact years and counts.
* The class counts also show how rare `change` is. That tells you accuracy alone will mislead, which is why precision and recall matter later.

Expected values: 210 empty results; eligible 2020-2022 = 2,000 rows, majority class `no change`; eligible 2023 = 1,000 rows; baseline accuracy 905 / 1,000 = 90.5%.

Done when: the counts table, label sentence, baseline accuracy, years and row counts are in the notebook and match the expected values.

## Stage 2: Choose what the model may learn from (Section 2 work cell, outcome 2, rules 1-3)

Steps:

1. Go through every column in the CHALLENGE.md column table and ask three questions:
   * Timing (rule 1): is it known when a new return is scored, before anyone selects it? Use the "when it is written" column.
   * Identity (rule 2): does it identify the filer or where the filer lives?
   * Group (rule 3): is it `synthetic_group`?
2. Columns to think hard about:
   * `posted_adjustment_amt`: written by the case system on the day a case closes. The data confirms the risk: it is non-zero on 285 of 287 change returns and on no other row, and it is 0 on all 500 new returns. Check this yourself with a crosstab against `exam_result`, and put that evidence in your reason.
   * `filer_zip`: from the name and address header. The data also shows most codes contain only one synthetic group, so it would act as a hidden stand-in for `synthetic_group` (rule 3) as well as a location (rule 2).
   * `tax_year`: training rows are 2020-2022 and new rows are 2024, a value the model never saw. Decide whether it describes the return or just the calendar.
   * `return_id`, `tax_year`, `exam_result`, `synthetic_group`.
   * `wages_prior_year_amt` and `prior_year_amended`: check their timing against "before this year's return is filed".
3. Write a markdown table for the features you keep: feature, source field, reason it may relate to a change, when it is known.
4. Write one line listing every column you leave out.
5. `withholding_amt` has empty values (272 past, 49 new) and true zeros (147 past, 28 new). Add a 0/1 "withholding missing" feature, then fill the empty amount with a fixed value. Do not fill blanks with 0 without the flag, or the 147 true zeros and the 272 unknowns become the same thing. If the fill value is learned from data (for example a median), learn it from 2020-2022 only.
6. Optional: derived features (for example a ratio or a year-over-year wage change) are fine if you defend them the same way. Watch for division by zero.
7. Build `X` (features) and `y` (label) for each split: train = 2020-2022 eligible, holdout = 2023 eligible, new = 2024 (no label). Keep `return_id` and `synthetic_group` beside `X` (for example as the index or a separate column), not inside it.

Why:

* A feature only written after an exam closes would make the model look excellent on past data but be useless, or unavailable, for new returns. That is leakage and breaks rule 1.
* Rules 2 and 3 are the group's privacy and fairness rules; the grader checks your exclusion line for them.
* A missing amount and a real zero mean different things (no data versus nothing withheld). The flag keeps them apart, which outcome 2 asks for explicitly.
* Keeping `synthetic_group` beside the data, not in it, lets you do the Stage 5 group comparison without the model ever seeing it.

Done when: the feature table and exclusion line exist, and `X_train`, `X_2023` and `X_2024` have the same columns in the same order.

## Stage 3: Train and record two candidates (Section 3 work cell, outcome 3, rules 5-6)

The metrics MLflow needs (`tn`, `fp`, `fn`, `tp`, `precision`, `recall`) come from the final 2023 flags, which use the capacity rule from Stage 4. So build the flagging logic in this cell, before logging.

Steps:

1. Point MLflow at `EXPERIMENT`.
2. Write a small capacity-flag routine you will reuse for 2023 and 2024:
   * N scored returns gives capacity = 4 per 100: 1,000 eligible 2023 returns give 40, and 500 new returns give 20. Assert these values in the cell so a changed input fails loudly.
   * Sort by score (high to low) with your tie rule.
   * Capacity cutoff = the score of the capacity-th return.
   * Count how many are strictly above the cutoff and how many equal it.
   * Flag the top `capacity` returns (or fewer, if you pick a stricter cutoff later).
3. Candidate 1 (for example run name `logistic_regression`): start a run, fit on `X_train`/`y_train` only, score `X_2023` (probability of change), apply the flags, compute TN, FP, FN, TP, precision, recall and accuracy, then log:
   * params: model type, its settings, seed, train years, holdout years, the measure, the tie rule.
   * metrics with these exact names: `tn`, `fp`, `fn`, `tp`, `precision`, `recall`, plus `accuracy`.
   * keep the run ID from the run object, plus the scores and flags in memory for Stage 4.
4. Candidate 2 (for example run name `decision_tree`): the same steps with a decision tree.
5. Print both candidates' metrics side by side beside the baseline accuracy from Stage 1 (90.5%). Accuracy at capacity may not beat it (see "What the data shows"). If so, say so, and show precision and recall within capacity as the measures that fit the group's question.
6. Run the given export helper cell, then call `export_candidate_runs(run_id_1, run_id_2)` with the two IDs from this execution. That writes `outputs/runs.csv`.

Why:

* Rule 5: fitting anything (model, scaler, fill value) on 2023 would leak the test answers into training, so the 2023 judgment would be too optimistic.
* Rule 6 and outcome 3: the grader reads `runs.csv` and matches each run ID to rows in `holdout_predictions.csv`. Exact metric names and distinct run names make that match work, including on a replay.
* Comparing with the baseline shows whether the model is better than always guessing the majority.
* Taking run IDs from the run objects (not typing them) ensures the exports belong to this execution.

Done when: two finished runs appear in the experiment, and `outputs/runs.csv` has two rows with the six metrics and no user name or notebook path. Ignore the two "resolving tags" warnings; START_HERE says they are normal.

## Stage 4: Set the group's list (Section 4 work cell, outcome 4, rule 7)

Steps:

1. Show each candidate's confusion counts and precision and recall on 2023, from the flags made in Stage 3.
2. In a markdown cell, write which error costs Harbor more, and why. Use the manager's own facts:
   * False positive (flagged, closes with no change): about 6 examiner hours wasted and a taxpayer answers letters for nothing.
   * False negative (a change nobody opens): tax stays as filed and the yearly report counts it as missed.
   * Consider that capacity is fixed: Harbor can only open 4 in 100 either way.
3. Choose the candidate and the cutoff from that sentence:
   * If false positives cost more, pick the candidate with higher precision within capacity, and consider a stricter (shorter) list.
   * If false negatives cost more, pick the higher recall within capacity and use the full capacity.
   * If you choose a stricter cutoff, still compute the capacity cutoff, and show on 2023 how the counts of each error change.
4. Write `outputs/holdout_predictions.csv`: one row per eligible 2023 return per candidate, columns `run_id,return_id,change_score,selected,actual_change`, 0/1 flags, full-precision scores, straight from the arrays you evaluated.
5. Score the 500 2024 returns with the chosen candidate. Apply the same capacity-flag routine (capacity = 20) and tie rule.
6. Write `outputs/new_returns_list.csv`: columns `return_id,change_score,selected`, in score order with your tie rule.
7. Write down the chosen run ID; it goes in the report.

Why:

* This is the main decision the group asked for. The trainer may ask you to explain it aloud, so the reasoning should be yours and tied to Harbor's facts, not a generic rule.
* Rule 7 fixes the list size from capacity. Ties at the cut could otherwise push the list over 20, so the tie rule matters.
* The two CSVs are how the grader recomputes your confusion counts and checks the list. Writing them from the same arrays used for evaluation means the numbers cannot drift apart.

Done when: recomputing TN, FP, FN, TP from `holdout_predictions.csv` gives the same numbers as `runs.csv`, and the 2024 list has at most 20 rows with `selected = 1`.

## Stage 5: Make the list defensible (Section 5 work cell, outcome 5, rules 3 and 8)

Steps:

1. Run the given `pushes` cell to define the function.
2. Take the top return of your 2024 list. Call `pushes(chosen_model, X_train, one_row)`, where `one_row` is that return's feature row with the training columns in training order.
3. Read the printed unit: log-odds for logistic regression, score for a tree.
4. Write two plain sentences an examiner can read: which features moved the score up or down, and by how much in that unit. Say what moved the score, never that the taxpayer did anything wrong. End with: an examiner decides whether to open the case.
5. Group comparison on the 2023 holdout, using the chosen candidate's final flags: for A and B, count the eligible scored returns (expected A 663, B 337) and the selected returns. For context, the true change rate in 2023 is about 9.8% for A (65/663) and 8.9% for B (30/337); a selection gap can partly reflect that. Compute each selection rate and the gap in percentage points (higher minus lower).
6. Write one or two sentences: the gap is a result that needs a reason, and the comparison alone cannot tell Harbor what caused it.

Why:

* The manager must defend why a return is on the list. The pushes show which features drove its score.
* Rule 8: a score is a risk indicator, not a finding, so the wording must stay about the score.
* The group comparison answers whether the list falls more on A or B. `synthetic_group` is used here only, never as a feature (rule 3).

Done when: the pushes table, two sentences and the A/B table with counts, rates and gap exist.

## Stage 6: Choose the technique for two tasks (Section 6, outcome 6)

This is written work for `SUBMISSION.md`, no model to build. For each task, answer four questions: what labelled examples Harbor has, the cost to build and run each approach, the harm of a wrong output, and who checks the output.

1. Cover-sheet summary: Harbor keeps no summaries marked good or bad. Think about what a trained model would need to learn from, and who reads each summary before it is used.
2. Payment letter routing: 6,000 past letters, each labelled with the team that answered it; 3 teams; about 40 letters a week; a misrouted letter waits until forwarded. Think about what that labelled set makes possible, and who notices a misrouted letter.
3. For any prompting choice, note the course's data-handling rules (taxpayer letters and case details are sensitive).

Why: outcome 6 checks that you match the technique to the data you have, the cost and the risk, rather than defaulting to one tool. These are graded reasons the trainer may ask you to explain.

Done when: each task has a choice, its reasons and a named checker.

## Stage 7: Check table and SUBMISSION.md (Section 6 work cell)

Steps:

1. Build a check table in the notebook from the variables of this run:
   * Baseline row: tax years and eligible row count used to learn the majority class, and those used to measure its accuracy.
   * One row per candidate on 2023 and one row for the chosen candidate on 2024: batch size, capacity, capacity-score cutoff, number strictly above it, number equal to it, number flagged.
2. Re-read `holdout_predictions.csv` and `new_returns_list.csv` from disk and recompute the confusion counts and flagged counts. Assert they match the check table and `runs.csv`.
3. Write `SUBMISSION.md` under its existing headings. Include the numbers from this run, the check table, the error-cost reason and threshold, the chosen run ID, the top-return explanation, the A/B comparison, both technique choices, and Files and limits (filled in Stage 8).

Why: the grader checks that every number agrees across files. Recomputing from the saved files, not from memory, proves they do. If your policy flags fewer than capacity, the table must still show the capacity cutoff, and the report must explain the difference using the 2023 results.

Done when: the asserts pass and `SUBMISSION.md` contains every outcome.

## Stage 8: Reproduce and submit

Steps:

1. Remove the practice cells and `outputs/connection-practice.json`.
2. Commit and push the finished notebook (it is stored as `notebook.py`). Save that commit's full SHA: this is the source commit.
3. Without editing the notebook, run it top to bottom (restart first) with the pinned versions. This creates a fresh pair of MLflow runs and rewrites all exports.
4. Update `SUBMISSION.md` with this run's numbers and run IDs, and fill in Files and limits: source commit SHA, both input versions, Python and package versions, chosen run ID, and steps to reproduce.
5. Commit and push the report and exports.
6. On GitHub, check that `notebook.py` is identical at the source commit and the final commit. If you changed the notebook, go back to step 2.
7. Confirm the fork is public and these exist at the root: `notebook.py`, `SUBMISSION.md`, `outputs/runs.csv`, `outputs/holdout_predictions.csv`, `outputs/new_returns_list.csv`.
8. In Classroom, submit the fork URL, branch `main` and the final commit SHA.

Why: the grader may replay your notebook from the inputs. The evidence must come from the exact committed code, so the report and exports have to be produced after the notebook is frozen.

Done when: GitHub shows all five files on `main` and the Classroom submission is turned in.

## Final check before submitting

* Rules 1-8 are each met and stated where they apply.
* `runs.csv`, `holdout_predictions.csv`, `new_returns_list.csv`, the check table and `SUBMISSION.md` agree.
* Flagged counts never exceed capacity on 2023 or 2024.
* The threshold reason and both technique reasons are written in full, in your own words.
