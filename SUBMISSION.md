# Report to the Harbor examination group

Complete this file in Databricks, at the root of your public fork of the Harbor starter. Keep its README.md as the task's navigation page. Write for the group's
manager; name the notebook section or export that holds each number. To hand in, commit and
push this file, `notebook.py` and your exports in `outputs/` to your fork's `main`, then submit
your fork's base URL, `main` and the final commit SHA in Classroom
([START_HERE.md](START_HERE.md), step 4).

## The group's result

`exam_result` is the result of the examination: change or no change. It is empty if the examination has not closed. A result is a closed examination's result, so the 210 empty results are left out (rule 4). (Notebook section 1, cell "Stage 0 and 1: pin inputs and know the label".)

Counts before training, from `closed_returns` version 34:

| Tax year | Empty | Change | No change | Total |
| --- | --- | --- | --- | --- |
| 2020 | 50 | 62 | 588 | 700 |
| 2021 | 50 | 77 | 573 | 700 |
| 2022 | 50 | 53 | 647 | 750 |
| 2023 | 60 | 95 | 905 | 1,060 |
| Total | 210 | 287 | 2,713 | 3,210 |

The baseline accuracy to beat is no change, which scored 90.5% of the 1,000 eligible 2023 returns. The majority class (no change) was learned on the 2,000 eligible 2020-2022 returns.

## What the model learns from

These could provide information on change rates and they are known when a new return is scored. (Notebook section 2, cells "Feature choices and reasons" and "Stage 2: build the feature tables".)

| Feature | Source field | Reason | When it is known |
| --- | --- | --- | --- |
| `wages_amt` | `wages_amt`, Form 1040 body | could provide information on change rates | when filed |
| `wages_prior_year_amt` | `wages_prior_year_amt`, previous year's Form 1040 body | could provide information on change rates | before this year's return is filed |
| `agi_amt` | `agi_amt`, Form 1040 body | could provide information on change rates | when filed |
| `deduction_amt` | `deduction_amt`, Form 1040 body | could provide information on change rates | when filed |
| `total_tax_amt` | `total_tax_amt`, Form 1040 body | could provide information on change rates | when filed |
| `withholding_amt` | `withholding_amt`, Form 1040 body; empty filled with the 2020-2022 median | could provide information on change rates | when filed |
| `withholding_missing` | 1 where `withholding_amt` is empty, else 0 | keeps a missing amount and a true zero different | when filed |
| `prior_year_amended` | `prior_year_amended`, the group's filing records | could provide information on change rates | before this year's return is filed |
| `deduction_to_agi` | `deduction_amt` ÷ `agi_amt` | has the chance to provide the greatest change for the model | when filed |

**Left out:** `return_id`, `filer_zip`, `synthetic_group`, `posted_adjustment_amt`, `tax_year`, `exam_result`. `return_id` is only an id and is not valuable for measure; `filer_zip` would leak data; `synthetic_group` is not allowed as a feature based on rule 3; `posted_adjustment_amt` is not known when a new return is scored (in the past data it is non-zero on 285 change returns and on no other return, and it is 0 on all 500 new returns); `tax_year` only describes a calendar, and the model would score 2024, a year outside 2020-2022; `exam_result` is the label.

**Empty amounts:** `withholding_amt` is empty on 157 training, 100 holdout and 49 new returns. Each empty amount gets `withholding_missing` = 1 and is filled with 5,810, the median of the 2020-2022 returns only. True zeros (92 training, 46 holdout, 28 new) keep `withholding_missing` = 0, so a missing amount and a true zero stay different.

## Two candidates, from the record

Both candidates learned from the 2,000 eligible 2020-2022 returns and were judged on the 1,000 eligible 2023 returns, at full capacity (40 flagged). Each is its own MLflow run; the numbers below are read back from `outputs/runs.csv`. (Notebook section 3, cells "Stage 3: train, flag at capacity, and log two candidates" and "Export the two runs and compare them from MLflow".)

| Run name | Run ID | Settings | TP | FP | FN | TN | Precision | Recall | Accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 3f7e6d86fdaf4fd18dab69d1b0438475 | StandardScaler + LogisticRegression defaults | 25 | 15 | 70 | 890 | 0.625 | 0.263 | 0.915 |
| decision_tree | ba944a08aa8247ef9a96baa77e104ca3 | DecisionTreeClassifier max_depth=5 | 17 | 23 | 78 | 882 | 0.425 | 0.179 | 0.899 |
| baseline (always no change) | | | | | | | | | 0.905 |

Logistic Regression performed better than the baseline at 0.915. The Decision Tree did not perform better than the baseline at 0.899. In this training the logistic regression is the stronger model with a higher accuracy than baseline and 25 of 40 flagged, which is more than the 20 of 40 required.

## Which error costs more for this group, and the list

**Which error costs more:** The false positive costs more because more man hours are wasted and taxpayer time is wasted. This will ultimately cost us more.

**Candidate:** Logistic Regression is the candidate model to choose as it had better results than the decision tree with accuracy and flagged results. Chosen run: `logistic_regression`, 3f7e6d86fdaf4fd18dab69d1b0438475.

**Threshold:** A shorter list doesn't reduce false positives in a meaningful way. Cutting to 30 saves 6 no-change exams (36 examiner hours) but misses 4 more changes, and cutting to 20 misses 12 more. At 40, 62.5% of exams still find a change, against a 9.5% change rate overall, and Harbor's capacity is 40 either way. The list uses the full capacity: 4 of every 100 scored, 40 of the 1,000 eligible 2023 returns and 20 of the 500 new 2024 returns. (Notebook section 4, cell "Stage 4: set the list and write the prediction exports".)

The chosen candidate on 2023 at each list size:

| List size | TP | FP | FN | Precision | Recall | Examiner hours on no-change exams |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 8 | 2 | 87 | 0.800 | 0.084 | 12 |
| 20 | 13 | 7 | 82 | 0.650 | 0.137 | 42 |
| 30 | 21 | 9 | 74 | 0.700 | 0.221 | 54 |
| 40 (capacity) | 25 | 15 | 70 | 0.625 | 0.263 | 90 |

**Ties:** The group should use `deduction_to_agi` to break a tie: among returns with the same score, the higher `deduction_to_agi` is listed first; if that is also equal, the lower `return_id`. On this run no tie decided who made the list: for the chosen candidate one return sits at the cutoff score in each year, and it is the last return on the list. (The decision tree, not chosen, had 13 returns at its 2023 cutoff score; the rule chose 9 of them.)

**Capacity thresholds:** 2023: 0.423203 (score of the 40th return); 2024: 0.447390 (score of the 20th return).

**The 2024 list:** 20 of the 500 new returns, in `outputs/new_returns_list.csv` (`selected` = 1), scored by run 3f7e6d86fdaf4fd18dab69d1b0438475.

### Checks from the submitted notebook

Produced by notebook section 6, cell "Stage 7: check table for SUBMISSION.md", counted from `outputs/holdout_predictions.csv` and `outputs/new_returns_list.csv`.

| majority class | learned on (tax years) | learned on (eligible rows) | measured on (tax years) | measured on (eligible rows) | baseline accuracy |
| --- | --- | --- | --- | --- | --- |
| no change | 2020-2022 | 2000 | 2023 | 1000 | 0.905 |

| batch | run_id | batch size | capacity | capacity-score cutoff | strictly above | equal to cutoff | flagged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2023 holdout, logistic_regression | 3f7e6d86fdaf4fd18dab69d1b0438475 | 1000 | 40 | 0.423203 | 39 | 1 | 40 |
| 2023 holdout, decision_tree | ba944a08aa8247ef9a96baa77e104ca3 | 1000 | 40 | 0.590909 | 31 | 13 | 40 |
| 2024 new, logistic_regression | 3f7e6d86fdaf4fd18dab69d1b0438475 | 500 | 20 | 0.447390 | 19 | 1 | 20 |

## Why a return is on the list

TO DO (stage 5, skipped for now with the trainer's agreement). The top 2024 return is `HN-2024-0241` (score 0.984).

## Groups A and B

TO DO (stage 5, skipped for now with the trainer's agreement).

## Two tasks: trained model or prompting

TO DO (stage 6): for each task, your choice, your reasons by the labelled data the group has, the cost (to build, and to run) and the harm of a wrong answer, and who checks the output.

### The cover-sheet summary

TO DO. Facts from the group: no past summaries are marked good or bad.

### Letters about paying over time, sent to one of three teams

TO DO. Facts from the group: 6,000 past letters, each marked with the team that answered it; three teams; about 40 letters a week; a letter sent to the wrong team waits until that team sends it on.

## Files and limits

**Files for this report:** `outputs/runs.csv`, `outputs/holdout_predictions.csv`, `outputs/new_returns_list.csv`. `outputs/connection-practice.json` is a practice file, not part of this report.

**Could not check:** TO DO (for example, sections not yet completed).

**Notebook source commit SHA:** TO DO (full SHA of the commit made before the evidence run).

**Chosen MLflow run ID:** 3f7e6d86fdaf4fd18dab69d1b0438475 (`logistic_regression`). TO DO: replace all run IDs in this file with the evidence run's IDs.

**Pinned inputs:** `training.to6_challenge4_inputs.closed_returns` version 34; `training.to6_challenge4_inputs.new_returns` version 13. Rows sorted by `return_id`.

**Versions:** Python 3.12.3, pandas 2.3.3, numpy 2.3.4, scikit-learn 1.7.2, mlflow 3.12.0, shap 0.49.1 (serverless Python 3.12 environment).

**Seeds and tie rule:** seed 42 (`random_state` of both models). Tie rule: score high to low; equal scores: higher `deduction_to_agi` first; still equal: `return_id` ascending.

**To regenerate the three CSVs:** open `notebook.py` in the Git folder of this fork on the assigned serverless Python 3.12 environment; run the runtime check, `%pip install shap==0.49.1`, `dbutils.library.restartPython()`, then every cell top to bottom. The notebook reads the pinned versions, logs a fresh pair of runs to the `week-04-challenge` experiment, and writes the three files under `outputs/`.
