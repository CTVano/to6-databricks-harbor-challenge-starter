# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "shap==0.49.1",
# ]
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT COUNT(*) FROM training.to6_challenge4_inputs.new_returns

# COMMAND ----------

from pathlib import Path
import json

# This notebook's own folder, found when the cell runs: no path is typed, so none is saved.
notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
task_root = Path("/Workspace" + notebook_path).parent
assert (task_root / "CHALLENGE.md").is_file(), "Check the Git folder path"
practice_result = spark.sql("SELECT 1 AS connection_check").first().asDict()
assert practice_result == {"connection_check": 1}
(task_root / "outputs").mkdir(exist_ok=True)
(task_root / "outputs/connection-practice.json").write_text(
    json.dumps(practice_result) + "\n", encoding="utf-8"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# DBTITLE 1,Stage 0 and 1: pin inputs and know the label
# ---- Stage 0: read fixed versions of both inputs (reproducibility) ----
import sys
import numpy as np
import pandas as pd
import sklearn, mlflow, shap

CLOSED_VERSION = 34  # Catalog Explorer > closed_returns > History, checked 2026-12-04
NEW_VERSION = 13     # Catalog Explorer > new_returns > History, checked 2026-12-04
SEED = 42            # one seed for every random step in this notebook

def read_pinned(table_name, version):
    """Read one Delta version of a table, in a fixed row order, as pandas."""
    df = spark.read.option("versionAsOf", version).table(table_name).orderBy("return_id")
    return df.toPandas().reset_index(drop=True)

closed = read_pinned(CLOSED_TABLE, CLOSED_VERSION)
new = read_pinned(NEW_TABLE, NEW_VERSION)
assert closed["return_id"].is_unique and new["return_id"].is_unique, "return_id must be unique"
assert len(new) == 500, "new_returns should hold 500 returns"

print("Inputs:", {CLOSED_TABLE: CLOSED_VERSION, NEW_TABLE: NEW_VERSION},
      "rows:", {"closed": len(closed), "new": len(new)})
print("Versions:", {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
                    "scikit-learn": sklearn.__version__, "mlflow": mlflow.__version__, "shap": shap.__version__})

# ---- Stage 1: know the group's result (outcome 1, rule 4) ----
# exam_result records a closed examination's result: 'change' or 'no change'.
# Empty means the examination had not closed when the extract was made: neither outcome.
assert set(closed["exam_result"].dropna()) == {"change", "no change"}, "unexpected label values"

# Count every value, empty included, per tax year, before any training.
label_counts = pd.crosstab(closed["tax_year"], closed["exam_result"].fillna("(empty)"), margins=True, margins_name="total")
display(label_counts.reset_index())

# Eligible rows: only closed results; 1 = change, 0 = no change.
eligible = closed[closed["exam_result"].notna()].copy()
eligible["label"] = (eligible["exam_result"] == "change").astype(int)

TRAIN_YEARS = [2020, 2021, 2022]   # rule 5: learn
HOLDOUT_YEARS = [2023]             # rule 5: judge
train_rows = eligible[eligible["tax_year"].isin(TRAIN_YEARS)]
holdout_rows = eligible[eligible["tax_year"].isin(HOLDOUT_YEARS)]

# Baseline: the majority class learned on 2020-2022, its accuracy measured on 2023.
majority_label = int(train_rows["label"].mode()[0])
baseline_accuracy = float((holdout_rows["label"] == majority_label).mean())
baseline = {
    "majority_class": "change" if majority_label == 1 else "no change",
    "learned_on_years": TRAIN_YEARS, "learned_on_eligible_rows": len(train_rows),
    "measured_on_years": HOLDOUT_YEARS, "measured_on_eligible_rows": len(holdout_rows),
    "baseline_accuracy": round(baseline_accuracy, 4),
}
print("Empty results excluded:", int(closed["exam_result"].isna().sum()))
print("Change rate, train:", round(train_rows["label"].mean(), 4), "holdout:", round(holdout_rows["label"].mean(), 4))
print("Baseline every candidate must beat:", baseline)

# COMMAND ----------

print("exam_result is the result of the examination: change or no change.  It is empty if the examination has not closed.  A result is a closed examination's result.")

print("The baseline accuracy to beat is no change which scored 90.5% of the 1,000 eligible 2023 returns.")

# COMMAND ----------

# DBTITLE 1,What the label records
# MAGIC %md
# MAGIC exam_result is the result of the examination: change or no change.  It is empty if the examination has not closed.  A result is a closed examination's result.
# MAGIC
# MAGIC The baseline accuracy to beat is no change which scored 90.5% of the 1,000 eligible 2023 returns.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# DBTITLE 1,Feature choices and reasons
# MAGIC %md
# MAGIC ### What the model may learn from
# MAGIC
# MAGIC **Left out:** `return_id`, `filer_zip`, `synthetic_group`, `posted_adjustment_amt`, `tax_year`, `exam_result`.
# MAGIC
# MAGIC * `return_id` is only an id and is not valuable for measure.
# MAGIC * `filer_zip` would leak data.
# MAGIC * `synthetic_group` is not allowed as a feature based on requirement rule 3.
# MAGIC * `posted_adjustment_amt` is not known when a new return is scored.
# MAGIC * `tax_year` will be excluded as a feature because it will include years outside the scope. It would include 2024 and we are looking at 2020-2022. It only described a calendar and isn't needed for the model.
# MAGIC * `exam_result` is the label the model predicts.
# MAGIC
# MAGIC **Kept:** these could provide information on change rates and they are known when a new return is scored.
# MAGIC
# MAGIC | Feature | Source field | Reason | When it is known |
# MAGIC | --- | --- | --- | --- |
# MAGIC | `wages_amt` | `wages_amt`, Form 1040 body | could provide information on change rates | when filed |
# MAGIC | `wages_prior_year_amt` | `wages_prior_year_amt`, previous year's Form 1040 body | could provide information on change rates | before this year's return is filed |
# MAGIC | `agi_amt` | `agi_amt`, Form 1040 body | could provide information on change rates | when filed |
# MAGIC | `deduction_amt` | `deduction_amt`, Form 1040 body | could provide information on change rates | when filed |
# MAGIC | `total_tax_amt` | `total_tax_amt`, Form 1040 body | could provide information on change rates | when filed |
# MAGIC | `withholding_amt` | `withholding_amt`, Form 1040 body; empty filled with the 2020-2022 median | could provide information on change rates | when filed |
# MAGIC | `withholding_missing` | 1 where `withholding_amt` is empty, else 0 | keeps a missing amount and a true zero different | when filed |
# MAGIC | `prior_year_amended` | `prior_year_amended`, the group's filing records | could provide information on change rates | before this year's return is filed |
# MAGIC | `deduction_to_agi` | `deduction_amt` ÷ `agi_amt` | has the chance to provide the greatest change for the model | when filed |

# COMMAND ----------

# DBTITLE 1,Stage 2: build the feature tables
# ---- Stage 2: choose what the model may learn from (outcome 2, rules 1-3) ----
RAW_FEATURES = ["wages_amt", "wages_prior_year_amt", "agi_amt", "deduction_amt",
                "total_tax_amt", "withholding_amt", "prior_year_amended"]
FEATURES = RAW_FEATURES + ["withholding_missing", "deduction_to_agi"]
EXCLUDED = ["return_id", "filer_zip", "synthetic_group", "posted_adjustment_amt", "tax_year", "exam_result"]
assert not set(FEATURES) & set(EXCLUDED), "an excluded column is in the features"

# Evidence for leaving out posted_adjustment_amt: it is only written when a case closes.
display(pd.crosstab(closed["exam_result"].fillna("(empty)"), closed["posted_adjustment_amt"] != 0)
          .rename(columns={False: "posted = 0", True: "posted != 0"}).reset_index())
print("New 2024 returns with a posted adjustment:", int((new["posted_adjustment_amt"] != 0).sum()), "of", len(new))

# Missing withholding: fill with a value learned from 2020-2022 only (rule 5), and flag it,
# so a missing amount and a true zero stay different.
WITHHOLDING_FILL = float(train_rows["withholding_amt"].median())
assert (closed["agi_amt"] > 0).all() and (new["agi_amt"] > 0).all(), "deduction_to_agi needs agi_amt > 0"

def build_features(rows):
    """Feature table for the given returns, indexed by return_id, columns in FEATURES order."""
    X = rows.set_index("return_id")[RAW_FEATURES].astype(float)
    X["withholding_missing"] = X["withholding_amt"].isna().astype(int)
    X["withholding_amt"] = X["withholding_amt"].fillna(WITHHOLDING_FILL)
    X["deduction_to_agi"] = X["deduction_amt"] / X["agi_amt"]
    return X[FEATURES]

X_train, y_train = build_features(train_rows), train_rows.set_index("return_id")["label"]
X_2023, y_2023 = build_features(holdout_rows), holdout_rows.set_index("return_id")["label"]
X_2024 = build_features(new)
# synthetic_group stays beside the features, for the Stage 5 group question only (rule 3).
group_2023 = holdout_rows.set_index("return_id")["synthetic_group"]
group_2024 = new.set_index("return_id")["synthetic_group"]

for name, X in {"X_2023": X_2023, "X_2024": X_2024}.items():
    assert list(X.columns) == list(X_train.columns), f"{name} columns differ from X_train"
for X in (X_train, X_2023, X_2024):
    assert X.index.is_unique and not X.isna().any().any(), "duplicate return_id or empty value left"
assert X_train.index.equals(y_train.index) and X_2023.index.equals(y_2023.index)

print("Withholding fill (2020-2022 median):", WITHHOLDING_FILL)
display(pd.DataFrame({
    "split": ["train 2020-2022", "holdout 2023", "new 2024"],
    "rows": [len(X_train), len(X_2023), len(X_2024)],
    "withholding missing": [int(X["withholding_missing"].sum()) for X in (X_train, X_2023, X_2024)],
    "withholding true zero": [int(((X["withholding_amt"] == 0) & (X["withholding_missing"] == 0)).sum())
                              for X in (X_train, X_2023, X_2024)],
}))

# Evidence for the reasons: change rate by fifth of each feature, 2020-2022 only (2023 untouched).
evidence = {}
for col in FEATURES:
    present = X_train["withholding_missing"] == 0 if col == "withholding_amt" else slice(None)
    values, labels = X_train.loc[present, col], y_train.loc[present]
    bands = values if values.nunique() <= 2 else pd.qcut(values, 5, labels=False, duplicates="drop")
    evidence[col] = labels.groupby(bands).mean().round(3).tolist()
display(pd.DataFrame({"feature": list(evidence),
                      "change rate, lowest to highest band": [str(v) for v in evidence.values()]}))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# DBTITLE 1,Stage 3: train, flag at capacity, and log two candidates
# ---- Stage 3: train and record two candidates (outcome 3, rules 5-7) ----
import mlflow
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix

mlflow.set_experiment(EXPERIMENT)

TIE_RULE = ("score high to low; equal scores: higher deduction_to_agi first; "
            "still equal: return_id ascending")

def capacity_flags(X, scores):
    """Rule 7: flag 4 of every 100 scored returns, breaking ties at the cut by TIE_RULE.

    Returns the returns in list order (with rank and selected 0/1) and a summary for the check table.
    """
    n = len(X)
    assert n % 100 == 0, "capacity is counted in whole hundreds here"
    capacity = n * 4 // 100
    frame = pd.DataFrame({"return_id": X.index, "change_score": scores,
                          "deduction_to_agi": X["deduction_to_agi"].to_numpy()})
    frame = frame.sort_values(["change_score", "deduction_to_agi", "return_id"],
                              ascending=[False, False, True], kind="mergesort").reset_index(drop=True)
    cutoff = frame["change_score"].iloc[capacity - 1]
    frame["rank"] = np.arange(1, n + 1)
    frame["selected"] = (frame["rank"] <= capacity).astype(int)
    summary = {"batch_size": n, "capacity": capacity, "capacity_cutoff": float(cutoff),
               "n_above_cutoff": int((frame["change_score"] > cutoff).sum()),
               "n_at_cutoff": int((frame["change_score"] == cutoff).sum()),
               "n_flagged": int(frame["selected"].sum())}
    assert summary["n_flagged"] == capacity, "the list must never exceed capacity"
    return frame.drop(columns="deduction_to_agi"), summary

def flag_metrics(y_true, selected):
    tn, fp, fn, tp = confusion_matrix(y_true, selected, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "accuracy": (tp + tn) / len(y_true)}

CANDIDATE_SPECS = {
    "logistic_regression": (Pipeline([("scale", StandardScaler()),
                                      ("model", LogisticRegression(random_state=SEED))]),
                            "StandardScaler + LogisticRegression defaults, random_state=SEED"),
    "decision_tree": (DecisionTreeClassifier(max_depth=5, random_state=SEED),
                      "DecisionTreeClassifier max_depth=5, other defaults, random_state=SEED"),
}

candidates = {}
for run_name, (model, settings) in CANDIDATE_SPECS.items():
    with mlflow.start_run(run_name=run_name) as run:
        model.fit(X_train, y_train)                  # rule 5: 2020-2022 only, scaler included
        scores = model.predict_proba(X_2023)[:, 1]   # probability of change
        scored, summary = capacity_flags(X_2023, scores)
        scored["actual_change"] = y_2023.loc[scored["return_id"]].to_numpy()
        metrics = flag_metrics(scored["actual_change"], scored["selected"])
        mlflow.log_params({
            "model_type": run_name, "settings": settings, "seed": SEED,
            "features": ",".join(FEATURES), "withholding_fill": WITHHOLDING_FILL,
            "train_split": "tax years 2020-2022, closed results", "train_rows": len(X_train),
            "holdout_split": "tax year 2023, closed results", "holdout_rows": len(X_2023),
            "measure": "confusion counts, precision and recall of final flags at capacity (4 per 100)",
            "cutoff_policy": "full capacity", "tie_rule": TIE_RULE,
            "input_versions": f"closed_returns v{CLOSED_VERSION}, new_returns v{NEW_VERSION}",
        })
        mlflow.log_metrics({**metrics, **{k: v for k, v in summary.items()}})
        candidates[run_name] = {"model": model, "run_id": run.info.run_id,
                                "scored_2023": scored, "summary_2023": summary, "metrics": metrics}

comparison = pd.DataFrame({name: {**c["metrics"], **c["summary_2023"]} for name, c in candidates.items()}).T
comparison["beats_baseline_accuracy"] = comparison["accuracy"] > baseline["baseline_accuracy"]
print("Baseline accuracy to beat:", baseline["baseline_accuracy"])
display(comparison.reset_index(names="candidate"))

# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# DBTITLE 1,Export the two runs and compare them from MLflow
# Write outputs/runs.csv from this execution's two runs, then compare the candidates from what the runs recorded.
export_candidate_runs(candidates["logistic_regression"]["run_id"], candidates["decision_tree"]["run_id"])

runs = pd.read_csv(OUTPUTS / "runs.csv")
assert not runs.astype(str).apply(lambda s: s.str.contains(workspace_user, regex=False)).any().any(), \
    "runs.csv must not hold the user name"
assert not runs.astype(str).apply(lambda s: s.str.contains("/Users/", regex=False)).any().any(), \
    "runs.csv must not hold a notebook path"
shown = ["run_name", "run_id", "metrics.tn", "metrics.fp", "metrics.fn", "metrics.tp",
         "metrics.precision", "metrics.recall", "metrics.accuracy"]
recorded = runs[shown].copy()
recorded["baseline_accuracy"] = baseline["baseline_accuracy"]
display(recorded)

# COMMAND ----------

# DBTITLE 1,Comparing the two candidates
# MAGIC %md
# MAGIC Logistic Regression performed better than the baseline at 0.915.  The Decision Tree did not perform better than the baseline at 0.899.  In this training the logistic regression is the stronger model with a higher accuracy than baseline and 25 of 40 flagged which is more than 20 of 40 required.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# DBTITLE 1,Which error costs more, and the chosen list
# MAGIC %md
# MAGIC **Candidate:** Logistic Regression is the candidate model to choose as it had better results than the decision tree with accuracy and flagged results.
# MAGIC
# MAGIC **Which error costs more:** The false positive costs more.  A shorter list doesn't reduce false positives in a meaninful way.  Cutting to 30 saves 6 no-change exams (36 examiner hours) but misses 4 more changes, and cutting to 20 misses 12 more. At 40, 62.5% of exams still find a change, against a 9.5% change rate overall, and Harbor's capacity is 40 either wa
# MAGIC
# MAGIC **Ties:** The group should use deduction_to_agi to break a tie.
# MAGIC
# MAGIC **List length:** List should be 40 as a shorter list doesn't meaninfully improve results.

# COMMAND ----------

# DBTITLE 1,Stage 4: set the list and write the prediction exports
# ---- Stage 4: set the group's list (outcome 4, rule 7) ----
CHOSEN = "logistic_regression"
chosen = candidates[CHOSEN]
CHOSEN_RUN_ID = chosen["run_id"]

# Both candidates' final 2023 flags at full capacity (from Stage 3).
display(comparison[["tp", "fp", "fn", "tn", "precision", "recall", "accuracy"]].reset_index(names="candidate"))

# Evidence for the list length: what a shorter list would change on 2023 (rule 7). Kept list = capacity.
total_changes = int(y_2023.sum())
shorter = []
for name, c in candidates.items():
    s = c["scored_2023"]
    for k in (10, 20, 30, c["summary_2023"]["capacity"]):
        tp = int(s["actual_change"].iloc[:k].sum())
        shorter.append({"candidate": name, "list_size": k, "tp": tp, "fp": k - tp, "fn": total_changes - tp,
                        "precision": round(tp / k, 3), "recall": round(tp / total_changes, 3),
                        "examiner_hours_on_no_change": (k - tp) * 6})
display(pd.DataFrame(shorter))

# outputs/holdout_predictions.csv: every eligible 2023 return, for each candidate, from the evaluated arrays.
holdout_predictions = pd.concat(
    [c["scored_2023"].assign(run_id=c["run_id"]) for c in candidates.values()], ignore_index=True
)[["run_id", "return_id", "change_score", "selected", "actual_change"]]
holdout_predictions.to_csv(OUTPUTS / "holdout_predictions.csv", index=False)

# Score the 2024 returns with the chosen candidate; same capacity rule and tie rule.
scores_2024 = chosen["model"].predict_proba(X_2024)[:, 1]
list_2024, summary_2024 = capacity_flags(X_2024, scores_2024)
list_2024[["return_id", "change_score", "selected"]].to_csv(OUTPUTS / "new_returns_list.csv", index=False)

# Check the files on disk against what the runs recorded.
saved_holdout = pd.read_csv(OUTPUTS / "holdout_predictions.csv")
saved_list = pd.read_csv(OUTPUTS / "new_returns_list.csv")
runs_saved = pd.read_csv(OUTPUTS / "runs.csv").set_index("run_id")
for run_id, rows in saved_holdout.groupby("run_id"):
    sel, act = rows["selected"], rows["actual_change"]
    counts = {"tn": int(((sel == 0) & (act == 0)).sum()), "fp": int(((sel == 1) & (act == 0)).sum()),
              "fn": int(((sel == 0) & (act == 1)).sum()), "tp": int(((sel == 1) & (act == 1)).sum())}
    assert all(counts[k] == int(runs_saved.loc[run_id, f"metrics.{k}"]) for k in counts), f"{run_id} differs from runs.csv"
    assert len(rows) == len(X_2023) and rows["return_id"].is_unique
assert len(saved_list) == len(X_2024) and saved_list["return_id"].is_unique
assert saved_list["selected"].sum() <= summary_2024["capacity"], "2024 list exceeds capacity"

print("Chosen candidate:", CHOSEN, "run ID:", CHOSEN_RUN_ID)
print("2023 list (chosen):", chosen["summary_2023"])
print("2024 list:", summary_2024)
print("holdout_predictions.csv rows:", len(saved_holdout), "| new_returns_list.csv rows:", len(saved_list),
      "flagged:", int(saved_list["selected"].sum()))
display(list_2024.head(summary_2024["capacity"]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# Your work here.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

# DBTITLE 1,Stage 7: check table for SUBMISSION.md
# ---- Check table for SUBMISSION.md, counted from the exported files of this run ----
def md_table(df):
    """Render a small DataFrame as a markdown table to paste into SUBMISSION.md."""
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "| " + " | ".join(["---"] * len(df.columns)) + " |"]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)

baseline_check = pd.DataFrame([{
    "majority class": baseline["majority_class"],
    "learned on (tax years)": "2020-2022", "learned on (eligible rows)": baseline["learned_on_eligible_rows"],
    "measured on (tax years)": "2023", "measured on (eligible rows)": baseline["measured_on_eligible_rows"],
    "baseline accuracy": baseline["baseline_accuracy"],
}])

def list_check(label, run_id, scores, selected):
    capacity = len(scores) * 4 // 100
    cutoff = scores.sort_values(ascending=False).iloc[capacity - 1]
    return {"batch": label, "run_id": run_id, "batch size": len(scores), "capacity": capacity,
            "capacity-score cutoff": f"{cutoff:.6f}", "strictly above": int((scores > cutoff).sum()),
            "equal to cutoff": int((scores == cutoff).sum()), "flagged": int(selected.sum())}

holdout_file = pd.read_csv(OUTPUTS / "holdout_predictions.csv")
list_file = pd.read_csv(OUTPUTS / "new_returns_list.csv")
list_rows = []
for name, c in candidates.items():
    rows = holdout_file[holdout_file["run_id"] == c["run_id"]]
    list_rows.append(list_check(f"2023 holdout, {name}", c["run_id"], rows["change_score"], rows["selected"]))
list_rows.append(list_check(f"2024 new, {CHOSEN}", CHOSEN_RUN_ID, list_file["change_score"], list_file["selected"]))
list_check_table = pd.DataFrame(list_rows)

# The counts from the files must agree with the decision made in Stages 3 and 4.
expected = [c["summary_2023"] for c in candidates.values()] + [summary_2024]
for got, want in zip(list_rows, expected):
    assert (got["batch size"], got["strictly above"], got["equal to cutoff"], got["flagged"]) == \
           (want["batch_size"], want["n_above_cutoff"], want["n_at_cutoff"], want["n_flagged"]), got["batch"]
    assert got["flagged"] <= got["capacity"], "a list exceeds capacity"

display(baseline_check)
display(list_check_table)
print(md_table(baseline_check), "\n")
print(md_table(list_check_table))