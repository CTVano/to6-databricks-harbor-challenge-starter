# Start in Databricks

Fork the Harbor starter, connect your fork, try one ungraded operation, then complete
[the task](CHALLENGE.md). No local installation is needed. Use the workspace link and compute
in the Classroom environment card; ask the trainer about missing access. Never save credentials
in a notebook, repository or prompt.

The notebook and report live at the root of your fork. Paths below start there.

## 1. Create and connect your fork

1. Open the [Harbor starter](https://github.com/GitRollTraining/to6-databricks-harbor-challenge-starter).
   Choose **Fork → Create a new fork**, select your personal account and keep the `main` branch.
   Confirm the **Public** label on your fork. If you already forked this Harbor starter,
   open your fork and choose **Sync fork → Update branch** before starting.
2. In Databricks, open your user menu → **Settings → Linked accounts → Add Git credential**.
   Select GitHub and link your own account, allowing access to your public fork. If you linked
   it for week 3's Challenge, it is already there. Linking alone is not enough to push: if
   Databricks later says "The link to your GitHub account does not have access", follow its link
   to the **Databricks GitHub app installation page**, choose your own account (not an
   organization), choose **Only select repositories**, pick your fork and click **Install**. If
   the app is already installed on your account, the page shows **Configure** instead: add your
   fork under **Only select repositories** and click **Save**.
3. Open **Workspace**, go to your own user folder, then **Create → Git folder**. Paste your
   fork's HTTPS URL, select GitHub and create the folder. Check its branch is `main`. This is the
   Git folder where you will do this Challenge.
4. Open `notebook.py` in that folder and select the compute named in Classroom.
   Use the assigned serverless Python 3.12 environment. Run the runtime check first. If it
   reports a different Python, select the assigned environment or ask the trainer for access.
   Run `%pip install shap==0.49.1`, then `dbutils.library.restartPython()`, then the setup cell.
   Keep the Spark and MLflow packages supplied by that environment. The setup cell names the input tables, your MLflow experiment and your own output schema (only if
   you save tables).

## 2. Try the connection (ungraded)

Add a SQL cell to the notebook, run `SELECT COUNT(*) FROM training.to6_challenge4_inputs.new_returns`,
and confirm it returns 500. This tests compute and read access, not the Challenge. Then save a
small practice file from a Python cell:

```python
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
```

The filename is relative to the root of your fork's Git folder. An
explicit path is needed because serverless compute does not guarantee the notebook's working
directory. Refresh the Workspace folder and open the file. This example only shows how to save
a file; it is not part of the task.

Open the Git dialog by clicking the branch name. Review the changes, enter a commit message,
then **Commit & Push**. Open your fork on GitHub and confirm the file changed under `outputs/` on `main`. If a read, write or push fails, resolve it with the trainer before
starting the task. Do not turn in this practice result.

## 3. Do the task and save your evidence

Use the scaffold's headings for the outcomes in [CHALLENGE.md](CHALLENGE.md). The setup cell
defines `INPUT_SCHEMA`, `CLOSED_TABLE`, `NEW_TABLE` and `EXPERIMENT`. Read the input
descriptions in Catalog Explorer. Do not change the shared input tables.

Record your runs in the experiment the setup cell names; open it from the workspace's
**Experiments** page to see them. The notebook's export helper under heading 3 writes
`outputs/runs.csv` from the two run IDs you pass to it. Call it with this execution's run IDs
after logging the metrics for both candidates. Two warnings may show when you record a run, each with `Encountered unexpected error
during resolving tags`. They are normal: the runs are still saved. Genie Code may help if enabled; review and check its suggestions.

Edit `SUBMISSION.md` in the Databricks file editor, or write it from a notebook Python cell with
`(task_root / "SUBMISSION.md").write_text(your_text, encoding="utf-8")`. Use the practice
file-writing pattern for your exports under `outputs/`.

## 4. Submit the completed task

Commit and push your finished notebook before the evidence run. Save that SHA, run the committed
source as described in [CHALLENGE.md](CHALLENGE.md), then commit and push the report and exports.
In GitHub, open the resulting commit. At the repository root, verify `notebook.py`, `SUBMISSION.md`,
`outputs/runs.csv`, `outputs/holdout_predictions.csv` and `outputs/new_returns_list.csv`. Record
that commit's full SHA. Confirm your fork is **Public** so the assessment service can read it
without an invitation.

In Classroom, use **Add or create → Link** for your fork's base URL
(`https://github.com/YOUR-USERNAME/YOUR-FORK`). Add branch `main` and the final SHA in a private
comment, then **Turn in** by the assignment's deadline.

References: [Git folder operations](https://docs.databricks.com/aws/en/repos/git-operations-with-repos),
[writing workspace files](https://docs.databricks.com/aws/en/files/workspace-interact),
[MLflow experiments](https://docs.databricks.com/aws/en/mlflow/experiments),
[Genie Code](https://docs.databricks.com/aws/en/notebooks/code-assistant).
