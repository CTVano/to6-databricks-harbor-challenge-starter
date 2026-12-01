# Optional: use your existing Codex workflow

The default is [Databricks in your browser](START_HERE.md). Your trainer will tell you when to use this alternative. Both routes use the same task, fork and submission files. No changes to this folder's files are needed.
Your notebook implementation and outputs still originate in Databricks. This route does require
tooling in your course Workstation (Python 3.11+, Git, uv, Codex and Databricks CLI).
Clone your public Harbor fork there and run the commands from its repository root.
Use the workspace base URL from the Classroom environment card. Replace
`YOUR-WORKSPACE-HOST` below with that host (no account IDs or query string).

Before work begins, your trainer tells you which route to use and which checkpoints count
toward your cohort grade and feedback. An administrator applies the cohort settings.
If you are assigned recorded work, follow [SESSION_RECORD.md](SESSION_RECORD.md) before
you start Codex. Preserve your own work prompts and the replies you see. The browser-only
route supplies the notebook, report and exports. Changing tools does not change your
cohort’s assessment settings.

## What the conversation shows

Ownership concerns how you direct and check this task's work. Trait checkpoints concern
broader working behaviours visible in that same conversation. Keep your actual observations
and reasons: what you checked, which result you compared it with, and why you chose the next
step. An agent's claim alone does not establish that you checked it. These explanations clarify
the existing assessment; they do not add another deliverable or change its criteria.

Here, **native** means authored and run in Databricks; **MCP** is the connection the tools use
to reach the platforms; a **receipt** is the tool's record of an operation; and **connection
smoke** or **round trip** means the ungraded practice that runs, submits and checks a result.
The **handoff** is SUBMISSION.md. See [the task's submission checklist](CHALLENGE.md#what-to-submit-and-how-it-is-checked)
for the required files.

## One-time connection setup

The following installs platform tooling, not a solution. Run from the root of your fork:

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

The exercise wrapper uses the Databricks SDK to submit a serverless notebook task in environment version 3 (Python 3.12), with SHAP 0.49.1. Tooling and local receipts are ignored by Git. Run the local checks with:

```sh
.venv/bin/python -m unittest discover -s tests -v
```

Sign in to the course Databricks workspace with the named profile (the CLI opens the browser):

```sh
databricks auth login --host 'YOUR-WORKSPACE-BASE-URL' --profile TO6
```

Use your own learner account, not an operator account. Do not set token or host environment
variables to override this profile. Set your own fork's base URL in the following command:

```sh
.venv/bin/python tools/databricks_platform.py init --repository https://github.com/YOUR-USERNAME/YOUR-FORK
```

If you already signed in to this course workspace under another profile, add `--profile YOUR-EXISTING-PROFILE`
to `init`. Use that existing authenticated profile; copying its host into a new profile does not
copy its OAuth login. Never copy tokens. Later commands automatically reuse the saved profile.

`init` reads your authenticated Databricks username and writes `.platform/config.json`. Read the
printed configuration before proceeding:

| Setting | Assigned value |
|---|---|
| Profile | `TO6` by default, or the existing signed-in profile you selected |
| Notebook | `/Users/<your Databricks username>/to6-challenge4/notebook` |
| Input schema | `training.to6_challenge4_inputs` |
| Input tables | `closed_returns` and `new_returns` in that schema |
| MLflow experiment | `/Users/<your Databricks username>/week-04-challenge`, as the notebook's setup cell names it |
| Output schema | `training.to6_c4_` followed by the first 12 hex characters of SHA-256 of your exact Databricks username; `init` calculates it |
| Submission | Your fork's URL, branch `main`, repository root |

The administrator must already have created your output schema and granted input read access.
Do not change the derived schema/path to another learner's values. Unity Catalog grants and
workspace permissions enforce isolation; this tool is **not** a SQL or Python sandbox. Both SQL
and notebook code run with your actual Databricks permissions. Use fully qualified table names.

### Authorize your own GitHub connection

The managed GitHub MCP service is named `system.ai.github`. Its endpoint in this workspace is:

`https://YOUR-WORKSPACE-HOST/ai-gateway/mcp-services/system.ai.github`

1. Open [Authorize GitHub for Databricks](https://YOUR-WORKSPACE-HOST/mcp-service-login?name=system.ai.github)
   while signed in to your training Databricks account.
2. Complete the GitHub authorization using **your own GitHub account**, the owner of the
   fork you created in START_HERE.md. Permit the connection to access your public fork.
3. Return to the Workstation. Never paste authorization tokens into a prompt. This connection
   belongs to you; an operator's connected account cannot submit your work. Run:

```sh
.venv/bin/python tools/databricks_platform.py check
```

The check verifies the connected GitHub user owns your fork, then reads your Databricks identity, both input table descriptions/columns, your output schema and
this folder's README on your fork's `main`. It does not write to external platforms. A successful check proves
these reads only. The walkthrough below tests compute/write/export; MLflow logging and
session-record transfer have their own checks.

## Ungraded native round trip

When the trainer assigns this route, first complete [SESSION_RECORD.md](SESSION_RECORD.md), steps 1–2.
Use its Databricks-specific finish steps after every submission. Remote GitHub commits do not
trigger your Workstation's Git hooks. When capture is required by the trainer, keep the genuine Codex conversation, including tool context;
screenshots and reconstructed chat are not substitutes.

Start Codex in this repository. Give it the following platform operating contract:

> Use `.venv/bin/python tools/databricks_platform.py execute` with JSON on stdin containing inline `code`.
> Author and update the notebook through that native operation, never a local solution file or
> `file_path`. Run only on Databricks. Read `.platform/config.json` for my exact paths/schema.
> Use `sql` for independent readback, `source` to freeze completed native source and `submit` for native exports. Ask before writes whose
> target I have not authorized. Never edit a downloaded/exported notebook locally.

For the connection smoke only, send this inline Python through `execute`, replacing
`YOUR_OUTPUT_SCHEMA` with the exact configuration value. No local `.py` file is created:

```python
import json
schema = "YOUR_OUTPUT_SCHEMA"
practice = schema + ".connection_smoke"
spark.createDataFrame([(1, "connected")], ["check_id", "message"]).write.mode("overwrite").saveAsTable(practice)
rows = [r.asDict() for r in spark.table(practice).collect()]
assert rows == [{"check_id": 1, "message": "connected"}]
dbutils.notebook.exit(json.dumps({"files": {
    "outputs/connection-smoke.json": json.dumps(rows)
}}))
```

For practice and development, pass `{"code":"...inline notebook source..."}` on stdin. Codex can
serialize that JSON and pass it directly without writing a solution file. Open the returned
run URL and your native notebook in the Databricks browser. Confirm the run succeeded.

Independently read the saved practice table with `sql`, passing JSON on stdin:

```json
{"query":"SELECT * FROM YOUR_OUTPUT_SCHEMA.connection_smoke"}
```

Replace `YOUR_OUTPUT_SCHEMA` first. Also open the two supplied inputs and their column
descriptions in Catalog Explorer, and open your MLflow experiment from the **Experiments** page.
The administrator owns missing permissions or metadata.

Now run:

```sh
.venv/bin/python tools/databricks_platform.py practice
.venv/bin/python tools/databricks_platform.py read outputs/connection-smoke.json
```

`practice` commits only the small synthetic connection check and reads it back at that commit.
Your starter notebook and report remain available in the fork. Open that commit in GitHub. A `verified: false` receipt means a commit
may already exist but its readback failed: inspect it before retrying. When capture is required by the trainer, complete SESSION_RECORD.md steps 3–5 and confirm the remote checkpoint too. Only then begin
the actual task.

## Work and submission contract

Use the same native notebook for your own implementation. Log your MLflow runs from that native
notebook and read them back there to write `outputs/runs.csv`. The wrapper retains run IDs
in ignored local receipts; include the required evidence in the native handoff/output files so
reviewers receive it. A successful run must end with `dbutils.notebook.exit` containing JSON of
the actual report and three exports written by your implementation. For example, if `TASK_ROOT` is your native output directory, place this at the end of your notebook:

```python
import json
names = ["SUBMISSION.md", "outputs/runs.csv", "outputs/holdout_predictions.csv", "outputs/new_returns_list.csv"]
files = {name: (TASK_ROOT / name).read_text(encoding="utf-8") for name in names}
dbutils.notebook.exit(json.dumps({"files": files}))
```

The wrapper permits only `SUBMISSION.md` and paths under `outputs/`. It adds `notebook.py` from the
native SOURCE export and `outputs/native-run.json` with the execution reference. Do not supply
a notebook file or reserved run receipt yourself. Large/truncated notebook output is rejected;
keep these synthetic exports small. Failed latest execution, changed native source, unsuccessful
run status or mismatched GitHub readback cannot produce a verified submission receipt.

`sql` accepts a query and returns the actual managed SQL result. If it returns a pending
`statement_id`, call `.venv/bin/python tools/databricks_platform.py sql --statement-id ID` to read its
status; repeat while pending, without resubmitting the original query. It is not an access-control
filter. Use it for inspecting your inputs and saved outputs; never modify the shared inputs.
The approved output boundary is your derived schema, enforced by platform grants.

For the final evidence run:

1. Have the native notebook read its source reference with `dbutils.widgets.text("source_sha", "")` and `dbutils.widgets.get("source_sha")`. Use the supplied value in the report.
2. Send the completed inline notebook as `{"code":"…"}` to `.venv/bin/python tools/databricks_platform.py source`. This writes the native SOURCE export to your fork. Take the full 40-character commit from its verified receipt.
3. Send the identical inline source and that commit as `{"code":"…","source_sha":"…"}` to `.venv/bin/python tools/databricks_platform.py execute`. The command checks the bytes at that commit and supplies the value as a native job parameter. Open the returned run URL and inspect the two MLflow records.
4. Run `.venv/bin/python tools/databricks_platform.py submit`. Check its verified final commit and the five task files. The tool also includes the native run receipt.

For terminal checks, use counts, selected columns or a few rows (`LIMIT`). If a result is over
8,000 bytes, the wrapper prints its size and digest. Inspect the complete result privately in
Databricks or at the submitted GitHub commit.

The task defines the actual deliverables and quality requirements. Record your final run references,
source/output identifiers and limitations in the native handoff. After `submit`, identify its
commit in the Classroom submission alongside your fork's **base** URL. Do not edit the
handoff locally merely to add its own commit hash (a file cannot name its containing future hash).
When the trainer assigns this route, follow SESSION_RECORD.md to preserve your genuine Codex session. This starter does
not promise that automated grading is ready.

The practice table and `outputs/connection-smoke.json` may remain as ungraded connection evidence.
Submission updates the files named by the successful native run; it does not erase older exports.
List the files belonging to your final task delivery in SUBMISSION.md so a reviewer can
distinguish them from practice runs and older exports.
