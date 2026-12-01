# Save the Codex work that produced your Databricks submission

Use this procedure when your trainer assigns a recorded Codex session. Before work starts,
your trainer will tell you which checkpoints count toward your cohort grade and feedback.
An administrator applies those settings. Follow the browser instructions in START_HERE.md
when assigned the browser-only route. For the recorded route, use the steps below in
place of the standing guide’s local-code commit step.
Your notebook and handoff are authored in Databricks. The Workstation only records the genuine
Codex conversation and pulls unchanged platform exports. Use the public fork created in START_HERE.md. Never commit credentials or unrelated personal conversations.

Use a separate checkout and a new primary Codex session for practice and for the assessed task. The assessment service can discover all advertised checkpoint refs in the destination repository, including older weeks. Before practice, make an isolated copy from your fork and give it a **local-only** Git destination. In a Workstation terminal:

```sh
practice_dir=$(mktemp -d)
git init --bare "$practice_dir/checkpoints.git"
git clone --single-branch --no-tags --branch main YOUR-FORK-URL "$practice_dir/work"
git -C "$practice_dir/work" remote set-url origin "$practice_dir/checkpoints.git"
git -C "$practice_dir/work" push origin HEAD:refs/heads/main
cd "$practice_dir/work"
git remote -v
```

Confirm both addresses point to the local practice destination. The Databricks `practice` command separately writes only the synthetic connection output to your configured GitHub fork. Complete steps 1–5 for practice. Keep its recorder files and Git refs in the local practice destination.

Before assessed work, use a separate checkout of your instructor-approved fork. Inspect `git remote -v` and run `git ls-remote origin 'refs/heads/entire/checkpoints/*' 'refs/entire/checkpoints/*'`. If it lists existing checkpoints, leave them intact and contact the instructor before recording. The instructor can arrange a suitable destination or select a specific verified session in the private pilot. A fresh checkout of the same remote still exposes its older refs. In the assessed checkout repeat setup and start a new primary session. Step 6 applies only to the completed task.

## 1. Install the tested recorder in your Workstation

This course walkthrough uses Entire **0.13.4**. Version 0.8.1 could not read the current Codex
session format in our check. Run these commands in a Workstation terminal (Linux) in your
fork's repository root, where every command on this page runs; they install the official release in the ignored tools directory:

```sh
mkdir -p .tools/entire
case "$(uname -m)" in
  x86_64) ENTIRE_ARCH=amd64 ;;
  aarch64|arm64) ENTIRE_ARCH=arm64 ;;
  *) echo 'Ask the facilitator for the build for this machine'; exit 1 ;;
esac
curl -fL "https://github.com/entireio/cli/releases/download/v0.13.4/entire_linux_${ENTIRE_ARCH}.tar.gz" -o .tools/entire/release.tar.gz
curl -fL https://github.com/entireio/cli/releases/download/v0.13.4/checksums.txt -o .tools/entire/checksums.txt
python3 - "$ENTIRE_ARCH" <<'PY'
import hashlib, pathlib, sys
p = pathlib.Path('.tools/entire')
name = f'entire_linux_{sys.argv[1]}.tar.gz'
expected = next(line.split()[0] for line in (p/'checksums.txt').read_text().splitlines() if line.split()[-1] == name)
assert hashlib.sha256((p/'release.tar.gz').read_bytes()).hexdigest() == expected, 'Download checksum mismatch'
PY
tar -xzf .tools/entire/release.tar.gz -C .tools/entire
export PATH="$PWD/.tools/entire:$PATH"
command -v entire
entire version
```

Continue only if the checksum passed, command -v printed the executable under your repository root at `.tools/entire/entire`, and the version is 0.13.4. A download or version error is
an environment issue; send the facilitator the failing command, without tokens.

## 2. Enable recording before starting Codex

```sh
.tools/entire/entire enable --agent codex --local --checkpoint-backend branch --absolute-git-hook-path --telemetry=false
python3 - <<'PY'
import json, pathlib, subprocess
repo = pathlib.Path(subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], text=True).strip())
p = repo / '.entire' / 'settings.local.json'
settings = json.loads(p.read_text())
settings['redaction'] = {'pii': {'enabled': True, 'email': True, 'phone': True}}
p.write_text(json.dumps(settings, indent=2) + '\n')
PY
.tools/entire/entire status
```

The recorder must be enabled. Do not commit `.entire/settings.local.json`, credentials or local
receipts. Never put tokens, passwords or sign-in codes into Codex. The recorder's automatic
redaction is an additional check, not a reason to include secrets.

The Codex hooks call `entire` by name. Start Codex in this same terminal. If you open another terminal, return to your repository root, run `export PATH="$PWD/.tools/entire:$PATH"` again, then check `command -v entire` and `entire version` before launching Codex.

Start **Codex CLI in your fork's repository root** (`codex`). In the interactive Codex session, open `/hooks`. Review the Entire hooks installed for this fork and approve them there if the client lists them as pending. A fresh setup of this version reported seven hooks requiring approval. Use your ungraded practice session to verify capture before starting the assessed work. If capture fails, contact the facilitator. Use the manual attach steps below only when the original session is available and its prompts and replies can be verified.

Complete the ungraded native round trip
in OPTIONAL_TOOLS.md. For the actual Challenge, start or resume Codex here again. Use a separate session for the assigned task. Keep your work prompts, the replies you see, and your own observations and reasons together. When a choice affects the outcome, explain what you decided and why before relying on it.

## 3. Finish the native submission, then save its conversation

For the assessed task, after `tools/databricks_platform.py submit` reports `verified: true`, note its native commit SHA.
Exit Codex. For practice, the local origin contains the practice base, and the native connection artifact stays on your configured fork. In the same Workstation terminal:

```sh
git pull --ff-only origin main
python3 tools/list_codex_sessions.py
```

The list shows the timestamp and original session ID for this folder. Select the session(s) you
actually used. Do not select someone else's session or invent a transcript. If the list is empty,
stop and report it; a notebook export is not a conversation record.

Create a new empty commit to hold the capture link. It does not change the exported notebook:

```sh
git commit --allow-empty -m "Record Codex work for native Databricks submission"
.tools/entire/entire session attach YOUR-SESSION-ID --agent codex
```

Read the confirmation: it must name your session and this new unpublished commit. Confirm to
attach. For additional sessions used on this submission, run `session attach` with each ID.
This supported command reads original Codex records; it does not reconstruct your conversation.
Do not amend the native submission or force-push.

## 4. Check the captured record and push it

```sh
.tools/entire/entire checkpoint list
# Review the full transcript privately, outside the assessed Codex session.
(umask 077; mkdir -p .platform; .tools/entire/entire checkpoint explain YOUR-CHECKPOINT-ID --full --no-pager > .platform/checkpoint-review.txt)
less .platform/checkpoint-review.txt
```

Use the checkpoint ID printed by attach/list. Check the original prompts and replies, their
order and the native operation context. The checkpoint branch of your public fork is readable
by anyone. Check that it contains only this synthetic course task. If turns are missing or
the record contains credentials, private conversations or unrelated work, stop before pushing
and contact the facilitator privately. Report the failing step without sharing sensitive text.

For practice, confirm again that origin points to the local bare destination. For assessed work, confirm the instructor-approved sharing route before sending any record. After checking both destination and contents, push:

```sh
git push origin main
git push origin entire/checkpoints/v1
```

If a push fails, tell the facilitator which command failed.

## 5. Confirm the remote record

```sh
git fetch origin entire/checkpoints/v1
git rev-parse entire/checkpoints/v1
git rev-parse FETCH_HEAD
git rev-parse HEAD
```

The first two hashes must match: the checkpoint branch reached the selected destination. For practice, verify the local bare destination and leave the record there. For the assessed route, open your public
fork in GitHub and select `entire/checkpoints/v1` to confirm the checkpoint files are there.
The last hash is your capture-link commit, which includes the capture link. Your native
run receipt still names the successful Databricks run.

**For the connection walkthrough, stop here. Do not turn in the practice result.** Return to
CHALLENGE.md and start the actual task. Repeat these finish steps after completing it.

## 6. Turn in the completed Challenge only

Check [the task’s submission checklist](CHALLENGE.md#what-to-submit-and-how-it-is-checked)
for the notebook, report and output evidence; this page adds the conversation-saving steps
only when the trainer requires them.

In Classroom, attach your fork's **base URL** with **Add or create → Link**, add branch `main` and the final
commit SHA in a private comment, and select **Turn in**. Keep your fork public so the assessment service can read the repository and checkpoint branch without an invitation.
Ownership and Trait evidence comes from your Codex work, not from Genie logs.
