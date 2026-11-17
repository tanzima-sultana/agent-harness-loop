---
name: git-commit
description: Sets up git if needed, writes a commit message, commits, and pushes to the remote. Use whenever the user asks to commit (e.g. "commit", "git commit", "commit this", "commit and push", "commit to github").
---

# Git commit

Use this whenever the user asks to commit changes in this repo. Do all of the
following, in order, without stopping to ask permission for each step — the
request to commit is itself the approval for this whole sequence, including
the setup and the push at the end.

## Rule: stop on any failure

If any command in any step fails (setup, staging, commit, push, or anything
else), stop immediately. Do not run the remaining steps, do not retry with
workarounds (`--no-verify`, `--force`, etc.), and do not try to fix it on
your own. Report to the user:
- which step failed
- the exact command that was run
- the exact error output

Then wait for the user to decide how to proceed.

## 0. Set up git if needed

Check whether this folder is a git repo:

```bash
git rev-parse --is-inside-work-tree
```

If it is not a git repo, run the setup:

```bash
git init
```

If `README.md` does not exist, create it with:

```bash
echo "# agent-harness-loop" >> README.md
```

If `README.md` already exists, leave it unchanged. Then:

```bash
git add README.md
git commit -m "first commit"
git branch -M main
git remote add origin https://github.com/tanzima-sultana/agent-harness-loop.git
git push -u origin main
```

If it is already a git repo but `git remote -v` shows no `origin`, run only
the `git remote add origin ...` line above.

If any setup command fails, follow the stop-on-failure rule.

After setup, continue with step 1 for the remaining changes.

## 1. Inspect the changes

Run in parallel:
- `git status` — see untracked files (never `-uall`)
- `git diff` — see unstaged changes
- `git diff --cached` — see anything already staged
- `git log --oneline -5` — match this repo's commit message style

## 2. Stage files deliberately

Stage specific files/paths by name — never `git add -A` or `git add .`.
Before staging, check `git status` output for anything that shouldn't be
committed:
- Gitignored files (local config, API keys, local paths) must stay untracked.
  If one shows as untracked-but-would-be-added, do not add it, and flag it
  to the user.
- Generated files (`__pycache__/`, `.pyc`, logs, caches) — do not stage them.
- Any other file that looks like it might hold secrets or credentials —
  open it and check before staging.

## 3. Write the commit message

Draft a concise commit message (1-2 sentences) from the actual staged diff,
focused on *why* the change was made, not a restatement of the diff.

Pass the message via a heredoc so formatting is preserved:

```bash
git commit -m "$(cat <<'EOF'
<summary line>

<optional body>

EOF
)"
```

If a pre-commit hook rejects the commit, follow the stop-on-failure rule.

Avoid co-author by claude message.

## 4. Push

After a successful commit, push to the tracking remote:

```bash
git push
```

If the current branch has no upstream yet, set one against `origin`:

```bash
git push -u origin <branch>
```

If `git push` fails, follow the stop-on-failure rule. Never force-push.

## 5. Confirm

Report the resulting commit hash and confirm it was pushed, in one or two
sentences.
