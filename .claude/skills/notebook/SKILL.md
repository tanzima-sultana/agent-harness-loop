---
name: notebook
description: Add or update a section in docs/notebook.md about one part of the project (a node, the loop, state, LLM client, config, etc.). Use when the user asks to add or update a notebook section, e.g. "add a section in notebook about the router", "update notebook about state", "/notebook loop".
---

# Notebook

docs/notebook.md is a running record of how each part of the project was built and changed.
It is raw material for the README later. It is not the README.

## When to run
Only when the user asks to add or update a section about a specific part.
Never update the notebook on your own.

## One section per part
Each part of the project has exactly one section, headed `## <Part name>`. Parts include:
- Nodes: Router, Tool, Grader, Retry, Producer, Verifier, Fallback
- State
- Loop
- LLM Client
- Config
- Entry Point (main.py)
- Harness (logging, limits)
- Any other part the user names

## Add or update: same behavior
- Section does not exist yet → add it at the end of the file with Entry 1.
- Section already exists → append the next entry inside it.
The user does not need to say "add" vs "update" correctly; check the file and do the right one.

## Entry 1 (new section)

```markdown
## <Part name>

### Entry 1: <YYYY-MM-DD>

**What it does**
One or two plain lines.

**Files**
- paths

**Design decisions (and why)**
- Decision: reason. Alternatives considered: ...

**Inputs / outputs**
- What it reads, what it returns or writes

**Config used**
- config keys it reads (or "none")

**Problems hit and fixes**
- What broke → what fixed it

**Results / observations**
- Test results, latency, tokens, example runs

**Open questions / later ideas**
- ...
```

## Entry N (existing section)
- Add `### Entry N: <YYYY-MM-DD>` at the end of that part's section (before the next `## ` heading).
- Start with one line: what changed and why.
- Fill in only the fields that changed; skip the rest.
- Never edit or delete earlier entries.

## Rules
1. Facts only. Use what was discussed, decided, built or run in this session.
   Never invent numbers or results. Write "none yet" for an empty field.
2. Short bullets, not paragraphs.
3. Only edit docs/notebook.md. Never touch README.md.
4. After writing, tell the user in one line which section and entry was added.
