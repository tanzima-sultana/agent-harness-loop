# Agent Harness Loop

An agent loop that answers questions from retrieved document chunks, checks the chunks and the answer with LLM judges, retries or falls back when a check fails, and reuses verified answers from a cache.

## Overview

This project wraps RAG's retrieval in an agent loop:

- A grader judges the retrieved chunks. If they fail, the search query is rewritten and retrieval runs again.
- A verifier judges the answer against the chunks it was written from. If it fails, the answer prompt is revised and the answer is generated again.
- When either retry limit is reached, the agent returns a fixed fallback message instead of an unverified answer.
- Verified answers are stored in a semantic cache. A later question close enough to a cached one gets the cached answer with no retrieval, generation or evaluation.

Both judges are label-free: they do not use the ground-truth answer.

Retrieval comes from RAG-Eval, a separate RAG project, through its `retrieve` tool on an MCP server. Two test sets have been run: the Jeep Gladiator 2023 owner's manual (25 questions) and finance 10-K (26 questions over company 10-K filings, the current config). The finance 10-K questions and ground-truth answers were generated synthetically with RAGAS.

## Architecture

```mermaid
flowchart TD
    Q[Question] --> QR[Question rewrite: only with earlier turns]
    QR --> C[Cache lookup]
    C -- hit --> CA[Cached answer]
    C -- miss --> T[Tool: MCP retrieve]
    T --> G[Grader]
    G -- fail, retries left --> GFR[Grade failure retry: rewrite query]
    GFR --> T
    G -- fail, no retries left --> F[Fallback message]
    G -- pass --> P[Producer: context, prompt, answer]
    P --> V[Verifier]
    V -- fail, retries left --> VFR[Verify failure retry: revise system prompt]
    VFR --> P
    V -- fail, no retries left --> F
    V -- pass --> A[Verified answer]
    A --> CS[Cache store]
```

- Every question goes to retrieval; there is no router. A router was tried and removed (see Example runs).
- The cache lookup and store run only when `cache.enabled` is true. Only verified answers are stored.
- Loop 1: tool → grader → grade_failure_retry → tool, up to `loop.max_grade_failure_retries` (2).
- Loop 2: producer → verifier → verify_failure_retry → producer, up to `loop.max_verify_failure_retries` (1).
- `src/loop.py` runs the nodes in order and is the only place that writes to state. Nodes read state and return their output and LLM usage.
- `AgentState` holds the latest output of each node, the loop counters, the final output, the stop reason and a history of every node run.
- Stop reasons: `verified`, `cache_hit`, `max_grade_failure_retries`, `max_verify_failure_retries`.

## Nodes

Each node has its own folder in `src/nodes/<node>/` with four files: `<node>.py` (the node function), `llm_prompt.py` (prompt), `llm_response.py` (LLM response and JSON schema) and `output.py` (output dataclass). The cache makes no chat LLM call, so its folder has only `cache.py` and `output.py`.

| Node | Input | Output | What it does |
|---|---|---|---|
| question_rewrite | question, last `chat_memory.max_turns` turns | standalone question, reason | Turns a follow-up into a standalone question. Runs only when there are earlier turns. |
| cache | standalone question | hit/miss, similarity, closest cached question, cached answer | Embeds the question and finds the most similar cached question by cosine similarity. A hit needs `cache.similarity_threshold`; entries past `cache.ttl_days` or from another embedding model are skipped. After a verified answer, stores the question, its embedding and the answer. |
| tool | question id, search query | retrieved chunks | Calls the RAG `retrieve` tool over MCP. No LLM call. |
| grader | question, chunks | relevance score, pass/fail, reason | Scores whether the chunks contain what the question needs. Pass/fail is decided in code with `grader.pass_threshold`. |
| grade_failure_retry | question, every query tried, grader reason | new search query | Rewrites the search query without repeating an earlier one. |
| producer | question, graded chunks | context, prompt, answer | Builds the context and prompt and answers only from the chunks, with source and pages. |
| verifier | question, context, answer | groundedness and relevance scores, pass/fail, reason | Scores the answer against the context. Both scores must reach their thresholds. A "not found" answer fails if the value is in the chunks. |
| verify_failure_retry | last system prompt, question, last answer, verifier reason | revised system prompt | Revises the producer's instructions. The user prompt (question and passages) stays the same. |
| fallback | stop reason | fixed message | Returns `fallback.message`. No LLM call. |

## Models

Each node's model is a LiteLLM string in `config/config.yaml`. The verifier uses a different model from the producer, so no model checks its own answer.

| Node | Model | Temperature |
|---|---|---|
| question_rewrite | ollama_chat/llama3.1:8b (local) | 0 |
| cache | openai/text-embedding-3-small (embedding) | not used |
| grader | anthropic/claude-haiku-5-5 | not sent |
| grade_failure_retry | openai/gpt-4.1-mini | 0 |
| producer | gemini/gemini-3.5-flash-lite (same answer model as the RAG) | not sent |
| verifier | openai/gpt-4.1-mini | 0 |
| verify_failure_retry | anthropic/claude-haiku-5-5 | not sent |

The tool and fallback make no LLM call. Temperature is left out for models that do not accept it.

## Example runs

The RAG's scores are labeled (compared with the ground truth). The agent's scores are label-free (its own verifier). They come from different judges, so they are not the same measurement.

### Jeep Gladiator 2023 owner's manual: all 25 test questions

Index: RAG-Eval build `f037c4c3c573`, setup `7e6457d773a0`, the same index the RAG's answers came from.

| Run | Results file | Stop reasons | Cost | Time |
|---|---|---|---|---|
| Run 1: full loop, cache empty | `results/agent_run_20261214_170631.json` | 25 `verified` | $0.1604 | 471.5 s |
| Run 2: same questions, cache on | `results/agent_run_20261214_171427.json` | 25 `cache_hit` (similarity 0.9998 to 1.0) | $0.0000278 | 9.2 s |
| RAG (for reference) | `test_files/jeep_test_answer_evals.json` | 25 answered | $0.0622 | 29.7 s |

Run 1 compared with the RAG, question by question (agent groundedness against RAG faithfulness, agent relevance against RAG relevance):

| | Questions |
|---|---|
| Agent improved | 1 (eval_qna_84) |
| Agent worse | 0 |
| Same (1.0 on both sides) | 24 |

- Two questions needed one query rewrite before the grader passed (eval_qna_77, eval_qna_54). None needed a prompt revision.
- Run 2 answered every question from the cache: about 50x faster than run 1 and almost no cost.

#### eval_qna_84: the agent answered the whole question where the RAG answered part of it

Question: *How do I activate Flash-To-Pass with the multifunction lever, what happens when I let go of the lever, and how is it different from the normal High/Low beam switch and the Automatic High Beam Headlamp Control, especially when the headlight switch is on AUTO?*

| | RAG | Agent |
|---|---|---|
| Activate / release | Pull and hold the lever; it deactivates on release. | Pull and hold the lever toward you; it deactivates on release. |
| vs. High/Low beam switch | "The context does not contain enough information to compare…" | High/Low is a toggle: push the lever toward the instrument panel for high beams, pull or push again for low beams. Flash-To-Pass is a temporary signal to another vehicle. |
| vs. Automatic High Beam | not answered | Uses a camera to switch high and low beams automatically once set up in Uconnect, with the switch on AUTO and the lever in high beam; Flash-To-Pass is manual and on demand. |
| Scores | correctness 0.33, faithfulness 0.5, relevance 0.5 | grader 0.93; verifier groundedness 1.0, relevance 1.0 |
| Cost, time | $0.0022, 0.92 s | $0.0054, 17.71 s |

#### Why there is no router

An earlier run of the same 25 questions (`results/agent_run_20261214_162843.json`) had a router (`ollama_chat/llama3.1:8b`) that chose between retrieval and an out-of-scope message. It sent 7 of the 25 manual questions to out-of-scope, calling them "general knowledge", so the agent gave no answer where the RAG scored 1.0. The router's prompt did not say what the documents cover. The router was removed: every question now goes to retrieval, and all 7 were answered in run 1.

### Finance 10-K: all 26 test questions

Index: RAG-Eval build `21359dfb8c34`, setup `01b00d1f8ca0`, the same index the RAG's answers came from. The questions and ground-truth answers were generated synthetically with RAGAS.

| Run | Results file | Stop reasons | Cost | Time |
|---|---|---|---|---|
| Run 1: full loop, cache empty | `results/agent_run_20261215_193444.json` | 15 `verified`, 10 `max_grade_failure_retries`, 1 `max_verify_failure_retries` | $0.0649 | 1164.4 s |
| Run 2: same questions, cache on | `results/agent_run_20261215_195544.json` | 15 `cache_hit` (similarity 0.9999 to 1.0), 11 `max_grade_failure_retries` | $0.0227 | 719.4 s |
| RAG (for reference) | `test_files/finance_10k_test_answer_evals.json` | 26 answered | $0.0211 | 40.9 s |

Run 1 compared with the RAG, question by question (agent groundedness against RAG faithfulness, agent relevance against RAG relevance; a fallback message counts as no answer):

| | Questions |
|---|---|
| Agent improved | 3 (eval_qna_71, eval_qna_69, eval_qna_90) |
| Agent worse | 2 (eval_qna_53, eval_qna_91) |
| Mixed | 1 (eval_qna_17: the RAG answered with faithfulness 0.0 and relevance 0.8; the agent returned the fallback message) |
| Same (1.0 on both sides) | 12 |
| Same (neither answered) | 8 (eval_qna_35, eval_qna_75, eval_qna_94, eval_qna_99, eval_qna_77, eval_qna_64, eval_qna_28, eval_qna_81) |

- In the 8 questions neither side answered, the RAG said "I do not know" and the agent stopped at `max_grade_failure_retries` with the fallback message.
- In eval_qna_69 and eval_qna_90 the RAG said "I do not know" and the agent gave a verified answer.
- Run 2: only verified answers are stored in the cache, so the 15 verified questions were cache hits and the other 11 ran the full loop again.

#### eval_qna_69: the agent answered where the RAG did not

Question: *December 22, 2017 Tax Cuts and Jobs Act enactment: statutory rate cut from 35% to 21%, SAB 118 provisional amounts and one-year measurement period, and how the $23 million reduction to fiscal 2018 provisional tax expense recorded in fiscal 2019 shows up in the Tax Act line and the 22.4% fiscal 2019 effective income tax rate*

| | RAG | Agent |
|---|---|---|
| Answer | "I do not know" | The $23 million reduction is shown as $(23) under the Tax Act line for fiscal 2019, contributing to the 22.4% fiscal 2019 effective income tax rate (BESTBUY_2020_10K.pdf page 63, BESTBUY_2018_10K.pdf page 85). |
| Scores | correctness 0.0, faithfulness 0.0, relevance 0.0 | grader 0.7; verifier groundedness 1.0, relevance 1.0 |
| Cost, time | $0.0009, 1.63 s | $0.0029, 23.96 s |

Agent steps:

- The grader passed the first retrieval (0.7): the fiscal 2020 10-K table shows (23) on the Tax Act line and the 22.4% fiscal 2019 rate.
- The producer answered with the sources and pages; the verifier passed it (1.0, 1.0).

#### eval_qna_53: the RAG answered where the agent did not

Question: *Adobe business combinations purchase price allocation: how does Adobe estimate fair value of deferred revenue and equity awards in purchase accounting, and how was the Marketo $4.73 billion purchase price split between goodwill, identifiable intangibles, and net liabilities, compared with Fotolia and Neolane allocations?*

| | RAG | Agent |
|---|---|---|
| Answer | Does not know the fair value method. Marketo: $3,459 million goodwill, $1,468 million identifiable intangibles, $(194) million net liabilities. Fotolia: $807.5 million, of which $745.1 million goodwill, $204.4 million intangibles, $142.0 million net liabilities. Neolane: not in the context. | Fallback message |
| Scores | correctness 0.95, faithfulness 0.9, relevance 0.9 | grader 0.4, 0.4, 0.4; verifier did not run |
| Cost, time | $0.0013, 2.44 s | $0.0020, 65.41 s |

Agent steps:

| Step | Search query | Grader score | Result |
|---|---|---|---|
| 0 | the question | 0.4 | Failed: Marketo and Fotolia splits found; the fair value method is missing and the Neolane figures are cut off. |
| 1 | "Adobe purchase price allocation deferred revenue fair value equity awards Marketo goodwill identifiable intangibles net liabilities Neolane allocation details Fotolia allocation details" | 0.4 | Failed: same gaps. |
| 2 | "Adobe purchase price allocation methodology deferred revenue fair value equity awards Marketo Fotolia Neolane goodwill identifiable intangibles net liabilities" | 0.4 | Failed: same gaps. Retries ran out and the agent returned the fallback message. |

#### eval_qna_17: the verifier rejected two answers

Question: *Amazon cash, cash equivalents and marketable securities balance December 31, 2018*

| | RAG | Agent |
|---|---|---|
| Answer | The total is not stated as a single sum; lists the components (cash $10,406 million, money market funds $12,515 million, and other securities). | Fallback message |
| Scores | correctness 0.6, faithfulness 0.0, relevance 0.8 | grader 0.4, 0.4, 0.7; verifier 0.0/0.0, then 0.5/0.5 |
| Cost, time | $0.0011, 1.34 s | $0.0053, 73.41 s |

Agent steps:

| Step | What ran | Score | Result |
|---|---|---|---|
| 0 | grader, the question | 0.4 | Failed: the fair value table is cut off before the totals. |
| 1 | grader, "Amazon 2018 10-K cash cash equivalents marketable securities total balance December 31, 2018" | 0.4 | Failed: still cut off. |
| 2 | grader, "Amazon 2018 10-K financial statements cash cash equivalents marketable securities total December 31, 2018" | 0.7 | Passed. |
| 3 | producer and verifier | 0.0 / 0.0 | The answer "The information is missing." failed: the values are in the passages. |
| 4 | verify_failure_retry, producer and verifier | 0.5 / 0.5 | The answer "cash and cash equivalents was $31,750 million" failed: marketable securities are not included. Retries ran out and the agent returned the fallback message. |

To see both results side by side, run `python compare.py --config config/compare_config.yaml`.

## Project structure

```
agent-harness-loop/
├── main.py                       # runs eval questions through the loop, writes a results file
├── compare.py                    # prints the RAG and agent results for the same questions
├── config/
│   ├── config.yaml               # loop limits, models, thresholds, tool, questions, results
│   └── compare_config.yaml       # paths for compare.py
├── src/
│   ├── loop.py                   # runs the nodes in order; only place that writes to state
│   ├── state.py                  # AgentState, LoopStatus, HistoryEntry
│   ├── rag_stage.py              # RAG data blocks (query, retrieve, context, prompt, answer, evals)
│   ├── llm_client.py             # one LLM or embedding call through LiteLLM, with tokens, cost and latency
│   ├── mcp_client.py             # calls a tool on an MCP server over stdio
│   ├── trial_loop.py             # earlier loop, kept for reference
│   ├── common/
│   │   ├── config_args.py        # loads config.yaml into typed dataclasses
│   │   ├── constants.py          # node names, stop reasons
│   │   └── format_chunks.py      # chunk format shared by the grader and the producer
│   └── nodes/                    # one folder per node
│       ├── question_rewrite/
│       ├── cache/
│       ├── tool/
│       ├── grader/
│       ├── grade_failure_retry/
│       ├── producer/
│       ├── verifier/
│       ├── verify_failure_retry/
│       └── fallback/
├── test_files/                   # Jeep and finance 10-K test questions and the RAG's answer evals
├── results/                      # one JSON file per agent run
├── cache/                        # semantic cache file (gitignored, created on the first stored answer)
├── tests/                        # one test file per module
├── .claude/                      # Claude Code hook that asks before paid API calls
├── pytest.ini
└── requirements.txt
```

## Setup

Requirements:

- Python 3.10
- Ollama running locally with `llama3.1:8b` (question_rewrite; it runs only when there are earlier turns, so `main.py` runs do not call it)
- The RAG-Eval MCP server script (provides the `retrieve` tool)
- API keys for Anthropic, OpenAI (also used for the cache embeddings) and Gemini

Install the dependencies:

```bash
pip install -r requirements.txt
```

Dependencies: PyYAML, litellm, mcp, python-dotenv, pytest.

Create `.env` in the repo root:

```
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...
GEMINI_API_KEY=...
MCP_SERVER_SCRIPT_PATH=/path/to/rag/mcp/server/script.sh
```

Set `PYTHONPATH` to the repo root:

```bash
export PYTHONPATH="$(pwd)"
```

## Configuration

`config/config.yaml` holds the settings. Secrets go in `.env`.

| Section | Keys |
|---|---|
| `loop` | `max_grade_failure_retries` (2), `max_verify_failure_retries` (1), `request_time_limit_seconds` |
| `llm` | `timeout_seconds`, `num_retries` (connection retries, not loop retries) |
| `providers` | `ollama_chat.api_base`, `ollama_chat.num_ctx` (32768) |
| `models` | `model` and optional `temperature` per node |
| `chat_memory` | `max_turns` (3) |
| `cache` | `enabled` (true), `similarity_threshold` (0.95), `ttl_days` (30), `file_path` (one cache file per test set, e.g. `cache/semantic_cache.json`), `embedding_model` |
| `tool` | `mcp_server_command`, `mcp_server_script_env_var`, `mcp_tool_name` |
| `grader` | `pass_threshold` (0.7) |
| `verifier` | `groundedness_threshold` (0.7), `relevance_threshold` (0.7) |
| `fallback` | `message` |
| `eval_questions` | `questions_file_path` (a test set in `test_files/`, e.g. `jeep_test_questions.json`), `number_of_questions`, `random_seed` (42) |
| `results` | `directory` |
| `logging` | `level`, `directory` |

To switch test sets, change `eval_questions.questions_file_path`, `eval_questions.number_of_questions` and `cache.file_path`. The other test set's values are kept as comments in `config/config.yaml`.

`config/compare_config.yaml` has `results_file_path` (the agent run) and `answer_evals_file_path` (the RAG's answers and evals).

## Usage

Run the agent on the eval questions:

```bash
python main.py --config config/config.yaml
```

- `main.py` picks `eval_questions.number_of_questions` questions with `random_seed` and runs each through the loop.
- It prints each node's output and history.
- It writes `results/agent_run_<YYYYMMDD_HHMMSS>.json` with, per question: output, stop reason, cache hit, cache similarity and closest cached question, retry counts, every search query, grader run, answer and verifier run, total seconds, tokens and cost. The run metadata holds the model per node, the seed and the RAG build and setup hashes.

This run makes paid API calls.

With `cache.enabled` true, a second run of the same questions reads the answers from the cache. The usual practice is to keep the cache off for eval runs, so each run measures the full loop. Delete the file at `cache.file_path` to start with an empty cache.

Compare an agent run with the RAG's results:

```bash
python compare.py --config config/compare_config.yaml
```

`compare.py` makes no API calls. It prints the question, the ground truth, the RAG block and the agent block for each question.

## Testing

```bash
pytest tests/ -m "not live"
```

- Tests marked `live` call a real model or the MCP server, and some cost money. `-m "not live"` skips them.
- In the other tests, the LLM and MCP calls are mocked.
- `.claude/hooks/paid_api_guard.py` is a Claude Code hook. It asks for permission before a command that may make paid API calls: `main.py`, `pytest` without `-m "not live"`, or a Python script that calls the nodes or the LLM client.

## Related projects

- RAG-Eval: the RAG project that builds the indexes and serves the `retrieve` tool over MCP. This project uses only its MCP interface. The answer evals in `test_files/` come from RAG-Eval, and `build_hash` and `setup_hash` match between the two projects.

## Limitations and future work

- There is no router: every question is retrieved, including ones the documents do not cover.
- The cache threshold has only been tried on identical questions, not on different wordings.
- Cache entries are cleared by deleting the cache file, not automatically when the documents change.
- Each tool call starts the MCP server again and takes about 12-13 s.
- The grader, producer and verifier each read about 6,000-7,000 input tokens of chunks per call.
- `loop.request_time_limit_seconds` and the `logging` section are loaded from config but not used by the loop yet.
- `src/trial_loop.py` imports names that no longer exist; it is kept for reference only.
- Live tests have not been run with the current paid models.
