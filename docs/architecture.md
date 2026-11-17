## Agentic Harness Loop

A generic agentic loop with pluggable use cases. First use case: Agentic RAG.

Primary Objective: Build a generic, stateful agentic loop (route → act with a tool → grade → retry with a change → verify) where each use case plugs in as an adapter. The first use case is RAG: evolve passive, single-pass RAG into an autonomous, stateful retrieval pipeline that evaluates its own context relevance, dynamically rewrites queries upon retrieval failure, and validates generated answers for hallucinations before returning output. Later use cases (document extraction, batch LLM inference routing, job search) swap in by adding an adapter, not by rewriting the loop. The project covers agentic control flow, loop engineering and harness engineering.

How to use this plan: Each module lists a default and alternatives, and each week ends with a decision point. Start with the defaults. Pick alternatives in later weeks, once your own numbers show what’s worth exploring.
Design rule: Build the RAG adapter first with generic node interfaces, then prove the design with a second adapter (Week 4). Keep the generic layer thin: plain Python interfaces in your own code, not a framework. Only generalize what two real use cases actually share.

## Generic Design
## The Generic Loop
  Task Input
      │
      ▼
  ┌──────────┐     ┌──────────┐     ┌──────────┐
  │  Router  │────►│   Tool   │────►│  Grader  │
  └──────────┘     └──────────┘     └────┬─────┘
                        ▲                │
                        │      [Weak]    │   [Good]
                   ┌────┴─────┐◄─────────┤
                   │  Retry   │          ▼
                   │ Strategy │     ┌──────────┐     ┌──────────┐
                   │ (Max N)  │     │ Producer │────►│ Verifier │
                   └──────────┘     └──────────┘     └────┬─────┘
                                                          │
                                         [Fail]           │  [Pass]
                                 Regenerate / Fallback ◄──┴──► Final Output
## What Each Adapter Defines
The loop, state, harness and evaluation are shared. Each use case plugs in by defining these parts:
    • Task input: what comes in (a question, a document, a batch record, job criteria).
    • Routes: which paths the Router can choose.
    • Tool: the action (retrieve chunks, extract fields, classify with an LLM, call job APIs).
    • Grading criteria: what makes a tool result good enough to continue.
    • Retry strategy: what to change on a weak result (rewrite the query, re-extract a field, switch to a larger model, change search terms).
    • Producer: what turns tool results into the output (generate an answer, assemble a record, write the label, build the shortlist).
    • Verification criteria: what the output is checked against (source context, document text, schema, user criteria).
    • Fallback: what to return when verification fails.
    • Eval set and metrics: how the adapter is measured.
## Adapters
Adapter 1: RAG (Build First, Weeks 1–3)
    • Task input: a user question. Routes: direct_response, vector_search, external_search.
    • Tool: hybrid retrieval over your RAG-Eval indexes. Grader: chunk relevance. Retry: query rewrite.
    • Producer: answer generation. Verifier: groundedness against retrieved chunks. Fallback: "The retrieved sources do not contain enough information to confirm X."
    • Eval: RAG-Eval question set and metrics.
Adapter 2: Document Extraction with the Document Ingestion Engine (Week 4)
    • Task input: a document from the Document Ingestion Engine and a field schema (for example, invoice number, date, total).
    • Tool: LLM extraction of the fields. Grader: schema validation and per-field confidence.
    • Retry: re-extract only failed or low-confidence fields, with the relevant page as focused context.
    • Producer: the assembled record. Verifier: each extracted value must appear in or follow from the source text (groundedness applied to fields).
    • Fallback: mark the field as missing for human review instead of guessing.
    • Eval: a small hand-labeled sample, field-level accuracy.
Adapter 3: Batch LLM Inference Routing for the GPU Project (Extension)
    • Task input: one document record from the batch job.
    • Tool: classification with the small model. Grader: output confidence and schema validity.
    • Retry: send low-confidence documents to a larger model.
    • Verifier: optional judge on a sample. Eval: accuracy and cost per million documents vs using only the large model.
    • Note: run the agentic loop only as a second pass on low-confidence documents. Running the full loop on every document inside Spark executors would erase the throughput gains of batch inference.
Adapter 4: Job Search (Extension)
    • Task input: your criteria and resume. Tool: job API calls. Grader: match score against your resume.
    • Retry: change search terms when too few jobs pass. Verifier: hard criteria check (role, location, level, posting date).
    • Producer: the shortlist. This is the code version of the n8n agent from Phase 1.
## Real-World Use Cases
## Agentic RAG (First Adapter)
Agentic RAG is used where a wrong or made-up answer is costly, so the system must check its own retrieval and answers before responding:
    • Customer support assistants: answering from help-center and policy documents, and saying "I don’t know" instead of inventing a policy.
    • Internal knowledge base Q&A: employees asking questions over wikis, runbooks and documentation where queries are often vague or misspelled.
    • Legal, compliance and finance document Q&A: answers must be backed by the source text and cite it.
    • Healthcare and insurance information lookup: grounded answers from policy and coverage documents, with a safe fallback when the documents don’t cover the question.
    • Technical documentation assistants: routing between product docs, general coding knowledge and live web search.
## Other Uses of the Same Loop (Later Adapters)
    • Document extraction: pulling fields from invoices, contracts or forms, with every value checked against the source text.
    • Batch LLM inference routing: sending only low-confidence documents to a larger, more expensive model.
    • Job search: searching, scoring and verifying jobs against your criteria.
    • Also possible with the same design: text-to-SQL (run, check error, rewrite), code generation (run tests, retry), web research (search, judge sources, refine), support ticket triage.
## Environments (Cost Control)
Rule: Run cheap, frequent steps locally and use paid models only where quality matters most.
Local: Your PC GPU + Ollama (Free)
    • Router, Retrieval Grader and Query Rewriter: a local model on Ollama (for example, Llama 3.1 8B), the same setup you used for query transformation in RAG-Eval.
    • Retrieval: your existing RAG-Eval indexes (FAISS, BM25, Qdrant in Docker) on your PC.
    • Development and tests: all node logic, state transitions and loop limits are built and tested locally.
Paid APIs (Small Cost)
    • Generator: a lightweight API model (for example, Gemini Flash-Lite through its batch API, as in RAG-Eval).
    • Groundedness Judge and evaluation judge: a model from a different provider than the generator, so no model grades its own work.
    • Cost control: reuse RAG-Eval’s caching so reruns with unchanged settings make no paid call, and keep the paid-call switch so nothing paid runs by accident.

## Architecture (RAG Adapter)
Key Architectural Nodes & Control Flow
                        ┌──────────────────┐
                        │    User Query    │
                        └────────┬─────────┘
                                 │
                                 ▼
                        ┌──────────────────┐
                        │   1. Router      │
                        └────────┬─────────┘
                                 │
                ┌────────────────┴────────────────┐
                ▼                                 ▼
      ┌──────────────────┐              ┌──────────────────┐
      │  Direct Answer / │              │  2. RAG Search   │
      │  External Search │              └────────┬─────────┘
      └─────────┬────────┘                       │
                │                                ▼
                │                       ┌──────────────────┐
                │                       │ 3. Retrieval     │
                │                       │    Grader        │
                │                       └────────┬─────────┘
                │                                │
                │                ┌───────────────┴───────────────┐
                │                ▼                               ▼
                │        [Low Relevance]                 [High Relevance]
                │                │                               │
                │                ▼                               ▼
                │       ┌──────────────────┐           ┌──────────────────┐
                │       │ 4. Query         │           │ 5. Generator     │
                │       │    Rewriter      │           └────────┬─────────┘
                │       └────────┬─────────┘                    │
                │                │                              ▼
                │                └──────► Loop Back     ┌──────────────────┐
                │                         (Max N)       │ 6. Groundedness  │
                │                                       │    Check (Judge) │
                │                                       └────────┬─────────┘
                │                                                │
                │                                ┌───────────────┴───────────────┐
                │                                ▼                               ▼
                │                         [Hallucination]                   [Grounded]
                │                                │                               │
                │                                ▼                               ▼
                └────────────────────────► Regenerate /           ┌──────────────────┐
                                           Fallback               │ Final Response   │
                                                                  └──────────────────┘
## Key Architectural Modules
## 0. Agent State (Generic)
    • Why: Every node reads and writes the same shared record, so the agent knows what it has tried, what it found and when to stop.
    • Generic implementation: A Pydantic base state with task input, current attempt, tool results, grades, retry count, output drafts, verification result and per-request metrics. Each adapter extends it with its own fields.
    • RAG adapter: AgentState tracking original query, current query, retrieved chunks, relevance scores, retry counts, answer drafts and evaluation metrics per request.
    • Alternatives:
        ◦ A. A plain Pydantic model passed between Python functions (simplest, no framework).
        ◦ B. LangGraph state, if you use LangGraph for orchestration (Module 7).
## 1. Router Node (Generic)
    • Why: Not every question needs document search. Routing sends each question down the cheapest path that can answer it.
    • Generic role: Chooses a path from the routes the adapter defines, using structured output.
    • RAG adapter, Function: Evaluates incoming user intent to select the appropriate retrieval path.
    • RAG adapter, Logic: Classifies queries into direct_response (general conversation/coding), vector_search (internal domain documents), or external_search (real-time web queries). Uses structured JSON output from the LLM library.
    • Alternatives:
        ◦ A. Two routes only (vector_search, direct_response) to start, as in Exercise 1. Add external_search later.
        ◦ B. A small embedding classifier instead of an LLM, for lower cost and latency.
## 2. Tool Node (Pluggable)
    • Generic role: Runs the adapter’s action and returns its result to the state. This is the node each adapter swaps: retriever (RAG), field extractor (document extraction), small-model classifier (batch inference), job API calls (job search).
    • RAG adapter, Why: Reuses the best retrieval setup you already measured, so this project focuses on the agentic loop, not on rebuilding retrieval.
    • RAG adapter, Function: Queries the vector database using your existing RAG-Eval pipeline and Document Ingestion Engine.
    • RAG adapter, Logic: Fetches the top-k document chunks using hybrid search (FAISS + BM25 with Reciprocal Rank Fusion), the best setup from RAG-Eval.
## 3. Result Grader (Generic; RAG: Retrieval Relevance Grader)
    • Generic role: Scores the tool result against the adapter’s grading criteria and decides: continue, retry or fall back.
    • RAG adapter, Why: Catches irrelevant context before it reaches the generator, which is where single-pass RAG fails silently.
    • RAG adapter, Function: Evaluates retrieved chunks against the prompt before context injection.
    • RAG adapter, Logic: Uses a lightweight binary/scalar classifier (e.g., Llama 3.1 8B or Gemini Flash-Lite) to grade whether the retrieved passages actually contain facts capable of answering the query.
    • Alternatives:
        ◦ A. Binary grade (relevant / not relevant) per chunk.
        ◦ B. Scalar score from 0 to 1 with a tuned threshold.
        ◦ C. Your RAG-Eval cross-encoder reranker score with a threshold, which needs no LLM call.
## 4. Retry Strategy (Generic; RAG: Dynamic Query Rewriter)
    • Generic role: Changes something about the attempt and loops back to the Tool node, up to a retry limit set in the harness.
    • RAG adapter, Why: A vague or misspelled question often retrieves the wrong chunks. Rewriting gives retrieval a second chance.
    • RAG adapter, Function: Triggers automatically if the Retrieval Grader scores chunks below the quality threshold.
    • RAG adapter, Logic: Rephrases the original question to optimize keyword density and semantic alignment, then loops back to the RAG Retrieval node. Tracks loop count (e.g., max 2 retries) to prevent infinite loops.
    • RAG adapter, Alternatives: Reuse the query types you built in RAG-Eval:
        ◦ A. Rewritten query.
        ◦ B. Multi-query (several rewrites, merged results).
        ◦ C. HyDE (search with a hypothetical answer; dense retrieval only).
## 5. Producer (Generic; RAG: Generation Node)
    • Generic role: Turns validated tool results into the adapter’s output (answer, record, label, shortlist).
    • RAG adapter, Why: Produces the answer from validated context only.
    • RAG adapter, Function: Synthesizes the answer using the validated context chunks.
    • RAG adapter, Logic: Uses targeted prompt templates encouraging strict grounding in the provided context and explicit partial-answer handling (the prompt that cut "I don’t know" answers in half in RAG-Eval).
## 6. Verifier (Generic; RAG: Groundedness & Hallucination Check)
    • Generic role: Checks the output against the adapter’s evidence (source context, document text, schema, criteria). On failure: one regeneration attempt, then the adapter’s fallback.
    • RAG adapter, Why: Blocks answers that aren’t supported by the retrieved sources before the user sees them.
    • RAG adapter, Function: Acts as an internal judge before displaying output to the user.
    • RAG adapter, Logic: Compares generated claims against retrieved context chunks. If hallucinated claims are detected, it triggers a single re-generation attempt or outputs a safe fallback response ("The retrieved sources do not contain enough information to confirm X").
    • Alternatives:
        ◦ A. LLM-as-judge from a different provider than the generator.
        ◦ B. RAGAS faithfulness score with a threshold, matching your RAG-Eval metric.
        ◦ C. A small NLI (entailment) model per claim, for lower cost.
## 7. Orchestration & Harness (Generic)
    • Why: Connects the nodes, enforces loop limits and timeouts, and logs every step so runs can be debugged and measured.
    • Default: A plain Python state machine with conditional edges, so every transition is visible in your own code.
    • Alternatives:
        ◦ A. LangGraph, the common graph framework for agentic RAG.
        ◦ B. LlamaIndex Workflows.
    • Adapter registry: the loop looks up the adapter by name from config, so switching use cases is a config change.
    • Harness features: max retries, per-request time and cost limits, retries on API timeouts, and a log of query transformations, retry counts and retrieval scores for each request.
## 8. Evaluation & Benchmarking (Generic Runner, Per-Adapter Metrics)
    • Why: Proves whether the agentic loop is worth its extra latency and cost compared with single-pass RAG.
    • Generic runner: one evaluation runner that loads an adapter’s eval set and metrics, and compares agentic vs single-pass for any adapter.
    • RAG adapter, Default: Reuse the RAG-Eval eval set (150 validation, 50 test), judge and metrics.
    • Metrics: answer correctness, faithfulness, relevance, "I don’t know" rate, retry frequency, latency and cost per question.
    • Comparisons: single-pass RAG vs Agentic Self-Correcting RAG, and each node on/off (grader only, grader + rewriter, full loop).
    • Expected headroom: in RAG-Eval, retrieval already found the source for 141 of 150 validation questions, so the rewriter loop can only help the remaining misses. Most of the measurable gain is likely to come from the groundedness check and fallback.

## Shared Helper Library Integration
This project relies directly on your core infrastructure:
    • Document Ingestion Engine: Provides clean, parsed, and deduplicated document chunks (via SHA-256 and MinHash) to populate the underlying vector index.
    • LLM library (third-party, replaces the planned LLM Provider): Handles structured Pydantic output parsing for routers/graders, retries on API timeouts, and automatic fallback routing across model providers.

## Technical Justifications & Resume Narrative
When discussing or documenting this project:
    • Why Agentic Control Flow over Standard RAG? Standard RAG fails silently when retrieved context is irrelevant or when LLMs hallucinate over weak context. Agentic control loops turn failure states into explicit branch conditions (re-querying, re-writing, or self-correcting).
    • Cost & Latency Management: Uses smaller/cheaper models (e.g., local Ollama or lightweight API endpoints) for intermediate routing, grading, and query rewriting, reserving larger LLMs solely for final synthesis.
    • State Management: Implemented state persistence tracking query transformations, retry counts, retrieval scores, and evaluation metrics per request lifecycle.
    • Why a generic loop with adapters? Route, act, grade, retry and verify is the same control flow across use cases. Separating the loop from the use case shows agent design skill beyond RAG, and the second adapter proves the design is reusable rather than claiming it.
    • Why not just LangGraph? LangGraph is a general framework. This project keeps a thin interface layer in your own code so every transition, limit and log is visible and measurable. LangGraph remains an option for orchestration (Module 7).

## Directory Structure
agentic-harness-loop/
├── config/
│   ├── agent_config.yaml       # Thresholds, max retries, model mappings
│   └── adapters/               # One config per use case
│       ├── rag.yaml
│       └── extraction.yaml
├── src/
│   ├── core/                   # Generic, shared by all adapters
│   │   ├── state.py            # Pydantic base state
│   │   ├── interfaces.py       # Tool, Grader, Retry, Producer, Verifier interfaces
│   │   ├── loop.py             # Graph / state machine orchestration
│   │   ├── harness.py          # Retry limits, timeouts, cost limits, logging
│   │   └── registry.py         # Adapter lookup by name from config
│   ├── adapters/               # One folder per use case
│   │   ├── rag/                # router, retriever, grader, rewriter,
│   │   │                       # generator, groundedness judge
│   │   ├── extraction/         # Week 4: Document Ingestion Engine adapter
│   │   ├── batch_routing/      # Extension: GPU project adapter
│   │   └── job_search/         # Extension: job search adapter
│   └── eval/                   # Generic eval runner, per-adapter metrics
├── tests/                      # Unit tests for routing, state transitions,
│                               # self-correction, and each adapter
├── requirements.txt
└── README.md

## Build Schedule
The build follows four small, isolated exercises:
Exercise 1: State & Router ──► Exercise 2: Retrieval Grader ──► Exercise 3: Loop & Rewriter ──► Exercise 4: Groundedness Judge
## Week 1: State Machine & Node Development (Exercises 1–2)
    • Focus: Build the underlying graph/state flow and individual node logic.
    • Exercise 1 (Harness): Define your Pydantic state model and write a Router node to classify inputs into vector_search or direct_response.
    • Exercise 2 (Reflection): Fetch context chunks and build a Retrieval Grader node to rate chunk relevance (0 to 1).
    • Tasks:
        ◦ Define the generic interfaces (Tool, Grader, Retry, Producer, Verifier) and the Pydantic base state in src/core.
        ◦ Extend the base state into the RAG AgentState schema using Pydantic (tracking original query, current query, retrieved chunks, relevance scores, retry counts, and answer drafts).
        ◦ Implement the Router Node (routing between direct answer vs. vector search) and RAG Retrieval Node using your existing RAG pipeline.
        ◦ Build the Retrieval Grader Node to evaluate chunk relevance before answer generation.
    • Deliverable: Linear state flow that routes queries, retrieves chunks, and filters out irrelevant context.
    • Decision point: Choose the orchestration approach (Module 7) and the grader type (Module 3). Check that RAG-specific logic stays in src/adapters/rag, not in src/core.
## Self-Correction Loops & Groundedness Judge (Exercises 3–4)
    • Focus: Implement dynamic query rewriting and hallucination checks.
    • Exercise 3 (Loop Engineering): Build the Dynamic Query Rewriter node. If relevance is low, rephrase the query and loop back to retrieval (capped at max 2 retries).
    • Exercise 4 (Self-Correction): Build the Groundedness Judge node. Check generated claims against retrieved context to block hallucinations before returning the final response.
    • Tasks:
        ◦ Build the Query Rewriter Node and connect it to a conditional edge (loop back to retrieval if chunks are graded low relevance, capped at max 2 retries).
        ◦ Build the Groundedness & Hallucination Check Node (LLM-as-a-judge step comparing final generated claims against retrieved context).
        ◦ Implement fallback logic when retrieval fails or when hallucinated output cannot be resolved.
    • Deliverable: Fully autonomous, self-correcting RAG loop capable of handling poor initial queries and preventing ungrounded outputs.
    • Decision point: Choose the rewrite type (Module 4) and the groundedness check type (Module 6).
## Week 3: Evaluation, Caching & Documentation (Polish & Benchmarking)
    • Focus: Benchmark the agentic pipeline against standard RAG and polish the repository.
    • Tasks:
        ◦ Run side-by-side comparative evaluations: single-pass RAG vs. Agentic Self-Correcting RAG across a test question set (measuring answer accuracy, retry frequency, and latency).
        ◦ Optimize cost/latency by assigning lightweight models (e.g., Gemini Flash-Lite or local Ollama) to intermediate grading and rewriting steps.
        ◦ Clean up directory structure, add PyTest integration tests for state transitions, and write a publication-grade README.md with architecture diagrams and benchmark findings.
    • Deliverable: Production-ready GitHub repository featuring your complete 3rd flagship project (RAG adapter).
    • Decision point: Choose which results lead the README.
## Week 4: Second Adapter – Document Extraction (Proving the Generic Design)
    • Focus: Add a second use case without changing src/core. Anything you have to change in the core shows what was RAG-specific; fix it there once.
    • Tasks:
        ◦ Build the extraction adapter (Generic Design, Adapter 2) on top of the Document Ingestion Engine.
        ◦ Hand-label a small sample of documents and fields for evaluation.
        ◦ Run the generic eval runner: single-pass extraction vs agentic extraction (field accuracy, retries, latency, cost).
        ◦ Record every change the core needed in the README, as evidence of what generalized and what didn’t.
        ◦ Update the README: generic loop diagram, adapter table, results for both adapters.
    • Deliverable: Two working adapters on one shared loop, each with measured results.
    • Decision point: Choose which extension adapter to build next, if any.
## Extensions (After Week 4)
Adapter 3: Batch LLM Inference Routing (GPU Project)
    • Second-pass routing of low-confidence documents to a larger model (Generic Design, Adapter 3), measured on accuracy and cost per million documents.
Adapter 4: Job Search
    • Code version of the n8n job search agent (Generic Design, Adapter 4).
Phase 5: Model Context Protocol (MCP) Integration
Goal: Decouple hardcoded Python tools into standardized, reusable MCP interfaces.
What is MCP?
MCP (Model Context Protocol) provides an open standard for agents (MCP Clients) to connect to external databases, search engines, and tools (MCP Servers) through unified JSON-RPC messages.
┌─────────────────────────────────────────────────────────┐
│                    Agent Harness                        │
│                 (MCP Client Core)                       │
└──────────────┬──────────────────────────┬───────────────┘
               │ (Standardized MCP Protocol)
       ┌───────┴──────────────┬───────────┴──────────────┐
       ▼                      ▼                          ▼
┌──────────────┐     ┌──────────────────┐       ┌─────────────────┐
│ Vector DB    │     │  Web Search      │       │ Local Docs      │
│ MCP Server   │     │  MCP Server      │       │ MCP Server      │
└──────────────┘     └──────────────────┘       └─────────────────┘
Step-by-Step Implementation
    • 1. Study MCP Fundamentals
        ◦ Take Anthropic’s free Introduction to Model Context Protocol course on Claude Academy.
        ◦ Understand the roles of Host/Client (your agent engine) and Server (data/tool providers).
    • 2. Replace Direct Tool Calls with an MCP Client
        ◦ Instead of importing vector database SDKs directly into your retriever.py node, instantiate an MCP Client session.
        ◦ Configure mcp library in Python to discover tools exposed by an MCP Server (tools/list).
    • 3. Build or Connect MCP Servers
        ◦ Vector Search Server: Wrap your document database retriever in an MCP Server exposing query_vector_store(query: str, top_k: int).
        ◦ Web Search Server: Add an MCP Server for real-time external search tools (e.g., Brave/Tavily API).
        ◦ FileSystem Server: Allow the agent to access local document logs via an off-the-shelf filesystem MCP Server.
    • 4. Dynamic Tool Selection in Router
        ◦ The Router Node uses MCP tool definitions dynamically retrieved at runtime, making your agent tool-agnostic.
Phase 6: Multi-Agent System Refactoring (Advanced)
Goal: Transition from a monolithic state machine to a collaborative Multi-Agent team.
                   ┌──────────────────┐
                   │ Supervisor Agent │
                   └────────┬─────────┘
                            │ Delegates / Coordinates
           ┌────────────────┴────────────────┐
           ▼                                 ▼
┌──────────────────────┐         ┌──────────────────────┐
│  Researcher Agent    │         │ Critic & Writer Team │
│  (Retriever/Grader)  │         │ (Generator & Judge)  │
└──────────────────────┘         └──────────────────────┘
    • 1. Supervisor Agent: Manages global state, handles user interaction, and delegates sub-tasks to downstream agents.
    • 2. Researcher Agent: An autonomous sub-agent containing its own retrieval, relevance grading, and query rewriting loop. It returns verified source context back to the Supervisor.
    • 3. Critic & Writer Team: A two-agent sub-loop where the Writer Agent drafts answers using retrieved context, and the Critic Agent evaluates claims for hallucinations, returning actionable feedback until approved.