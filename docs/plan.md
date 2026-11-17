## Implementation Plan

## Phase 1: LLM adapter (complete the whole loop)

- Step 1: Project skeleton and config
- Step 2: State model
- Step 3: LLM call wrapper (Ollama, structured output)
- Step 4: Router node
- Step 5: Tool node: the LLM drafts an answer
- Step 6: Grader node: is the draft good enough?
- Step 7: Retry: re-prompt with what was wrong (with a max retry limit)
- Step 8: Producer node: the final answer
- Step 9: Verifier node: a second model checks the answer
- Step 10: Fallback when verification fails
- Step 11: Harness: logging, time limits and tests
- Step 12: Run the full loop on a few questions and review the logs

## Phase 2: RAG adapter (swap the LLM for RAG)

- Step 1: Retrieval as the tool (your RAG-Eval hybrid search)
- Step 2: Router: add the vector_search route
- Step 3: Grader: chunk relevance
- Step 4: Retry: query rewriting
- Step 5: Producer: answer generated from the chunks
- Step 6: Verifier: groundedness check against the chunks
- Step 7: Fallback: "Sources don't contain enough information"
- Step 8: Note what in the loop had to change for RAG
- Step 9: Evaluate agentic vs single-pass RAG