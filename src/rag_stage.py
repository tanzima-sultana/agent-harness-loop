from dataclasses import dataclass, field


# ---------------------------------------------------------------
# RAG data blocks: only RAG data, no agent decisions (is_passed, reason).
# Node outputs import the block they produce and add their own agent fields.
# ---------------------------------------------------------------

@dataclass(frozen=True)
class QueryBlock:
    """
    Input: question id, question, search query.
    Output: the query sent to retrieval.
    """
    question_id: str
    question: str
    search_query: str


@dataclass(frozen=True)
class RetrievedChunk:
    """
    Input: one chunk from the retrieve tool.
    Output: the chunk's id, text, source file and pages.
    """
    rank: int
    chunk_id: str
    document_id: str
    text: str
    chunk_size: int
    chunk_type: str
    source: str
    page_numbers: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class RetrieveBlock:
    """
    Input: the retrieve tool's response.
    Output: call status, chunks (best first) and retrieval setup.
    """
    status_state: str
    status_message: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    setup: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RetrieveEvalBlock:
    """
    Input: a label-free judgment of the chunks.
    Output: chunk relevance to the question, 0 to 1.
    """
    relevance_score: float


@dataclass(frozen=True)
class ContextBlock:
    """
    Input: the retrieved chunks.
    Output: the context text for the answering LLM and its chunk ids.
    """
    context_text: str
    chunk_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PromptBlock:
    """
    Input: the question and the context.
    Output: the system and user prompts sent to the answering LLM.
    """
    system_prompt: str
    user_prompt: str


@dataclass(frozen=True)
class AnswerBlock:
    """
    Input: the answering LLM's reply.
    Output: the answer text with citations.
    """
    answer_text: str


@dataclass(frozen=True)
class AnswerEvalBlock:
    """
    Input: a label-free judgment of the answer.
    Output: groundedness and relevance scores, 0 to 1.
    """
    groundedness_score: float
    relevance_score: float
