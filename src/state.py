
import time
from dataclasses import dataclass, field

from src.llm_client import LLMUsage
from src.nodes.question_rewrite.output import QuestionRewriteOutput
from src.nodes.cache.output import CacheOutput
from src.nodes.tool.output import ToolOutput
from src.nodes.grader.output import GraderOutput
from src.nodes.grade_failure_retry.output import GradeFailureRetryOutput
from src.nodes.producer.output import ProducerOutput
from src.nodes.verifier.output import VerifierOutput
from src.nodes.verify_failure_retry.output import VerifyFailureRetryOutput
from src.nodes.fallback.output import FallbackOutput


# ---------------------------------------------------------------
# Chat turn: one earlier question and its final output in a conversation
# ---------------------------------------------------------------

@dataclass(frozen=True)
class ChatTurn:
    """
    Input: built by the caller from a finished AgentState (question, standalone_question, output, loop.stop_reason).
    Output: one earlier turn of the conversation, passed to run_loop for the next question.
    Every turn is kept, whatever its stop reason.
    """
    question: str               # what the user asked
    standalone_question: str    # the question after question_rewrite (same as question on the first turn)
    output: str                 # what the user got: answer, cached answer or fallback message
    stop_reason: str


def format_chat_turns(chat_turns):
    """
    Input: a list of ChatTurn.
    Output: the turns as text, one "User:" and one "Assistant:" line per turn.
    Shared by the question_rewrite and producer prompts.
    """
    lines = []
    for chat_turn in chat_turns:
        lines.append("User: " + chat_turn.question)
        lines.append("Assistant: " + chat_turn.output)
    return "\n".join(lines)


# ---------------------------------------------------------------
# History: one entry per node run, appended in order
# ---------------------------------------------------------------

@dataclass(frozen=True)
class HistoryEntry:
    """
    Input: created by loop.py right after a node finishes.
    Output: which node ran, on which pass, what it returned, its LLM usage, and when.
    One entry in the request's flat, ordered history.
    """
    node: str                 # a node name from src/common/constants.py ALL_NODES
    attempt: int              # value of loop.grade_failure_retry_count when the node ran
    output: object            # the node's output dataclass
    usage: LLMUsage | None    # tokens, cost, time of the node's LLM call; None if the node made no LLM call
    elapsed_seconds: float    # seconds since the request started


# ---------------------------------------------------------------
# Loop bookkeeping: mutable, updated only by loop.py
# ---------------------------------------------------------------

@dataclass
class LoopStatus:
    """
    Input: created empty when a request starts.
    Output: the loop's counters, position and stop reason.
    loop.py updates it on every step to decide what runs next and when to stop.
    """
    grade_failure_retry_count: int = 0      # compared with config loop.max_grade_failure_retries
    verify_failure_retry_count: int = 0     # compared with config loop.max_verify_failure_retries
    current_node: str = ""
    next_node: str = ""
    start_time: float = field(default_factory=time.time)
    finished: bool = False
    stop_reason: str = ""                # "verified", "cache_hit","max_grade_failure_retries", "max_verify_failure_retries", "time_limit", "error"


# ---------------------------------------------------------------
# Agent state: one per question, travels through the whole loop
# ---------------------------------------------------------------

@dataclass
class AgentState:
    """
    Input: the question id and the question; everything else fills in as the loop runs.
    Output: the full record of one request: latest node outputs, loop status, final output and history.
    Nodes read it; only loop.py writes to it.
    """
    question_id: str
    question: str
    standalone_question: str = ""            # the question the nodes use; set to question when left empty
    chat_history: list[ChatTurn] = field(default_factory=list)   # earlier turns (already cut to the last N); read-only for nodes

    loop: LoopStatus = field(default_factory=LoopStatus)

    question_rewrite: QuestionRewriteOutput | None = None   # latest output of each node; None = not run yet
    cache: CacheOutput | None = None
    tool: ToolOutput | None = None
    grader: GraderOutput | None = None
    grade_failure_retry: GradeFailureRetryOutput | None = None
    producer: ProducerOutput | None = None
    verifier: VerifierOutput | None = None
    verify_failure_retry: VerifyFailureRetryOutput | None = None
    fallback: FallbackOutput | None = None

    output: str = ""                         # what the user finally gets
    history: list[HistoryEntry] = field(default_factory=list)

    def __post_init__(self):
        """
        Input: the fields given when the state is created.
        Output: none; sets standalone_question to the question when it was left empty.
        So a state with no chat history works the same as before.
        """
        if self.standalone_question == "":
            self.standalone_question = self.question