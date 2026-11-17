
import time
from dataclasses import dataclass, field

from src.llm_client import LLMUsage
from src.nodes.router.output import RouterOutput


# ---------------------------------------------------------------
# Node outputs: one per node, frozen so a recorded output never changes
# Moved into src/nodes/<node>/output.py one node at a time.
# ---------------------------------------------------------------

@dataclass(frozen=True)
class ToolOutput:
    """
    Input: created by the tool node.
    Output: the prompt that was sent and the draft answer that came back.
    Records one tool attempt.
    """
    current_prompt: str
    draft_answer: str


@dataclass(frozen=True)
class GraderOutput:
    """
    Input: created by the grader node.
    Output: a score from 0 to 1, whether the draft passed, and what was wrong.
    Decides whether the draft goes to the producer or to retry.
    """
    score: float
    is_passed: bool
    reason: str


@dataclass(frozen=True)
class RetryOutput:
    """
    Input: created by the retry node.
    Output: the new prompt for the next tool attempt.
    Records what was changed before looping back to the tool.
    """
    new_prompt: str


@dataclass(frozen=True)
class ProducerOutput:
    """
    Input: created by the producer node.
    Output: the final answer built from the graded draft.
    This is what the verifier checks.
    """
    final_answer: str


@dataclass(frozen=True)
class VerifierOutput:
    """
    Input: created by the verifier node.
    Output: whether the final answer passed verification, and the reason.
    Decides between returning the final answer and using the fallback.
    """
    is_passed: bool
    reason: str


@dataclass(frozen=True)
class FallbackOutput:
    """
    Input: created by the fallback node.
    Output: the safe message returned instead of an unverified answer.
    Used when verification fails and no attempts are left.
    """
    message: str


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
    node: str                 # "router", "tool", "grader", "retry", "producer", "verifier", "fallback"
    attempt: int              # value of loop.retry_count when the node ran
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
    retry_count: int = 0                 # compared with config loop.max_retries
    verification_attempts: int = 0       # compared with config loop.max_verification_attempts
    current_node: str = ""
    next_node: str = ""
    start_time: float = field(default_factory=time.time)
    finished: bool = False
    stop_reason: str = ""                # "verified", "fallback", "max_retries", "time_limit", "error"


# ---------------------------------------------------------------
# Agent state: one per question, travels through the whole loop
# ---------------------------------------------------------------

@dataclass
class AgentState:
    """
    Input: the user's question; everything else fills in as the loop runs.
    Output: the full record of one request: latest node outputs, loop status, final output and history.
    Nodes read it; only loop.py writes to it.
    """
    question: str

    loop: LoopStatus = field(default_factory=LoopStatus)

    router: RouterOutput | None = None       # latest output of each node; None = not run yet
    tool: ToolOutput | None = None
    grader: GraderOutput | None = None
    retry: RetryOutput | None = None
    producer: ProducerOutput | None = None
    verifier: VerifierOutput | None = None
    fallback: FallbackOutput | None = None

    output: str = ""                         # what the user finally gets
    history: list[HistoryEntry] = field(default_factory=list)