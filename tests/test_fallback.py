import os
from unittest.mock import patch

import pytest

from src.common.config_args import FallbackConfig, load_config
from src.common.constants import (
    FALLBACK_NODE,
    STOP_REASON_MAX_GRADE_FAILURE_RETRIES,
    STOP_REASON_MAX_VERIFY_FAILURE_RETRIES,
    STOP_REASON_VERIFIED,
)
from src.llm_client import LLMUsage
from src.loop import run_loop
from src.nodes.fallback.fallback import run_fallback
from src.nodes.fallback.output import FallbackOutput
from src.nodes.grader.output import GraderOutput
from src.nodes.producer.output import ProducerOutput
from src.nodes.router.output import RouterOutput
from src.nodes.tool.output import ToolOutput
from src.nodes.verifier.output import VerifierOutput
from src.rag_stage import AnswerBlock, AnswerEvalBlock, ContextBlock, PromptBlock, RetrieveBlock, RetrieveEvalBlock
from src.state import AgentState


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")

QUESTION_ID = "test_id"
QUESTION = "What was Acme's total revenue in 2021?"
FALLBACK_MESSAGE = "test fallback message"
UNVERIFIED_ANSWER = "Acme's revenue was $9.8 billion."

FAKE_USAGE = LLMUsage(model="ollama_chat/llama3.1:8b", input_tokens=100, output_tokens=20, cost_usd=0.0, latency_seconds=0.5)

PASSING_GRADE = GraderOutput(retrieve_eval=RetrieveEvalBlock(relevance_score=0.9), is_passed=True, reason="good")
FAILING_GRADE = GraderOutput(retrieve_eval=RetrieveEvalBlock(relevance_score=0.2), is_passed=False, reason="off topic")
PASSING_VERIFICATION = VerifierOutput(
    answer_eval=AnswerEvalBlock(groundedness_score=1.0, relevance_score=1.0), is_passed=True, reason="good",
)
FAILING_VERIFICATION = VerifierOutput(
    answer_eval=AnswerEvalBlock(groundedness_score=0.0, relevance_score=1.0), is_passed=False, reason="not grounded",
)

FAKE_ROUTER_OUTPUT = RouterOutput(route="vector_search", reason="needs documents")
FAKE_TOOL_OUTPUT = ToolOutput(retrieve=RetrieveBlock(status_state="successful", status_message=""))
FAKE_PRODUCER_OUTPUT = ProducerOutput(
    context=ContextBlock(context_text="passages", chunk_ids=["acme_1"]),
    prompt=PromptBlock(system_prompt="system", user_prompt="user"),
    answer=AnswerBlock(answer_text=UNVERIFIED_ANSWER),
)


def make_test_fallback_config():
    """
    Input: none.
    Output: a FallbackConfig with a test message.
    """
    return FallbackConfig(message=FALLBACK_MESSAGE)


# ---------------------------------------------------------------
# Node (no LLM call)
# ---------------------------------------------------------------

def test_fallback_after_failed_grade_returns_message():
    """
    Input: a state where the grader failed and the verifier never ran.
    Output: passes if the config message is returned with no usage.
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)
    state.grader = FAILING_GRADE

    fallback_output, fallback_usage = run_fallback(state, make_test_fallback_config())

    assert fallback_output == FallbackOutput(message=FALLBACK_MESSAGE)
    assert fallback_usage is None


def test_fallback_after_failed_verification_returns_message():
    """
    Input: a state where the grader passed and the verifier failed.
    Output: passes if the config message is returned with no usage.
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)
    state.grader = PASSING_GRADE
    state.verifier = FAILING_VERIFICATION

    fallback_output, fallback_usage = run_fallback(state, make_test_fallback_config())

    assert fallback_output == FallbackOutput(message=FALLBACK_MESSAGE)
    assert fallback_usage is None


def test_fallback_when_nothing_failed_raises_clear_error():
    """
    Input: a state where the grader and verifier both passed.
    Output: passes if ValueError says the fallback only runs after a failure.
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)
    state.grader = PASSING_GRADE
    state.verifier = PASSING_VERIFICATION

    with pytest.raises(ValueError, match="Fallback only runs"):
        run_fallback(state, make_test_fallback_config())


def test_fallback_does_not_change_state():
    """
    Input: a state where the grader failed.
    Output: passes if the state is unchanged (only the loop writes to state).
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)
    state.grader = FAILING_GRADE

    run_fallback(state, make_test_fallback_config())

    assert state.fallback is None
    assert state.output == ""
    assert state.history == []


# ---------------------------------------------------------------
# Loop (nodes mocked)
# ---------------------------------------------------------------

def run_loop_with(grade, verification):
    """
    Input: the grade and verification every call returns.
    Output: the AgentState from run_loop with every LLM node and the tool mocked.
    """
    app_config = load_config(CONFIG_FILE_PATH)

    with patch("src.loop.run_router", return_value=(FAKE_ROUTER_OUTPUT, FAKE_USAGE)):
        with patch("src.loop.run_tool", return_value=(FAKE_TOOL_OUTPUT, None)):
            with patch("src.loop.run_grader", return_value=(grade, FAKE_USAGE)):
                with patch("src.loop.run_grade_failure_retry", return_value=(None, FAKE_USAGE)):
                    with patch("src.loop.run_producer", return_value=(FAKE_PRODUCER_OUTPUT, FAKE_USAGE)):
                        with patch("src.loop.run_verifier", return_value=(verification, FAKE_USAGE)):
                            with patch("src.loop.run_verify_failure_retry", return_value=(None, FAKE_USAGE)):
                                state = run_loop(QUESTION_ID, QUESTION, app_config)

    return state, app_config


def test_loop_runs_fallback_after_max_grade_failure_retries():
    """
    Input: the grader always fails.
    Output: passes if the fallback ran last, the output is the config message, and the stop reason stays.
    """
    state, app_config = run_loop_with(FAILING_GRADE, PASSING_VERIFICATION)

    assert state.history[-1].node == FALLBACK_NODE
    assert state.history[-1].usage is None
    assert state.output == app_config.fallback.message
    assert state.loop.stop_reason == STOP_REASON_MAX_GRADE_FAILURE_RETRIES


def test_loop_runs_fallback_after_max_verify_failure_retries():
    """
    Input: the grader passes, the verifier always fails.
    Output: passes if the fallback ran last and the output is the config message, not the unverified answer.
    """
    state, app_config = run_loop_with(PASSING_GRADE, FAILING_VERIFICATION)

    assert state.history[-1].node == FALLBACK_NODE
    assert state.output == app_config.fallback.message
    assert state.output != UNVERIFIED_ANSWER
    assert state.loop.stop_reason == STOP_REASON_MAX_VERIFY_FAILURE_RETRIES


def test_loop_skips_fallback_when_verified():
    """
    Input: the grader and verifier both pass.
    Output: passes if the fallback never ran and the output is the answer.
    """
    state, app_config = run_loop_with(PASSING_GRADE, PASSING_VERIFICATION)

    assert state.fallback is None
    for history_entry in state.history:
        assert history_entry.node != FALLBACK_NODE
    assert state.output == UNVERIFIED_ANSWER
    assert state.loop.stop_reason == STOP_REASON_VERIFIED
