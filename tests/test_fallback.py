import os
from unittest.mock import patch

import pytest

from src.common.constants import (
    DIRECT_RESPONSE_ROUTE,
    FALLBACK_NODE,
    GRADER_NODE,
    STOP_REASON_FALLBACK,
    STOP_REASON_MAX_RETRIES,
    STOP_REASON_VERIFIED,
    VECTOR_SEARCH_ROUTE,
    VERIFIER_NODE,
)
from src.common.config_args import FallbackConfig, load_config
from src.llm_client import LLMUsage
from src.loop import run_loop
from src.nodes.fallback.fallback import run_fallback
from src.nodes.fallback.output import FallbackOutput
from src.nodes.grader.output import GraderOutput
from src.nodes.producer.output import ProducerOutput
from src.nodes.router.output import RouterOutput
from src.nodes.tool.output import ToolOutput
from src.nodes.verifier.output import VerifierOutput
from src.state import AgentState


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")

QUESTION = "What is the capital of France?"
DRAFT = "Paris"
FINAL_ANSWER = "The capital of France is Paris."
FALLBACK_MESSAGE = "test fallback message"

FAKE_USAGE = LLMUsage(model="ollama_chat/llama3.1:8b", input_tokens=200, output_tokens=20, cost_usd=0.0, latency_seconds=1.0)

PASSING_GRADE = GraderOutput(score=1.0, is_passed=True, reason="correct")
FAILING_GRADE = GraderOutput(score=0.0, is_passed=False, reason="wrong")

PASSING_VERIFICATION = VerifierOutput(is_passed=True, reason="correct")
FAILING_VERIFICATION = VerifierOutput(is_passed=False, reason="wrong city")


def make_test_fallback_config():
    """
    Input: none.
    Output: a FallbackConfig with a test message, built without reading config.yaml.
    Used by the unit tests so they do not depend on the real config file.
    """
    return FallbackConfig(message=FALLBACK_MESSAGE)


def make_state_after_grader(grade):
    """
    Input: the grader's output for the latest draft.
    Output: an AgentState where the tool drafted an answer and the grader returned that grade.
    Lets fallback tests start from the point where the grader's retries ran out.
    """
    state = AgentState(question=QUESTION)
    state.tool = ToolOutput(current_prompt=QUESTION, draft_answer=DRAFT)
    state.grader = grade
    return state


def make_state_after_verifier(verification):
    """
    Input: the verifier's output for the final answer.
    Output: an AgentState where tool, grader (passed), producer and verifier have run.
    Lets fallback tests start from the point where verification has finished.
    """
    state = make_state_after_grader(PASSING_GRADE)
    state.producer = ProducerOutput(final_answer=FINAL_ANSWER)
    state.verifier = verification
    return state


# ---------------------------------------------------------------
# Node (no LLM call)
# ---------------------------------------------------------------

def test_run_fallback_after_failed_verification_returns_config_message():
    """
    Input: a state where the verifier failed the final answer.
    Output: passes if run_fallback returns the config message and None usage (no LLM call).
    """
    state = make_state_after_verifier(FAILING_VERIFICATION)

    fallback_output, fallback_usage = run_fallback(state, make_test_fallback_config())

    assert fallback_output == FallbackOutput(message=FALLBACK_MESSAGE)
    assert fallback_usage is None


def test_run_fallback_after_grader_out_of_retries_returns_config_message():
    """
    Input: a state where the grader failed the latest draft and the verifier never ran.
    Output: passes if run_fallback returns the config message and None usage.
    """
    state = make_state_after_grader(FAILING_GRADE)

    fallback_output, fallback_usage = run_fallback(state, make_test_fallback_config())

    assert fallback_output == FallbackOutput(message=FALLBACK_MESSAGE)
    assert fallback_usage is None


def test_run_fallback_after_passed_verification_raises_clear_error():
    """
    Input: a state where the verifier passed the final answer.
    Output: passes if run_fallback refuses with a ValueError (nothing failed).
    """
    state = make_state_after_verifier(PASSING_VERIFICATION)

    with pytest.raises(ValueError, match="Fallback only runs"):
        run_fallback(state, make_test_fallback_config())


def test_run_fallback_after_passing_grade_without_verifier_raises_clear_error():
    """
    Input: a state where the grader passed the draft and the verifier has not run.
    Output: passes if run_fallback refuses with a ValueError (nothing failed).
    """
    state = make_state_after_grader(PASSING_GRADE)

    with pytest.raises(ValueError, match="Fallback only runs"):
        run_fallback(state, make_test_fallback_config())


def test_run_fallback_on_empty_state_raises_clear_error():
    """
    Input: a state where no node has run.
    Output: passes if run_fallback refuses with a ValueError.
    """
    with pytest.raises(ValueError, match="Fallback only runs"):
        run_fallback(AgentState(question=QUESTION), make_test_fallback_config())


def test_run_fallback_does_not_change_state():
    """
    Input: a state where the verifier failed the final answer.
    Output: passes if state.fallback, state.output and history are unchanged after run_fallback.
    """
    state = make_state_after_verifier(FAILING_VERIFICATION)

    run_fallback(state, make_test_fallback_config())

    assert state.fallback is None
    assert state.output == ""
    assert state.history == []


# ---------------------------------------------------------------
# Loop (router, tool, grader, producer and verifier faked; fallback is real)
# ---------------------------------------------------------------

def run_loop_with_fake_results(route, grader_results, verifier_result):
    """
    Input: the route the fake router returns, the grades the fake grader returns in order,
           and the verdict the fake verifier returns.
    Output: the final AgentState.
    Runs the real loop, retry and fallback nodes, with router, tool, grader, producer and verifier faked.
    """
    fake_router_output = RouterOutput(route=route, reason="test route")

    fake_tool_results = []
    for grade in grader_results:
        fake_tool_results.append((ToolOutput(current_prompt=QUESTION, draft_answer=DRAFT), FAKE_USAGE))

    fake_grader_results = []
    for grade in grader_results:
        fake_grader_results.append((grade, FAKE_USAGE))

    fake_producer_result = (ProducerOutput(final_answer=FINAL_ANSWER), FAKE_USAGE)
    fake_verifier_result = (verifier_result, FAKE_USAGE)

    with patch("src.loop.run_router", return_value=(fake_router_output, FAKE_USAGE)):
        with patch("src.loop.run_tool", side_effect=fake_tool_results):
            with patch("src.loop.run_grader", side_effect=fake_grader_results):
                with patch("src.loop.run_producer", return_value=fake_producer_result):
                    with patch("src.loop.run_verifier", return_value=fake_verifier_result):
                        state = run_loop(QUESTION, load_config(CONFIG_FILE_PATH))

    return state


def test_loop_runs_fallback_after_failed_verification():
    """
    Input: the grader passes the draft but the verifier fails the final answer.
    Output: passes if the fallback runs right after the verifier, state.output is the config message,
            and stop_reason stays fallback.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = run_loop_with_fake_results(DIRECT_RESPONSE_ROUTE, [PASSING_GRADE], FAILING_VERIFICATION)

    assert state.fallback == FallbackOutput(message=app_config.fallback.message)
    assert state.output == app_config.fallback.message
    assert state.history[-2].node == VERIFIER_NODE
    assert state.history[-1].node == FALLBACK_NODE
    assert state.history[-1].attempt == 0
    assert state.history[-1].usage is None
    assert state.loop.finished is True
    assert state.loop.stop_reason == STOP_REASON_FALLBACK


def test_loop_runs_fallback_after_max_retries():
    """
    Input: the grader fails every draft (config max_retries is 2).
    Output: passes if the fallback runs right after the last grader, state.output is the config message,
            and stop_reason stays max_retries.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = run_loop_with_fake_results(DIRECT_RESPONSE_ROUTE, [FAILING_GRADE, FAILING_GRADE, FAILING_GRADE], PASSING_VERIFICATION)

    assert state.fallback == FallbackOutput(message=app_config.fallback.message)
    assert state.output == app_config.fallback.message
    assert state.verifier is None
    assert state.history[-2].node == GRADER_NODE
    assert state.history[-1].node == FALLBACK_NODE
    assert state.history[-1].usage is None
    assert state.loop.finished is True
    assert state.loop.stop_reason == STOP_REASON_MAX_RETRIES


def test_loop_skips_fallback_when_verified():
    """
    Input: the grader passes the draft and the verifier passes the final answer.
    Output: passes if the fallback never runs and state.output is the final answer.
    """
    state = run_loop_with_fake_results(DIRECT_RESPONSE_ROUTE, [PASSING_GRADE], PASSING_VERIFICATION)

    assert state.fallback is None
    assert state.output == FINAL_ANSWER
    assert state.history[-1].node == VERIFIER_NODE
    assert state.loop.stop_reason == STOP_REASON_VERIFIED


def test_loop_skips_fallback_for_vector_search():
    """
    Input: the router chooses vector_search (not built in Phase 1).
    Output: passes if the fallback never runs and the only history entry is the router's.
    """
    state = run_loop_with_fake_results(VECTOR_SEARCH_ROUTE, [], PASSING_VERIFICATION)

    assert state.fallback is None
    assert state.output == ""
    assert len(state.history) == 1
