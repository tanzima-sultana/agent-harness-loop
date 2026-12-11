import os
from unittest.mock import patch

import pytest

from src.common.constants import (
    DIRECT_RESPONSE_ROUTE,
    FALLBACK_NODE,
    GRADER_NODE,
    PRODUCER_NODE,
    RETRY_NODE,
    ROUTER_NODE,
    STOP_REASON_MAX_RETRIES,
    STOP_REASON_VERIFIED,
    TOOL_NODE,
    VERIFIER_NODE,
)
from src.common.config_args import LLMSettings, ModelConfig, ToolConfig, load_config
from src.llm_client import LLMCallResult, LLMUsage
from src.loop import run_loop
from src.nodes.grader.output import GraderOutput
from src.nodes.producer.output import ProducerOutput
from src.nodes.retry.llm_prompt import build_retry_prompt
from src.nodes.retry.output import RetryOutput
from src.nodes.retry.retry import run_retry
from src.nodes.router.output import RouterOutput
from src.nodes.tool.output import ToolOutput
from src.nodes.tool.tool import run_tool
from src.nodes.verifier.output import VerifierOutput
from src.state import AgentState


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")

QUESTION = "Explain what a Python decorator is."

FAKE_USAGE = LLMUsage(model="ollama_chat/llama3.1:8b", input_tokens=100, output_tokens=20, cost_usd=0.0, latency_seconds=0.3)

PASSING_GRADE = GraderOutput(score=1.0, is_passed=True, reason="complete and correct")
FAILING_GRADE = GraderOutput(score=0.0, is_passed=False, reason="too vague")
FAKE_PRODUCER_OUTPUT = ProducerOutput(final_answer="final answer")
FAKE_VERIFIER_OUTPUT = VerifierOutput(is_passed=True, reason="correct")


def make_state_after_failed_grade():
    """
    Input: none.
    Output: an AgentState where the tool drafted a vague answer and the grader failed it.
    Lets retry tests start from the point where retry normally runs.
    """
    state = AgentState(question=QUESTION)
    state.tool = ToolOutput(current_prompt=QUESTION, draft_answer="It is a thing in Python.")
    state.grader = FAILING_GRADE
    return state


def make_fake_tool_output(attempt_number):
    """
    Input: the attempt number.
    Output: a ToolOutput with a draft labelled by that attempt.
    Used as the fake tool's answer so each draft in a loop test is different.
    """
    return ToolOutput(current_prompt=QUESTION, draft_answer="draft " + str(attempt_number))


def run_loop_with_fake_grades(grader_results):
    """
    Input: the grades the fake grader returns, in order (one per tool attempt).
    Output: (final AgentState, number of times the tool ran).
    Runs the real loop and the real retry node, with router, tool, grader, producer and verifier faked.
    """
    fake_router_output = RouterOutput(route=DIRECT_RESPONSE_ROUTE, reason="general question")

    fake_tool_results = []
    attempt_number = 0
    while attempt_number < len(grader_results):
        fake_tool_results.append((make_fake_tool_output(attempt_number), FAKE_USAGE))
        attempt_number = attempt_number + 1

    fake_grader_results = []
    for grade in grader_results:
        fake_grader_results.append((grade, FAKE_USAGE))

    with patch("src.loop.run_router", return_value=(fake_router_output, FAKE_USAGE)):
        with patch("src.loop.run_tool", side_effect=fake_tool_results) as fake_run_tool:
            with patch("src.loop.run_grader", side_effect=fake_grader_results):
                with patch("src.loop.run_producer", return_value=(FAKE_PRODUCER_OUTPUT, FAKE_USAGE)):
                    with patch("src.loop.run_verifier", return_value=(FAKE_VERIFIER_OUTPUT, FAKE_USAGE)):
                        state = run_loop(QUESTION, load_config(CONFIG_FILE_PATH))

    return state, fake_run_tool.call_count


def get_history_nodes(state):
    """
    Input: an AgentState after a run.
    Output: list of (node name, attempt) pairs from its history, in order.
    Makes loop-order assertions short and readable.
    """
    history_nodes = []
    for history_entry in state.history:
        history_nodes.append((history_entry.node, history_entry.attempt))
    return history_nodes


# ---------------------------------------------------------------
# Retry prompt
# ---------------------------------------------------------------

def test_retry_prompt_contains_question_previous_draft_and_reason():
    """
    Input: a question, a failed draft and the grader's reason.
    Output: passes if the retry prompt contains all three.
    """
    retry_prompt = build_retry_prompt(QUESTION, "It is a thing in Python.", "too vague")

    assert "Question: " + QUESTION in retry_prompt
    assert "It is a thing in Python." in retry_prompt
    assert "too vague" in retry_prompt


# ---------------------------------------------------------------
# Retry node
# ---------------------------------------------------------------

def test_run_retry_builds_prompt_from_latest_draft_and_reason():
    """
    Input: a state with a failed draft and grade.
    Output: passes if run_retry returns the expected prompt and None for usage (no LLM call).
    """
    state = make_state_after_failed_grade()

    retry_output, retry_usage = run_retry(state)

    expected_prompt = build_retry_prompt(QUESTION, "It is a thing in Python.", "too vague")
    assert retry_output == RetryOutput(new_prompt=expected_prompt)
    assert retry_usage is None


def test_run_retry_without_draft_raises_clear_error():
    """
    Input: a state where the tool has not run.
    Output: passes if run_retry raises ValueError mentioning the missing draft.
    """
    with pytest.raises(ValueError, match="tool has not run"):
        run_retry(AgentState(question=QUESTION))


def test_run_retry_without_grade_raises_clear_error():
    """
    Input: a state where the tool ran but the grader has not.
    Output: passes if run_retry raises ValueError mentioning the missing grade.
    """
    state = AgentState(question=QUESTION)
    state.tool = ToolOutput(current_prompt=QUESTION, draft_answer="It is a thing in Python.")

    with pytest.raises(ValueError, match="grader has not run"):
        run_retry(state)


def test_run_retry_does_not_change_state():
    """
    Input: a state with a failed draft and grade.
    Output: passes if state.retry and history are unchanged after run_retry.
    """
    state = make_state_after_failed_grade()

    run_retry(state)

    assert state.retry is None
    assert state.history == []


# ---------------------------------------------------------------
# Tool uses the retry prompt
# ---------------------------------------------------------------

def test_tool_uses_retry_prompt_after_retry():
    """
    Input: a state where retry has run; call_llm replaced by a fake answer.
    Output: passes if the tool sends retry's new prompt (not the plain question) and records it as current_prompt.
    """
    state = make_state_after_failed_grade()
    state.retry = RetryOutput(new_prompt="IMPROVED PROMPT")
    fake_result = LLMCallResult(text="", parsed={"draft_answer": "better draft"}, usage=FAKE_USAGE)
    tool_config = ToolConfig(model=ModelConfig(model="ollama_chat/llama3.1:8b", temperature=0.7))
    llm_settings = LLMSettings(timeout_seconds=10, num_retries=0, providers={})

    with patch("src.nodes.tool.tool.call_llm", return_value=fake_result) as fake_call_llm:
        tool_output, tool_usage = run_tool(state, tool_config, llm_settings)

    assert fake_call_llm.call_args.kwargs["messages"][1]["content"] == "IMPROVED PROMPT"
    assert tool_output.current_prompt == "IMPROVED PROMPT"


# ---------------------------------------------------------------
# Loop with retry (router, tool, grader faked; retry is real)
# ---------------------------------------------------------------

def test_loop_passes_first_time_without_retry():
    """
    Input: the grader passes the first draft.
    Output: passes if the tool runs once, no retry happens and the loop ends verified, not by max_retries.
    """
    state, tool_call_count = run_loop_with_fake_grades([PASSING_GRADE])

    assert tool_call_count == 1
    assert state.retry is None
    assert state.loop.retry_count == 0
    assert state.loop.stop_reason == STOP_REASON_VERIFIED
    assert get_history_nodes(state) == [
        (ROUTER_NODE, 0),
        (TOOL_NODE, 0),
        (GRADER_NODE, 0),
        (PRODUCER_NODE, 0),
        (VERIFIER_NODE, 0),
    ]


def test_loop_retries_once_then_passes():
    """
    Input: the grader fails the first draft and passes the second.
    Output: passes if retry runs once, the second tool/grader run is attempt 1, and the loop ends verified, not by max_retries.
    """
    state, tool_call_count = run_loop_with_fake_grades([FAILING_GRADE, PASSING_GRADE])

    assert tool_call_count == 2
    assert state.loop.retry_count == 1
    assert state.loop.stop_reason == STOP_REASON_VERIFIED
    assert state.grader == PASSING_GRADE
    assert state.tool.draft_answer == "draft 1"
    assert get_history_nodes(state) == [
        (ROUTER_NODE, 0),
        (TOOL_NODE, 0),
        (GRADER_NODE, 0),
        (RETRY_NODE, 0),
        (TOOL_NODE, 1),
        (GRADER_NODE, 1),
        (PRODUCER_NODE, 1),
        (VERIFIER_NODE, 0),
    ]


def test_loop_stops_after_max_retries():
    """
    Input: the grader fails every draft (config max_retries is 2).
    Output: passes if the tool runs 3 times, retry runs twice, the loop stops with stop_reason max_retries,
            and the fallback runs last.
    """
    state, tool_call_count = run_loop_with_fake_grades([FAILING_GRADE, FAILING_GRADE, FAILING_GRADE])

    assert tool_call_count == 3
    assert state.loop.retry_count == 2
    assert state.loop.finished is True
    assert state.loop.stop_reason == STOP_REASON_MAX_RETRIES
    assert get_history_nodes(state) == [
        (ROUTER_NODE, 0),
        (TOOL_NODE, 0),
        (GRADER_NODE, 0),
        (RETRY_NODE, 0),
        (TOOL_NODE, 1),
        (GRADER_NODE, 1),
        (RETRY_NODE, 1),
        (TOOL_NODE, 2),
        (GRADER_NODE, 2),
        (FALLBACK_NODE, 0),
    ]


def test_retry_history_entries_have_no_usage():
    """
    Input: the grader fails every draft.
    Output: passes if every retry history entry has usage None (retry makes no LLM call).
    """
    state, tool_call_count = run_loop_with_fake_grades([FAILING_GRADE, FAILING_GRADE, FAILING_GRADE])

    for history_entry in state.history:
        if history_entry.node == RETRY_NODE:
            assert history_entry.usage is None
