import os
import urllib.request
from unittest.mock import patch

import pytest

from src.common.constants import (
    DIRECT_RESPONSE_ROUTE,
    PRODUCER_NODE,
    STOP_REASON_FALLBACK,
    STOP_REASON_MAX_RETRIES,
    STOP_REASON_VERIFIED,
    VERIFIER_NODE,
)
from src.common.config_args import LLMSettings, ModelConfig, VerifierConfig, load_config
from src.llm_client import LLMCallResult, LLMUsage
from src.loop import run_loop
from src.nodes.grader.output import GraderOutput
from src.nodes.producer.output import ProducerOutput
from src.nodes.router.output import RouterOutput
from src.nodes.tool.output import ToolOutput
from src.nodes.verifier.llm_prompt import build_verifier_messages
from src.nodes.verifier.llm_response import build_verifier_response_schema
from src.nodes.verifier.output import VerifierOutput
from src.nodes.verifier.verifier import run_verifier
from src.state import AgentState


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")

QUESTION = "What is the capital of France?"
DRAFT = "Paris"
FINAL_ANSWER = "The capital of France is Paris."

FAKE_USAGE = LLMUsage(model="ollama_chat/llama3.1:8b", input_tokens=250, output_tokens=30, cost_usd=0.0, latency_seconds=1.0)

PASSING_GRADE = GraderOutput(score=1.0, is_passed=True, reason="correct")
FAILING_GRADE = GraderOutput(score=0.0, is_passed=False, reason="wrong")

PASSING_VERIFICATION = VerifierOutput(is_passed=True, reason="The answer is correct.")
FAILING_VERIFICATION = VerifierOutput(is_passed=False, reason="The answer names the wrong city.")


def make_test_verifier_config():
    """
    Input: none.
    Output: a VerifierConfig with a local model, built without reading config.yaml.
    Used by the unit tests so they do not depend on the real config file.
    """
    return VerifierConfig(model=ModelConfig(model="ollama_chat/llama3.1:8b", temperature=0))


def make_test_llm_settings():
    """
    Input: none.
    Output: LLMSettings with small test values and a local Ollama provider.
    Used by the unit tests so they do not depend on the real config file.
    """
    return LLMSettings(
        timeout_seconds=10,
        num_retries=0,
        providers={"ollama_chat": {"api_base": "http://localhost:11434"}},
    )


def make_state_with_final_answer(question, final_answer):
    """
    Input: a question and the producer's final answer.
    Output: an AgentState where the tool, grader and producer have run and the producer wrote that answer.
    Lets verifier tests start from the point where the verifier normally runs.
    """
    state = AgentState(question=question)
    state.tool = ToolOutput(current_prompt=question, draft_answer=final_answer)
    state.grader = PASSING_GRADE
    state.producer = ProducerOutput(final_answer=final_answer)
    return state


def is_ollama_running():
    """
    Input: none.
    Output: True if the local Ollama server answers, False otherwise.
    Lets the live tests skip instead of fail when Ollama is not running.
    """
    try:
        urllib.request.urlopen("http://localhost:11434/api/version", timeout=2)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------

def test_verifier_messages_contain_question_and_final_answer():
    """
    Input: a question and a final answer.
    Output: passes if the system message holds the checking rules and the user message holds both inputs.
    """
    messages = build_verifier_messages(QUESTION, FINAL_ANSWER)

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "fact checker" in messages[0]["content"]
    assert "is_passed" in messages[0]["content"]
    assert "Question: " + QUESTION in messages[1]["content"]
    assert FINAL_ANSWER in messages[1]["content"]


# ---------------------------------------------------------------
# Response schema
# ---------------------------------------------------------------

def test_verifier_schema_requires_boolean_and_reason():
    """
    Input: none.
    Output: passes if the schema requires a boolean is_passed and a string reason.
    """
    schema = build_verifier_response_schema()

    assert schema["properties"]["is_passed"]["type"] == "boolean"
    assert schema["properties"]["reason"]["type"] == "string"
    assert schema["required"] == ["is_passed", "reason"]


# ---------------------------------------------------------------
# Node (LLM call mocked)
# ---------------------------------------------------------------

def test_run_verifier_returns_output_and_usage():
    """
    Input: a state with a final answer; call_llm replaced by a fake passing verdict.
    Output: passes if run_verifier returns VerifierOutput with that verdict and the call's usage,
            and sends the question and final answer to the LLM.
    """
    fake_result = LLMCallResult(text="", parsed={"is_passed": True, "reason": "correct"}, usage=FAKE_USAGE)
    state = make_state_with_final_answer(QUESTION, FINAL_ANSWER)

    with patch("src.nodes.verifier.verifier.call_llm", return_value=fake_result) as fake_call_llm:
        verifier_output, verifier_usage = run_verifier(state, make_test_verifier_config(), make_test_llm_settings())

    assert verifier_output == VerifierOutput(is_passed=True, reason="correct")
    assert verifier_usage == FAKE_USAGE
    user_message = fake_call_llm.call_args.kwargs["messages"][1]["content"]
    assert QUESTION in user_message
    assert FINAL_ANSWER in user_message


def test_run_verifier_keeps_failed_verdict():
    """
    Input: a state with a final answer; call_llm replaced by a fake failing verdict.
    Output: passes if run_verifier returns is_passed False with the LLM's reason.
    """
    fake_result = LLMCallResult(text="", parsed={"is_passed": False, "reason": "wrong city"}, usage=FAKE_USAGE)
    state = make_state_with_final_answer(QUESTION, FINAL_ANSWER)

    with patch("src.nodes.verifier.verifier.call_llm", return_value=fake_result):
        verifier_output, verifier_usage = run_verifier(state, make_test_verifier_config(), make_test_llm_settings())

    assert verifier_output == VerifierOutput(is_passed=False, reason="wrong city")


def test_run_verifier_without_final_answer_raises_clear_error():
    """
    Input: a state where the producer has not run.
    Output: passes if run_verifier raises ValueError mentioning the missing final answer.
    """
    with pytest.raises(ValueError, match="producer has not run"):
        run_verifier(AgentState(question=QUESTION), make_test_verifier_config(), make_test_llm_settings())


def test_run_verifier_does_not_change_state():
    """
    Input: a state with a final answer; call_llm replaced by a fake verdict.
    Output: passes if state.verifier, state.output and history are unchanged after run_verifier.
    """
    fake_result = LLMCallResult(text="", parsed={"is_passed": True, "reason": "correct"}, usage=FAKE_USAGE)
    state = make_state_with_final_answer(QUESTION, FINAL_ANSWER)

    with patch("src.nodes.verifier.verifier.call_llm", return_value=fake_result):
        run_verifier(state, make_test_verifier_config(), make_test_llm_settings())

    assert state.verifier is None
    assert state.output == ""
    assert state.history == []


# ---------------------------------------------------------------
# Loop (router, tool, grader, producer and verifier faked)
# ---------------------------------------------------------------

def run_loop_with_fake_results(grader_results, verifier_result):
    """
    Input: the grades the fake grader returns, in order, and the verdict the fake verifier returns.
    Output: (final AgentState, number of times the verifier ran).
    Runs the real loop and the real retry node, with router, tool, grader, producer and verifier faked.
    """
    fake_router_output = RouterOutput(route=DIRECT_RESPONSE_ROUTE, reason="general question")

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
                    with patch("src.loop.run_verifier", return_value=fake_verifier_result) as fake_run_verifier:
                        state = run_loop(QUESTION, load_config(CONFIG_FILE_PATH))

    return state, fake_run_verifier.call_count


def test_loop_returns_final_answer_when_verified():
    """
    Input: the grader passes the draft and the verifier passes the final answer.
    Output: passes if the verifier runs once right after the producer, state.output is the final answer,
            and the loop stops with stop_reason verified.
    """
    state, verifier_call_count = run_loop_with_fake_results([PASSING_GRADE], PASSING_VERIFICATION)

    assert verifier_call_count == 1
    assert state.verifier == PASSING_VERIFICATION
    assert state.history[-2].node == PRODUCER_NODE
    assert state.history[-1].node == VERIFIER_NODE
    assert state.history[-1].attempt == 0
    assert state.loop.verification_attempts == 1
    assert state.output == FINAL_ANSWER
    assert state.loop.finished is True
    assert state.loop.stop_reason == STOP_REASON_VERIFIED


def test_loop_stops_with_fallback_when_not_verified():
    """
    Input: the grader passes the draft but the verifier fails the final answer.
    Output: passes if the final answer is not returned and the loop stops with stop_reason fallback.
    """
    state, verifier_call_count = run_loop_with_fake_results([PASSING_GRADE], FAILING_VERIFICATION)

    assert verifier_call_count == 1
    assert state.verifier == FAILING_VERIFICATION
    assert state.loop.verification_attempts == 1
    assert state.output != FINAL_ANSWER
    assert state.loop.finished is True
    assert state.loop.stop_reason == STOP_REASON_FALLBACK


def test_loop_skips_verifier_after_max_retries():
    """
    Input: the grader fails every draft (config max_retries is 2).
    Output: passes if the verifier never runs and the loop stops with stop_reason max_retries.
    """
    state, verifier_call_count = run_loop_with_fake_results([FAILING_GRADE, FAILING_GRADE, FAILING_GRADE], PASSING_VERIFICATION)

    assert verifier_call_count == 0
    assert state.verifier is None
    assert state.loop.stop_reason == STOP_REASON_MAX_RETRIES


# ---------------------------------------------------------------
# Live (real Ollama call, skipped if Ollama is not running)
# ---------------------------------------------------------------

@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
def test_live_verifier_returns_boolean_and_reason():
    """
    Input: a correct final answer for the capital of France, and the real config.
    Output: passes if the real LLM returns a boolean is_passed, a non-empty reason and usage with output tokens.
    Checks only the shape of the answer, not the verdict.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = make_state_with_final_answer(QUESTION, FINAL_ANSWER)

    verifier_output, verifier_usage = run_verifier(state, app_config.verifier, app_config.llm)

    assert isinstance(verifier_output.is_passed, bool)
    assert len(verifier_output.reason) > 0
    assert verifier_usage.output_tokens > 0
