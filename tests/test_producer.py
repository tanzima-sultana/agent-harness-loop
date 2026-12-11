import os
import urllib.request
from unittest.mock import patch

import pytest

from src.common.constants import DIRECT_RESPONSE_ROUTE, GRADER_NODE, PRODUCER_NODE, STOP_REASON_MAX_RETRIES
from src.common.config_args import LLMSettings, ModelConfig, ProducerConfig, load_config
from src.llm_client import LLMCallResult, LLMUsage
from src.loop import run_loop
from src.nodes.grader.output import GraderOutput
from src.nodes.producer.llm_prompt import build_producer_messages
from src.nodes.producer.llm_response import build_producer_response_schema
from src.nodes.producer.output import ProducerOutput
from src.nodes.producer.producer import run_producer
from src.nodes.router.output import RouterOutput
from src.nodes.tool.output import ToolOutput
from src.nodes.verifier.output import VerifierOutput
from src.state import AgentState


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")

QUESTION = "Tell me about databases."
DRAFT = "A database is a collection of organized data."
GRADER_REASON = "Missing the types of databases (relational, NoSQL)."

FAKE_USAGE = LLMUsage(model="ollama_chat/llama3.1:8b", input_tokens=250, output_tokens=80, cost_usd=0.0, latency_seconds=1.0)

PASSING_GRADE = GraderOutput(score=0.7, is_passed=True, reason=GRADER_REASON)
FAILING_GRADE = GraderOutput(score=0.0, is_passed=False, reason="too vague")


def make_test_producer_config():
    """
    Input: none.
    Output: a ProducerConfig with a local model, built without reading config.yaml.
    Used by the unit tests so they do not depend on the real config file.
    """
    return ProducerConfig(model=ModelConfig(model="ollama_chat/llama3.1:8b", temperature=0.7))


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


def make_state_with_passed_draft(question, draft_answer, grader_reason):
    """
    Input: a question, a draft and the grader's reason.
    Output: an AgentState where the tool drafted that answer and the grader passed it.
    Lets producer tests start from the point where the producer normally runs.
    """
    state = AgentState(question=question)
    state.tool = ToolOutput(current_prompt=question, draft_answer=draft_answer)
    state.grader = GraderOutput(score=0.7, is_passed=True, reason=grader_reason)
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

def test_producer_messages_contain_question_draft_and_note():
    """
    Input: a question, an accepted draft and the grader's note.
    Output: passes if the system message holds the finishing rules and the user message holds all three inputs.
    """
    messages = build_producer_messages(QUESTION, DRAFT, GRADER_REASON)

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "only add facts you are sure are correct" in messages[0]["content"]
    assert "final_answer" in messages[0]["content"]
    assert "Question: " + QUESTION in messages[1]["content"]
    assert DRAFT in messages[1]["content"]
    assert GRADER_REASON in messages[1]["content"]


# ---------------------------------------------------------------
# Response schema
# ---------------------------------------------------------------

def test_producer_schema_requires_final_answer():
    """
    Input: none.
    Output: passes if the schema has one required string field, final_answer.
    """
    schema = build_producer_response_schema()

    assert schema["properties"]["final_answer"]["type"] == "string"
    assert schema["required"] == ["final_answer"]


# ---------------------------------------------------------------
# Node (LLM call mocked)
# ---------------------------------------------------------------

def test_run_producer_returns_output_and_usage():
    """
    Input: a state with a passed draft; call_llm replaced by a fake final answer.
    Output: passes if run_producer returns ProducerOutput with that answer and the call's usage,
            and sends the question, draft and grader note to the LLM.
    """
    fake_result = LLMCallResult(text="", parsed={"final_answer": "polished answer"}, usage=FAKE_USAGE)
    state = make_state_with_passed_draft(QUESTION, DRAFT, GRADER_REASON)

    with patch("src.nodes.producer.producer.call_llm", return_value=fake_result) as fake_call_llm:
        producer_output, producer_usage = run_producer(state, make_test_producer_config(), make_test_llm_settings())

    assert producer_output == ProducerOutput(final_answer="polished answer")
    assert producer_usage == FAKE_USAGE
    user_message = fake_call_llm.call_args.kwargs["messages"][1]["content"]
    assert QUESTION in user_message
    assert DRAFT in user_message
    assert GRADER_REASON in user_message


def test_run_producer_without_draft_raises_clear_error():
    """
    Input: a state where the tool has not run.
    Output: passes if run_producer raises ValueError mentioning the missing draft.
    """
    with pytest.raises(ValueError, match="tool has not run"):
        run_producer(AgentState(question=QUESTION), make_test_producer_config(), make_test_llm_settings())


def test_run_producer_without_grade_raises_clear_error():
    """
    Input: a state where the tool ran but the grader has not.
    Output: passes if run_producer raises ValueError mentioning the missing grade.
    """
    state = AgentState(question=QUESTION)
    state.tool = ToolOutput(current_prompt=QUESTION, draft_answer=DRAFT)

    with pytest.raises(ValueError, match="grader has not run"):
        run_producer(state, make_test_producer_config(), make_test_llm_settings())


def test_run_producer_on_failed_draft_raises_clear_error():
    """
    Input: a state where the latest draft failed the grader.
    Output: passes if run_producer refuses with a ValueError (it only polishes accepted drafts).
    """
    state = make_state_with_passed_draft(QUESTION, DRAFT, GRADER_REASON)
    state.grader = FAILING_GRADE

    with pytest.raises(ValueError, match="latest draft failed"):
        run_producer(state, make_test_producer_config(), make_test_llm_settings())


def test_run_producer_does_not_change_state():
    """
    Input: a state with a passed draft; call_llm replaced by a fake answer.
    Output: passes if state.producer and history are unchanged after run_producer.
    """
    fake_result = LLMCallResult(text="", parsed={"final_answer": "polished answer"}, usage=FAKE_USAGE)
    state = make_state_with_passed_draft(QUESTION, DRAFT, GRADER_REASON)

    with patch("src.nodes.producer.producer.call_llm", return_value=fake_result):
        run_producer(state, make_test_producer_config(), make_test_llm_settings())

    assert state.producer is None
    assert state.history == []


# ---------------------------------------------------------------
# Loop (router, tool, grader and producer faked)
# ---------------------------------------------------------------

def run_loop_with_fake_grades(grader_results):
    """
    Input: the grades the fake grader returns, in order (one per tool attempt).
    Output: (final AgentState, number of times the producer ran).
    Runs the real loop and the real retry node, with router, tool, grader, producer and verifier faked.
    """
    fake_router_output = RouterOutput(route=DIRECT_RESPONSE_ROUTE, reason="general question")

    fake_tool_results = []
    for grade in grader_results:
        fake_tool_results.append((ToolOutput(current_prompt=QUESTION, draft_answer=DRAFT), FAKE_USAGE))

    fake_grader_results = []
    for grade in grader_results:
        fake_grader_results.append((grade, FAKE_USAGE))

    with patch("src.loop.run_router", return_value=(fake_router_output, FAKE_USAGE)):
        with patch("src.loop.run_tool", side_effect=fake_tool_results):
            with patch("src.loop.run_grader", side_effect=fake_grader_results):
                with patch("src.loop.run_producer", return_value=(ProducerOutput(final_answer="final"), FAKE_USAGE)) as fake_run_producer:
                    with patch("src.loop.run_verifier", return_value=(VerifierOutput(is_passed=True, reason="correct"), FAKE_USAGE)):
                        state = run_loop(QUESTION, load_config(CONFIG_FILE_PATH))

    return state, fake_run_producer.call_count


def test_loop_runs_producer_after_passing_grade():
    """
    Input: the grader passes the first draft.
    Output: passes if the producer runs once, right after the grader, and state.producer is stored.
    (The verifier runs after the producer, so the producer is the second-to-last history entry.)
    """
    state, producer_call_count = run_loop_with_fake_grades([PASSING_GRADE])

    assert producer_call_count == 1
    assert state.producer == ProducerOutput(final_answer="final")
    assert state.history[-3].node == GRADER_NODE
    assert state.history[-2].node == PRODUCER_NODE
    assert state.history[-2].attempt == 0


def test_loop_producer_uses_attempt_of_passed_draft():
    """
    Input: the grader fails the first draft and passes the second.
    Output: passes if the producer's history entry has attempt 1 (the draft it polished).
    """
    state, producer_call_count = run_loop_with_fake_grades([FAILING_GRADE, PASSING_GRADE])

    assert producer_call_count == 1
    assert state.history[-2].node == PRODUCER_NODE
    assert state.history[-2].attempt == 1


def test_loop_skips_producer_after_max_retries():
    """
    Input: the grader fails every draft (config max_retries is 2).
    Output: passes if the producer never runs and the loop stops with stop_reason max_retries.
    """
    state, producer_call_count = run_loop_with_fake_grades([FAILING_GRADE, FAILING_GRADE, FAILING_GRADE])

    assert producer_call_count == 0
    assert state.producer is None
    assert state.loop.stop_reason == STOP_REASON_MAX_RETRIES


# ---------------------------------------------------------------
# Live (real Ollama call, skipped if Ollama is not running)
# ---------------------------------------------------------------

@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
def test_live_producer_keeps_short_answer_short():
    """
    Input: "Paris" for the capital of France with a "correct" note, and the real config.
    Output: passes if the final answer still mentions Paris and stays short (under 30 words).
    Checks the "match the length to the question" rule.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = make_state_with_passed_draft(
        "What is the capital of France?",
        "Paris",
        "The answer is correct and directly addresses the question.",
    )

    producer_output, producer_usage = run_producer(state, app_config.producer, app_config.llm)

    assert "paris" in producer_output.final_answer.lower()
    assert len(producer_output.final_answer.split()) < 30
    assert producer_usage.output_tokens > 0
