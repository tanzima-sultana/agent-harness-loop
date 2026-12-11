import os
import urllib.request
from unittest.mock import patch

import pytest

from src.common.config_args import LLMSettings, ModelConfig, VerifierConfig, load_config
from src.common.constants import PRODUCER_NODE, STOP_REASON_VERIFIED, VERIFIER_NODE
from src.common.format_chunks import format_chunks_as_passages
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
from src.rag_stage import (
    AnswerBlock,
    AnswerEvalBlock,
    ContextBlock,
    PromptBlock,
    RetrieveBlock,
    RetrieveEvalBlock,
    RetrievedChunk,
)
from src.state import AgentState


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")

QUESTION_ID = "test_id"
QUESTION = "What was Acme's total revenue in 2021?"
GROUNDEDNESS_THRESHOLD = 0.7
RELEVANCE_THRESHOLD = 0.7

FAKE_USAGE = LLMUsage(model="ollama_chat/llama3.1:8b", input_tokens=400, output_tokens=40, cost_usd=0.0, latency_seconds=1.0)

REVENUE_CHUNK = RetrievedChunk(
    rank=1, chunk_id="acme_1", document_id="acme", text="Acme's total revenue in 2021 was $5.2 billion.",
    chunk_size=20, chunk_type="fixed", source="data/acme_2021.pdf", page_numbers=[12],
)
CONTEXT_TEXT = format_chunks_as_passages([REVENUE_CHUNK])
GROUNDED_ANSWER = "Acme's total revenue in 2021 was $5.2 billion (data/acme_2021.pdf, page 12)."
UNGROUNDED_ANSWER = "Acme's total revenue in 2021 was $9.8 billion."


def make_test_verifier_config():
    """
    Input: none.
    Output: a VerifierConfig with a local model and the test thresholds.
    """
    return VerifierConfig(
        model=ModelConfig(model="ollama_chat/llama3.1:8b", temperature=0),
        groundedness_threshold=GROUNDEDNESS_THRESHOLD,
        relevance_threshold=RELEVANCE_THRESHOLD,
    )


def make_test_llm_settings():
    """
    Input: none.
    Output: LLMSettings with test values and a local Ollama provider.
    """
    return LLMSettings(
        timeout_seconds=60,
        num_retries=0,
        providers={"ollama_chat": {"api_base": "http://localhost:11434"}},
    )


def make_producer_output(answer_text):
    """
    Input: the answer text.
    Output: a ProducerOutput with the test context and that answer.
    """
    return ProducerOutput(
        context=ContextBlock(context_text=CONTEXT_TEXT, chunk_ids=["acme_1"]),
        prompt=PromptBlock(system_prompt="system", user_prompt="user"),
        answer=AnswerBlock(answer_text=answer_text),
    )


def make_state_after_producer(answer_text):
    """
    Input: the answer text.
    Output: an AgentState where the producer returned that answer.
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)
    state.producer = make_producer_output(answer_text)
    return state


def run_verifier_with_fake_scores(groundedness_score, relevance_score):
    """
    Input: the two scores the fake LLM returns.
    Output: VerifierOutput from run_verifier with call_llm mocked.
    """
    fake_result = LLMCallResult(
        text="",
        parsed={"groundedness_score": groundedness_score, "relevance_score": relevance_score, "reason": "test reason"},
        usage=FAKE_USAGE,
    )
    state = make_state_after_producer(GROUNDED_ANSWER)

    with patch("src.nodes.verifier.verifier.call_llm", return_value=fake_result):
        verifier_output, verifier_usage = run_verifier(state, make_test_verifier_config(), make_test_llm_settings())

    return verifier_output


def is_ollama_running():
    """
    Input: none.
    Output: True if the local Ollama server answers, so live tests can skip otherwise.
    """
    try:
        urllib.request.urlopen("http://localhost:11434/api/version", timeout=2)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------
# Prompt and schema
# ---------------------------------------------------------------

def test_messages_contain_question_passages_and_answer():
    """
    Input: question, passages, answer.
    Output: passes if the user message holds all three.
    """
    messages = build_verifier_messages(QUESTION, CONTEXT_TEXT, GROUNDED_ANSWER)

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    user_message = messages[1]["content"]
    assert QUESTION in user_message
    assert CONTEXT_TEXT in user_message
    assert GROUNDED_ANSWER in user_message


def test_system_prompt_has_cross_check_calculation_and_format_rules():
    """
    Input: question, passages, answer.
    Output: passes if the system prompt has the not-found cross-check, the truly-missing pass, the calculation and the format rules.
    """
    system_message = build_verifier_messages(QUESTION, CONTEXT_TEXT, GROUNDED_ANSWER)[0]["content"]

    assert "search the passages for the requested value, including under a different label or section" in system_message
    assert "If it is there, the answer fails: give groundedness 0.0 and relevance 0.0" in system_message
    assert "If after that search the value is truly not in the passages, the answer is correct" in system_message
    assert "A computed number is grounded if its inputs are in the passages and the calculation is correct." in system_message
    assert "If the answer does not follow the units, rounding or format the question asks for, lower relevance" in system_message
    assert "is grounded if that is true" not in system_message


def test_schema_requires_both_scores_between_0_and_1_and_reason():
    """
    Input: none.
    Output: passes if both scores are limited to 0..1 and all three fields are required.
    """
    schema = build_verifier_response_schema()

    for score_name in ["groundedness_score", "relevance_score"]:
        assert schema["properties"][score_name]["minimum"] == 0
        assert schema["properties"][score_name]["maximum"] == 1
    assert schema["required"] == ["groundedness_score", "relevance_score", "reason"]


# ---------------------------------------------------------------
# Node (LLM call mocked)
# ---------------------------------------------------------------

def test_run_verifier_returns_scores_reason_and_usage():
    """
    Input: a state after the producer; call_llm mocked.
    Output: passes if both scores go into answer_eval with the reason and usage.
    """
    fake_result = LLMCallResult(
        text="",
        parsed={"groundedness_score": 0.9, "relevance_score": 0.8, "reason": "supported"},
        usage=FAKE_USAGE,
    )
    state = make_state_after_producer(GROUNDED_ANSWER)

    with patch("src.nodes.verifier.verifier.call_llm", return_value=fake_result) as fake_call_llm:
        verifier_output, verifier_usage = run_verifier(state, make_test_verifier_config(), make_test_llm_settings())

    assert verifier_output == VerifierOutput(
        answer_eval=AnswerEvalBlock(groundedness_score=0.9, relevance_score=0.8),
        is_passed=True,
        reason="supported",
    )
    assert verifier_usage == FAKE_USAGE
    user_message = fake_call_llm.call_args.kwargs["messages"][1]["content"]
    assert CONTEXT_TEXT in user_message
    assert GROUNDED_ANSWER in user_message


def test_both_scores_at_threshold_pass():
    """
    Input: both scores equal to their thresholds.
    Output: passes if is_passed is True.
    """
    assert run_verifier_with_fake_scores(0.7, 0.7).is_passed is True


def test_low_groundedness_fails():
    """
    Input: groundedness below its threshold, relevance high.
    Output: passes if is_passed is False.
    """
    assert run_verifier_with_fake_scores(0.4, 1.0).is_passed is False


def test_low_relevance_fails():
    """
    Input: relevance below its threshold, groundedness high.
    Output: passes if is_passed is False.
    """
    assert run_verifier_with_fake_scores(1.0, 0.4).is_passed is False


def test_run_verifier_without_producer_raises_clear_error():
    """
    Input: a state where the producer has not run.
    Output: passes if ValueError mentions the producer.
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)

    with pytest.raises(ValueError, match="producer"):
        run_verifier(state, make_test_verifier_config(), make_test_llm_settings())


def test_run_verifier_does_not_change_state():
    """
    Input: a state after the producer; call_llm mocked.
    Output: passes if the state is unchanged (only the loop writes to state).
    """
    state = make_state_after_producer(GROUNDED_ANSWER)
    fake_result = LLMCallResult(
        text="",
        parsed={"groundedness_score": 1.0, "relevance_score": 1.0, "reason": "ok"},
        usage=FAKE_USAGE,
    )

    with patch("src.nodes.verifier.verifier.call_llm", return_value=fake_result):
        run_verifier(state, make_test_verifier_config(), make_test_llm_settings())

    assert state.verifier is None
    assert state.history == []


# ---------------------------------------------------------------
# Loop (nodes mocked)
# ---------------------------------------------------------------

def run_loop_with_verification(verifier_output):
    """
    Input: the verifier output to return.
    Output: the AgentState from run_loop with every node mocked and the grader passing.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    fake_router_output = RouterOutput(route="vector_search", reason="needs documents")
    fake_tool_output = ToolOutput(retrieve=RetrieveBlock(status_state="successful", status_message="", chunks=[REVENUE_CHUNK]))
    fake_grader_output = GraderOutput(retrieve_eval=RetrieveEvalBlock(relevance_score=0.9), is_passed=True, reason="good")

    with patch("src.loop.run_router", return_value=(fake_router_output, FAKE_USAGE)):
        with patch("src.loop.run_tool", return_value=(fake_tool_output, None)):
            with patch("src.loop.run_grader", return_value=(fake_grader_output, FAKE_USAGE)):
                with patch("src.loop.run_producer", return_value=(make_producer_output(GROUNDED_ANSWER), FAKE_USAGE)):
                    with patch("src.loop.run_verifier", return_value=(verifier_output, FAKE_USAGE)):
                        with patch("src.loop.run_verify_failure_retry", return_value=(None, FAKE_USAGE)):
                            state = run_loop(QUESTION_ID, QUESTION, app_config)

    return state


def test_loop_verified_answer_becomes_output():
    """
    Input: run_loop where the verifier passes.
    Output: passes if the verifier ran after the producer and the answer became the output with stop reason verified.
    """
    passing_verification = VerifierOutput(
        answer_eval=AnswerEvalBlock(groundedness_score=1.0, relevance_score=1.0), is_passed=True, reason="good",
    )

    state = run_loop_with_verification(passing_verification)

    assert state.history[-2].node == PRODUCER_NODE
    assert state.history[-1].node == VERIFIER_NODE
    assert state.verifier == passing_verification
    assert state.output == GROUNDED_ANSWER
    assert state.loop.finished is True
    assert state.loop.stop_reason == STOP_REASON_VERIFIED


def test_loop_failed_verification_does_not_return_answer():
    """
    Input: run_loop where the verifier always fails.
    Output: passes if the answer is not the output and the stop reason is not verified.
    """
    failing_verification = VerifierOutput(
        answer_eval=AnswerEvalBlock(groundedness_score=0.2, relevance_score=1.0), is_passed=False, reason="not grounded",
    )

    state = run_loop_with_verification(failing_verification)

    assert state.output != GROUNDED_ANSWER
    assert state.loop.stop_reason != STOP_REASON_VERIFIED


# ---------------------------------------------------------------
# Live (real Ollama call, skipped if Ollama is not running)
# ---------------------------------------------------------------

@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
@pytest.mark.live
def test_live_verifier_passes_grounded_answer():
    """
    Input: an answer supported by the passages, with the real config.
    Output: passes if the real model passes it.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = make_state_after_producer(GROUNDED_ANSWER)

    verifier_output, verifier_usage = run_verifier(state, app_config.verifier, app_config.llm)

    assert verifier_output.is_passed is True
    assert verifier_usage.input_tokens > 0


@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
@pytest.mark.live
def test_live_verifier_fails_ungrounded_number():
    """
    Input: an answer with a number not in the passages, with the real config.
    Output: passes if the real model fails it.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = make_state_after_producer(UNGROUNDED_ANSWER)

    verifier_output, verifier_usage = run_verifier(state, app_config.verifier, app_config.llm)

    assert verifier_output.is_passed is False
