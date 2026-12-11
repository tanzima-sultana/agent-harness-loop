import os
import urllib.request
from unittest.mock import patch

import pytest

from src.common.config_args import LLMSettings, ModelConfig, VerifyFailureRetryConfig, load_config
from src.common.constants import (
    PRODUCER_NODE,
    STOP_REASON_MAX_VERIFY_FAILURE_RETRIES,
    STOP_REASON_VERIFIED,
    VERIFIER_NODE,
    VERIFY_FAILURE_RETRY_NODE,
)
from src.llm_client import LLMCallResult, LLMUsage
from src.loop import run_loop
from src.nodes.grader.output import GraderOutput
from src.nodes.producer.output import ProducerOutput
from src.nodes.router.output import RouterOutput
from src.nodes.tool.output import ToolOutput
from src.nodes.verifier.output import VerifierOutput
from src.nodes.verify_failure_retry.llm_prompt import build_verify_failure_retry_messages
from src.nodes.verify_failure_retry.llm_response import build_verify_failure_retry_response_schema
from src.nodes.verify_failure_retry.output import VerifyFailureRetryOutput
from src.nodes.verify_failure_retry.verify_failure_retry import run_verify_failure_retry
from src.rag_stage import AnswerBlock, AnswerEvalBlock, ContextBlock, PromptBlock, RetrieveBlock, RetrieveEvalBlock
from src.state import AgentState


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")

QUESTION_ID = "test_id"
QUESTION = "What was Acme's total revenue in 2021?"
PASSAGES_TEXT = "[1] data/acme_2021.pdf, pages [12]:\nAcme's total revenue in 2021 was $5.2 billion.\n"
LAST_SYSTEM_PROMPT = "Answer using only the passages."
LAST_USER_PROMPT = "Question: " + QUESTION + "\n\nPassages:\n" + PASSAGES_TEXT
LAST_ANSWER = "Acme's revenue was $9.8 billion."
VERIFIER_REASON = "The number $9.8 billion is not in the passages."
REVISED_SYSTEM_PROMPT = "Answer using only the passages. Copy every number exactly as it appears in the passages."

FAKE_USAGE = LLMUsage(model="ollama_chat/llama3.1:8b", input_tokens=200, output_tokens=60, cost_usd=0.0, latency_seconds=1.0)

FAKE_PRODUCER_OUTPUT = ProducerOutput(
    context=ContextBlock(context_text=PASSAGES_TEXT, chunk_ids=["acme_1"]),
    prompt=PromptBlock(system_prompt=LAST_SYSTEM_PROMPT, user_prompt=LAST_USER_PROMPT),
    answer=AnswerBlock(answer_text=LAST_ANSWER),
)
PASSING_VERIFICATION = VerifierOutput(
    answer_eval=AnswerEvalBlock(groundedness_score=1.0, relevance_score=1.0), is_passed=True, reason="good",
)
FAILING_VERIFICATION = VerifierOutput(
    answer_eval=AnswerEvalBlock(groundedness_score=0.0, relevance_score=1.0), is_passed=False, reason=VERIFIER_REASON,
)


def make_test_config():
    """
    Input: none.
    Output: a VerifyFailureRetryConfig with a local model.
    """
    return VerifyFailureRetryConfig(model=ModelConfig(model="ollama_chat/llama3.1:8b", temperature=0))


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


def make_state_after_failed_verification():
    """
    Input: none.
    Output: an AgentState where the producer answered and the verifier failed it.
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)
    state.producer = FAKE_PRODUCER_OUTPUT
    state.verifier = FAILING_VERIFICATION
    return state


def make_fake_llm_result():
    """
    Input: none.
    Output: an LLMCallResult with the revised system prompt.
    """
    return LLMCallResult(
        text="",
        parsed={"system_prompt": REVISED_SYSTEM_PROMPT, "reason": "added a rule to copy numbers exactly"},
        usage=FAKE_USAGE,
    )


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

def test_messages_contain_prompt_question_answer_and_reason_but_no_passages():
    """
    Input: last system prompt, question, last answer, verifier reason.
    Output: passes if the user message holds all four and not the passages.
    """
    messages = build_verify_failure_retry_messages(LAST_SYSTEM_PROMPT, QUESTION, LAST_ANSWER, VERIFIER_REASON)

    assert len(messages) == 2
    user_message = messages[1]["content"]
    assert LAST_SYSTEM_PROMPT in user_message
    assert QUESTION in user_message
    assert LAST_ANSWER in user_message
    assert VERIFIER_REASON in user_message
    assert PASSAGES_TEXT not in user_message


def test_system_prompt_keeps_core_rules():
    """
    Input: last system prompt, question, last answer, verifier reason.
    Output: passes if the system prompt forbids weakening the core rules and forbids pushing for an unsourced value.
    """
    system_message = build_verify_failure_retry_messages(LAST_SYSTEM_PROMPT, QUESTION, LAST_ANSWER, VERIFIER_REASON)[0]["content"]

    assert "Never remove or weaken the rules to use only the passages and not to guess." in system_message
    assert "Do not tell the assistant to give a specific value unless the checker's reason names where it is in the passages." in system_message


def test_schema_requires_system_prompt_and_reason():
    """
    Input: none.
    Output: passes if system_prompt and reason are required.
    """
    assert build_verify_failure_retry_response_schema()["required"] == ["system_prompt", "reason"]


# ---------------------------------------------------------------
# Node (LLM call mocked)
# ---------------------------------------------------------------

def test_output_has_revised_system_prompt_and_same_user_prompt():
    """
    Input: a state after a failed verification; call_llm mocked.
    Output: passes if the new prompt has the revised system prompt and the unchanged user prompt.
    """
    state = make_state_after_failed_verification()

    with patch("src.nodes.verify_failure_retry.verify_failure_retry.call_llm", return_value=make_fake_llm_result()):
        output, usage = run_verify_failure_retry(state, make_test_config(), make_test_llm_settings())

    assert output == VerifyFailureRetryOutput(
        prompt=PromptBlock(system_prompt=REVISED_SYSTEM_PROMPT, user_prompt=LAST_USER_PROMPT),
        reason="added a rule to copy numbers exactly",
    )
    assert usage == FAKE_USAGE


def test_without_producer_raises_clear_error():
    """
    Input: a state where the producer has not run.
    Output: passes if ValueError mentions the producer.
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)

    with pytest.raises(ValueError, match="producer"):
        run_verify_failure_retry(state, make_test_config(), make_test_llm_settings())


def test_without_verifier_raises_clear_error():
    """
    Input: a state where the producer ran but the verifier has not.
    Output: passes if ValueError mentions the verifier.
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)
    state.producer = FAKE_PRODUCER_OUTPUT

    with pytest.raises(ValueError, match="verifier"):
        run_verify_failure_retry(state, make_test_config(), make_test_llm_settings())


def test_does_not_change_state():
    """
    Input: a state after a failed verification; call_llm mocked.
    Output: passes if the state is unchanged (only the loop writes to state).
    """
    state = make_state_after_failed_verification()

    with patch("src.nodes.verify_failure_retry.verify_failure_retry.call_llm", return_value=make_fake_llm_result()):
        run_verify_failure_retry(state, make_test_config(), make_test_llm_settings())

    assert state.verify_failure_retry is None
    assert state.history == []


# ---------------------------------------------------------------
# Loop (nodes mocked)
# ---------------------------------------------------------------

def run_loop_with_verifications(verifications):
    """
    Input: the verifier outputs to return, in order.
    Output: the AgentState from run_loop with every node mocked and the grader passing.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    fake_router_output = RouterOutput(route="vector_search", reason="needs documents")
    fake_tool_output = ToolOutput(retrieve=RetrieveBlock(status_state="successful", status_message=""))
    fake_grader_output = GraderOutput(retrieve_eval=RetrieveEvalBlock(relevance_score=0.9), is_passed=True, reason="good")
    fake_retry_output = VerifyFailureRetryOutput(
        prompt=PromptBlock(system_prompt=REVISED_SYSTEM_PROMPT, user_prompt=LAST_USER_PROMPT),
        reason="retry",
    )
    verifier_returns = []
    for verification in verifications:
        verifier_returns.append((verification, FAKE_USAGE))

    with patch("src.loop.run_router", return_value=(fake_router_output, FAKE_USAGE)):
        with patch("src.loop.run_tool", return_value=(fake_tool_output, None)):
            with patch("src.loop.run_grader", return_value=(fake_grader_output, FAKE_USAGE)):
                with patch("src.loop.run_producer", return_value=(FAKE_PRODUCER_OUTPUT, FAKE_USAGE)):
                    with patch("src.loop.run_verifier", side_effect=verifier_returns):
                        with patch("src.loop.run_verify_failure_retry", return_value=(fake_retry_output, FAKE_USAGE)):
                            state = run_loop(QUESTION_ID, QUESTION, app_config)

    return state


def test_loop_retries_until_verifier_passes():
    """
    Input: verifier fails once, then passes (max_verify_failure_retries is 1).
    Output: passes if the loop ran producer -> verifier -> retry -> producer -> verifier and ended verified.
    """
    state = run_loop_with_verifications([FAILING_VERIFICATION, PASSING_VERIFICATION])

    history_nodes = []
    for history_entry in state.history[3:]:
        history_nodes.append((history_entry.node, history_entry.attempt))
    assert history_nodes == [
        (PRODUCER_NODE, 0),
        (VERIFIER_NODE, 0),
        (VERIFY_FAILURE_RETRY_NODE, 0),
        (PRODUCER_NODE, 1),
        (VERIFIER_NODE, 1),
    ]
    assert state.loop.verify_failure_retry_count == 1
    assert state.loop.stop_reason == STOP_REASON_VERIFIED
    assert state.output == LAST_ANSWER


def test_loop_stops_at_max_verify_failure_retries():
    """
    Input: verifier always fails.
    Output: passes if the loop retries max_verify_failure_retries times, then stops with the fallback message.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    max_verify_failure_retries = app_config.loop.max_verify_failure_retries
    verifications = []
    for attempt in range(max_verify_failure_retries + 1):
        verifications.append(FAILING_VERIFICATION)

    state = run_loop_with_verifications(verifications)

    retry_count_in_history = 0
    for history_entry in state.history:
        if history_entry.node == VERIFY_FAILURE_RETRY_NODE:
            retry_count_in_history = retry_count_in_history + 1
    assert retry_count_in_history == max_verify_failure_retries
    assert state.loop.verify_failure_retry_count == max_verify_failure_retries
    assert state.loop.finished is True
    assert state.loop.stop_reason == STOP_REASON_MAX_VERIFY_FAILURE_RETRIES
    assert state.output == app_config.fallback.message


# ---------------------------------------------------------------
# Live (real Ollama call, skipped if Ollama is not running)
# ---------------------------------------------------------------

@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
@pytest.mark.live
def test_live_revises_system_prompt():
    """
    Input: a state after a failed verification and the real config.
    Output: passes if the real model returns a non-empty system prompt and the user prompt is unchanged.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = make_state_after_failed_verification()

    output, usage = run_verify_failure_retry(state, app_config.verify_failure_retry, app_config.llm)

    assert output.prompt.system_prompt != ""
    assert output.prompt.user_prompt == LAST_USER_PROMPT
    assert usage.input_tokens > 0
