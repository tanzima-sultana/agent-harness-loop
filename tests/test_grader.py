import os
import urllib.request
from unittest.mock import patch

import pytest

from src.common.config_args import GraderConfig, LLMSettings, ModelConfig, load_config
from src.common.constants import GRADER_NODE, TOOL_NODE
from src.llm_client import LLMCallResult, LLMUsage
from src.loop import run_loop
from src.nodes.grader.grader import run_grader
from src.nodes.grader.llm_prompt import build_grader_messages
from src.nodes.grader.llm_response import build_grader_response_schema
from src.nodes.router.output import RouterOutput
from src.nodes.producer.output import ProducerOutput
from src.nodes.tool.output import ToolOutput
from src.nodes.verifier.output import VerifierOutput
from src.rag_stage import AnswerBlock, AnswerEvalBlock, ContextBlock, PromptBlock, RetrieveBlock, RetrievedChunk
from src.state import AgentState


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")

QUESTION_ID = "test_id"
QUESTION = "What was Acme's total revenue in 2021?"
PASS_THRESHOLD = 0.7

FAKE_USAGE = LLMUsage(model="ollama_chat/llama3.1:8b", input_tokens=500, output_tokens=30, cost_usd=0.0, latency_seconds=1.0)

RELEVANT_CHUNK = RetrievedChunk(
    rank=1, chunk_id="acme_1", document_id="acme", text="Acme's total revenue in 2021 was $5.2 billion.",
    chunk_size=20, chunk_type="fixed", source="data/acme_2021.pdf", page_numbers=[12],
)
FAKE_PRODUCER_OUTPUT = ProducerOutput(
    context=ContextBlock(context_text="passages", chunk_ids=["acme_1"]),
    prompt=PromptBlock(system_prompt="system", user_prompt="user"),
    answer=AnswerBlock(answer_text="answer"),
)
PASSING_VERIFICATION = VerifierOutput(
    answer_eval=AnswerEvalBlock(groundedness_score=1.0, relevance_score=1.0), is_passed=True, reason="good",
)
OFF_TOPIC_CHUNK = RetrievedChunk(
    rank=1, chunk_id="weather_1", document_id="weather", text="It rained in the city for three days in April.",
    chunk_size=20, chunk_type="fixed", source="data/weather.pdf", page_numbers=[3],
)


def make_test_grader_config():
    """
    Input: none.
    Output: a GraderConfig with a local model and the test threshold.
    """
    return GraderConfig(
        model=ModelConfig(model="ollama_chat/llama3.1:8b", temperature=0),
        pass_threshold=PASS_THRESHOLD,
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


def make_state_with_chunks(chunks, status_state="successful", status_message=""):
    """
    Input: chunks and the tool's status.
    Output: an AgentState where the tool returned those chunks.
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)
    state.tool = ToolOutput(retrieve=RetrieveBlock(status_state=status_state, status_message=status_message, chunks=chunks))
    return state


def run_grader_with_fake_score(score):
    """
    Input: the score the fake LLM returns.
    Output: GraderOutput from run_grader with call_llm mocked.
    """
    fake_result = LLMCallResult(text="", parsed={"score": score, "reason": "test reason"}, usage=FAKE_USAGE)
    state = make_state_with_chunks([RELEVANT_CHUNK])

    with patch("src.nodes.grader.grader.call_llm", return_value=fake_result):
        grader_output, grader_usage = run_grader(state, make_test_grader_config(), make_test_llm_settings())

    return grader_output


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

def test_grader_messages_contain_question_and_every_chunk():
    """
    Input: a question and two chunks.
    Output: passes if the user message holds the question and each chunk's rank, source and text.
    """
    second_chunk = RetrievedChunk(
        rank=2, chunk_id="acme_2", document_id="acme", text="Second chunk text.",
        chunk_size=5, chunk_type="fixed", source="data/acme_2021.pdf", page_numbers=[13, 14],
    )
    messages = build_grader_messages(QUESTION, [RELEVANT_CHUNK, second_chunk])

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    user_message = messages[1]["content"]
    assert QUESTION in user_message
    assert "[1] data/acme_2021.pdf, pages [12]:" in user_message
    assert RELEVANT_CHUNK.text in user_message
    assert "[2] data/acme_2021.pdf, pages [13, 14]:" in user_message
    assert "Second chunk text." in user_message


def test_grader_system_prompt_has_rubric_and_rules():
    """
    Input: a question and one chunk.
    Output: passes if the system prompt has the 0.7 wording, the label rule, the calculation rule and the reason rule.
    """
    system_message = build_grader_messages(QUESTION, [RELEVANT_CHUNK])[0]["content"]

    assert "0.7: the passages contain everything needed; only minor detail or context is missing." in system_message
    assert "different label or section than the question names" in system_message
    assert "If the question asks for a calculation, the passages are enough when they contain all the inputs" in system_message
    assert "name the ranks of the passages that hold the needed information" in system_message


def test_grader_schema_requires_score_between_0_and_1_and_reason():
    """
    Input: none.
    Output: passes if score is limited to 0..1 and score + reason are required.
    """
    schema = build_grader_response_schema()

    assert schema["properties"]["score"]["minimum"] == 0
    assert schema["properties"]["score"]["maximum"] == 1
    assert schema["required"] == ["score", "reason"]


# ---------------------------------------------------------------
# Node (LLM call mocked)
# ---------------------------------------------------------------

def test_run_grader_returns_output_and_usage():
    """
    Input: a state with chunks; call_llm mocked.
    Output: passes if the score goes into retrieve_eval with the reason and usage.
    """
    fake_result = LLMCallResult(text="", parsed={"score": 0.9, "reason": "chunks have the revenue"}, usage=FAKE_USAGE)
    state = make_state_with_chunks([RELEVANT_CHUNK])

    with patch("src.nodes.grader.grader.call_llm", return_value=fake_result):
        grader_output, grader_usage = run_grader(state, make_test_grader_config(), make_test_llm_settings())

    assert grader_output.retrieve_eval.relevance_score == 0.9
    assert grader_output.is_passed is True
    assert grader_output.reason == "chunks have the revenue"
    assert grader_usage == FAKE_USAGE


def test_score_above_threshold_passes():
    """
    Input: score 0.9, threshold 0.7.
    Output: passes if is_passed is True.
    """
    assert run_grader_with_fake_score(0.9).is_passed is True


def test_score_equal_to_threshold_passes():
    """
    Input: score 0.7, threshold 0.7.
    Output: passes if is_passed is True.
    """
    assert run_grader_with_fake_score(0.7).is_passed is True


def test_score_below_threshold_fails():
    """
    Input: score 0.4, threshold 0.7.
    Output: passes if is_passed is False.
    """
    assert run_grader_with_fake_score(0.4).is_passed is False


def test_run_grader_failed_tool_scores_zero_without_llm_call():
    """
    Input: a state where the tool failed with no chunks.
    Output: passes if score is 0, it fails, the reason has the tool's message, and no LLM call is made.
    """
    state = make_state_with_chunks([], status_state="failed", status_message="Retrieval failed.")

    with patch("src.nodes.grader.grader.call_llm") as fake_call_llm:
        grader_output, grader_usage = run_grader(state, make_test_grader_config(), make_test_llm_settings())

    assert grader_output.retrieve_eval.relevance_score == 0.0
    assert grader_output.is_passed is False
    assert "Retrieval failed." in grader_output.reason
    assert grader_usage is None
    fake_call_llm.assert_not_called()


def test_run_grader_without_tool_raises_clear_error():
    """
    Input: a state where the tool has not run.
    Output: passes if ValueError mentions the tool.
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)

    with pytest.raises(ValueError, match="tool"):
        run_grader(state, make_test_grader_config(), make_test_llm_settings())


def test_run_grader_does_not_change_state():
    """
    Input: a state with chunks; call_llm mocked.
    Output: passes if the state is unchanged (only the loop writes to state).
    """
    fake_result = LLMCallResult(text="", parsed={"score": 0.9, "reason": "ok"}, usage=FAKE_USAGE)
    state = make_state_with_chunks([RELEVANT_CHUNK])

    with patch("src.nodes.grader.grader.call_llm", return_value=fake_result):
        run_grader(state, make_test_grader_config(), make_test_llm_settings())

    assert state.grader is None
    assert state.history == []


# ---------------------------------------------------------------
# Loop (router, tool and grader mocked)
# ---------------------------------------------------------------

def test_loop_runs_grader_after_tool():
    """
    Input: run_loop with router, tool and grader mocked; producer and verifier mocked too (no real LLM call).
    Output: passes if the grader ran after the tool and is recorded in state and history.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    fake_router_output = RouterOutput(route="vector_search", reason="needs documents")
    fake_tool_output = ToolOutput(retrieve=RetrieveBlock(status_state="successful", status_message="", chunks=[RELEVANT_CHUNK]))
    fake_grader_output = run_grader_with_fake_score(0.9)

    with patch("src.loop.run_router", return_value=(fake_router_output, FAKE_USAGE)):
        with patch("src.loop.run_tool", return_value=(fake_tool_output, None)):
            with patch("src.loop.run_grader", return_value=(fake_grader_output, FAKE_USAGE)):
                with patch("src.loop.run_producer", return_value=(FAKE_PRODUCER_OUTPUT, FAKE_USAGE)):
                    with patch("src.loop.run_verifier", return_value=(PASSING_VERIFICATION, FAKE_USAGE)):
                        state = run_loop(QUESTION_ID, QUESTION, app_config)

    assert state.grader == fake_grader_output
    assert state.history[1].node == TOOL_NODE
    assert state.history[2].node == GRADER_NODE
    assert state.history[2].usage == FAKE_USAGE


# ---------------------------------------------------------------
# Live (real Ollama call, skipped if Ollama is not running)
# ---------------------------------------------------------------

@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
@pytest.mark.live
def test_live_grader_passes_relevant_chunk():
    """
    Input: a chunk that answers the question, with the real config.
    Output: passes if the real model passes it.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = make_state_with_chunks([RELEVANT_CHUNK])

    grader_output, grader_usage = run_grader(state, app_config.grader, app_config.llm)

    assert grader_output.is_passed is True
    assert grader_usage.input_tokens > 0


@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
@pytest.mark.live
def test_live_grader_fails_off_topic_chunk():
    """
    Input: an off-topic chunk, with the real config.
    Output: passes if the real model fails it.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = make_state_with_chunks([OFF_TOPIC_CHUNK])

    grader_output, grader_usage = run_grader(state, app_config.grader, app_config.llm)

    assert grader_output.is_passed is False
