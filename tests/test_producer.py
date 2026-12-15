import dataclasses
import os
import urllib.request
from unittest.mock import patch

import pytest

from src.common.config_args import LLMSettings, ModelConfig, ProducerConfig, load_config
from src.common.constants import GRADER_NODE, PRODUCER_NODE, STOP_REASON_MAX_GRADE_FAILURE_RETRIES
from src.common.format_chunks import format_chunks_as_passages
from src.llm_client import LLMCallResult, LLMUsage
from src.loop import run_loop
from src.nodes.grader.output import GraderOutput
from src.nodes.producer.llm_prompt import build_producer_context, build_producer_prompt
from src.nodes.producer.llm_response import build_producer_response_schema
from src.nodes.producer.producer import run_producer
from src.nodes.tool.output import ToolOutput
from src.rag_stage import AnswerEvalBlock, PromptBlock, RetrieveBlock, RetrieveEvalBlock, RetrievedChunk
from src.nodes.verifier.output import VerifierOutput
from src.nodes.verify_failure_retry.output import VerifyFailureRetryOutput
from src.state import AgentState, ChatTurn


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")

QUESTION_ID = "test_id"
QUESTION = "What was Acme's total revenue in 2021?"

FAKE_USAGE = LLMUsage(model="ollama_chat/llama3.1:8b", input_tokens=400, output_tokens=40, cost_usd=0.0, latency_seconds=1.0)

# Verifier mocked as failing, so the loop sets no output
FAKE_VERIFIER_OUTPUT = VerifierOutput(
    answer_eval=AnswerEvalBlock(groundedness_score=0.0, relevance_score=0.0), is_passed=False, reason="mocked",
)

FIRST_CHUNK = RetrievedChunk(
    rank=1, chunk_id="acme_1", document_id="acme", text="Acme's total revenue in 2021 was $5.2 billion.",
    chunk_size=20, chunk_type="fixed", source="data/acme_2021.pdf", page_numbers=[12],
)
SECOND_CHUNK = RetrievedChunk(
    rank=2, chunk_id="acme_2", document_id="acme", text="Acme had 1,200 employees in 2021.",
    chunk_size=15, chunk_type="fixed", source="data/acme_2021.pdf", page_numbers=[20],
)

PASSING_GRADE = GraderOutput(retrieve_eval=RetrieveEvalBlock(relevance_score=0.9), is_passed=True, reason="good")
FAILING_GRADE = GraderOutput(retrieve_eval=RetrieveEvalBlock(relevance_score=0.2), is_passed=False, reason="off topic")

FAKE_TOOL_OUTPUT = ToolOutput(retrieve=RetrieveBlock(status_state="successful", status_message="", chunks=[FIRST_CHUNK, SECOND_CHUNK]))


def make_test_producer_config():
    """
    Input: none.
    Output: a ProducerConfig with a local model.
    """
    return ProducerConfig(model=ModelConfig(model="ollama_chat/llama3.1:8b", temperature=0))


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


def make_state_after_grade(grade):
    """
    Input: the grader's output.
    Output: an AgentState where the tool returned two chunks and the grader gave that grade.
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)
    state.tool = FAKE_TOOL_OUTPUT
    state.grader = grade
    return state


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
# Context, prompt and schema
# ---------------------------------------------------------------

def test_context_holds_formatted_chunks_and_ids():
    """
    Input: two chunks.
    Output: passes if the context text is the shared format and chunk ids are in rank order.
    """
    context_block = build_producer_context([FIRST_CHUNK, SECOND_CHUNK])

    assert context_block.context_text == format_chunks_as_passages([FIRST_CHUNK, SECOND_CHUNK])
    assert context_block.chunk_ids == ["acme_1", "acme_2"]


def test_prompt_holds_question_and_context():
    """
    Input: a question and context text.
    Output: passes if the user prompt holds both and the system prompt is set.
    """
    prompt_block = build_producer_prompt(QUESTION, "CONTEXT TEXT", [])

    assert QUESTION in prompt_block.user_prompt
    assert "CONTEXT TEXT" in prompt_block.user_prompt
    assert prompt_block.system_prompt != ""


def test_prompt_without_turns_has_no_conversation_section():
    """
    Input: a question, context text and no earlier turns.
    Output: passes if the user prompt starts with the question and has no conversation section.
    """
    prompt_block = build_producer_prompt(QUESTION, "CONTEXT TEXT", [])

    assert prompt_block.user_prompt.startswith("Question: ")
    assert "Conversation so far" not in prompt_block.user_prompt


def test_prompt_with_turns_starts_with_conversation_section():
    """
    Input: a follow-up question, context text and one earlier turn.
    Output: passes if the user prompt starts with the conversation, then holds the question and context.
    """
    earlier_turn = ChatTurn(
        question="What was Acme's revenue in 2023?",
        standalone_question="What was Acme's revenue in 2023?",
        output="$5.2 million",
        stop_reason="verified",
    )

    prompt_block = build_producer_prompt("And in 2022?", "CONTEXT TEXT", [earlier_turn])

    assert prompt_block.user_prompt.startswith("Conversation so far:\nUser: What was Acme's revenue in 2023?\nAssistant: $5.2 million")
    assert "Question: And in 2022?" in prompt_block.user_prompt
    assert "CONTEXT TEXT" in prompt_block.user_prompt
    assert "use it only to understand what the question refers to" in prompt_block.system_prompt


def test_system_prompt_has_answer_rules():
    """
    Input: a question and context text.
    Output: passes if the system prompt has the entity, equivalent value, calculation, format and missing-information rules.
    """
    system_prompt = build_producer_prompt(QUESTION, "CONTEXT TEXT", []).system_prompt

    assert "Use the passage that matches the entity and time period in the question." in system_prompt
    assert "contain an equivalent value, answer with it and say which passage and label it came from" in system_prompt
    assert "If the question asks for a calculation, compute it from values in the passages and show the inputs used." in system_prompt
    assert "Follow the units, rounding and format the question asks for." in system_prompt
    assert "Say the information is missing only if no equivalent value or inputs are in the passages. Do not guess." in system_prompt


def test_schema_requires_answer():
    """
    Input: none.
    Output: passes if answer is required.
    """
    assert build_producer_response_schema()["required"] == ["answer"]


# ---------------------------------------------------------------
# Node (LLM call mocked)
# ---------------------------------------------------------------

def test_run_producer_returns_context_prompt_and_answer():
    """
    Input: a state where the grader passed; call_llm mocked.
    Output: passes if the output holds the context, the prompt sent, and the answer.
    """
    fake_result = LLMCallResult(text="", parsed={"answer": "$5.2 billion (data/acme_2021.pdf, page 12)"}, usage=FAKE_USAGE)
    state = make_state_after_grade(PASSING_GRADE)

    with patch("src.nodes.producer.producer.call_llm", return_value=fake_result) as fake_call_llm:
        producer_output, producer_usage = run_producer(state, make_test_producer_config(), make_test_llm_settings())

    assert producer_output.context.chunk_ids == ["acme_1", "acme_2"]
    assert producer_output.answer.answer_text == "$5.2 billion (data/acme_2021.pdf, page 12)"
    assert producer_usage == FAKE_USAGE
    sent_messages = fake_call_llm.call_args.kwargs["messages"]
    assert sent_messages[0]["content"] == producer_output.prompt.system_prompt
    assert sent_messages[1]["content"] == producer_output.prompt.user_prompt


def test_run_producer_without_tool_raises_clear_error():
    """
    Input: a state where the tool has not run.
    Output: passes if ValueError mentions the tool.
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)

    with pytest.raises(ValueError, match="tool"):
        run_producer(state, make_test_producer_config(), make_test_llm_settings())


def test_run_producer_without_grader_raises_clear_error():
    """
    Input: a state where the tool ran but the grader has not.
    Output: passes if ValueError mentions the grader.
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)
    state.tool = FAKE_TOOL_OUTPUT

    with pytest.raises(ValueError, match="grader"):
        run_producer(state, make_test_producer_config(), make_test_llm_settings())


def test_run_producer_after_failed_grade_raises_clear_error():
    """
    Input: a state where the grader failed the chunks.
    Output: passes if ValueError says the chunks failed.
    """
    state = make_state_after_grade(FAILING_GRADE)

    with pytest.raises(ValueError, match="failed"):
        run_producer(state, make_test_producer_config(), make_test_llm_settings())


def test_run_producer_uses_revised_prompt_after_verify_failure_retry():
    """
    Input: a state where verify_failure_retry revised the prompt; call_llm mocked.
    Output: passes if the producer sends the revised prompt and records it.
    """
    revised_prompt = PromptBlock(system_prompt="REVISED SYSTEM", user_prompt="SAME USER")
    state = make_state_after_grade(PASSING_GRADE)
    state.verify_failure_retry = VerifyFailureRetryOutput(prompt=revised_prompt, reason="revised")
    fake_result = LLMCallResult(text="", parsed={"answer": "answer"}, usage=FAKE_USAGE)

    with patch("src.nodes.producer.producer.call_llm", return_value=fake_result) as fake_call_llm:
        producer_output, producer_usage = run_producer(state, make_test_producer_config(), make_test_llm_settings())

    assert producer_output.prompt == revised_prompt
    sent_messages = fake_call_llm.call_args.kwargs["messages"]
    assert sent_messages[0]["content"] == "REVISED SYSTEM"
    assert sent_messages[1]["content"] == "SAME USER"


def test_run_producer_does_not_change_state():
    """
    Input: a state where the grader passed; call_llm mocked.
    Output: passes if the state is unchanged (only the loop writes to state).
    """
    fake_result = LLMCallResult(text="", parsed={"answer": "answer"}, usage=FAKE_USAGE)
    state = make_state_after_grade(PASSING_GRADE)

    with patch("src.nodes.producer.producer.call_llm", return_value=fake_result):
        run_producer(state, make_test_producer_config(), make_test_llm_settings())

    assert state.producer is None
    assert state.history == []


# ---------------------------------------------------------------
# Loop (nodes mocked)
# ---------------------------------------------------------------

def test_loop_runs_producer_after_grader_passes():
    """
    Input: run_loop with tool, grader (passing) and producer mocked.
    Output: passes if the producer ran right after the grader.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    # Cache off, so the test makes no embedding call and writes no cache file
    app_config = dataclasses.replace(app_config, cache=dataclasses.replace(app_config.cache, enabled=False))
    fake_result = LLMCallResult(text="", parsed={"answer": "answer"}, usage=FAKE_USAGE)
    with patch("src.nodes.producer.producer.call_llm", return_value=fake_result):
        fake_producer_output, fake_producer_usage = run_producer(
            make_state_after_grade(PASSING_GRADE), make_test_producer_config(), make_test_llm_settings()
        )

    with patch("src.loop.run_tool", return_value=(FAKE_TOOL_OUTPUT, None)):
        with patch("src.loop.run_grader", return_value=(PASSING_GRADE, FAKE_USAGE)):
            with patch("src.loop.run_producer", return_value=(fake_producer_output, FAKE_USAGE)):
                with patch("src.loop.run_verifier", return_value=(FAKE_VERIFIER_OUTPUT, FAKE_USAGE)):
                    with patch("src.loop.run_verify_failure_retry", return_value=(None, FAKE_USAGE)):
                        state = run_loop(QUESTION_ID, QUESTION, app_config)

    assert state.producer == fake_producer_output
    assert state.history[1].node == GRADER_NODE
    assert state.history[2].node == PRODUCER_NODE


def test_loop_skips_producer_after_max_grade_failure_retries():
    """
    Input: run_loop where the grader always fails; retry mocked.
    Output: passes if the producer never runs and the stop reason is max_grade_failure_retries.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    # Cache off, so the test makes no embedding call and writes no cache file
    app_config = dataclasses.replace(app_config, cache=dataclasses.replace(app_config.cache, enabled=False))

    with patch("src.loop.run_tool", return_value=(FAKE_TOOL_OUTPUT, None)):
        with patch("src.loop.run_grader", return_value=(FAILING_GRADE, FAKE_USAGE)):
            with patch("src.loop.run_grade_failure_retry") as fake_retry:
                fake_retry.return_value = (None, FAKE_USAGE)
                with patch("src.loop.run_producer") as fake_run_producer:
                    state = run_loop(QUESTION_ID, QUESTION, app_config)

    fake_run_producer.assert_not_called()
    assert state.producer is None
    assert state.loop.stop_reason == STOP_REASON_MAX_GRADE_FAILURE_RETRIES


# ---------------------------------------------------------------
# Live (real Ollama call, skipped if Ollama is not running)
# ---------------------------------------------------------------

@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
@pytest.mark.live
def test_live_producer_answers_from_chunks():
    """
    Input: a state with chunks that hold the answer, and the real config.
    Output: passes if the real model returns a non-empty answer that mentions the revenue figure.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = make_state_after_grade(PASSING_GRADE)

    producer_output, producer_usage = run_producer(state, app_config.producer, app_config.llm)

    assert producer_output.answer.answer_text != ""
    assert "5.2" in producer_output.answer.answer_text
    assert producer_usage.input_tokens > 0
