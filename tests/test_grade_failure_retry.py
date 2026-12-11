import os
import urllib.request
from unittest.mock import patch

import pytest

from src.common.config_args import GradeFailureRetryConfig, LLMSettings, ModelConfig, load_config
from src.common.constants import GRADE_FAILURE_RETRY_NODE, GRADER_NODE, PRODUCER_NODE, STOP_REASON_MAX_GRADE_FAILURE_RETRIES, TOOL_NODE, VERIFIER_NODE
from src.llm_client import LLMCallResult, LLMUsage
from src.loop import run_loop
from src.nodes.grade_failure_retry.grade_failure_retry import run_grade_failure_retry
from src.nodes.grade_failure_retry.llm_prompt import build_grade_failure_retry_messages
from src.nodes.grade_failure_retry.llm_response import build_grade_failure_retry_response_schema
from src.nodes.grade_failure_retry.output import GradeFailureRetryOutput
from src.nodes.grader.output import GraderOutput
from src.nodes.router.output import RouterOutput
from src.nodes.tool.output import ToolOutput
from src.rag_stage import AnswerEvalBlock, QueryBlock, RetrieveBlock, RetrieveEvalBlock
from src.nodes.verifier.output import VerifierOutput
from src.state import AgentState, HistoryEntry


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")

QUESTION_ID = "test_id"
QUESTION = "What was Acme's total revenue in 2021?"
GRADER_REASON = "The passages are about 2019, not 2021."

FAKE_USAGE = LLMUsage(model="ollama_chat/llama3.1:8b", input_tokens=150, output_tokens=30, cost_usd=0.0, latency_seconds=0.5)

# Verifier mocked as failing, so the loop sets no output
FAKE_VERIFIER_OUTPUT = VerifierOutput(
    answer_eval=AnswerEvalBlock(groundedness_score=0.0, relevance_score=0.0), is_passed=False, reason="mocked",
)

PASSING_GRADE = GraderOutput(retrieve_eval=RetrieveEvalBlock(relevance_score=0.9), is_passed=True, reason="good")
FAILING_GRADE = GraderOutput(retrieve_eval=RetrieveEvalBlock(relevance_score=0.2), is_passed=False, reason=GRADER_REASON)

FAKE_ROUTER_OUTPUT = RouterOutput(route="vector_search", reason="needs documents")
FAKE_TOOL_OUTPUT = ToolOutput(retrieve=RetrieveBlock(status_state="successful", status_message=""))


def make_test_config():
    """
    Input: none.
    Output: a GradeFailureRetryConfig with a local model.
    """
    return GradeFailureRetryConfig(model=ModelConfig(model="ollama_chat/llama3.1:8b", temperature=0))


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


def make_state_after_failed_grade():
    """
    Input: none.
    Output: an AgentState where the grader failed the chunks.
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)
    state.grader = FAILING_GRADE
    return state


def make_fake_llm_result(search_query):
    """
    Input: the search query the fake LLM returns.
    Output: an LLMCallResult with that query.
    """
    return LLMCallResult(text="", parsed={"search_query": search_query, "reason": "targets 2021"}, usage=FAKE_USAGE)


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

def test_messages_contain_question_every_tried_query_and_grader_reason():
    """
    Input: question, two tried queries, grader reason.
    Output: passes if the user message holds the question, both queries numbered in order, and the reason.
    """
    messages = build_grade_failure_retry_messages(QUESTION, [QUESTION, "acme revenue"], GRADER_REASON)

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    user_message = messages[1]["content"]
    assert "Question: " + QUESTION in user_message
    assert "Queries already tried:\n0: " + QUESTION + "\n1: acme revenue" in user_message
    assert GRADER_REASON in user_message


def test_system_prompt_has_new_rules():
    """
    Input: question, one tried query, grader reason.
    Output: passes if the system prompt has the no-repeat, no-format and calculation rules.
    """
    system_message = build_grade_failure_retry_messages(QUESTION, [QUESTION], GRADER_REASON)[0]["content"]

    assert "Do not repeat any query already tried." in system_message
    assert "Leave out instructions about answer format, rounding or units" in system_message
    assert "If the question asks for a calculation, search for the values it needs." in system_message


def test_schema_requires_search_query_and_reason():
    """
    Input: none.
    Output: passes if search_query and reason are required.
    """
    schema = build_grade_failure_retry_response_schema()

    assert schema["required"] == ["search_query", "reason"]


# ---------------------------------------------------------------
# Node (LLM call mocked)
# ---------------------------------------------------------------

def test_first_retry_rewrites_from_question():
    """
    Input: a state after the first failed grade; call_llm mocked.
    Output: passes if only the question is listed as tried and the output holds the new query.
    """
    state = make_state_after_failed_grade()

    with patch("src.nodes.grade_failure_retry.grade_failure_retry.call_llm", return_value=make_fake_llm_result("acme revenue 2021")) as fake_call_llm:
        output, usage = run_grade_failure_retry(state, make_test_config(), make_test_llm_settings())

    assert output == GradeFailureRetryOutput(
        query=QueryBlock(question_id=QUESTION_ID, question=QUESTION, search_query="acme revenue 2021"),
        reason="targets 2021",
    )
    assert usage == FAKE_USAGE
    user_message = fake_call_llm.call_args.kwargs["messages"][1]["content"]
    assert "Queries already tried:\n0: " + QUESTION + "\n\n" in user_message


def test_second_retry_lists_every_tried_query():
    """
    Input: a state whose history has one earlier rewrite; call_llm mocked.
    Output: passes if the question and the earlier rewrite are both listed, in order.
    """
    state = make_state_after_failed_grade()
    first_rewrite = GradeFailureRetryOutput(
        query=QueryBlock(question_id=QUESTION_ID, question=QUESTION, search_query="first rewrite"),
        reason="first",
    )
    state.grade_failure_retry = first_rewrite
    state.history.append(
        HistoryEntry(node=GRADE_FAILURE_RETRY_NODE, attempt=0, output=first_rewrite, usage=FAKE_USAGE, elapsed_seconds=1.0)
    )

    with patch("src.nodes.grade_failure_retry.grade_failure_retry.call_llm", return_value=make_fake_llm_result("second rewrite")) as fake_call_llm:
        run_grade_failure_retry(state, make_test_config(), make_test_llm_settings())

    user_message = fake_call_llm.call_args.kwargs["messages"][1]["content"]
    assert "Queries already tried:\n0: " + QUESTION + "\n1: first rewrite" in user_message


def test_without_grader_raises_clear_error():
    """
    Input: a state where the grader has not run.
    Output: passes if ValueError mentions the grader.
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)

    with pytest.raises(ValueError, match="grader"):
        run_grade_failure_retry(state, make_test_config(), make_test_llm_settings())


def test_does_not_change_state():
    """
    Input: a state after a failed grade; call_llm mocked.
    Output: passes if the state is unchanged (only the loop writes to state).
    """
    state = make_state_after_failed_grade()

    with patch("src.nodes.grade_failure_retry.grade_failure_retry.call_llm", return_value=make_fake_llm_result("new query")):
        run_grade_failure_retry(state, make_test_config(), make_test_llm_settings())

    assert state.grade_failure_retry is None
    assert state.history == []


# ---------------------------------------------------------------
# Loop (router, tool, grader and retry mocked)
# ---------------------------------------------------------------

def run_loop_with_grades(grades):
    """
    Input: the grader outputs to return, in order.
    Output: the AgentState from run_loop with all nodes mocked.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    grader_returns = []
    for grade in grades:
        grader_returns.append((grade, FAKE_USAGE))
    fake_retry_output = GradeFailureRetryOutput(
        query=QueryBlock(question_id=QUESTION_ID, question=QUESTION, search_query="rewritten"),
        reason="retry",
    )

    with patch("src.loop.run_router", return_value=(FAKE_ROUTER_OUTPUT, FAKE_USAGE)):
        with patch("src.loop.run_tool", return_value=(FAKE_TOOL_OUTPUT, None)):
            with patch("src.loop.run_grader", side_effect=grader_returns):
                with patch("src.loop.run_grade_failure_retry", return_value=(fake_retry_output, FAKE_USAGE)):
                    with patch("src.loop.run_producer", return_value=(None, FAKE_USAGE)):
                        with patch("src.loop.run_verifier", return_value=(FAKE_VERIFIER_OUTPUT, FAKE_USAGE)):
                            with patch("src.loop.run_verify_failure_retry", return_value=(None, FAKE_USAGE)):
                                state = run_loop(QUESTION_ID, QUESTION, app_config)

    return state, app_config


def test_loop_retries_until_grader_passes():
    """
    Input: grader fails once, then passes.
    Output: passes if the loop ran tool -> grader -> retry -> tool -> grader -> producer -> verifier and did not stop with max_grade_failure_retries.
    """
    state, app_config = run_loop_with_grades([FAILING_GRADE, PASSING_GRADE])

    history_nodes = []
    for history_entry in state.history[1:8]:
        history_nodes.append((history_entry.node, history_entry.attempt))
    assert history_nodes == [
        (TOOL_NODE, 0),
        (GRADER_NODE, 0),
        (GRADE_FAILURE_RETRY_NODE, 0),
        (TOOL_NODE, 1),
        (GRADER_NODE, 1),
        (PRODUCER_NODE, 0),
        (VERIFIER_NODE, 0),
    ]
    assert state.loop.grade_failure_retry_count == 1
    assert state.loop.stop_reason != STOP_REASON_MAX_GRADE_FAILURE_RETRIES
    assert state.grader.is_passed is True


def test_loop_stops_at_max_retries():
    """
    Input: grader always fails.
    Output: passes if the loop retries max_grade_failure_retries times, then stops with max_grade_failure_retries.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    max_grade_failure_retries = app_config.loop.max_grade_failure_retries
    grades = []
    for attempt in range(max_grade_failure_retries + 1):
        grades.append(FAILING_GRADE)

    state, app_config = run_loop_with_grades(grades)

    retry_count_in_history = 0
    for history_entry in state.history:
        if history_entry.node == GRADE_FAILURE_RETRY_NODE:
            retry_count_in_history = retry_count_in_history + 1
    assert retry_count_in_history == max_grade_failure_retries
    assert state.loop.grade_failure_retry_count == max_grade_failure_retries
    assert state.loop.finished is True
    assert state.loop.stop_reason == STOP_REASON_MAX_GRADE_FAILURE_RETRIES


# ---------------------------------------------------------------
# Live (real Ollama call, skipped if Ollama is not running)
# ---------------------------------------------------------------

@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
@pytest.mark.live
def test_live_rewrites_query():
    """
    Input: a state after a failed grade and the real config.
    Output: passes if the real model returns a non-empty query different from the question.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = make_state_after_failed_grade()

    output, usage = run_grade_failure_retry(state, app_config.grade_failure_retry, app_config.llm)

    assert output.query.search_query != ""
    assert output.query.search_query != QUESTION
    assert usage.input_tokens > 0
