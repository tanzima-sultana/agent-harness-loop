import os
import urllib.request
from unittest.mock import patch

import pytest

from src.common.constants import ROUTER_NODE, STOP_REASON_OUT_OF_SCOPE, TOOL_NODE
from src.common.config_args import LLMSettings, ModelConfig, RouterConfig, load_config
from src.llm_client import LLMCallResult, LLMUsage
from src.loop import run_loop
from src.nodes.router.llm_prompt import build_router_messages
from src.nodes.router.llm_response import build_router_response_schema
from src.nodes.router.output import RouterOutput
from src.nodes.router.router import run_router
from src.nodes.tool.output import ToolOutput
from src.nodes.grader.output import GraderOutput
from src.rag_stage import AnswerEvalBlock, RetrieveBlock, RetrieveEvalBlock
from src.nodes.verifier.output import VerifierOutput
from src.state import AgentState


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")

QUESTION_ID = "test_id"

TEST_ROUTES = {
    "direct_response": {"description": "General knowledge questions."},
    "vector_search": {"description": "Questions that need documents."},
}

FAKE_USAGE = LLMUsage(model="ollama_chat/llama3.1:8b", input_tokens=100, output_tokens=20, cost_usd=0.0, latency_seconds=0.5)

# Verifier mocked as failing, so the loop sets no output
FAKE_VERIFIER_OUTPUT = VerifierOutput(
    answer_eval=AnswerEvalBlock(groundedness_score=0.0, relevance_score=0.0), is_passed=False, reason="mocked",
)


def make_test_router_config():
    """
    Input: none.
    Output: a RouterConfig with test routes, without reading config.yaml.
    """
    return RouterConfig(
        model=ModelConfig(model="ollama_chat/llama3.1:8b", temperature=0),
        routes=TEST_ROUTES,
        out_of_scope_message="test out of scope message",
    )


def make_test_llm_settings():
    """
    Input: none.
    Output: LLMSettings with test values and a local Ollama provider.
    """
    return LLMSettings(
        timeout_seconds=10,
        num_retries=0,
        providers={"ollama_chat": {"api_base": "http://localhost:11434"}},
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
# Prompt
# ---------------------------------------------------------------

def test_router_messages_contain_question_and_every_route():
    """
    Input: a question and the test routes.
    Output: passes if the system message lists every route and the user message holds the question.
    """
    messages = build_router_messages("What is a decorator?", TEST_ROUTES)

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    for route_name in TEST_ROUTES:
        route_line = "- " + route_name + ": " + TEST_ROUTES[route_name]["description"]
        assert route_line in messages[0]["content"]
    assert "What is a decorator?" in messages[1]["content"]


# ---------------------------------------------------------------
# Response schema
# ---------------------------------------------------------------

def test_router_schema_allows_only_configured_routes():
    """
    Input: the test routes.
    Output: passes if the enum is exactly the route names and route + reason are required.
    """
    schema = build_router_response_schema(TEST_ROUTES)

    assert schema["properties"]["route"]["enum"] == ["direct_response", "vector_search"]
    assert schema["required"] == ["route", "reason"]


# ---------------------------------------------------------------
# Node (LLM call mocked)
# ---------------------------------------------------------------

def test_run_router_returns_output_and_usage():
    """
    Input: a state; call_llm replaced by a fake answer.
    Output: passes if run_router returns the fake route and reason with the call's usage.
    """
    fake_result = LLMCallResult(
        text='{"route": "vector_search", "reason": "needs documents"}',
        parsed={"route": "vector_search", "reason": "needs documents"},
        usage=FAKE_USAGE,
    )
    state = AgentState(question_id=QUESTION_ID, question="What was the revenue last year?")

    with patch("src.nodes.router.router.call_llm", return_value=fake_result) as fake_call_llm:
        router_output, router_usage = run_router(state, make_test_router_config(), make_test_llm_settings())

    assert router_output == RouterOutput(route="vector_search", reason="needs documents")
    assert router_usage == FAKE_USAGE
    call_arguments = fake_call_llm.call_args.kwargs
    assert call_arguments["json_schema"]["properties"]["route"]["enum"] == ["direct_response", "vector_search"]
    assert "What was the revenue last year?" in call_arguments["messages"][1]["content"]


def test_run_router_does_not_change_state():
    """
    Input: a fresh state; call_llm replaced by a fake answer.
    Output: passes if the state is unchanged (only the loop writes to state).
    """
    fake_result = LLMCallResult(
        text="",
        parsed={"route": "direct_response", "reason": "general question"},
        usage=FAKE_USAGE,
    )
    state = AgentState(question_id=QUESTION_ID, question="What is the capital of France?")

    with patch("src.nodes.router.router.call_llm", return_value=fake_result):
        run_router(state, make_test_router_config(), make_test_llm_settings())

    assert state.router is None
    assert state.history == []


# ---------------------------------------------------------------
# Loop (router mocked)
# ---------------------------------------------------------------

def test_loop_direct_response_stops_with_out_of_scope_message():
    """
    Input: run_loop with the router mocked to pick direct_response.
    Output: passes if the loop stops with the configured message and records the router in history.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    fake_router_output = RouterOutput(route="direct_response", reason="general question")

    with patch("src.loop.run_router", return_value=(fake_router_output, FAKE_USAGE)):
        state = run_loop(QUESTION_ID, "What is the capital of France?", app_config)

    assert state.router == fake_router_output
    assert state.output == app_config.router.out_of_scope_message
    assert state.loop.finished is True
    assert state.loop.stop_reason == STOP_REASON_OUT_OF_SCOPE
    assert len(state.history) == 1
    assert state.history[0].node == ROUTER_NODE
    assert state.history[0].usage == FAKE_USAGE


def test_loop_vector_search_continues_without_output():
    """
    Input: run_loop with the router mocked to pick vector_search; later nodes mocked, verifier failing.
    Output: passes if the tool ran next and it did not stop as out of scope.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    fake_router_output = RouterOutput(route="vector_search", reason="needs documents")
    fake_tool_output = ToolOutput(retrieve=RetrieveBlock(status_state="successful", status_message=""))
    fake_grader_output = GraderOutput(retrieve_eval=RetrieveEvalBlock(relevance_score=0.9), is_passed=True, reason="good")

    with patch("src.loop.run_router", return_value=(fake_router_output, FAKE_USAGE)):
        with patch("src.loop.run_tool", return_value=(fake_tool_output, None)):
            with patch("src.loop.run_grader", return_value=(fake_grader_output, FAKE_USAGE)):
                with patch("src.loop.run_producer", return_value=(None, FAKE_USAGE)):
                    with patch("src.loop.run_verifier", return_value=(FAKE_VERIFIER_OUTPUT, FAKE_USAGE)):
                        with patch("src.loop.run_verify_failure_retry", return_value=(None, FAKE_USAGE)):
                            state = run_loop(QUESTION_ID, "What was the revenue last year?", app_config)

    assert state.router == fake_router_output
    assert state.tool == fake_tool_output
    assert state.history[1].node == TOOL_NODE
    assert state.output != app_config.router.out_of_scope_message
    assert state.loop.stop_reason != STOP_REASON_OUT_OF_SCOPE


# ---------------------------------------------------------------
# Live (real Ollama call, skipped if Ollama is not running)
# ---------------------------------------------------------------

@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
@pytest.mark.live
def test_live_router_picks_direct_response_for_general_question():
    """
    Input: a general-knowledge question and the real config.
    Output: passes if the real model picks direct_response and usage is recorded.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = AgentState(question_id=QUESTION_ID, question="What is the capital of France?")

    router_output, router_usage = run_router(state, app_config.router, app_config.llm)

    assert router_output.route == "direct_response"
    assert router_output.reason != ""
    assert router_usage.input_tokens > 0
    assert router_usage.output_tokens > 0


@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
@pytest.mark.live
def test_live_router_picks_vector_search_for_document_question():
    """
    Input: a question that needs documents and the real config.
    Output: passes if the real model picks vector_search.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = AgentState(question_id=QUESTION_ID, question="According to the documents, what was the company's total revenue last year?")

    router_output, router_usage = run_router(state, app_config.router, app_config.llm)

    assert router_output.route == "vector_search"
