import os
import urllib.request
from unittest.mock import patch

import pytest

from src.common.constants import ROUTER_NODE
from src.config import LLMSettings, ModelConfig, RouterConfig, load_config
from src.llm_client import LLMCallResult, LLMUsage
from src.nodes.router.llm_prompt import build_router_messages
from src.nodes.router.llm_response import build_router_response_schema
from src.nodes.router.output import RouterOutput
from src.nodes.router.router import run_router
from src.state import AgentState


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")

TEST_ROUTES = {
    "direct_response": {"description": "General knowledge questions."},
    "vector_search": {"description": "Questions about internal documents."},
}


def make_test_router_config():
    """
    Input: none.
    Output: a RouterConfig with two test routes and a local model, built without reading config.yaml.
    Used by the unit tests so they do not depend on the real config file.
    """
    return RouterConfig(
        model=ModelConfig(model="ollama_chat/llama3.1:8b", temperature=0),
        routes=TEST_ROUTES,
    )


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

def test_router_messages_contain_question_and_every_route():
    """
    Input: a question and the test routes.
    Output: passes if the system message lists every route with its description and the user message holds the question.
    Checks that the prompt is built from config, not hardcoded.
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
    Output: passes if the schema's enum is exactly the configured route names and route + reason are required.
    Checks that the LLM is forced to answer with a known route.
    """
    schema = build_router_response_schema(TEST_ROUTES)

    assert schema["properties"]["route"]["enum"] == ["direct_response", "vector_search"]
    assert schema["required"] == ["route", "reason"]


# ---------------------------------------------------------------
# Node (LLM call mocked)
# ---------------------------------------------------------------

def test_run_router_returns_output_and_usage():
    """
    Input: a state with a question; call_llm replaced by a fake answer.
    Output: passes if run_router returns RouterOutput with the fake route/reason and the call's LLMUsage.
    Checks the node's wiring without needing a running model.
    """
    fake_usage = LLMUsage(model="ollama_chat/llama3.1:8b", input_tokens=100, output_tokens=20, cost_usd=0.0, latency_seconds=0.5)
    fake_result = LLMCallResult(
        text='{"route": "vector_search", "reason": "needs internal documents"}',
        parsed={"route": "vector_search", "reason": "needs internal documents"},
        usage=fake_usage,
    )
    state = AgentState(question="What is our leave policy?")

    with patch("src.nodes.router.router.call_llm", return_value=fake_result) as fake_call_llm:
        router_output, router_usage = run_router(state, make_test_router_config(), make_test_llm_settings())

    assert router_output == RouterOutput(route="vector_search", reason="needs internal documents")
    assert router_usage == fake_usage
    call_arguments = fake_call_llm.call_args.kwargs
    assert call_arguments["json_schema"]["properties"]["route"]["enum"] == ["direct_response", "vector_search"]
    assert "What is our leave policy?" in call_arguments["messages"][1]["content"]


def test_run_router_does_not_change_state():
    """
    Input: a fresh state; call_llm replaced by a fake answer.
    Output: passes if the state is unchanged after run_router.
    Checks the rule that nodes only read state and only loop.py writes to it.
    """
    fake_result = LLMCallResult(
        text="",
        parsed={"route": "direct_response", "reason": "general question"},
        usage=LLMUsage(model="m", input_tokens=1, output_tokens=1, cost_usd=0.0, latency_seconds=0.1),
    )
    state = AgentState(question="What is the capital of France?")

    with patch("src.nodes.router.router.call_llm", return_value=fake_result):
        run_router(state, make_test_router_config(), make_test_llm_settings())

    assert state.router is None
    assert state.history == []


# ---------------------------------------------------------------
# Live (real Ollama call, skipped if Ollama is not running)
# ---------------------------------------------------------------

@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
def test_live_router_picks_direct_response_for_general_question():
    """
    Input: a general-knowledge question and the real config.
    Output: passes if the real model routes it to direct_response and usage is recorded.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = AgentState(question="What is the capital of France?")

    router_output, router_usage = run_router(state, app_config.router, app_config.llm)

    assert router_output.route == "direct_response"
    assert router_output.reason != ""
    assert router_usage.input_tokens > 0
    assert router_usage.output_tokens > 0


@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
def test_live_router_picks_vector_search_for_internal_question():
    """
    Input: a question about internal company documents and the real config.
    Output: passes if the real model routes it to vector_search.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = AgentState(question="What does our company onboarding document say about laptop setup?")

    router_output, router_usage = run_router(state, app_config.router, app_config.llm)

    assert router_output.route == "vector_search"


@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
def test_live_loop_records_router_in_state_and_history():
    """
    Input: a question run through run_loop with the real config.
    Output: passes if state.router is set and the first history entry is the router's, with usage.
    Checks that loop.py writes the router's result into state.
    """
    from src.loop import run_loop

    state = run_loop("What is the capital of France?", load_config(CONFIG_FILE_PATH))

    assert state.router is not None
    assert len(state.history) >= 1
    assert state.history[0].node == ROUTER_NODE
    assert state.history[0].attempt == 0
    assert state.history[0].usage is not None
