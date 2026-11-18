import os
import urllib.request
from unittest.mock import patch

import pytest

from src.common.constants import DIRECT_RESPONSE_ROUTE, ROUTER_NODE, TOOL_NODE, VECTOR_SEARCH_ROUTE
from src.config import LLMSettings, ModelConfig, ToolConfig, load_config
from src.llm_client import LLMCallResult, LLMUsage
from src.loop import run_loop
from src.nodes.grader.output import GraderOutput
from src.nodes.producer.output import ProducerOutput
from src.nodes.router.output import RouterOutput
from src.nodes.tool.llm_prompt import build_tool_messages
from src.nodes.tool.llm_response import build_tool_response_schema
from src.nodes.tool.output import ToolOutput
from src.nodes.tool.tool import run_tool
from src.nodes.verifier.output import VerifierOutput
from src.state import AgentState


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")

FAKE_USAGE = LLMUsage(model="ollama_chat/llama3.1:8b", input_tokens=60, output_tokens=10, cost_usd=0.0, latency_seconds=0.3)


def make_test_tool_config():
    """
    Input: none.
    Output: a ToolConfig with a local model, built without reading config.yaml.
    Used by the unit tests so they do not depend on the real config file.
    """
    return ToolConfig(model=ModelConfig(model="ollama_chat/llama3.1:8b", temperature=0.7))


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

def test_tool_messages_contain_prompt_and_instructions():
    """
    Input: a prompt.
    Output: passes if the system message holds the answering instructions and the user message is the prompt.
    """
    messages = build_tool_messages("What is a decorator?")

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "draft_answer" in messages[0]["content"]
    assert messages[1]["content"] == "What is a decorator?"


# ---------------------------------------------------------------
# Response schema
# ---------------------------------------------------------------

def test_tool_schema_requires_draft_answer():
    """
    Input: none.
    Output: passes if the schema has one required string field, draft_answer.
    """
    schema = build_tool_response_schema()

    assert schema["properties"]["draft_answer"]["type"] == "string"
    assert schema["required"] == ["draft_answer"]


# ---------------------------------------------------------------
# Node (LLM call mocked)
# ---------------------------------------------------------------

def test_run_tool_returns_output_and_usage():
    """
    Input: a state with a question; call_llm replaced by a fake answer.
    Output: passes if run_tool returns ToolOutput (question as prompt + fake draft) and the call's usage.
    Checks the node's wiring without needing a running model.
    """
    fake_result = LLMCallResult(
        text='{"draft_answer": "Paris"}',
        parsed={"draft_answer": "Paris"},
        usage=FAKE_USAGE,
    )
    state = AgentState(question="What is the capital of France?")

    with patch("src.nodes.tool.tool.call_llm", return_value=fake_result) as fake_call_llm:
        tool_output, tool_usage = run_tool(state, make_test_tool_config(), make_test_llm_settings())

    assert tool_output == ToolOutput(current_prompt="What is the capital of France?", draft_answer="Paris")
    assert tool_usage == FAKE_USAGE
    call_arguments = fake_call_llm.call_args.kwargs
    assert call_arguments["json_schema"]["required"] == ["draft_answer"]
    assert call_arguments["messages"][1]["content"] == "What is the capital of France?"


def test_run_tool_does_not_change_state():
    """
    Input: a fresh state; call_llm replaced by a fake answer.
    Output: passes if the state is unchanged after run_tool.
    Checks the rule that nodes only read state and only loop.py writes to it.
    """
    fake_result = LLMCallResult(text="", parsed={"draft_answer": "Paris"}, usage=FAKE_USAGE)
    state = AgentState(question="What is the capital of France?")

    with patch("src.nodes.tool.tool.call_llm", return_value=fake_result):
        run_tool(state, make_test_tool_config(), make_test_llm_settings())

    assert state.tool is None
    assert state.history == []


# ---------------------------------------------------------------
# Loop branching (router and tool mocked)
# ---------------------------------------------------------------

def test_loop_runs_tool_for_direct_response():
    """
    Input: router forced to return direct_response; tool, grader, producer and verifier replaced by fakes.
    Output: passes if the loop runs the tool, stores state.tool, and the tool's history entry follows the router's.
    """
    fake_router_output = RouterOutput(route=DIRECT_RESPONSE_ROUTE, reason="general question")
    fake_tool_output = ToolOutput(current_prompt="What is the capital of France?", draft_answer="Paris")
    fake_grader_output = GraderOutput(score=1.0, is_passed=True, reason="correct")
    fake_producer_output = ProducerOutput(final_answer="Paris")
    fake_verifier_output = VerifierOutput(is_passed=True, reason="correct")

    with patch("src.loop.run_router", return_value=(fake_router_output, FAKE_USAGE)):
        with patch("src.loop.run_tool", return_value=(fake_tool_output, FAKE_USAGE)) as fake_run_tool:
            with patch("src.loop.run_grader", return_value=(fake_grader_output, FAKE_USAGE)):
                with patch("src.loop.run_producer", return_value=(fake_producer_output, FAKE_USAGE)):
                    with patch("src.loop.run_verifier", return_value=(fake_verifier_output, FAKE_USAGE)):
                        state = run_loop("What is the capital of France?", load_config(CONFIG_FILE_PATH))

    assert fake_run_tool.call_count == 1
    assert state.tool == fake_tool_output
    assert state.history[0].node == ROUTER_NODE
    assert state.history[1].node == TOOL_NODE
    assert state.history[1].usage == FAKE_USAGE


def test_loop_skips_tool_for_vector_search():
    """
    Input: router forced to return vector_search; tool replaced by a fake.
    Output: passes if the loop does not run the tool and history has only the router.
    vector_search is not built in Phase 1.
    """
    fake_router_output = RouterOutput(route=VECTOR_SEARCH_ROUTE, reason="needs internal documents")

    with patch("src.loop.run_router", return_value=(fake_router_output, FAKE_USAGE)):
        with patch("src.loop.run_tool") as fake_run_tool:
            state = run_loop("What is our leave policy?", load_config(CONFIG_FILE_PATH))

    assert fake_run_tool.call_count == 0
    assert state.tool is None
    assert len(state.history) == 1
    assert state.history[0].node == ROUTER_NODE


# ---------------------------------------------------------------
# Live (real Ollama call, skipped if Ollama is not running)
# ---------------------------------------------------------------

@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
def test_live_tool_drafts_an_answer():
    """
    Input: a simple factual question and the real config.
    Output: passes if the real model drafts a non-empty answer mentioning Paris and usage is recorded.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = AgentState(question="What is the capital of France?")

    tool_output, tool_usage = run_tool(state, app_config.tool, app_config.llm)

    assert tool_output.current_prompt == "What is the capital of France?"
    assert "paris" in tool_output.draft_answer.lower()
    assert tool_usage.output_tokens > 0
