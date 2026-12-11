import os
import urllib.request
from unittest.mock import patch

import pytest

from src.common.constants import DIRECT_RESPONSE_ROUTE, GRADER_NODE, ROUTER_NODE, TOOL_NODE
from src.common.config_args import GraderConfig, LLMSettings, ModelConfig, load_config
from src.llm_client import LLMCallResult, LLMUsage
from src.loop import run_loop
from src.nodes.grader.grader import run_grader
from src.nodes.grader.llm_prompt import build_grader_messages
from src.nodes.grader.llm_response import build_grader_response_schema
from src.nodes.grader.output import GraderOutput
from src.nodes.producer.output import ProducerOutput
from src.nodes.router.output import RouterOutput
from src.nodes.tool.output import ToolOutput
from src.nodes.verifier.output import VerifierOutput
from src.state import AgentState


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")

FAKE_USAGE = LLMUsage(model="ollama_chat/llama3.1:8b", input_tokens=200, output_tokens=30, cost_usd=0.0, latency_seconds=0.4)


def make_test_grader_config():
    """
    Input: none.
    Output: a GraderConfig with a local model and pass_threshold 0.7, built without reading config.yaml.
    Used by the unit tests so they do not depend on the real config file.
    """
    return GraderConfig(model=ModelConfig(model="ollama_chat/llama3.1:8b", temperature=0), pass_threshold=0.7)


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


def make_state_with_draft(question, draft_answer):
    """
    Input: a question and a draft answer.
    Output: an AgentState whose tool output holds that draft, as if the tool had run.
    Lets grader tests start from the point where the grader normally runs.
    """
    state = AgentState(question=question)
    state.tool = ToolOutput(current_prompt=question, draft_answer=draft_answer)
    return state


def run_grader_with_fake_score(score):
    """
    Input: the score the fake LLM should return.
    Output: the GraderOutput run_grader produces from that score (pass_threshold 0.7).
    Used by the pass/fail threshold tests.
    """
    fake_result = LLMCallResult(text="", parsed={"score": score, "reason": "test reason"}, usage=FAKE_USAGE)
    state = make_state_with_draft("What is the capital of France?", "Paris")

    with patch("src.nodes.grader.grader.call_llm", return_value=fake_result):
        grader_output, grader_usage = run_grader(state, make_test_grader_config(), make_test_llm_settings())

    return grader_output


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

def test_grader_messages_contain_question_draft_and_rubric():
    """
    Input: a question and a draft.
    Output: passes if the system message holds the rubric and the user message holds both question and draft.
    """
    messages = build_grader_messages("What is the capital of France?", "Paris")

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "Score the draft from 0.0 to 1.0" in messages[0]["content"]
    assert "Question: What is the capital of France?" in messages[1]["content"]
    assert "Draft answer: Paris" in messages[1]["content"]


# ---------------------------------------------------------------
# Response schema
# ---------------------------------------------------------------

def test_grader_schema_requires_score_between_0_and_1_and_reason():
    """
    Input: none.
    Output: passes if the schema requires score (number, 0 to 1) and reason (string).
    """
    schema = build_grader_response_schema()

    assert schema["properties"]["score"]["type"] == "number"
    assert schema["properties"]["score"]["minimum"] == 0
    assert schema["properties"]["score"]["maximum"] == 1
    assert schema["properties"]["reason"]["type"] == "string"
    assert schema["required"] == ["score", "reason"]


# ---------------------------------------------------------------
# Node (LLM call mocked)
# ---------------------------------------------------------------

def test_run_grader_returns_output_and_usage():
    """
    Input: a state with a draft; call_llm replaced by a fake score and reason.
    Output: passes if run_grader returns GraderOutput with that score/reason and the call's usage,
            and sends both question and draft to the LLM.
    """
    fake_result = LLMCallResult(text="", parsed={"score": 1.0, "reason": "correct"}, usage=FAKE_USAGE)
    state = make_state_with_draft("What is the capital of France?", "Paris")

    with patch("src.nodes.grader.grader.call_llm", return_value=fake_result) as fake_call_llm:
        grader_output, grader_usage = run_grader(state, make_test_grader_config(), make_test_llm_settings())

    assert grader_output == GraderOutput(score=1.0, is_passed=True, reason="correct")
    assert grader_usage == FAKE_USAGE
    user_message = fake_call_llm.call_args.kwargs["messages"][1]["content"]
    assert "What is the capital of France?" in user_message
    assert "Paris" in user_message


def test_score_above_threshold_passes():
    """
    Input: fake score 0.9 with pass_threshold 0.7.
    Output: passes if is_passed is True.
    """
    assert run_grader_with_fake_score(0.9).is_passed is True


def test_score_equal_to_threshold_passes():
    """
    Input: fake score 0.7 with pass_threshold 0.7.
    Output: passes if is_passed is True (the threshold uses >=).
    """
    assert run_grader_with_fake_score(0.7).is_passed is True


def test_score_below_threshold_fails():
    """
    Input: fake score 0.4 with pass_threshold 0.7.
    Output: passes if is_passed is False.
    """
    assert run_grader_with_fake_score(0.4).is_passed is False


def test_run_grader_without_draft_raises_clear_error():
    """
    Input: a state where the tool has not run (state.tool is None).
    Output: passes if run_grader raises ValueError mentioning the missing draft.
    """
    state = AgentState(question="What is the capital of France?")

    with pytest.raises(ValueError, match="tool has not run"):
        run_grader(state, make_test_grader_config(), make_test_llm_settings())


def test_run_grader_does_not_change_state():
    """
    Input: a state with a draft; call_llm replaced by a fake answer.
    Output: passes if state.grader and history are unchanged after run_grader.
    Checks the rule that nodes only read state and only loop.py writes to it.
    """
    fake_result = LLMCallResult(text="", parsed={"score": 1.0, "reason": "correct"}, usage=FAKE_USAGE)
    state = make_state_with_draft("What is the capital of France?", "Paris")

    with patch("src.nodes.grader.grader.call_llm", return_value=fake_result):
        run_grader(state, make_test_grader_config(), make_test_llm_settings())

    assert state.grader is None
    assert state.history == []


# ---------------------------------------------------------------
# Loop (router, tool and grader mocked)
# ---------------------------------------------------------------

def test_loop_runs_grader_after_tool():
    """
    Input: router forced to direct_response; tool, grader, producer and verifier replaced by fakes.
    Output: passes if history starts router, tool, grader in that order and state.grader is stored.
    """
    fake_router_output = RouterOutput(route=DIRECT_RESPONSE_ROUTE, reason="general question")
    fake_tool_output = ToolOutput(current_prompt="What is the capital of France?", draft_answer="Paris")
    fake_grader_output = GraderOutput(score=1.0, is_passed=True, reason="correct")
    fake_producer_output = ProducerOutput(final_answer="Paris")
    fake_verifier_output = VerifierOutput(is_passed=True, reason="correct")

    with patch("src.loop.run_router", return_value=(fake_router_output, FAKE_USAGE)):
        with patch("src.loop.run_tool", return_value=(fake_tool_output, FAKE_USAGE)):
            with patch("src.loop.run_grader", return_value=(fake_grader_output, FAKE_USAGE)):
                with patch("src.loop.run_producer", return_value=(fake_producer_output, FAKE_USAGE)):
                    with patch("src.loop.run_verifier", return_value=(fake_verifier_output, FAKE_USAGE)):
                        state = run_loop("What is the capital of France?", load_config(CONFIG_FILE_PATH))

    assert state.grader == fake_grader_output
    assert state.history[0].node == ROUTER_NODE
    assert state.history[1].node == TOOL_NODE
    assert state.history[2].node == GRADER_NODE


# ---------------------------------------------------------------
# Live (real Ollama call, skipped if Ollama is not running)
# ---------------------------------------------------------------

@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
def test_live_grader_passes_correct_draft():
    """
    Input: a correct short draft ("Paris") and the real config.
    Output: passes if the real model gives it a passing score.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = make_state_with_draft("What is the capital of France?", "Paris")

    grader_output, grader_usage = run_grader(state, app_config.grader, app_config.llm)

    assert grader_output.is_passed is True
    assert grader_output.reason != ""


@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
def test_live_grader_fails_wrong_draft():
    """
    Input: a wrong draft ("Berlin") and the real config.
    Output: passes if the real model gives it a failing score.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = make_state_with_draft("What is the capital of France?", "Berlin")

    grader_output, grader_usage = run_grader(state, app_config.grader, app_config.llm)

    assert grader_output.is_passed is False
