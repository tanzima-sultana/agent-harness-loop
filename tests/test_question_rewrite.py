import dataclasses
import os
import urllib.request
from unittest.mock import patch

import pytest

from src.common.config_args import LLMSettings, ModelConfig, QuestionRewriteConfig, load_config
from src.common.constants import CACHE_NODE, QUESTION_REWRITE_NODE
from src.llm_client import LLMCallResult, LLMUsage
from src.loop import run_loop
from src.nodes.question_rewrite.llm_prompt import build_question_rewrite_messages
from src.nodes.question_rewrite.output import QuestionRewriteOutput
from src.nodes.question_rewrite.question_rewrite import run_question_rewrite
from src.nodes.cache.output import CacheOutput
from src.state import AgentState, ChatTurn, format_chat_turns


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")

QUESTION_ID = "test_id"

FAKE_USAGE = LLMUsage(model="ollama_chat/llama3.1:8b", input_tokens=50, output_tokens=10, cost_usd=0.0, latency_seconds=0.5)

FIRST_TURN = ChatTurn(
    question="What was Amazon's net income in 2019?",
    standalone_question="What was Amazon's net income in 2019?",
    output="$11,588 million",
    stop_reason="verified",
)

# Five turns, numbered so the kept ones are easy to check
FIVE_TURNS = []
for turn_number in range(1, 6):
    FIVE_TURNS.append(ChatTurn(
        question="question " + str(turn_number),
        standalone_question="question " + str(turn_number),
        output="answer " + str(turn_number),
        stop_reason="verified",
    ))

# Cache lookup mocked as a hit, so the loop stops right after it
FAKE_CACHE_HIT_OUTPUT = CacheOutput(is_hit=True, similarity=0.99, matched_question="mocked",
                                    answer="cached answer", question_embedding=[1.0, 0.0])


def make_test_question_rewrite_config():
    """
    Input: none.
    Output: a QuestionRewriteConfig with a local Ollama model, without reading config.yaml.
    """
    return QuestionRewriteConfig(model=ModelConfig(model="ollama_chat/llama3.1:8b", temperature=0))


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
# State: chat turns and standalone question
# ---------------------------------------------------------------

def test_format_chat_turns_writes_user_and_assistant_lines():
    """
    Input: one chat turn.
    Output: passes if the text has one User line and one Assistant line.
    """
    conversation_text = format_chat_turns([FIRST_TURN])

    assert conversation_text == "User: What was Amazon's net income in 2019?\nAssistant: $11,588 million"


def test_state_standalone_question_defaults_to_question():
    """
    Input: a state created with only a question id and question.
    Output: passes if standalone_question equals the question and chat_history is empty.
    """
    state = AgentState(question_id=QUESTION_ID, question="And in 2020?")

    assert state.standalone_question == "And in 2020?"
    assert state.chat_history == []


# ---------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------

def test_messages_hold_conversation_and_latest_question():
    """
    Input: one earlier turn and a follow-up question.
    Output: passes if the user message holds the earlier turn and the follow-up.
    """
    messages = build_question_rewrite_messages("And in 2020?", [FIRST_TURN])

    assert messages[0]["role"] == "system"
    assert "You do not answer the question." in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert "User: What was Amazon's net income in 2019?" in messages[1]["content"]
    assert "Assistant: $11,588 million" in messages[1]["content"]
    assert "Latest question: And in 2020?" in messages[1]["content"]


# ---------------------------------------------------------------
# Node (LLM call mocked)
# ---------------------------------------------------------------

def test_run_question_rewrite_returns_standalone_question():
    """
    Input: a state with one earlier turn; call_llm returns a standalone question.
    Output: passes if the output holds the standalone question and reason, and the usage is returned.
    """
    fake_result = LLMCallResult(
        text="",
        parsed={"standalone_question": "What was Amazon's net income in 2020?", "reason": "adds company and metric"},
        usage=FAKE_USAGE,
    )
    state = AgentState(question_id=QUESTION_ID, question="And in 2020?", chat_history=[FIRST_TURN])

    with patch("src.nodes.question_rewrite.question_rewrite.call_llm", return_value=fake_result) as fake_call_llm:
        question_rewrite_output, question_rewrite_usage = run_question_rewrite(
            state, make_test_question_rewrite_config(), make_test_llm_settings()
        )

    assert question_rewrite_output == QuestionRewriteOutput(
        standalone_question="What was Amazon's net income in 2020?", reason="adds company and metric",
    )
    assert question_rewrite_usage == FAKE_USAGE
    call_arguments = fake_call_llm.call_args.kwargs
    assert call_arguments["json_schema"]["required"] == ["standalone_question", "reason"]


def test_run_question_rewrite_without_history_raises_clear_error():
    """
    Input: a state with no earlier turns.
    Output: passes if ValueError says the chat history is empty.
    """
    state = AgentState(question_id=QUESTION_ID, question="And in 2020?")

    with pytest.raises(ValueError, match="chat history is empty"):
        run_question_rewrite(state, make_test_question_rewrite_config(), make_test_llm_settings())


# ---------------------------------------------------------------
# Loop: chat memory (question rewrite and cache lookup mocked)
# ---------------------------------------------------------------

def test_loop_first_turn_skips_question_rewrite(tmp_path):
    """
    Input: run_loop with no chat history and the cache on (lookup mocked as a hit).
    Output: passes if question_rewrite is not called and the cache lookup gets the question unchanged.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    cache_config = dataclasses.replace(app_config.cache, enabled=True, file_path=str(tmp_path / "cache.json"))
    app_config = dataclasses.replace(app_config, cache=cache_config)

    with patch("src.loop.run_question_rewrite") as fake_run_question_rewrite:
        with patch("src.loop.run_cache_lookup", return_value=(FAKE_CACHE_HIT_OUTPUT, FAKE_USAGE)) as fake_run_cache_lookup:
            state = run_loop(QUESTION_ID, "What was Amazon's net income in 2019?", app_config)

    assert fake_run_question_rewrite.call_count == 0
    assert state.question_rewrite is None
    assert state.standalone_question == "What was Amazon's net income in 2019?"
    assert fake_run_cache_lookup.call_args[0][0].standalone_question == "What was Amazon's net income in 2019?"
    assert state.history[0].node == CACHE_NODE


def test_loop_keeps_only_last_max_turns_and_uses_standalone_question(tmp_path):
    """
    Input: run_loop with five earlier turns, chat_memory.max_turns from config.yaml and the cache on (lookup mocked as a hit).
    Output: passes if the state keeps only the last max_turns turns, question rewrite runs first,
    and the cache lookup gets the standalone question.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    cache_config = dataclasses.replace(app_config.cache, enabled=True, file_path=str(tmp_path / "cache.json"))
    app_config = dataclasses.replace(app_config, cache=cache_config)
    max_turns = app_config.chat_memory.max_turns
    fake_question_rewrite_output = QuestionRewriteOutput(standalone_question="question 5, rewritten", reason="mocked")

    with patch("src.loop.run_question_rewrite", return_value=(fake_question_rewrite_output, FAKE_USAGE)) as fake_run_question_rewrite:
        with patch("src.loop.run_cache_lookup", return_value=(FAKE_CACHE_HIT_OUTPUT, FAKE_USAGE)) as fake_run_cache_lookup:
            state = run_loop(QUESTION_ID, "and the next one?", app_config, FIVE_TURNS)

    assert len(state.chat_history) == max_turns
    expected_turns = FIVE_TURNS[-max_turns:]
    for kept_turn, expected_turn in zip(state.chat_history, expected_turns):
        assert kept_turn == expected_turn
    assert fake_run_question_rewrite.call_count == 1
    assert state.question == "and the next one?"
    assert state.standalone_question == "question 5, rewritten"
    assert fake_run_cache_lookup.call_args[0][0].standalone_question == "question 5, rewritten"
    assert state.history[0].node == QUESTION_REWRITE_NODE
    assert state.history[1].node == CACHE_NODE


def test_loop_max_turns_zero_keeps_no_history(tmp_path):
    """
    Input: run_loop with five earlier turns, chat_memory.max_turns set to 0 and the cache on (lookup mocked as a hit).
    Output: passes if no turns are kept and question rewrite is not called.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    cache_config = dataclasses.replace(app_config.cache, enabled=True, file_path=str(tmp_path / "cache.json"))
    app_config = dataclasses.replace(app_config, cache=cache_config,
                                     chat_memory=dataclasses.replace(app_config.chat_memory, max_turns=0))

    with patch("src.loop.run_question_rewrite") as fake_run_question_rewrite:
        with patch("src.loop.run_cache_lookup", return_value=(FAKE_CACHE_HIT_OUTPUT, FAKE_USAGE)):
            state = run_loop(QUESTION_ID, "and the next one?", app_config, FIVE_TURNS)

    assert state.chat_history == []
    assert fake_run_question_rewrite.call_count == 0
    assert state.standalone_question == "and the next one?"


# ---------------------------------------------------------------
# Live (real Ollama call, skipped if Ollama is not running)
# ---------------------------------------------------------------

@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running on localhost:11434")
@pytest.mark.live
def test_live_question_rewrite_fills_in_company():
    """
    Input: one earlier turn about Amazon and the follow-up "And in 2020?", with a local Ollama model.
    Output: passes if the standalone question names Amazon and 2020.
    """
    state = AgentState(question_id=QUESTION_ID, question="And in 2020?", chat_history=[FIRST_TURN])

    question_rewrite_output, question_rewrite_usage = run_question_rewrite(
        state, make_test_question_rewrite_config(), make_test_llm_settings()
    )

    assert "Amazon" in question_rewrite_output.standalone_question
    assert "2020" in question_rewrite_output.standalone_question
    assert question_rewrite_usage.input_tokens > 0
