import json
import os
import sys
from unittest.mock import patch

import pytest
import yaml

import main as main_module
from main import build_question_result, pick_eval_questions, read_eval_questions_file
from src.common.config_args import load_config
from src.common.constants import (
    GRADE_FAILURE_RETRY_NODE,
    GRADER_NODE,
    PRODUCER_NODE,
    ROUTER_NODE,
    STOP_REASON_VERIFIED,
    VERIFIER_NODE,
)
from src.llm_client import LLMUsage
from src.loop import run_loop
from src.nodes.grade_failure_retry.output import GradeFailureRetryOutput
from src.nodes.grader.output import GraderOutput
from src.nodes.producer.output import ProducerOutput
from src.nodes.router.output import RouterOutput
from src.nodes.verifier.output import VerifierOutput
from src.rag_stage import AnswerBlock, AnswerEvalBlock, ContextBlock, PromptBlock, QueryBlock, RetrieveEvalBlock
from src.state import AgentState, HistoryEntry


REPO_ROOT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_FILE_PATH = os.path.join(REPO_ROOT_PATH, "config", "config.yaml")

TEST_QUESTIONS = [
    {"question_id": "id_1", "question": "question one"},
    {"question_id": "id_2", "question": "question two"},
    {"question_id": "id_3", "question": "question three"},
    {"question_id": "id_4", "question": "question four"},
    {"question_id": "id_5", "question": "question five"},
]


# ---------------------------------------------------------------
# Reading the eval questions file
# ---------------------------------------------------------------

def test_read_eval_questions_file_reads_real_file():
    """
    Input: the real eval questions file.
    Output: passes if metadata has the hashes and each question has an id and text.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    questions_file_path = os.path.join(REPO_ROOT_PATH, app_config.eval_questions.questions_file_path)

    metadata, questions = read_eval_questions_file(questions_file_path)

    assert "build_hash" in metadata
    assert "setup_hash" in metadata
    assert len(questions) > 0
    for question in questions:
        assert "question_id" in question
        assert "question" in question


def test_read_eval_questions_file_missing_file_raises_clear_error(tmp_path):
    """
    Input: a missing file path.
    Output: passes if FileNotFoundError names the file.
    """
    missing_file_path = str(tmp_path / "missing.json")

    with pytest.raises(FileNotFoundError, match="missing.json"):
        read_eval_questions_file(missing_file_path)


def test_read_eval_questions_file_without_questions_raises_clear_error(tmp_path):
    """
    Input: a file with no questions list.
    Output: passes if ValueError mentions 'questions'.
    """
    broken_file_path = tmp_path / "broken.json"
    with open(broken_file_path, "w", encoding="utf-8") as broken_file:
        json.dump({"metadata": {}}, broken_file)

    with pytest.raises(ValueError, match="questions"):
        read_eval_questions_file(str(broken_file_path))


# ---------------------------------------------------------------
# Picking questions
# ---------------------------------------------------------------

def test_pick_eval_questions_returns_requested_number():
    """
    Input: 5 questions, pick 3.
    Output: passes if 3 different questions from the list are returned.
    """
    picked_questions = pick_eval_questions(TEST_QUESTIONS, 3, 42)

    assert len(picked_questions) == 3
    picked_question_ids = []
    for picked_question in picked_questions:
        assert picked_question in TEST_QUESTIONS
        picked_question_ids.append(picked_question["question_id"])
    assert len(set(picked_question_ids)) == 3


def test_pick_eval_questions_same_seed_picks_same_questions():
    """
    Input: the same pick made twice.
    Output: passes if both picks are identical.
    """
    first_pick = pick_eval_questions(TEST_QUESTIONS, 3, 42)
    second_pick = pick_eval_questions(TEST_QUESTIONS, 3, 42)

    assert first_pick == second_pick


def test_pick_eval_questions_too_many_raises_clear_error():
    """
    Input: 5 questions, pick 6.
    Output: passes if ValueError says the file has only 5.
    """
    with pytest.raises(ValueError, match="only 5"):
        pick_eval_questions(TEST_QUESTIONS, 6, 42)


# ---------------------------------------------------------------
# Loop: creates the state
# ---------------------------------------------------------------

def test_run_loop_creates_state_with_question_id_and_question():
    """
    Input: a question id and question; the router mocked to stop as out of scope.
    Output: passes if the state holds the question id and question.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    fake_router_output = RouterOutput(route="direct_response", reason="general question")

    with patch("src.loop.run_router", return_value=(fake_router_output, None)):
        state = run_loop("id_1", "question one", app_config)

    assert state.question_id == "id_1"
    assert state.question == "question one"


# ---------------------------------------------------------------
# Results file
# ---------------------------------------------------------------

FAKE_USAGE = LLMUsage(model="ollama_chat/llama3.1:8b", input_tokens=100, output_tokens=10, cost_usd=0.5, latency_seconds=1.0)


def make_finished_state():
    """
    Input: none.
    Output: an AgentState whose history has router, failed grader, query rewrite, passed grader, producer, verifier.
    """
    state = AgentState(question_id="id_1", question="question one")
    state.router = RouterOutput(route="vector_search", reason="needs documents")
    history_items = [
        (ROUTER_NODE, 0, state.router, FAKE_USAGE, 1.0),
        (GRADER_NODE, 0, GraderOutput(retrieve_eval=RetrieveEvalBlock(relevance_score=0.2), is_passed=False, reason="off topic"), FAKE_USAGE, 2.0),
        (GRADE_FAILURE_RETRY_NODE, 0, GradeFailureRetryOutput(query=QueryBlock(question_id="id_1", question="question one", search_query="rewritten query"), reason="retry"), FAKE_USAGE, 3.0),
        (GRADER_NODE, 1, GraderOutput(retrieve_eval=RetrieveEvalBlock(relevance_score=0.9), is_passed=True, reason="good"), FAKE_USAGE, 4.0),
        (PRODUCER_NODE, 0, ProducerOutput(context=ContextBlock(context_text="c", chunk_ids=["a"]), prompt=PromptBlock(system_prompt="s", user_prompt="u"), answer=AnswerBlock(answer_text="the answer")), FAKE_USAGE, 5.0),
        (VERIFIER_NODE, 0, VerifierOutput(answer_eval=AnswerEvalBlock(groundedness_score=1.0, relevance_score=0.8), is_passed=True, reason="grounded"), FAKE_USAGE, 6.0),
    ]
    for node_name, attempt, output, usage, elapsed_seconds in history_items:
        state.history.append(HistoryEntry(node=node_name, attempt=attempt, output=output, usage=usage, elapsed_seconds=elapsed_seconds))
    state.loop.grade_failure_retry_count = 1
    state.loop.stop_reason = STOP_REASON_VERIFIED
    state.output = "the answer"
    return state


def test_build_question_result_keeps_every_retry():
    """
    Input: a finished state with one query rewrite.
    Output: passes if queries, grader runs, answers, verifier runs and totals are all recorded.
    """
    question_result = build_question_result(make_finished_state())

    assert question_result["question_id"] == "id_1"
    assert question_result["output"] == "the answer"
    assert question_result["stop_reason"] == STOP_REASON_VERIFIED
    assert question_result["route"] == "vector_search"
    assert question_result["search_queries"] == ["question one", "rewritten query"]
    assert question_result["grader_runs"][0]["search_query"] == "question one"
    assert question_result["grader_runs"][0]["is_passed"] is False
    assert question_result["grader_runs"][1]["search_query"] == "rewritten query"
    assert question_result["grader_runs"][1]["relevance_score"] == 0.9
    assert question_result["answers"] == [{"attempt": 0, "answer": "the answer"}]
    assert question_result["verifier_runs"][0]["groundedness_score"] == 1.0
    assert question_result["total_seconds"] == 6.0
    assert question_result["total_input_tokens"] == 600
    assert question_result["total_output_tokens"] == 60
    assert question_result["total_cost_usd"] == 3.0


def test_main_writes_results_file(tmp_path):
    """
    Input: main() with run_loop mocked and results.directory pointed at a temp folder.
    Output: passes if one results file is written with metadata and one entry per picked question.
    """
    with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as config_file:
        raw_config = yaml.safe_load(config_file)
    raw_config["results"]["directory"] = str(tmp_path / "results")
    test_config_file_path = tmp_path / "config.yaml"
    with open(test_config_file_path, "w", encoding="utf-8") as test_config_file:
        yaml.safe_dump(raw_config, test_config_file)

    with patch.object(sys, "argv", ["main.py", "--config", str(test_config_file_path)]):
        with patch("main.run_loop", return_value=make_finished_state()):
            main_module.main()

    results_file_names = os.listdir(tmp_path / "results")
    assert len(results_file_names) == 1
    with open(tmp_path / "results" / results_file_names[0], "r", encoding="utf-8") as results_file:
        run_result = json.load(results_file)
    assert run_result["metadata"]["setup_hash"] != ""
    assert run_result["metadata"]["random_seed"] == raw_config["eval_questions"]["random_seed"]
    assert "producer" in run_result["metadata"]["models"]
    assert len(run_result["questions"]) == raw_config["eval_questions"]["number_of_questions"]
