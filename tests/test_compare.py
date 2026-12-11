import json
import sys
from unittest.mock import patch

import pytest
import yaml

import compare as compare_module
from compare import match_questions, read_compare_config, read_questions_json_file


AGENT_QUESTIONS = [
    {
        "question_id": "id_2", "question": "question two", "output": "agent answer two",
        "stop_reason": "verified", "route": "vector_search",
        "grade_failure_retry_count": 0, "verify_failure_retry_count": 0,
        "search_queries": ["question two"],
        "grader_runs": [{"attempt": 0, "search_query": "question two", "relevance_score": 0.7, "is_passed": True, "reason": "good"}],
        "answers": [{"attempt": 0, "answer": "agent answer two"}],
        "verifier_runs": [{"attempt": 0, "groundedness_score": 1.0, "relevance_score": 0.9, "is_passed": True, "reason": "grounded"}],
        "total_seconds": 30.0, "total_input_tokens": 100, "total_output_tokens": 10, "total_cost_usd": 0.0,
    },
]
RAG_QUESTIONS = [
    {
        "question_id": "id_1", "question": "question one", "ground_truth_answer": "truth one",
        "generated_answer": "rag answer one", "answer_eval": {"correctness": 0.0},
    },
    {
        "question_id": "id_2", "question": "question two", "ground_truth_answer": "truth two",
        "generated_answer": "rag answer two",
        "answer_eval": {"correctness": 1.0, "faithfulness": 1.0, "relevance": 1.0},
        "latency": {"total_seconds": 2.5},
        "query_model": {"llm_model": "query-model", "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "cache_hit": True},
        "answer_model": {"llm_model": "answer-model", "input_tokens": 50, "output_tokens": 5, "cost_usd": 0.01, "cache_hit": False},
        "cost_usd": 0.01,
    },
]


def write_json_file(file_path, content):
    """
    Input: a path and the content to write.
    Output: none; writes the content as JSON.
    """
    with open(file_path, "w", encoding="utf-8") as json_file:
        json.dump(content, json_file)


# ---------------------------------------------------------------
# Reading files
# ---------------------------------------------------------------

def test_read_compare_config_returns_both_paths(tmp_path):
    """
    Input: a compare config with both paths.
    Output: passes if both paths are returned.
    """
    config_file_path = tmp_path / "compare_config.yaml"
    with open(config_file_path, "w", encoding="utf-8") as config_file:
        yaml.safe_dump({"results_file_path": "r.json", "answer_evals_file_path": "a.json"}, config_file)

    assert read_compare_config(str(config_file_path)) == ("r.json", "a.json")


def test_read_compare_config_missing_key_raises_clear_error(tmp_path):
    """
    Input: a compare config without answer_evals_file_path.
    Output: passes if ValueError names the missing key.
    """
    config_file_path = tmp_path / "compare_config.yaml"
    with open(config_file_path, "w", encoding="utf-8") as config_file:
        yaml.safe_dump({"results_file_path": "r.json"}, config_file)

    with pytest.raises(ValueError, match="answer_evals_file_path"):
        read_compare_config(str(config_file_path))


def test_read_questions_json_file_missing_file_raises_clear_error(tmp_path):
    """
    Input: a path to a file that does not exist.
    Output: passes if FileNotFoundError names the file label.
    """
    with pytest.raises(FileNotFoundError, match="Results"):
        read_questions_json_file(str(tmp_path / "missing.json"), "Results")


# ---------------------------------------------------------------
# Matching
# ---------------------------------------------------------------

def test_match_questions_keeps_only_questions_the_agent_ran():
    """
    Input: one agent question and two RAG questions.
    Output: passes if only the matching pair is returned.
    """
    question_pairs = match_questions(AGENT_QUESTIONS, RAG_QUESTIONS)

    assert len(question_pairs) == 1
    assert question_pairs[0][0]["question_id"] == "id_2"
    assert question_pairs[0][1]["question_id"] == "id_2"


def test_match_questions_unknown_id_raises_clear_error():
    """
    Input: an agent question whose id is not in the RAG questions.
    Output: passes if ValueError names the id.
    """
    unknown_agent_question = dict(AGENT_QUESTIONS[0])
    unknown_agent_question["question_id"] = "id_9"

    with pytest.raises(ValueError, match="id_9"):
        match_questions([unknown_agent_question], RAG_QUESTIONS)


# ---------------------------------------------------------------
# Printing
# ---------------------------------------------------------------

def test_main_prints_both_answers_and_both_score_sets(tmp_path, capsys):
    """
    Input: a results file and an answer evals file, run through compare.main().
    Output: passes if the printout has the ground truth, both answers, both score sets, and not the question the agent did not run.
    """
    results_file_path = tmp_path / "results.json"
    answer_evals_file_path = tmp_path / "answer_evals.json"
    write_json_file(results_file_path, {"metadata": {"build_hash": "b1", "setup_hash": "s1"}, "questions": AGENT_QUESTIONS})
    write_json_file(answer_evals_file_path, {"metadata": {"build_hash": "b1", "setup_hash": "s1"}, "questions": RAG_QUESTIONS})
    config_file_path = tmp_path / "compare_config.yaml"
    with open(config_file_path, "w", encoding="utf-8") as config_file:
        yaml.safe_dump({"results_file_path": str(results_file_path), "answer_evals_file_path": str(answer_evals_file_path)}, config_file)

    with patch.object(sys, "argv", ["compare.py", "--config", str(config_file_path)]):
        compare_module.main()

    printed = capsys.readouterr().out
    assert "Ground truth: truth two" in printed
    assert "answer: rag answer two" in printed
    assert "output: agent answer two" in printed
    assert "answer_eval: correctness 1.0, faithfulness 1.0, relevance 1.0" in printed
    assert "groundedness 1.0, relevance 0.9, passed" in printed
    assert "question one" not in printed
