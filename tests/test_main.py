import json
import os

import pytest

from main import pick_eval_questions, read_eval_questions_file
from src.config import load_config
from src.loop import run_loop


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
    Input: the eval questions file named in config.yaml.
    Output: passes if metadata has the build and setup hash and every question has question_id and question.
    Checks the real file matches what main.py expects.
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
    Input: a path to a file that does not exist.
    Output: passes if FileNotFoundError is raised naming the file.
    """
    missing_file_path = str(tmp_path / "missing.json")

    with pytest.raises(FileNotFoundError, match="missing.json"):
        read_eval_questions_file(missing_file_path)


def test_read_eval_questions_file_without_questions_raises_clear_error(tmp_path):
    """
    Input: a JSON file with metadata but no questions list.
    Output: passes if ValueError is raised mentioning 'questions'.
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
    Input: 5 test questions, pick 3.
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
    Input: the same questions, count and seed, picked twice.
    Output: passes if both picks are identical.
    Checks runs are repeatable.
    """
    first_pick = pick_eval_questions(TEST_QUESTIONS, 3, 42)
    second_pick = pick_eval_questions(TEST_QUESTIONS, 3, 42)

    assert first_pick == second_pick


def test_pick_eval_questions_too_many_raises_clear_error():
    """
    Input: 5 test questions, pick 6.
    Output: passes if ValueError is raised saying how many the file has.
    """
    with pytest.raises(ValueError, match="only 5"):
        pick_eval_questions(TEST_QUESTIONS, 6, 42)


# ---------------------------------------------------------------
# Loop: creates the state
# ---------------------------------------------------------------

def test_run_loop_creates_state_with_question_id_and_question():
    """
    Input: a question id and question.
    Output: passes if the returned state holds them, no node has run, and history is empty.
    """
    app_config = load_config(CONFIG_FILE_PATH)

    state = run_loop("id_1", "question one", app_config)

    assert state.question_id == "id_1"
    assert state.question == "question one"
    assert state.router is None
    assert state.tool is None
    assert state.history == []
