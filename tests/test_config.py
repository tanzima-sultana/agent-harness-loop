import os

import pytest
import yaml

from src.config import EvalQuestionsConfig, load_config


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")


def test_load_config_reads_eval_questions_section():
    """
    Input: the real config/config.yaml.
    Output: passes if eval_questions is loaded as an EvalQuestionsConfig with the expected value types.
    Checks the new eval_questions section is read at startup.
    """
    app_config = load_config(CONFIG_FILE_PATH)

    assert isinstance(app_config.eval_questions, EvalQuestionsConfig)
    assert isinstance(app_config.eval_questions.questions_file_path, str)
    assert isinstance(app_config.eval_questions.number_of_questions, int)
    assert isinstance(app_config.eval_questions.random_seed, int)


def test_load_config_without_eval_questions_section_raises_clear_error(tmp_path):
    """
    Input: a copy of config.yaml with the eval_questions section removed.
    Output: passes if load_config raises ValueError naming eval_questions.
    Checks a missing section is caught at startup with a clear message.
    """
    with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as config_file:
        raw_config = yaml.safe_load(config_file)
    del raw_config["eval_questions"]

    broken_config_file_path = tmp_path / "config.yaml"
    with open(broken_config_file_path, "w", encoding="utf-8") as broken_config_file:
        yaml.safe_dump(raw_config, broken_config_file)

    with pytest.raises(ValueError, match="eval_questions"):
        load_config(str(broken_config_file_path))


def test_load_config_without_number_of_questions_raises_clear_error(tmp_path):
    """
    Input: a copy of config.yaml with eval_questions.number_of_questions removed.
    Output: passes if load_config raises ValueError naming eval_questions.number_of_questions.
    Checks a missing setting inside the section is caught with a clear message.
    """
    with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as config_file:
        raw_config = yaml.safe_load(config_file)
    del raw_config["eval_questions"]["number_of_questions"]

    broken_config_file_path = tmp_path / "config.yaml"
    with open(broken_config_file_path, "w", encoding="utf-8") as broken_config_file:
        yaml.safe_dump(raw_config, broken_config_file)

    with pytest.raises(ValueError, match="eval_questions.number_of_questions"):
        load_config(str(broken_config_file_path))
