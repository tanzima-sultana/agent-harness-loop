import os

import pytest
import yaml

from src.common.config_args import EvalQuestionsConfig, load_config


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")


def test_load_config_reads_eval_questions_section():
    """
    Input: the real config.yaml.
    Output: passes if eval_questions loads with the expected types.
    """
    app_config = load_config(CONFIG_FILE_PATH)

    assert isinstance(app_config.eval_questions, EvalQuestionsConfig)
    assert isinstance(app_config.eval_questions.questions_file_path, str)
    assert isinstance(app_config.eval_questions.number_of_questions, int)
    assert isinstance(app_config.eval_questions.random_seed, int)


def test_load_config_without_eval_questions_section_raises_clear_error(tmp_path):
    """
    Input: config without the eval_questions section.
    Output: passes if ValueError names eval_questions.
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
    Input: config without eval_questions.number_of_questions.
    Output: passes if ValueError names that setting.
    """
    with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as config_file:
        raw_config = yaml.safe_load(config_file)
    del raw_config["eval_questions"]["number_of_questions"]

    broken_config_file_path = tmp_path / "config.yaml"
    with open(broken_config_file_path, "w", encoding="utf-8") as broken_config_file:
        yaml.safe_dump(raw_config, broken_config_file)

    with pytest.raises(ValueError, match="eval_questions.number_of_questions"):
        load_config(str(broken_config_file_path))
