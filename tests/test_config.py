import os

import pytest
import yaml

from src.common.config_args import CacheConfig, EvalQuestionsConfig, load_config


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


def test_load_config_reads_chat_memory_and_question_rewrite():
    """
    Input: the real config file.
    Output: passes if chat_memory.max_turns is an int of 0 or more and question_rewrite has a model.
    """
    app_config = load_config(CONFIG_FILE_PATH)

    assert isinstance(app_config.chat_memory.max_turns, int)
    assert app_config.chat_memory.max_turns >= 0
    assert app_config.question_rewrite.model.model != ""


def test_load_config_reads_cache_section():
    """
    Input: the real config file.
    Output: passes if the cache section loads with the expected types and a threshold between 0 and 1.
    """
    app_config = load_config(CONFIG_FILE_PATH)

    assert isinstance(app_config.cache, CacheConfig)
    assert isinstance(app_config.cache.enabled, bool)
    assert 0 <= app_config.cache.similarity_threshold <= 1
    assert app_config.cache.ttl_days > 0
    assert app_config.cache.file_path != ""
    assert app_config.cache.embedding_model != ""


def test_load_config_without_cache_section_raises_clear_error(tmp_path):
    """
    Input: config without the cache section.
    Output: passes if ValueError names cache.
    """
    with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as config_file:
        raw_config = yaml.safe_load(config_file)
    del raw_config["cache"]

    broken_config_file_path = tmp_path / "config.yaml"
    with open(broken_config_file_path, "w", encoding="utf-8") as broken_config_file:
        yaml.safe_dump(raw_config, broken_config_file)

    with pytest.raises(ValueError, match="cache"):
        load_config(str(broken_config_file_path))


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
