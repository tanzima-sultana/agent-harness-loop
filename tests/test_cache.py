import dataclasses
import json
import os
import time
from unittest.mock import patch

import pytest

from src.common.config_args import CacheConfig, LLMSettings, load_config
from src.common.constants import (
    CACHE_NODE,
    STOP_REASON_CACHE_HIT,
    STOP_REASON_MAX_GRADE_FAILURE_RETRIES,
    STOP_REASON_VERIFIED,
    TOOL_NODE,
)
from src.llm_client import EmbeddingCallResult, LLMUsage
from src.loop import run_loop
from src.nodes.cache.cache import compute_cosine_similarity, read_cache_entries, run_cache_lookup, store_in_cache
from src.nodes.cache.output import CacheOutput
from src.nodes.grader.output import GraderOutput
from src.nodes.producer.output import ProducerOutput
from src.nodes.tool.output import ToolOutput
from src.nodes.verifier.output import VerifierOutput
from src.rag_stage import AnswerBlock, AnswerEvalBlock, ContextBlock, PromptBlock, RetrieveBlock, RetrieveEvalBlock
from src.state import AgentState


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml")

EMBEDDING_MODEL = "openai/text-embedding-3-small"

FAKE_USAGE = LLMUsage(model=EMBEDDING_MODEL, input_tokens=10, output_tokens=0, cost_usd=0.0001, latency_seconds=0.1)


def make_test_cache_config(cache_file_path):
    """
    Input: path to a cache file in a temp folder.
    Output: a CacheConfig with the cache on, threshold 0.95 and a 30 day TTL, without reading config.yaml.
    """
    return CacheConfig(
        enabled=True,
        similarity_threshold=0.95,
        ttl_days=30,
        file_path=str(cache_file_path),
        embedding_model=EMBEDDING_MODEL,
    )


def make_test_llm_settings():
    """
    Input: none.
    Output: LLMSettings with test values and no provider extras.
    """
    return LLMSettings(timeout_seconds=10, num_retries=0, providers={})


def write_cache_file(cache_file_path, cache_entries):
    """
    Input: path to the cache file and the entries to write.
    Output: none; writes the entries in the cache file format.
    """
    with open(cache_file_path, "w", encoding="utf-8") as cache_file:
        json.dump({"entries": cache_entries}, cache_file)


def make_cache_entry(standalone_question, answer, embedding, created_at):
    """
    Input: the cached question, its answer, its embedding and when it was stored.
    Output: one cache entry dict, as store_in_cache writes it.
    """
    return {
        "question_id": "cached_id",
        "question": standalone_question,
        "standalone_question": standalone_question,
        "answer": answer,
        "embedding_model": EMBEDDING_MODEL,
        "created_at": created_at,
        "created_at_text": "",
        "embedding": embedding,
    }


# ---------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------

def test_cosine_similarity_of_same_vector_is_one():
    """
    Input: a vector compared with itself.
    Output: passes if the similarity is 1.0.
    """
    assert compute_cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_cosine_similarity_of_orthogonal_vectors_is_zero():
    """
    Input: two vectors at a right angle.
    Output: passes if the similarity is 0.0.
    """
    assert compute_cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_similarity_of_different_lengths_raises_error():
    """
    Input: two vectors of different lengths.
    Output: passes if ValueError is raised.
    """
    with pytest.raises(ValueError):
        compute_cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])


# ---------------------------------------------------------------
# Lookup (embedding call mocked)
# ---------------------------------------------------------------

def test_lookup_returns_hit_when_similarity_reaches_threshold(tmp_path):
    """
    Input: a cache with one fresh entry whose embedding matches the question's.
    Output: passes if the lookup is a hit with the cached answer.
    """
    cache_file_path = tmp_path / "cache.json"
    write_cache_file(cache_file_path, [make_cache_entry("cached question", "cached answer", [1.0, 0.0], time.time())])
    state = AgentState(question_id="id_1", question="new question")

    fake_embedding = EmbeddingCallResult(embedding=[1.0, 0.0], usage=FAKE_USAGE)
    with patch("src.nodes.cache.cache.call_embedding", return_value=fake_embedding):
        cache_output, cache_usage = run_cache_lookup(state, make_test_cache_config(cache_file_path), make_test_llm_settings())

    assert cache_output.is_hit is True
    assert cache_output.answer == "cached answer"
    assert cache_output.matched_question == "cached question"
    assert cache_output.similarity == pytest.approx(1.0)
    assert cache_usage == FAKE_USAGE


def test_lookup_returns_miss_when_similarity_is_below_threshold(tmp_path):
    """
    Input: a cache with one entry whose embedding is far from the question's.
    Output: passes if the lookup is a miss with no answer, but still names the closest question.
    """
    cache_file_path = tmp_path / "cache.json"
    write_cache_file(cache_file_path, [make_cache_entry("cached question", "cached answer", [0.0, 1.0], time.time())])
    state = AgentState(question_id="id_1", question="new question")

    fake_embedding = EmbeddingCallResult(embedding=[1.0, 0.2], usage=FAKE_USAGE)
    with patch("src.nodes.cache.cache.call_embedding", return_value=fake_embedding):
        cache_output, cache_usage = run_cache_lookup(state, make_test_cache_config(cache_file_path), make_test_llm_settings())

    assert cache_output.is_hit is False
    assert cache_output.answer == ""
    assert cache_output.matched_question == "cached question"
    assert cache_output.similarity < 0.95


def test_lookup_ignores_expired_entry(tmp_path):
    """
    Input: a cache with one matching entry stored 31 days ago (TTL is 30 days).
    Output: passes if the lookup is a miss and finds no entry.
    """
    cache_file_path = tmp_path / "cache.json"
    thirty_one_days_ago = time.time() - 31 * 24 * 60 * 60
    write_cache_file(cache_file_path, [make_cache_entry("cached question", "cached answer", [1.0, 0.0], thirty_one_days_ago)])
    state = AgentState(question_id="id_1", question="new question")

    fake_embedding = EmbeddingCallResult(embedding=[1.0, 0.0], usage=FAKE_USAGE)
    with patch("src.nodes.cache.cache.call_embedding", return_value=fake_embedding):
        cache_output, cache_usage = run_cache_lookup(state, make_test_cache_config(cache_file_path), make_test_llm_settings())

    assert cache_output.is_hit is False
    assert cache_output.matched_question == ""


def test_lookup_ignores_entry_from_another_embedding_model(tmp_path):
    """
    Input: a cache with one matching entry made by a different embedding model.
    Output: passes if the lookup is a miss and finds no entry.
    """
    cache_file_path = tmp_path / "cache.json"
    other_model_entry = make_cache_entry("cached question", "cached answer", [1.0, 0.0], time.time())
    other_model_entry["embedding_model"] = "openai/another-embedding-model"
    write_cache_file(cache_file_path, [other_model_entry])
    state = AgentState(question_id="id_1", question="new question")

    fake_embedding = EmbeddingCallResult(embedding=[1.0, 0.0], usage=FAKE_USAGE)
    with patch("src.nodes.cache.cache.call_embedding", return_value=fake_embedding):
        cache_output, cache_usage = run_cache_lookup(state, make_test_cache_config(cache_file_path), make_test_llm_settings())

    assert cache_output.is_hit is False
    assert cache_output.matched_question == ""


def test_lookup_with_no_cache_file_is_a_miss(tmp_path):
    """
    Input: a cache file path that does not exist yet.
    Output: passes if the lookup is a miss.
    """
    state = AgentState(question_id="id_1", question="new question")

    fake_embedding = EmbeddingCallResult(embedding=[1.0, 0.0], usage=FAKE_USAGE)
    with patch("src.nodes.cache.cache.call_embedding", return_value=fake_embedding):
        cache_output, cache_usage = run_cache_lookup(state, make_test_cache_config(tmp_path / "missing.json"), make_test_llm_settings())

    assert cache_output.is_hit is False
    assert cache_output.similarity == 0.0


# ---------------------------------------------------------------
# Store
# ---------------------------------------------------------------

def make_finished_state(stop_reason):
    """
    Input: the stop reason to give the state.
    Output: an AgentState with an output and a cache lookup result, as the loop leaves it.
    """
    state = AgentState(question_id="id_1", question="new question")
    state.output = "the answer"
    state.loop.stop_reason = stop_reason
    state.cache = CacheOutput(is_hit=False, similarity=0.0, matched_question="", answer="", question_embedding=[1.0, 0.0])
    return state


def test_store_writes_verified_answer(tmp_path):
    """
    Input: a verified state and a cache file in a folder that does not exist yet.
    Output: passes if the folder and file are created with one entry holding the answer and embedding.
    """
    cache_file_path = tmp_path / "cache_folder" / "cache.json"

    store_in_cache(make_finished_state(STOP_REASON_VERIFIED), make_test_cache_config(cache_file_path))

    cache_entries = read_cache_entries(str(cache_file_path))
    assert len(cache_entries) == 1
    assert cache_entries[0]["answer"] == "the answer"
    assert cache_entries[0]["standalone_question"] == "new question"
    assert cache_entries[0]["embedding"] == [1.0, 0.0]
    assert cache_entries[0]["embedding_model"] == EMBEDDING_MODEL


def test_store_refuses_answer_that_is_not_verified(tmp_path):
    """
    Input: a state that ended with max_grade_failure_retries (fallback output).
    Output: passes if ValueError is raised and no cache file is written.
    """
    cache_file_path = tmp_path / "cache.json"

    with pytest.raises(ValueError, match="verified"):
        store_in_cache(make_finished_state(STOP_REASON_MAX_GRADE_FAILURE_RETRIES), make_test_cache_config(cache_file_path))

    assert not os.path.isfile(cache_file_path)


# ---------------------------------------------------------------
# Loop (cache lookup and the nodes after it mocked)
# ---------------------------------------------------------------

FAKE_TOOL_OUTPUT = ToolOutput(retrieve=RetrieveBlock(status_state="successful", status_message=""))
PASSING_GRADE = GraderOutput(retrieve_eval=RetrieveEvalBlock(relevance_score=0.9), is_passed=True, reason="good")
FAILING_GRADE = GraderOutput(retrieve_eval=RetrieveEvalBlock(relevance_score=0.2), is_passed=False, reason="off topic")
FAKE_PRODUCER_OUTPUT = ProducerOutput(
    context=ContextBlock(context_text="c", chunk_ids=["a"]),
    prompt=PromptBlock(system_prompt="s", user_prompt="u"),
    answer=AnswerBlock(answer_text="the new answer"),
)
PASSING_VERIFICATION = VerifierOutput(
    answer_eval=AnswerEvalBlock(groundedness_score=1.0, relevance_score=1.0), is_passed=True, reason="grounded",
)
CACHE_MISS_OUTPUT = CacheOutput(is_hit=False, similarity=0.5, matched_question="cached question",
                                answer="", question_embedding=[1.0, 0.0])


def make_app_config_with_cache(cache_file_path, is_cache_enabled):
    """
    Input: path to a cache file in a temp folder, and whether the cache is on.
    Output: the real AppConfig with the cache turned on or off and pointed at that file.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    cache_config = dataclasses.replace(app_config.cache, enabled=is_cache_enabled, file_path=str(cache_file_path))
    return dataclasses.replace(app_config, cache=cache_config)


def run_loop_after_cache(app_config, grade):
    """
    Input: AppConfig and the grade every grader call returns.
    Output: the AgentState from run_loop with the cache lookup mocked as a miss and every node after it mocked.
    """
    with patch("src.loop.run_cache_lookup", return_value=(CACHE_MISS_OUTPUT, FAKE_USAGE)) as fake_run_cache_lookup:
        with patch("src.loop.run_tool", return_value=(FAKE_TOOL_OUTPUT, None)):
            with patch("src.loop.run_grader", return_value=(grade, FAKE_USAGE)):
                with patch("src.loop.run_grade_failure_retry", return_value=(None, FAKE_USAGE)):
                    with patch("src.loop.run_producer", return_value=(FAKE_PRODUCER_OUTPUT, FAKE_USAGE)):
                        with patch("src.loop.run_verifier", return_value=(PASSING_VERIFICATION, FAKE_USAGE)):
                            state = run_loop("id_1", "new question", app_config)

    return state, fake_run_cache_lookup


def test_loop_cache_hit_returns_cached_answer_and_skips_other_nodes(tmp_path):
    """
    Input: run_loop with the cache on and the lookup mocked as a hit.
    Output: passes if the output is the cached answer, the stop reason is cache_hit, and the tool never runs.
    """
    app_config = make_app_config_with_cache(tmp_path / "cache.json", True)
    fake_cache_output = CacheOutput(is_hit=True, similarity=0.99, matched_question="cached question",
                                    answer="cached answer", question_embedding=[1.0, 0.0])

    with patch("src.loop.run_cache_lookup", return_value=(fake_cache_output, FAKE_USAGE)):
        with patch("src.loop.run_tool") as fake_run_tool:
            state = run_loop("id_1", "new question", app_config)

    assert state.output == "cached answer"
    assert state.loop.stop_reason == STOP_REASON_CACHE_HIT
    assert len(state.history) == 1
    assert state.history[0].node == CACHE_NODE
    fake_run_tool.assert_not_called()


def test_loop_cache_miss_runs_full_path_and_stores_verified_answer(tmp_path):
    """
    Input: run_loop with the cache on, the lookup mocked as a miss, and the grader and verifier passing.
    Output: passes if the tool runs after the cache, the answer is verified, and it is stored with the question's embedding.
    """
    cache_file_path = tmp_path / "cache.json"
    app_config = make_app_config_with_cache(cache_file_path, True)

    state, fake_run_cache_lookup = run_loop_after_cache(app_config, PASSING_GRADE)

    assert state.history[0].node == CACHE_NODE
    assert state.history[1].node == TOOL_NODE
    assert state.loop.stop_reason == STOP_REASON_VERIFIED
    cache_entries = read_cache_entries(str(cache_file_path))
    assert len(cache_entries) == 1
    assert cache_entries[0]["answer"] == "the new answer"
    assert cache_entries[0]["embedding"] == [1.0, 0.0]


def test_loop_cache_miss_does_not_store_fallback_output(tmp_path):
    """
    Input: run_loop with the cache on, the lookup mocked as a miss, and the grader always failing.
    Output: passes if the loop ends with max_grade_failure_retries and nothing is stored.
    """
    cache_file_path = tmp_path / "cache.json"
    app_config = make_app_config_with_cache(cache_file_path, True)

    state, fake_run_cache_lookup = run_loop_after_cache(app_config, FAILING_GRADE)

    assert state.loop.stop_reason == STOP_REASON_MAX_GRADE_FAILURE_RETRIES
    assert not os.path.isfile(cache_file_path)


def test_loop_with_cache_off_does_not_look_up_or_store(tmp_path):
    """
    Input: run_loop with the cache off, and the grader and verifier passing.
    Output: passes if the cache lookup is never called, state.cache stays None and nothing is stored.
    """
    cache_file_path = tmp_path / "cache.json"
    app_config = make_app_config_with_cache(cache_file_path, False)

    state, fake_run_cache_lookup = run_loop_after_cache(app_config, PASSING_GRADE)

    fake_run_cache_lookup.assert_not_called()
    assert state.cache is None
    assert state.loop.stop_reason == STOP_REASON_VERIFIED
    assert not os.path.isfile(cache_file_path)
