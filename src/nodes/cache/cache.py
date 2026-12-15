import json
import math
import os
import time
from datetime import datetime

from src.common.constants import STOP_REASON_VERIFIED
from src.llm_client import call_embedding
from src.nodes.cache.output import CacheOutput


SECONDS_PER_DAY = 24 * 60 * 60


def read_cache_entries(cache_file_path):
    """
    Input: path to the cache JSON file.
    Output: the list of cache entries; an empty list if the file does not exist yet.
    """
    if not os.path.isfile(cache_file_path):
        return []

    with open(cache_file_path, "r", encoding="utf-8") as cache_file:
        cache_file_content = json.load(cache_file)

    return cache_file_content["entries"]


def compute_cosine_similarity(first_vector, second_vector):
    """
    Input: two embedding vectors of the same length.
    Output: their cosine similarity (1.0 = same direction, 0.0 = unrelated); 0.0 if either vector is all zeros.
    """
    if len(first_vector) != len(second_vector):
        raise ValueError("Vectors have different lengths: " + str(len(first_vector)) + " and " + str(len(second_vector)) + ".")

    dot_product = 0.0
    first_squared_sum = 0.0
    second_squared_sum = 0.0
    for index in range(len(first_vector)):
        dot_product = dot_product + first_vector[index] * second_vector[index]
        first_squared_sum = first_squared_sum + first_vector[index] * first_vector[index]
        second_squared_sum = second_squared_sum + second_vector[index] * second_vector[index]

    if first_squared_sum == 0.0 or second_squared_sum == 0.0:
        return 0.0

    return dot_product / (math.sqrt(first_squared_sum) * math.sqrt(second_squared_sum))


def run_cache_lookup(state, cache_config, llm_settings):
    """
    Input: AgentState (reads standalone_question), CacheConfig, LLMSettings.
    Output: CacheOutput and LLMUsage of the embedding call.
    Embeds the question and finds the most similar cached question; entries from another embedding model or past the TTL are skipped.
    """
    embedding_call_result = call_embedding(cache_config.embedding_model, state.standalone_question, llm_settings)
    question_embedding = embedding_call_result.embedding

    cache_entries = read_cache_entries(cache_config.file_path)
    oldest_allowed_time = time.time() - cache_config.ttl_days * SECONDS_PER_DAY

    best_similarity = 0.0
    best_entry = None
    for cache_entry in cache_entries:
        if cache_entry["embedding_model"] != cache_config.embedding_model:
            continue
        if cache_entry["created_at"] < oldest_allowed_time:
            continue

        similarity = compute_cosine_similarity(question_embedding, cache_entry["embedding"])
        if best_entry is None or similarity > best_similarity:
            best_similarity = similarity
            best_entry = cache_entry

    is_hit = False
    if best_entry is not None and best_similarity >= cache_config.similarity_threshold:
        is_hit = True

    matched_question = ""
    if best_entry is not None:
        matched_question = best_entry["standalone_question"]

    answer = ""
    if is_hit:
        answer = best_entry["answer"]

    cache_output = CacheOutput(
        is_hit=is_hit,
        similarity=best_similarity,
        matched_question=matched_question,
        answer=answer,
        question_embedding=question_embedding,
    )

    return cache_output, embedding_call_result.usage


def store_in_cache(state, cache_config):
    """
    Input: a finished AgentState (reads question, standalone_question, output, cache, loop.stop_reason), CacheConfig.
    Output: none; appends the question and its answer to the cache file, creating the file and folder if needed.
    Only verified answers may be stored; anything else raises an error.
    """
    if state.loop.stop_reason != STOP_REASON_VERIFIED:
        raise ValueError("Only verified answers are stored in the cache; stop reason was '" + state.loop.stop_reason + "'.")
    if state.cache is None:
        raise ValueError("The cache lookup did not run, so there is no question embedding to store.")

    cache_entries = read_cache_entries(cache_config.file_path)

    created_at = time.time()
    cache_entries.append({
        "question_id": state.question_id,
        "question": state.question,
        "standalone_question": state.standalone_question,
        "answer": state.output,
        "embedding_model": cache_config.embedding_model,
        "created_at": created_at,
        "created_at_text": datetime.fromtimestamp(created_at).isoformat(timespec="seconds"),
        "embedding": state.cache.question_embedding,
    })

    cache_folder = os.path.dirname(cache_config.file_path)
    if cache_folder != "":
        os.makedirs(cache_folder, exist_ok=True)

    with open(cache_config.file_path, "w", encoding="utf-8") as cache_file:
        json.dump({"entries": cache_entries}, cache_file, indent=2)
