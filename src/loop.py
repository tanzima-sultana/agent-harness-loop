import time

from src.common.constants import (
    CACHE_NODE,
    FALLBACK_NODE,
    GRADE_FAILURE_RETRY_NODE,
    GRADER_NODE,
    PRODUCER_NODE,
    QUESTION_REWRITE_NODE,
    STOP_REASON_CACHE_HIT,
    STOP_REASON_MAX_GRADE_FAILURE_RETRIES,
    STOP_REASON_MAX_VERIFY_FAILURE_RETRIES,
    STOP_REASON_VERIFIED,
    TOOL_NODE,
    VERIFIER_NODE,
    VERIFY_FAILURE_RETRY_NODE,
)
from src.nodes.cache.cache import run_cache_lookup, store_in_cache
from src.nodes.fallback.fallback import run_fallback
from src.nodes.grade_failure_retry.grade_failure_retry import run_grade_failure_retry
from src.nodes.grader.grader import run_grader
from src.nodes.producer.producer import run_producer
from src.nodes.question_rewrite.question_rewrite import run_question_rewrite
from src.nodes.tool.tool import run_tool
from src.nodes.verifier.verifier import run_verifier
from src.nodes.verify_failure_retry.verify_failure_retry import run_verify_failure_retry
from src.state import AgentState, HistoryEntry


def run_loop(question_id, question, app_config, chat_history=None):
    """
    Input: question id, question, AppConfig, earlier turns of the conversation (list of ChatTurn; None = no turns).
    Output: the AgentState for this question.
    Runs the nodes in order; the only place that writes to state.
    """
    # Keep only the last chat_memory.max_turns turns; 0 keeps none
    recent_chat_turns = []
    if chat_history is not None:
        max_turns = app_config.chat_memory.max_turns
        if max_turns > 0:
            for chat_turn in chat_history[-max_turns:]:
                recent_chat_turns.append(chat_turn)

    state = AgentState(question_id=question_id, question=question, chat_history=recent_chat_turns)

    # --- Question rewrite: only when there are earlier turns; otherwise the question is already standalone ---
    if len(state.chat_history) > 0:
        state.loop.current_node = QUESTION_REWRITE_NODE
        question_rewrite_output, question_rewrite_usage = run_question_rewrite(
            state, app_config.question_rewrite, app_config.llm
        )
        state.question_rewrite = question_rewrite_output
        state.standalone_question = question_rewrite_output.standalone_question
        state.history.append(
            HistoryEntry(
                node=QUESTION_REWRITE_NODE,
                attempt=0,                  # question rewrite runs at most once per question
                output=question_rewrite_output,
                usage=question_rewrite_usage,
                elapsed_seconds=time.time() - state.loop.start_time,
            )
        )

    # --- Cache lookup: only when the cache is on ---
    if app_config.cache.enabled:
        state.loop.current_node = CACHE_NODE
        cache_output, cache_usage = run_cache_lookup(state, app_config.cache, app_config.llm)
        state.cache = cache_output
        state.history.append(
            HistoryEntry(
                node=CACHE_NODE,
                attempt=0,                  # cache lookup runs at most once per question
                output=cache_output,
                usage=cache_usage,
                elapsed_seconds=time.time() - state.loop.start_time,
            )
        )

        # Cache hit: the cached answer was verified when it was stored, so stop here
        if state.cache.is_hit:
            state.output = state.cache.answer
            state.loop.finished = True
            state.loop.stop_reason = STOP_REASON_CACHE_HIT
            return state

    # --- Tool -> Grader -> Grade failure retry loop ---
    while True:
        # --- Tool ---
        state.loop.current_node = TOOL_NODE
        tool_output, tool_usage = run_tool(state, app_config.tool)
        state.tool = tool_output
        state.history.append(
            HistoryEntry(
                node=TOOL_NODE,
                attempt=state.loop.grade_failure_retry_count,
                output=tool_output,
                usage=tool_usage,
                elapsed_seconds=time.time() - state.loop.start_time,
            )
        )

        # --- Grader ---
        state.loop.current_node = GRADER_NODE
        grader_output, grader_usage = run_grader(state, app_config.grader, app_config.llm)
        state.grader = grader_output
        state.history.append(
            HistoryEntry(
                node=GRADER_NODE,
                attempt=state.loop.grade_failure_retry_count,
                output=grader_output,
                usage=grader_usage,
                elapsed_seconds=time.time() - state.loop.start_time,
            )
        )

        # Chunks are good enough: leave the loop (producer comes next, later)
        if state.grader.is_passed:
            break

        # Chunks failed and no retries left: stop (fallback runs below)
        if state.loop.grade_failure_retry_count >= app_config.loop.max_grade_failure_retries:
            state.loop.finished = True
            state.loop.stop_reason = STOP_REASON_MAX_GRADE_FAILURE_RETRIES
            break

        # --- Grade failure retry ---
        state.loop.current_node = GRADE_FAILURE_RETRY_NODE
        grade_failure_retry_output, grade_failure_retry_usage = run_grade_failure_retry(
            state, app_config.grade_failure_retry, app_config.llm
        )
        state.grade_failure_retry = grade_failure_retry_output
        state.history.append(
            HistoryEntry(
                node=GRADE_FAILURE_RETRY_NODE,
                attempt=state.loop.grade_failure_retry_count,
                output=grade_failure_retry_output,
                usage=grade_failure_retry_usage,
                elapsed_seconds=time.time() - state.loop.start_time,
            )
        )
        state.loop.grade_failure_retry_count = state.loop.grade_failure_retry_count + 1

    # Chunks passed: answer and verify (Loop 2); otherwise go straight to the fallback check
    if state.grader.is_passed:
        # --- Producer -> Verifier -> Verify failure retry loop ---
        while True:
            # --- Producer ---
            state.loop.current_node = PRODUCER_NODE
            producer_output, producer_usage = run_producer(state, app_config.producer, app_config.llm)
            state.producer = producer_output
            state.history.append(
                HistoryEntry(
                    node=PRODUCER_NODE,
                    attempt=state.loop.verify_failure_retry_count,
                    output=producer_output,
                    usage=producer_usage,
                    elapsed_seconds=time.time() - state.loop.start_time,
                )
            )

            # --- Verifier ---
            state.loop.current_node = VERIFIER_NODE
            verifier_output, verifier_usage = run_verifier(state, app_config.verifier, app_config.llm)
            state.verifier = verifier_output
            state.history.append(
                HistoryEntry(
                    node=VERIFIER_NODE,
                    attempt=state.loop.verify_failure_retry_count,
                    output=verifier_output,
                    usage=verifier_usage,
                    elapsed_seconds=time.time() - state.loop.start_time,
                )
            )

            # Verified: the answer is what the user gets
            if state.verifier.is_passed:
                state.output = state.producer.answer.answer_text
                state.loop.finished = True
                state.loop.stop_reason = STOP_REASON_VERIFIED
                break

            # Not verified and no retries left: stop (fallback runs below)
            if state.loop.verify_failure_retry_count >= app_config.loop.max_verify_failure_retries:
                state.loop.finished = True
                state.loop.stop_reason = STOP_REASON_MAX_VERIFY_FAILURE_RETRIES
                break

            # --- Verify failure retry ---
            state.loop.current_node = VERIFY_FAILURE_RETRY_NODE
            verify_failure_retry_output, verify_failure_retry_usage = run_verify_failure_retry(
                state, app_config.verify_failure_retry, app_config.llm
            )
            state.verify_failure_retry = verify_failure_retry_output
            state.history.append(
                HistoryEntry(
                    node=VERIFY_FAILURE_RETRY_NODE,
                    attempt=state.loop.verify_failure_retry_count,
                    output=verify_failure_retry_output,
                    usage=verify_failure_retry_usage,
                    elapsed_seconds=time.time() - state.loop.start_time,
                )
            )
            state.loop.verify_failure_retry_count = state.loop.verify_failure_retry_count + 1

    # --- Fallback (a retry loop ran out): return the fixed message, never an unverified answer ---
    is_fallback_needed = False
    if state.loop.stop_reason == STOP_REASON_MAX_GRADE_FAILURE_RETRIES:
        is_fallback_needed = True
    if state.loop.stop_reason == STOP_REASON_MAX_VERIFY_FAILURE_RETRIES:
        is_fallback_needed = True

    if is_fallback_needed:
        state.loop.current_node = FALLBACK_NODE
        fallback_output, fallback_usage = run_fallback(state, app_config.fallback)
        state.fallback = fallback_output
        state.history.append(
            HistoryEntry(
                node=FALLBACK_NODE,
                attempt=0,                  # fallback runs at most once per question
                output=fallback_output,
                usage=fallback_usage,
                elapsed_seconds=time.time() - state.loop.start_time,
            )
        )
        state.output = state.fallback.message

    # --- Cache store: only verified answers, and only when the cache is on ---
    if app_config.cache.enabled and state.loop.stop_reason == STOP_REASON_VERIFIED:
        store_in_cache(state, app_config.cache)

    return state
