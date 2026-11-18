import time

from src.common.constants import (
    DIRECT_RESPONSE_ROUTE,
    GRADER_NODE,
    PRODUCER_NODE,
    RETRY_NODE,
    ROUTER_NODE,
    STOP_REASON_MAX_RETRIES,
    TOOL_NODE,
)
from src.nodes.grader.grader import run_grader
from src.nodes.producer.producer import run_producer
from src.nodes.retry.retry import run_retry
from src.nodes.router.router import run_router
from src.nodes.tool.tool import run_tool
from src.state import AgentState, HistoryEntry


def run_loop(question, app_config):
    """
    Input: the user's question and the AppConfig loaded from config/config.yaml.
    Output: the AgentState for this question, with every node output and history filled in.
    Runs the nodes in order and is the only place that writes to state.
    For now: router, then for direct_response tool -> grader, retrying up to loop.max_retries times,
    then producer if the latest draft passed.
    """
    state = AgentState(question=question)

    # --- Router ---
    state.loop.current_node = ROUTER_NODE
    router_output, router_usage = run_router(state, app_config.router, app_config.llm)
    state.router = router_output
    state.history.append(
        HistoryEntry(
            node=ROUTER_NODE,
            attempt=state.loop.retry_count,
            output=router_output,
            usage=router_usage,
            elapsed_seconds=time.time() - state.loop.start_time,
        )
    )

    # --- Tool -> Grader -> Retry loop (only for direct_response; vector_search is not built in Phase 1) ---
    if state.router.route == DIRECT_RESPONSE_ROUTE:
        while True:
            # --- Tool ---
            state.loop.current_node = TOOL_NODE
            tool_output, tool_usage = run_tool(state, app_config.tool, app_config.llm)
            state.tool = tool_output
            state.history.append(
                HistoryEntry(
                    node=TOOL_NODE,
                    attempt=state.loop.retry_count,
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
                    attempt=state.loop.retry_count,
                    output=grader_output,
                    usage=grader_usage,
                    elapsed_seconds=time.time() - state.loop.start_time,
                )
            )

            # Draft is good enough: leave the loop (producer comes later)
            if state.grader.is_passed:
                break

            # Draft failed and no retries left: stop (fallback comes later)
            if state.loop.retry_count >= app_config.loop.max_retries:
                state.loop.finished = True
                state.loop.stop_reason = STOP_REASON_MAX_RETRIES
                break

            # --- Retry ---
            state.loop.current_node = RETRY_NODE
            retry_output, retry_usage = run_retry(state)
            state.retry = retry_output
            state.history.append(
                HistoryEntry(
                    node=RETRY_NODE,
                    attempt=state.loop.retry_count,
                    output=retry_output,
                    usage=retry_usage,
                    elapsed_seconds=time.time() - state.loop.start_time,
                )
            )
            state.loop.retry_count = state.loop.retry_count + 1

        # --- Producer (only when the latest draft passed; verifier comes later) ---
        if state.grader.is_passed:
            state.loop.current_node = PRODUCER_NODE
            producer_output, producer_usage = run_producer(state, app_config.producer, app_config.llm)
            state.producer = producer_output
            state.history.append(
                HistoryEntry(
                    node=PRODUCER_NODE,
                    attempt=state.loop.retry_count,
                    output=producer_output,
                    usage=producer_usage,
                    elapsed_seconds=time.time() - state.loop.start_time,
                )
            )

    return state
