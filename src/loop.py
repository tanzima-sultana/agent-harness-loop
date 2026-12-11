import time

from src.common.constants import (
    DIRECT_RESPONSE_ROUTE,
    ROUTER_NODE,
    STOP_REASON_OUT_OF_SCOPE,
    TOOL_NODE,
)
from src.nodes.router.router import run_router
from src.nodes.tool.tool import run_tool
from src.state import AgentState, HistoryEntry


def run_loop(question_id, question, app_config):
    """
    Input: question id, question, AppConfig.
    Output: the AgentState for this question.
    Runs the nodes in order; the only place that writes to state.
    """
    state = AgentState(question_id=question_id, question=question)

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

    # Out of scope: the question needs no documents, so stop here
    if state.router.route == DIRECT_RESPONSE_ROUTE:
        state.output = app_config.router.out_of_scope_message
        state.loop.finished = True
        state.loop.stop_reason = STOP_REASON_OUT_OF_SCOPE
        return state

    # --- Tool ---
    state.loop.current_node = TOOL_NODE
    tool_output, tool_usage = run_tool(state, app_config.tool)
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

    # Grader comes next

    return state
