import time

from src.common.constants import DIRECT_RESPONSE_ROUTE, ROUTER_NODE, TOOL_NODE
from src.nodes.router.router import run_router
from src.nodes.tool.tool import run_tool
from src.state import AgentState, HistoryEntry


def run_loop(question, app_config):
    """
    Input: the user's question and the AppConfig loaded from config/config.yaml.
    Output: the AgentState for this question, with every node output and history filled in.
    Runs the nodes in order and is the only place that writes to state. For now: router, then tool for direct_response.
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

    # --- Tool (only for direct_response; vector_search is not built in Phase 1) ---
    if state.router.route == DIRECT_RESPONSE_ROUTE:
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

    return state
