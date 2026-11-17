import time

from src.common.constants import ROUTER_NODE
from src.nodes.router.router import run_router
from src.state import AgentState, HistoryEntry


def run_loop(question, app_config):
    """
    Input: the user's question and the AppConfig loaded from config/config.yaml.
    Output: the AgentState for this question, with every node output and history filled in.
    Runs the nodes in order and is the only place that writes to state. For now it runs the router only.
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

    return state
