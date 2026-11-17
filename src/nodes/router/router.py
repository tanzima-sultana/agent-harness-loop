from src.llm_client import call_llm
from src.nodes.router.llm_prompt import build_router_messages
from src.nodes.router.llm_response import RouterLLMResponse, build_router_response_schema
from src.nodes.router.output import RouterOutput


def run_router(state, router_config, llm_settings):
    """
    Input: the current AgentState (reads state.question), the RouterConfig and the shared LLMSettings.
    Output: RouterOutput (route + reason) for state, and LLMUsage (tokens, cost, time) for history.
    Asks the LLM to pick one of the routes listed in config router.routes.
    """
    messages = build_router_messages(state.question, router_config.routes)
    response_schema = build_router_response_schema(router_config.routes)

    llm_call_result = call_llm(
        model_config=router_config.model,
        messages=messages,
        json_schema=response_schema,
        llm_settings=llm_settings,
    )

    router_llm_response = RouterLLMResponse(
        route=llm_call_result.parsed["route"],
        reason=llm_call_result.parsed["reason"],
        usage=llm_call_result.usage,
    )

    router_output = RouterOutput(
        route=router_llm_response.route,
        reason=router_llm_response.reason,
    )

    return router_output, router_llm_response.usage
