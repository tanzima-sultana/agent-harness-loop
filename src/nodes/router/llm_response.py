from dataclasses import dataclass

from src.llm_client import LLMUsage


@dataclass(frozen=True)
class RouterLLMResponse:
    """
    Input: built by the router node from the LLM's parsed JSON answer plus the call's usage.
    Output: the route the LLM chose, why it chose it, and the call's tokens, cost and time.
    This is what came back from the LLM, before the router turns it into RouterOutput.
    """
    route: str
    reason: str
    usage: LLMUsage


def build_router_response_schema(route_names):
    """
    Input: list of allowed route names, taken from config router.routes.
    Output: JSON schema dict that the LLM's answer must follow.
    The enum forces the LLM to return exactly one of the configured routes.
    """
    allowed_routes = []
    for route_name in route_names:
        allowed_routes.append(route_name)

    schema = {
        "type": "object",
        "properties": {
            "route": {
                "type": "string",
                "enum": allowed_routes,
            },
            "reason": {
                "type": "string",
            },
        },
        "required": ["route", "reason"],
    }
    return schema
