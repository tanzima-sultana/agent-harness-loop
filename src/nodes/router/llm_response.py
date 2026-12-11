from dataclasses import dataclass

from src.llm_client import LLMUsage


@dataclass(frozen=True)
class RouterLLMResponse:
    """
    Input: the LLM's parsed JSON and the call's usage.
    Output: the chosen route, the reason, and usage.
    """
    route: str
    reason: str
    usage: LLMUsage


def build_router_response_schema(route_names):
    """
    Input: allowed route names from config.
    Output: JSON schema that limits the LLM to one of those routes.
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
