from dataclasses import dataclass

from src.llm_client import LLMUsage


@dataclass(frozen=True)
class GradeFailureRetryLLMResponse:
    """
    Input: the LLM's parsed JSON and the call's usage.
    Output: the new search query, the reason, and usage.
    """
    search_query: str
    reason: str
    usage: LLMUsage


def build_grade_failure_retry_response_schema():
    """
    Input: none.
    Output: JSON schema requiring a search query and a reason.
    """
    schema = {
        "type": "object",
        "properties": {
            "search_query": {
                "type": "string",
            },
            "reason": {
                "type": "string",
            },
        },
        "required": ["search_query", "reason"],
    }
    return schema
