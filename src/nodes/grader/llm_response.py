from dataclasses import dataclass

from src.llm_client import LLMUsage


@dataclass(frozen=True)
class GraderLLMResponse:
    """
    Input: the LLM's parsed JSON and the call's usage.
    Output: the score, the reason, and usage.
    """
    score: float
    reason: str
    usage: LLMUsage


def build_grader_response_schema():
    """
    Input: none.
    Output: JSON schema requiring a score from 0 to 1 and a reason.
    """
    schema = {
        "type": "object",
        "properties": {
            "score": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
            },
            "reason": {
                "type": "string",
            },
        },
        "required": ["score", "reason"],
    }
    return schema
