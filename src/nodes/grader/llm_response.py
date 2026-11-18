from dataclasses import dataclass

from src.llm_client import LLMUsage


@dataclass(frozen=True)
class GraderLLMResponse:
    """
    Input: built by the grader node from the LLM's parsed JSON answer plus the call's usage.
    Output: the score the LLM gave, its reason, and the call's tokens, cost and time.
    This is what came back from the LLM, before the grader adds is_passed and turns it into GraderOutput.
    """
    score: float
    reason: str
    usage: LLMUsage


def build_grader_response_schema():
    """
    Input: none (the grader's answer shape does not depend on config).
    Output: JSON schema dict that the LLM's answer must follow.
    Requires a score between 0 and 1 and a reason. Kept as a function so every node builds its schema the same way.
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
