from dataclasses import dataclass

from src.llm_client import LLMUsage


@dataclass(frozen=True)
class VerifierLLMResponse:
    """
    Input: the LLM's parsed JSON and the call's usage.
    Output: groundedness and relevance scores, the reason, and usage.
    """
    groundedness_score: float
    relevance_score: float
    reason: str
    usage: LLMUsage


def build_verifier_response_schema():
    """
    Input: none.
    Output: JSON schema requiring two scores from 0 to 1 and a reason.
    """
    schema = {
        "type": "object",
        "properties": {
            "groundedness_score": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
            },
            "relevance_score": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
            },
            "reason": {
                "type": "string",
            },
        },
        "required": ["groundedness_score", "relevance_score", "reason"],
    }
    return schema
