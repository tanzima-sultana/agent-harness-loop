from dataclasses import dataclass

from src.llm_client import LLMUsage


@dataclass(frozen=True)
class VerifierLLMResponse:
    """
    Input: built by the verifier node from the LLM's parsed JSON answer plus the call's usage.
    Output: whether the LLM passed the final answer, its reason, and the call's tokens, cost and time.
    This is what came back from the LLM, before the verifier turns it into VerifierOutput.
    """
    is_passed: bool
    reason: str
    usage: LLMUsage


def build_verifier_response_schema():
    """
    Input: none (the verifier's answer shape does not depend on config).
    Output: JSON schema dict that the LLM's answer must follow.
    Requires a true/false is_passed and a reason. Kept as a function so every node builds its schema the same way.
    """
    schema = {
        "type": "object",
        "properties": {
            "is_passed": {
                "type": "boolean",
            },
            "reason": {
                "type": "string",
            },
        },
        "required": ["is_passed", "reason"],
    }
    return schema
