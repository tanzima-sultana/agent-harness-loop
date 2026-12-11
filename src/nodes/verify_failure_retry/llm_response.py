from dataclasses import dataclass

from src.llm_client import LLMUsage


@dataclass(frozen=True)
class VerifyFailureRetryLLMResponse:
    """
    Input: the LLM's parsed JSON and the call's usage.
    Output: the revised system prompt, the reason, and usage.
    """
    system_prompt: str
    reason: str
    usage: LLMUsage


def build_verify_failure_retry_response_schema():
    """
    Input: none.
    Output: JSON schema requiring a system prompt and a reason.
    """
    schema = {
        "type": "object",
        "properties": {
            "system_prompt": {
                "type": "string",
            },
            "reason": {
                "type": "string",
            },
        },
        "required": ["system_prompt", "reason"],
    }
    return schema
