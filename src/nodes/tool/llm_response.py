from dataclasses import dataclass

from src.llm_client import LLMUsage


@dataclass(frozen=True)
class ToolLLMResponse:
    """
    Input: built by the tool node from the LLM's parsed JSON answer plus the call's usage.
    Output: the drafted answer and the call's tokens, cost and time.
    This is what came back from the LLM, before the tool turns it into ToolOutput.
    """
    draft_answer: str
    usage: LLMUsage


def build_tool_response_schema():
    """
    Input: none (the tool's answer shape does not depend on config).
    Output: JSON schema dict that the LLM's answer must follow.
    Requires one string field, draft_answer. Kept as a function so every node builds its schema the same way.
    """
    schema = {
        "type": "object",
        "properties": {
            "draft_answer": {
                "type": "string",
            },
        },
        "required": ["draft_answer"],
    }
    return schema
