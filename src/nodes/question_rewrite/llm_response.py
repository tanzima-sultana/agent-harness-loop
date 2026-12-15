from dataclasses import dataclass

from src.llm_client import LLMUsage


@dataclass(frozen=True)
class QuestionRewriteLLMResponse:
    """
    Input: the LLM's parsed JSON and the call's usage.
    Output: the standalone question, the reason, and usage.
    """
    standalone_question: str
    reason: str
    usage: LLMUsage


def build_question_rewrite_response_schema():
    """
    Input: none.
    Output: JSON schema for the standalone question and the reason.
    """
    schema = {
        "type": "object",
        "properties": {
            "standalone_question": {
                "type": "string",
            },
            "reason": {
                "type": "string",
            },
        },
        "required": ["standalone_question", "reason"],
    }
    return schema
