from dataclasses import dataclass

from src.llm_client import LLMUsage


@dataclass(frozen=True)
class ProducerLLMResponse:
    """
    Input: the LLM's parsed JSON and the call's usage.
    Output: the answer and usage.
    """
    answer: str
    usage: LLMUsage


def build_producer_response_schema():
    """
    Input: none.
    Output: JSON schema requiring one string field, answer.
    """
    schema = {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
            },
        },
        "required": ["answer"],
    }
    return schema
