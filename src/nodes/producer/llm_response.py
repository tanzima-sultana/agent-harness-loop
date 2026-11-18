from dataclasses import dataclass

from src.llm_client import LLMUsage


@dataclass(frozen=True)
class ProducerLLMResponse:
    """
    Input: built by the producer node from the LLM's parsed JSON answer plus the call's usage.
    Output: the polished final answer and the call's tokens, cost and time.
    This is what came back from the LLM, before the producer turns it into ProducerOutput.
    """
    final_answer: str
    usage: LLMUsage


def build_producer_response_schema():
    """
    Input: none (the producer's answer shape does not depend on config).
    Output: JSON schema dict that the LLM's answer must follow.
    Requires one string field, final_answer. Kept as a function so every node builds its schema the same way.
    """
    schema = {
        "type": "object",
        "properties": {
            "final_answer": {
                "type": "string",
            },
        },
        "required": ["final_answer"],
    }
    return schema
