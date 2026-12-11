from dataclasses import dataclass

from src.rag_stage import AnswerBlock, ContextBlock, PromptBlock


@dataclass(frozen=True)
class ProducerOutput:
    """
    Input: created by the producer node.
    Output: the context used, the prompt sent, and the answer.
    """
    context: ContextBlock
    prompt: PromptBlock
    answer: AnswerBlock
