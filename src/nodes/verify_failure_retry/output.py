from dataclasses import dataclass

from src.rag_stage import PromptBlock


@dataclass(frozen=True)
class VerifyFailureRetryOutput:
    """
    Input: created by the verify failure retry node.
    Output: the revised prompt and why it was revised.
    """
    prompt: PromptBlock
    reason: str
