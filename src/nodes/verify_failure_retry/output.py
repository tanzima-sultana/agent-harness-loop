from dataclasses import dataclass

from src.rag_stage import PromptBlock


@dataclass(frozen=True)
class VerifyFailureRetryOutput:
    """
    Input: created by the verify failure retry node after the verifier fails the answer.
    Output: the revised prompt and why it was revised.
    The producer answers again with this prompt and the same context.
    """
    prompt: PromptBlock
    reason: str
