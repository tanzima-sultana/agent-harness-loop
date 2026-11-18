from dataclasses import dataclass


@dataclass(frozen=True)
class ProducerOutput:
    """
    Input: created by the producer node.
    Output: the final answer built from the graded draft.
    This is what the verifier checks.
    """
    final_answer: str
