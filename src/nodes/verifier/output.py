from dataclasses import dataclass

from src.rag_stage import AnswerEvalBlock


@dataclass(frozen=True)
class VerifierOutput:
    """
    Input: created by the verifier node.
    Output: the answer scores, whether they passed, and why.
    """
    answer_eval: AnswerEvalBlock
    is_passed: bool
    reason: str
