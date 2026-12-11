from dataclasses import dataclass

from src.rag_stage import RetrieveEvalBlock


@dataclass(frozen=True)
class GraderOutput:
    """
    Input: created by the grader node.
    Output: the retrieval scores, whether they passed, and why.
    """
    retrieve_eval: RetrieveEvalBlock
    is_passed: bool
    reason: str
