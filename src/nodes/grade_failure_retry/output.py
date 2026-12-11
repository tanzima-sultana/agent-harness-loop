from dataclasses import dataclass

from src.rag_stage import QueryBlock


@dataclass(frozen=True)
class GradeFailureRetryOutput:
    """
    Input: created by the grade failure retry node.
    Output: the rewritten query and why it was rewritten.
    """
    query: QueryBlock
    reason: str
