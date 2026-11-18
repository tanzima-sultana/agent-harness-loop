from dataclasses import dataclass


@dataclass(frozen=True)
class GraderOutput:
    """
    Input: created by the grader node.
    Output: a score from 0 to 1, whether the draft passed, and what was wrong.
    Decides whether the draft goes to the producer or to retry.
    """
    score: float
    is_passed: bool
    reason: str
