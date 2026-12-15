from dataclasses import dataclass


@dataclass(frozen=True)
class QuestionRewriteOutput:
    """
    Input: created by the question_rewrite node.
    Output: the standalone question and why it was written that way.
    """
    standalone_question: str
    reason: str
