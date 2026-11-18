from dataclasses import dataclass


@dataclass(frozen=True)
class ToolOutput:
    """
    Input: created by the tool node.
    Output: the prompt that was sent and the draft answer that came back.
    Records one tool attempt; the grader checks draft_answer next.
    """
    current_prompt: str
    draft_answer: str
