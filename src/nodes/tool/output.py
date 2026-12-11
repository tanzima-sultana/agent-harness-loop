from dataclasses import dataclass

from src.rag_stage import RetrieveBlock


@dataclass(frozen=True)
class ToolOutput:
    """
    Input: created by the tool node.
    Output: the result of one tool call.
    """
    retrieve: RetrieveBlock
