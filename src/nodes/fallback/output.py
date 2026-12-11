from dataclasses import dataclass


@dataclass(frozen=True)
class FallbackOutput:
    """
    Input: created by the fallback node.
    Output: the fixed message returned instead of a failed answer.
    """
    message: str
