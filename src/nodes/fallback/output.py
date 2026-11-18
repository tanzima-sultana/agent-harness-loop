from dataclasses import dataclass


@dataclass(frozen=True)
class FallbackOutput:
    """
    Input: created by the fallback node.
    Output: the safe message returned instead of an unverified or failed answer.
    Used when the grader runs out of retries or verification fails.
    """
    message: str
