from dataclasses import dataclass


@dataclass(frozen=True)
class VerifierOutput:
    """
    Input: created by the verifier node.
    Output: whether the final answer passed verification, and the reason.
    Decides between returning the final answer and using the fallback.
    """
    is_passed: bool
    reason: str
