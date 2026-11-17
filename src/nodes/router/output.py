from dataclasses import dataclass


@dataclass(frozen=True)
class RouterOutput:
    """
    Input: created by the router node.
    Output: the path chosen for the question and why it was chosen.
    Tells loop.py which route to follow; the reason is kept for history and debugging.
    """
    route: str
    reason: str
