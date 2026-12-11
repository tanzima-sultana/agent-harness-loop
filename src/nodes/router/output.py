from dataclasses import dataclass


@dataclass(frozen=True)
class RouterOutput:
    """
    Input: created by the router node.
    Output: the chosen route and why.
    """
    route: str
    reason: str
