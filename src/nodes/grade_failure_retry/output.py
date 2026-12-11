from dataclasses import dataclass


@dataclass(frozen=True)
class RetryOutput:
    """
    Input: created by the retry node.
    Output: the new prompt for the next tool attempt.
    Records what was changed before looping back to the tool.
    """
    new_prompt: str
