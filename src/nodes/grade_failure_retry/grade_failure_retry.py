from src.nodes.grade_failure_retry.llm_prompt import build_retry_prompt
from src.nodes.grade_failure_retry.output import RetryOutput


def run_retry(state):
    """
    Input: the current AgentState (reads state.question, state.tool.draft_answer and state.grader.reason).
    Output: RetryOutput (new prompt for the tool) for state, and None for usage because retry makes no LLM call.
    Builds the tool's next prompt from the question, the failed draft and the grader's reason.
    """
    if state.tool is None:
        raise ValueError("Retry needs a draft answer, but the tool has not run yet.")
    if state.grader is None:
        raise ValueError("Retry needs the grader's reason, but the grader has not run yet.")

    new_prompt = build_retry_prompt(
        question=state.question,
        previous_draft=state.tool.draft_answer,
        grader_reason=state.grader.reason,
    )

    retry_output = RetryOutput(new_prompt=new_prompt)

    return retry_output, None
