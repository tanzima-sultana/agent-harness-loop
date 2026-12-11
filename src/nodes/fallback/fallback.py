from src.nodes.fallback.output import FallbackOutput


def run_fallback(state, fallback_config):
    """
    Input: AgentState (reads grader, verifier), FallbackConfig.
    Output: FallbackOutput with the config message, and None for usage (no LLM call).
    Runs only after a failed grade or a failed verification.
    """
    is_grader_out_of_retries = False
    if state.verifier is None and state.grader is not None and not state.grader.is_passed:
        is_grader_out_of_retries = True

    is_verification_failed = False
    if state.verifier is not None and not state.verifier.is_passed:
        is_verification_failed = True

    if not is_grader_out_of_retries and not is_verification_failed:
        raise ValueError("Fallback only runs when the grader's retries ran out or the verifier failed the answer.")

    fallback_output = FallbackOutput(message=fallback_config.message)

    return fallback_output, None
