from src.llm_client import call_llm
from src.nodes.grader.llm_prompt import build_grader_messages
from src.nodes.grader.llm_response import GraderLLMResponse, build_grader_response_schema
from src.nodes.grader.output import GraderOutput


def run_grader(state, grader_config, llm_settings):
    """
    Input: the current AgentState (reads state.question and state.tool.draft_answer), the GraderConfig and the shared LLMSettings.
    Output: GraderOutput (score, is_passed, reason) for state, and LLMUsage (tokens, cost, time) for history.
    Asks the LLM to score the tool's draft; pass/fail is decided here from config grader.pass_threshold, not by the LLM.
    """
    if state.tool is None:
        raise ValueError("Grader needs a draft answer, but the tool has not run yet.")

    messages = build_grader_messages(state.question, state.tool.draft_answer)
    response_schema = build_grader_response_schema()

    llm_call_result = call_llm(
        model_config=grader_config.model,
        messages=messages,
        json_schema=response_schema,
        llm_settings=llm_settings,
    )

    grader_llm_response = GraderLLMResponse(
        score=llm_call_result.parsed["score"],
        reason=llm_call_result.parsed["reason"],
        usage=llm_call_result.usage,
    )

    is_passed = grader_llm_response.score >= grader_config.pass_threshold

    grader_output = GraderOutput(
        score=grader_llm_response.score,
        is_passed=is_passed,
        reason=grader_llm_response.reason,
    )

    return grader_output, grader_llm_response.usage
