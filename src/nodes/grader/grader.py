from src.llm_client import call_llm
from src.nodes.grader.llm_prompt import build_grader_messages
from src.nodes.grader.llm_response import GraderLLMResponse, build_grader_response_schema
from src.nodes.grader.output import GraderOutput
from src.rag_stage import RetrieveEvalBlock


def run_grader(state, grader_config, llm_settings):
    """
    Input: AgentState (reads standalone_question, tool), GraderConfig, LLMSettings.
    Output: GraderOutput and LLMUsage (None when no LLM call was needed).
    Scores the tool's chunks against the question; pass/fail comes from config pass_threshold.
    """
    if state.tool is None:
        raise ValueError("Grader needs the tool's result, but the tool has not run yet.")

    retrieve_block = state.tool.retrieve

    # Tool failed or found nothing: nothing to grade
    is_tool_failed = False
    if retrieve_block.status_state != "successful":
        is_tool_failed = True
    if len(retrieve_block.chunks) == 0:
        is_tool_failed = True

    if is_tool_failed:
        failure_reason = "The tool returned no chunks. Status: " + retrieve_block.status_state
        if retrieve_block.status_message != "":
            failure_reason = failure_reason + ", " + retrieve_block.status_message
        grader_output = GraderOutput(
            retrieve_eval=RetrieveEvalBlock(relevance_score=0.0),
            is_passed=False,
            reason=failure_reason,
        )
        return grader_output, None

    messages = build_grader_messages(state.standalone_question, retrieve_block.chunks)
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
        retrieve_eval=RetrieveEvalBlock(relevance_score=grader_llm_response.score),
        is_passed=is_passed,
        reason=grader_llm_response.reason,
    )

    return grader_output, grader_llm_response.usage
