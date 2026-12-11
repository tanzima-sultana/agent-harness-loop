from src.llm_client import call_llm
from src.nodes.grade_failure_retry.llm_prompt import build_grade_failure_retry_messages
from src.nodes.grade_failure_retry.llm_response import (
    GradeFailureRetryLLMResponse,
    build_grade_failure_retry_response_schema,
)
from src.nodes.grade_failure_retry.output import GradeFailureRetryOutput
from src.rag_stage import QueryBlock


def run_grade_failure_retry(state, grade_failure_retry_config, llm_settings):
    """
    Input: AgentState (reads question_id, question, grader, last grade_failure_retry), config, LLMSettings.
    Output: GradeFailureRetryOutput and LLMUsage.
    Asks the LLM to rewrite the last search query using the grader's reason.
    """
    if state.grader is None:
        raise ValueError("Grade failure retry needs the grader's result, but the grader has not run yet.")

    if state.grade_failure_retry is None:
        last_search_query = state.question
    else:
        last_search_query = state.grade_failure_retry.query.search_query

    messages = build_grade_failure_retry_messages(state.question, last_search_query, state.grader.reason)
    response_schema = build_grade_failure_retry_response_schema()

    llm_call_result = call_llm(
        model_config=grade_failure_retry_config.model,
        messages=messages,
        json_schema=response_schema,
        llm_settings=llm_settings,
    )

    grade_failure_retry_llm_response = GradeFailureRetryLLMResponse(
        search_query=llm_call_result.parsed["search_query"],
        reason=llm_call_result.parsed["reason"],
        usage=llm_call_result.usage,
    )

    grade_failure_retry_output = GradeFailureRetryOutput(
        query=QueryBlock(
            question_id=state.question_id,
            question=state.question,
            search_query=grade_failure_retry_llm_response.search_query,
        ),
        reason=grade_failure_retry_llm_response.reason,
    )

    return grade_failure_retry_output, grade_failure_retry_llm_response.usage
