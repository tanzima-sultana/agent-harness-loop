from src.common.constants import GRADE_FAILURE_RETRY_NODE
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
    Input: AgentState (reads question_id, standalone_question, grader, history), config, LLMSettings.
    Output: GradeFailureRetryOutput and LLMUsage.
    Asks the LLM for a new search query, given every query tried so far and the grader's reason.
    """
    if state.grader is None:
        raise ValueError("Grade failure retry needs the grader's result, but the grader has not run yet.")

    # Every query tried so far: the standalone question first, then each earlier rewrite in order
    tried_search_queries = [state.standalone_question]
    for history_entry in state.history:
        if history_entry.node == GRADE_FAILURE_RETRY_NODE:
            tried_search_queries.append(history_entry.output.query.search_query)

    messages = build_grade_failure_retry_messages(state.standalone_question, tried_search_queries, state.grader.reason)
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
            question=state.standalone_question,
            search_query=grade_failure_retry_llm_response.search_query,
        ),
        reason=grade_failure_retry_llm_response.reason,
    )

    return grade_failure_retry_output, grade_failure_retry_llm_response.usage
