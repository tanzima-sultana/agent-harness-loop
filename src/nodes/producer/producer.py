from src.llm_client import call_llm
from src.nodes.producer.llm_prompt import build_producer_messages
from src.nodes.producer.llm_response import ProducerLLMResponse, build_producer_response_schema
from src.nodes.producer.output import ProducerOutput


def run_producer(state, producer_config, llm_settings):
    """
    Input: the current AgentState (reads state.question, state.tool.draft_answer and state.grader.reason),
           the ProducerConfig and the shared LLMSettings.
    Output: ProducerOutput (final answer) for state, and LLMUsage (tokens, cost, time) for history.
    Asks the LLM to turn the accepted draft into the polished final answer, using the grader's note.
    """
    if state.tool is None:
        raise ValueError("Producer needs a draft answer, but the tool has not run yet.")
    if state.grader is None:
        raise ValueError("Producer needs the grader's result, but the grader has not run yet.")
    if not state.grader.is_passed:
        raise ValueError("Producer only runs on a draft the grader passed, but the latest draft failed.")

    messages = build_producer_messages(
        question=state.question,
        draft_answer=state.tool.draft_answer,
        grader_reason=state.grader.reason,
    )
    response_schema = build_producer_response_schema()

    llm_call_result = call_llm(
        model_config=producer_config.model,
        messages=messages,
        json_schema=response_schema,
        llm_settings=llm_settings,
    )

    producer_llm_response = ProducerLLMResponse(
        final_answer=llm_call_result.parsed["final_answer"],
        usage=llm_call_result.usage,
    )

    producer_output = ProducerOutput(
        final_answer=producer_llm_response.final_answer,
    )

    return producer_output, producer_llm_response.usage
