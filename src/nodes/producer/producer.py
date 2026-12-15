from src.llm_client import call_llm
from src.nodes.producer.llm_prompt import build_producer_context, build_producer_prompt
from src.nodes.producer.llm_response import ProducerLLMResponse, build_producer_response_schema
from src.nodes.producer.output import ProducerOutput
from src.rag_stage import AnswerBlock


def run_producer(state, producer_config, llm_settings):
    """
    Input: AgentState (reads question, chat_history, tool, grader, verify_failure_retry), ProducerConfig, LLMSettings.
    Output: ProducerOutput and LLMUsage.
    Builds the context and prompt (or uses the revised prompt after a retry) and asks the LLM to answer.
    """
    if state.tool is None:
        raise ValueError("Producer needs the tool's chunks, but the tool has not run yet.")
    if state.grader is None:
        raise ValueError("Producer needs the grader's result, but the grader has not run yet.")
    if not state.grader.is_passed:
        raise ValueError("Producer only runs on chunks the grader passed, but the latest chunks failed.")

    context_block = build_producer_context(state.tool.retrieve.chunks)

    # After a verify failure retry, use its revised prompt; otherwise build the first prompt
    if state.verify_failure_retry is None:
        prompt_block = build_producer_prompt(state.question, context_block.context_text, state.chat_history)
    else:
        prompt_block = state.verify_failure_retry.prompt

    messages = [
        {"role": "system", "content": prompt_block.system_prompt},
        {"role": "user", "content": prompt_block.user_prompt},
    ]
    response_schema = build_producer_response_schema()

    llm_call_result = call_llm(
        model_config=producer_config.model,
        messages=messages,
        json_schema=response_schema,
        llm_settings=llm_settings,
    )

    producer_llm_response = ProducerLLMResponse(
        answer=llm_call_result.parsed["answer"],
        usage=llm_call_result.usage,
    )

    producer_output = ProducerOutput(
        context=context_block,
        prompt=prompt_block,
        answer=AnswerBlock(answer_text=producer_llm_response.answer),
    )

    return producer_output, producer_llm_response.usage
