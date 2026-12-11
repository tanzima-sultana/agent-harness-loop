from src.llm_client import call_llm
from src.nodes.verify_failure_retry.llm_prompt import build_verify_failure_retry_messages
from src.nodes.verify_failure_retry.llm_response import (
    VerifyFailureRetryLLMResponse,
    build_verify_failure_retry_response_schema,
)
from src.nodes.verify_failure_retry.output import VerifyFailureRetryOutput
from src.rag_stage import PromptBlock


def run_verify_failure_retry(state, verify_failure_retry_config, llm_settings):
    """
    Input: AgentState (reads question, producer, verifier), config, LLMSettings.
    Output: VerifyFailureRetryOutput and LLMUsage.
    Asks the LLM to revise the producer's system prompt; the user prompt is kept unchanged.
    """
    if state.producer is None:
        raise ValueError("Verify failure retry needs the producer's prompt, but the producer has not run yet.")
    if state.verifier is None:
        raise ValueError("Verify failure retry needs the verifier's result, but the verifier has not run yet.")

    last_prompt = state.producer.prompt

    messages = build_verify_failure_retry_messages(
        last_system_prompt=last_prompt.system_prompt,
        question=state.question,
        last_answer=state.producer.answer.answer_text,
        verifier_reason=state.verifier.reason,
    )
    response_schema = build_verify_failure_retry_response_schema()

    llm_call_result = call_llm(
        model_config=verify_failure_retry_config.model,
        messages=messages,
        json_schema=response_schema,
        llm_settings=llm_settings,
    )

    verify_failure_retry_llm_response = VerifyFailureRetryLLMResponse(
        system_prompt=llm_call_result.parsed["system_prompt"],
        reason=llm_call_result.parsed["reason"],
        usage=llm_call_result.usage,
    )

    verify_failure_retry_output = VerifyFailureRetryOutput(
        prompt=PromptBlock(
            system_prompt=verify_failure_retry_llm_response.system_prompt,
            user_prompt=last_prompt.user_prompt,
        ),
        reason=verify_failure_retry_llm_response.reason,
    )

    return verify_failure_retry_output, verify_failure_retry_llm_response.usage
