from src.llm_client import call_llm
from src.nodes.verifier.llm_prompt import build_verifier_messages
from src.nodes.verifier.llm_response import VerifierLLMResponse, build_verifier_response_schema
from src.nodes.verifier.output import VerifierOutput


def run_verifier(state, verifier_config, llm_settings):
    """
    Input: the current AgentState (reads state.question and state.producer.final_answer),
           the VerifierConfig and the shared LLMSettings.
    Output: VerifierOutput (is_passed, reason) for state, and LLMUsage (tokens, cost, time) for history.
    Asks a second LLM call to check the final answer for wrong or unsupported statements before it is returned.
    """
    if state.producer is None:
        raise ValueError("Verifier needs a final answer, but the producer has not run yet.")

    messages = build_verifier_messages(
        question=state.question,
        final_answer=state.producer.final_answer,
    )
    response_schema = build_verifier_response_schema()

    llm_call_result = call_llm(
        model_config=verifier_config.model,
        messages=messages,
        json_schema=response_schema,
        llm_settings=llm_settings,
    )

    verifier_llm_response = VerifierLLMResponse(
        is_passed=llm_call_result.parsed["is_passed"],
        reason=llm_call_result.parsed["reason"],
        usage=llm_call_result.usage,
    )

    verifier_output = VerifierOutput(
        is_passed=verifier_llm_response.is_passed,
        reason=verifier_llm_response.reason,
    )

    return verifier_output, verifier_llm_response.usage
