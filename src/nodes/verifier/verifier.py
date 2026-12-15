from src.llm_client import call_llm
from src.nodes.verifier.llm_prompt import build_verifier_messages
from src.nodes.verifier.llm_response import VerifierLLMResponse, build_verifier_response_schema
from src.nodes.verifier.output import VerifierOutput
from src.rag_stage import AnswerEvalBlock


def run_verifier(state, verifier_config, llm_settings):
    """
    Input: AgentState (reads standalone_question, producer), VerifierConfig, LLMSettings.
    Output: VerifierOutput and LLMUsage.
    Scores the answer against its passages; passes only if both scores reach their config thresholds.
    """
    if state.producer is None:
        raise ValueError("Verifier needs the producer's answer, but the producer has not run yet.")

    messages = build_verifier_messages(
        question=state.standalone_question,
        context_text=state.producer.context.context_text,
        answer_text=state.producer.answer.answer_text,
    )
    response_schema = build_verifier_response_schema()

    llm_call_result = call_llm(
        model_config=verifier_config.model,
        messages=messages,
        json_schema=response_schema,
        llm_settings=llm_settings,
    )

    verifier_llm_response = VerifierLLMResponse(
        groundedness_score=llm_call_result.parsed["groundedness_score"],
        relevance_score=llm_call_result.parsed["relevance_score"],
        reason=llm_call_result.parsed["reason"],
        usage=llm_call_result.usage,
    )

    is_grounded = verifier_llm_response.groundedness_score >= verifier_config.groundedness_threshold
    is_relevant = verifier_llm_response.relevance_score >= verifier_config.relevance_threshold
    is_passed = False
    if is_grounded and is_relevant:
        is_passed = True

    verifier_output = VerifierOutput(
        answer_eval=AnswerEvalBlock(
            groundedness_score=verifier_llm_response.groundedness_score,
            relevance_score=verifier_llm_response.relevance_score,
        ),
        is_passed=is_passed,
        reason=verifier_llm_response.reason,
    )

    return verifier_output, verifier_llm_response.usage
