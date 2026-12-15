from src.llm_client import call_llm
from src.nodes.question_rewrite.llm_prompt import build_question_rewrite_messages
from src.nodes.question_rewrite.llm_response import (
    QuestionRewriteLLMResponse,
    build_question_rewrite_response_schema,
)
from src.nodes.question_rewrite.output import QuestionRewriteOutput


def run_question_rewrite(state, question_rewrite_config, llm_settings):
    """
    Input: AgentState (reads question, chat_history), QuestionRewriteConfig, LLMSettings.
    Output: QuestionRewriteOutput and LLMUsage.
    Asks the LLM to turn the latest question into one that makes sense without the earlier turns.
    """
    if len(state.chat_history) == 0:
        raise ValueError("Question rewrite needs earlier turns, but the chat history is empty.")

    messages = build_question_rewrite_messages(state.question, state.chat_history)
    response_schema = build_question_rewrite_response_schema()

    llm_call_result = call_llm(
        model_config=question_rewrite_config.model,
        messages=messages,
        json_schema=response_schema,
        llm_settings=llm_settings,
    )

    question_rewrite_llm_response = QuestionRewriteLLMResponse(
        standalone_question=llm_call_result.parsed["standalone_question"],
        reason=llm_call_result.parsed["reason"],
        usage=llm_call_result.usage,
    )

    question_rewrite_output = QuestionRewriteOutput(
        standalone_question=question_rewrite_llm_response.standalone_question,
        reason=question_rewrite_llm_response.reason,
    )

    return question_rewrite_output, question_rewrite_llm_response.usage
