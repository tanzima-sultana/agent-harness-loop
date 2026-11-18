from src.llm_client import call_llm
from src.nodes.tool.llm_prompt import build_tool_messages
from src.nodes.tool.llm_response import ToolLLMResponse, build_tool_response_schema
from src.nodes.tool.output import ToolOutput


def run_tool(state, tool_config, llm_settings):
    """
    Input: the current AgentState (reads state.question, or state.retry.new_prompt after a retry), the ToolConfig and the shared LLMSettings.
    Output: ToolOutput (prompt sent + draft answer) for state, and LLMUsage (tokens, cost, time) for history.
    Asks the LLM to draft an answer: the question on the first attempt, the retry prompt on later attempts.
    """
    if state.retry is None:
        current_prompt = state.question
    else:
        current_prompt = state.retry.new_prompt

    messages = build_tool_messages(current_prompt)
    response_schema = build_tool_response_schema()

    llm_call_result = call_llm(
        model_config=tool_config.model,
        messages=messages,
        json_schema=response_schema,
        llm_settings=llm_settings,
    )

    tool_llm_response = ToolLLMResponse(
        draft_answer=llm_call_result.parsed["draft_answer"],
        usage=llm_call_result.usage,
    )

    tool_output = ToolOutput(
        current_prompt=current_prompt,
        draft_answer=tool_llm_response.draft_answer,
    )

    return tool_output, tool_llm_response.usage
