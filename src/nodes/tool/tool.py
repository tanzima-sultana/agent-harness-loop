import os

from src.mcp_client import call_mcp_tool
from src.nodes.tool.output import ToolOutput
from src.rag_stage import RetrieveBlock, RetrievedChunk


def run_tool(state, tool_config):
    """
    Input: AgentState (reads question_id, standalone_question, latest grade_failure_retry), ToolConfig.
    Output: ToolOutput and None for usage (no LLM call).
    Calls the MCP tool with the latest search query; a failed call returns a failed status and no chunks.
    """
    if state.grade_failure_retry is None:
        search_query = state.standalone_question
    else:
        search_query = state.grade_failure_retry.query.search_query

    server_script_path = os.environ.get(tool_config.mcp_server_script_env_var, "")
    if server_script_path == "":
        raise ValueError("Environment variable '" + tool_config.mcp_server_script_env_var + "' is not set. Add it to .env.")

    mcp_tool_result = call_mcp_tool(
        server_command=tool_config.mcp_server_command,
        server_args=[server_script_path],
        tool_name=tool_config.mcp_tool_name,
        arguments={"question_id": state.question_id, "question": search_query},
    )

    response = mcp_tool_result.structured_content
    if response is None:
        retrieve_block = RetrieveBlock(
            status_state="failed",
            status_message="The tool returned no structured content: " + mcp_tool_result.text_content,
        )
        return ToolOutput(retrieve=retrieve_block), None

    retrieved_chunks = []
    for chunk in response.get("chunks", []):
        retrieved_chunk = RetrievedChunk(
            rank=chunk["rank"],
            chunk_id=chunk["chunk_id"],
            document_id=chunk["document_id"],
            text=chunk["text"],
            chunk_size=chunk["chunk_size"],
            chunk_type=chunk["chunk_type"],
            source=chunk["source"],
            page_numbers=chunk["page_numbers"],
        )
        retrieved_chunks.append(retrieved_chunk)

    status_state = response["status"]["state"]
    if mcp_tool_result.is_error:
        status_state = "failed"

    retrieve_block = RetrieveBlock(
        status_state=status_state,
        status_message=response["status"]["message"],
        chunks=retrieved_chunks,
        setup=response.get("setup", {}),
    )

    tool_output = ToolOutput(retrieve=retrieve_block)
    return tool_output, None
