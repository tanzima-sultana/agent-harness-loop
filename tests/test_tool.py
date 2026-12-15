import os
from unittest.mock import patch

import pytest
from dotenv import load_dotenv

from src.common.config_args import ToolConfig, load_config
from src.mcp_client import MCPToolResult
from src.nodes.grade_failure_retry.output import GradeFailureRetryOutput
from src.nodes.tool.output import ToolOutput
from src.nodes.tool.tool import run_tool
from src.rag_stage import QueryBlock
from src.state import AgentState


REPO_ROOT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_FILE_PATH = os.path.join(REPO_ROOT_PATH, "config", "config.yaml")
ENV_FILE_PATH = os.path.join(REPO_ROOT_PATH, ".env")

QUESTION_ID = "test_id"
QUESTION = "What was the revenue last year?"
SCRIPT_ENV_VAR = "TEST_MCP_SERVER_SCRIPT_PATH"

SUCCESSFUL_RESPONSE = {
    "status": {"state": "successful", "message": "", "dev_msg": "ok"},
    "question_id": QUESTION_ID,
    "question": QUESTION,
    "chunks": [
        {"rank": 1, "chunk_id": "doc1_3", "document_id": "doc1", "text": "chunk one", "chunk_size": 256,
         "chunk_type": "fixed", "source": "data/doc1.pdf", "page_numbers": [5]},
        {"rank": 2, "chunk_id": "doc2_7", "document_id": "doc2", "text": "chunk two", "chunk_size": 256,
         "chunk_type": "fixed", "source": "data/doc2.pdf", "page_numbers": [8, 9]},
    ],
    "setup": {"top_k": 20},
}

FAILED_RESPONSE = {
    "status": {"state": "failed", "message": "The question is empty.", "dev_msg": "empty"},
    "question_id": QUESTION_ID,
    "question": "",
    "chunks": [],
    "setup": {},
}


def make_test_tool_config():
    """
    Input: none.
    Output: a ToolConfig with a test env variable name, without reading config.yaml.
    """
    return ToolConfig(
        mcp_server_command="bash",
        mcp_server_script_env_var=SCRIPT_ENV_VAR,
        mcp_tool_name="retrieve",
    )


# ---------------------------------------------------------------
# Node (MCP call mocked)
# ---------------------------------------------------------------

def test_run_tool_returns_chunks_from_successful_call():
    """
    Input: a state; call_mcp_tool returns two chunks.
    Output: passes if ToolOutput holds both chunks, the status and the setup, with no usage.
    """
    fake_result = MCPToolResult(structured_content=SUCCESSFUL_RESPONSE, text_content="", is_error=False)
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)

    with patch.dict(os.environ, {SCRIPT_ENV_VAR: "/fake/server.sh"}):
        with patch("src.nodes.tool.tool.call_mcp_tool", return_value=fake_result) as fake_call_mcp_tool:
            tool_output, tool_usage = run_tool(state, make_test_tool_config())

    assert isinstance(tool_output, ToolOutput)
    assert tool_usage is None
    assert tool_output.retrieve.status_state == "successful"
    assert len(tool_output.retrieve.chunks) == 2
    assert tool_output.retrieve.chunks[0].chunk_id == "doc1_3"
    assert tool_output.retrieve.chunks[1].page_numbers == [8, 9]
    assert tool_output.retrieve.setup == {"top_k": 20}
    call_arguments = fake_call_mcp_tool.call_args.kwargs
    assert call_arguments["server_args"] == ["/fake/server.sh"]
    assert call_arguments["arguments"] == {"question_id": QUESTION_ID, "question": QUESTION}


def test_run_tool_failed_call_returns_failed_status_and_no_chunks():
    """
    Input: a state; call_mcp_tool returns an error response.
    Output: passes if the status is failed with the tool's message and there are no chunks.
    """
    fake_result = MCPToolResult(structured_content=FAILED_RESPONSE, text_content="", is_error=True)
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)

    with patch.dict(os.environ, {SCRIPT_ENV_VAR: "/fake/server.sh"}):
        with patch("src.nodes.tool.tool.call_mcp_tool", return_value=fake_result):
            tool_output, tool_usage = run_tool(state, make_test_tool_config())

    assert tool_output.retrieve.status_state == "failed"
    assert tool_output.retrieve.status_message == "The question is empty."
    assert tool_output.retrieve.chunks == []


def test_run_tool_uses_rewritten_query_after_retry():
    """
    Input: a state where grade_failure_retry has rewritten the query.
    Output: passes if the tool sends the rewritten query.
    """
    fake_result = MCPToolResult(structured_content=SUCCESSFUL_RESPONSE, text_content="", is_error=False)
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)
    state.grade_failure_retry = GradeFailureRetryOutput(
        query=QueryBlock(question_id=QUESTION_ID, question=QUESTION, search_query="rewritten query"),
        reason="chunks were off topic",
    )

    with patch.dict(os.environ, {SCRIPT_ENV_VAR: "/fake/server.sh"}):
        with patch("src.nodes.tool.tool.call_mcp_tool", return_value=fake_result) as fake_call_mcp_tool:
            run_tool(state, make_test_tool_config())

    assert fake_call_mcp_tool.call_args.kwargs["arguments"]["question"] == "rewritten query"


def test_run_tool_sends_standalone_question_first():
    """
    Input: a state whose standalone question differs from the raw follow-up question.
    Output: passes if the tool sends the standalone question.
    """
    fake_result = MCPToolResult(structured_content=SUCCESSFUL_RESPONSE, text_content="", is_error=False)
    state = AgentState(question_id=QUESTION_ID, question="And in 2020?", standalone_question="What was Amazon's net income in 2020?")

    with patch.dict(os.environ, {SCRIPT_ENV_VAR: "/fake/server.sh"}):
        with patch("src.nodes.tool.tool.call_mcp_tool", return_value=fake_result) as fake_call_mcp_tool:
            run_tool(state, make_test_tool_config())

    assert fake_call_mcp_tool.call_args.kwargs["arguments"]["question"] == "What was Amazon's net income in 2020?"


def test_run_tool_without_env_variable_raises_clear_error():
    """
    Input: a state; the script path env variable is not set.
    Output: passes if ValueError names the missing variable.
    """
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)

    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(ValueError, match=SCRIPT_ENV_VAR):
            run_tool(state, make_test_tool_config())


def test_run_tool_does_not_change_state():
    """
    Input: a fresh state; call_mcp_tool mocked.
    Output: passes if the state is unchanged (only the loop writes to state).
    """
    fake_result = MCPToolResult(structured_content=SUCCESSFUL_RESPONSE, text_content="", is_error=False)
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)

    with patch.dict(os.environ, {SCRIPT_ENV_VAR: "/fake/server.sh"}):
        with patch("src.nodes.tool.tool.call_mcp_tool", return_value=fake_result):
            run_tool(state, make_test_tool_config())

    assert state.tool is None
    assert state.history == []


# ---------------------------------------------------------------
# Live (real MCP server, skipped if its script path is not set)
# ---------------------------------------------------------------

load_dotenv(ENV_FILE_PATH)


@pytest.mark.skipif(os.environ.get("MCP_SERVER_SCRIPT_PATH", "") == "", reason="MCP_SERVER_SCRIPT_PATH is not set")
@pytest.mark.live
def test_live_tool_returns_chunks():
    """
    Input: a question and the real config and MCP server.
    Output: passes if the call succeeds and returns at least one chunk.
    """
    app_config = load_config(CONFIG_FILE_PATH)
    state = AgentState(question_id=QUESTION_ID, question=QUESTION)

    tool_output, tool_usage = run_tool(state, app_config.tool)

    assert tool_output.retrieve.status_state == "successful"
    assert len(tool_output.retrieve.chunks) > 0
