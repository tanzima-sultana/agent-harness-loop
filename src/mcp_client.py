import asyncio
from dataclasses import dataclass

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@dataclass(frozen=True)
class MCPToolResult:
    """
    Input: built from one MCP tools/call response.
    Output: the structured content, the text content, and whether the tool reported an error.
    """
    structured_content: dict | None
    text_content: str
    is_error: bool


async def call_mcp_tool_async(server_command, server_args, tool_name, arguments):
    """
    Input: server command and args, tool name, tool arguments.
    Output: MCPToolResult.
    Starts the server over stdio, checks the tool exists, calls it, then closes the server.
    """
    server_parameters = StdioServerParameters(command=server_command, args=server_args)

    async with stdio_client(server_parameters) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            list_tools_result = await session.list_tools()
            available_tool_names = []
            for tool in list_tools_result.tools:
                available_tool_names.append(tool.name)
            if tool_name not in available_tool_names:
                raise ValueError("MCP server has no tool '" + tool_name + "'. Available: " + str(available_tool_names))

            call_tool_result = await session.call_tool(tool_name, arguments)

    text_parts = []
    for content_block in call_tool_result.content:
        if content_block.type == "text":
            text_parts.append(content_block.text)

    mcp_tool_result = MCPToolResult(
        structured_content=call_tool_result.structured_content,
        text_content="\n".join(text_parts),
        is_error=call_tool_result.is_error,
    )
    return mcp_tool_result


def call_mcp_tool(server_command, server_args, tool_name, arguments):
    """
    Input: server command and args, tool name, tool arguments.
    Output: MCPToolResult.
    Sync wrapper so the loop can call the async MCP client.
    """
    return asyncio.run(call_mcp_tool_async(server_command, server_args, tool_name, arguments))
