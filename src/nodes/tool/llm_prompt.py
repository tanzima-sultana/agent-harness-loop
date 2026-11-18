TOOL_SYSTEM_PROMPT = """You are a helpful assistant.
Answer the user's question accurately and concisely.
If you are not sure about something, say so instead of guessing.

Respond only in JSON with the field "draft_answer"."""


TOOL_USER_PROMPT = """{current_prompt}"""


def build_tool_messages(current_prompt):
    """
    Input: the prompt for this attempt (the user's question for now).
    Output: list of chat messages (system + user) ready to send to the LLM.
    Puts the answering instructions in the system message and the prompt in the user message.
    """
    system_message = TOOL_SYSTEM_PROMPT
    user_message = TOOL_USER_PROMPT.format(current_prompt=current_prompt)

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]
    return messages
