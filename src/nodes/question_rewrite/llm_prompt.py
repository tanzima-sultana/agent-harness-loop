from src.state import format_chat_turns


QUESTION_REWRITE_SYSTEM_PROMPT = """You rewrite the user's latest question so it can be understood without the conversation.
You do not answer the question.

Rules:
- Use the conversation only to fill in what the latest question leaves out, such as the company, metric or time period it refers to.
- If the latest question already makes sense on its own, return it unchanged.
- Do not add facts that are not in the conversation or the latest question.
- Keep the user's wording where possible.
- Give a short reason in one sentence.

Respond only in JSON with the fields "standalone_question" and "reason"."""


QUESTION_REWRITE_USER_PROMPT = """Conversation so far:
{conversation_text}

Latest question: {question}"""


def build_question_rewrite_messages(question, chat_turns):
    """
    Input: the latest question, the earlier turns (list of ChatTurn).
    Output: system and user chat messages for the LLM.
    """
    user_message = QUESTION_REWRITE_USER_PROMPT.format(
        conversation_text=format_chat_turns(chat_turns),
        question=question,
    )

    messages = [
        {"role": "system", "content": QUESTION_REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    return messages
