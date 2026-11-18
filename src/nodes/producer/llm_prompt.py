PRODUCER_SYSTEM_PROMPT = """You write the final answer that the user will see.
You are given the user's question, a draft answer that has already been checked and accepted,
and a reviewer's note about what could still be better.

Rules:
- Keep everything in the draft that is correct and relevant.
- Use the reviewer's note to add missing detail or make the answer clearer, but only add facts you are sure are correct.
- If you are not sure about a detail, leave it out rather than guess.
- Match the length to the question: a short question gets a short answer.
- Do not mention the draft, the reviewer or this process in your answer.

Respond only in JSON with the field "final_answer"."""


PRODUCER_USER_PROMPT = """Question: {question}

Accepted draft:
{draft_answer}

Reviewer's note:
{grader_reason}"""


def build_producer_messages(question, draft_answer, grader_reason):
    """
    Input: the user's original question, the draft the grader accepted, and the grader's reason.
    Output: list of chat messages (system + user) ready to send to the LLM.
    Puts the finishing rules in the system message and the question, draft and note in the user message.
    """
    system_message = PRODUCER_SYSTEM_PROMPT
    user_message = PRODUCER_USER_PROMPT.format(
        question=question,
        draft_answer=draft_answer,
        grader_reason=grader_reason,
    )

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]
    return messages
