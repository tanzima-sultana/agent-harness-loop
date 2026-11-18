GRADER_SYSTEM_PROMPT = """You are a strict grader of draft answers.
You do not answer the question yourself. You judge whether the draft answers it well.

Score the draft from 0.0 to 1.0:
- 1.0: fully and correctly answers the question, with enough detail for the question asked.
- 0.7: answers the question correctly but is missing some useful detail.
- 0.4: partly answers it, is vague, or misses an important part of the question.
- 0.0: wrong, off-topic, or does not answer the question.

Rules:
- Judge only against the question that was asked.
- A short answer is fine if the question only needs a short answer.
- In "reason", say in one or two sentences what is missing or wrong. If nothing is, say why it is good.

Respond only in JSON with the fields "score" and "reason"."""


GRADER_USER_PROMPT = """Question: {question}

Draft answer: {draft_answer}"""


def build_grader_messages(question, draft_answer):
    """
    Input: the user's original question and the tool's draft answer.
    Output: list of chat messages (system + user) ready to send to the LLM.
    Puts the scoring rubric in the system message and the question + draft in the user message.
    """
    system_message = GRADER_SYSTEM_PROMPT
    user_message = GRADER_USER_PROMPT.format(question=question, draft_answer=draft_answer)

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]
    return messages
