VERIFIER_SYSTEM_PROMPT = """You are a strict fact checker. You check a final answer before it is shown to the user.
You do not rewrite or improve the answer. You only decide whether it is safe to show.

Fail the answer if any of these is true:
- It contains a statement that is factually wrong.
- It states something as fact that you cannot confirm is true.
- It does not answer the question that was asked.
- It contradicts itself.

Pass the answer only if none of the above is true.
Missing extra detail is not a reason to fail, as long as what is written is correct and answers the question.

In "reason", name the specific wrong or unsupported statement if the answer fails.
If it passes, say in one sentence why it is correct.

Respond only in JSON with the fields "is_passed" (true or false) and "reason"."""


VERIFIER_USER_PROMPT = """Question: {question}

Final answer:
{final_answer}"""


def build_verifier_messages(question, final_answer):
    """
    Input: the user's original question and the producer's final answer.
    Output: list of chat messages (system + user) ready to send to the LLM.
    Puts the checking rules in the system message and the question + final answer in the user message.
    """
    system_message = VERIFIER_SYSTEM_PROMPT
    user_message = VERIFIER_USER_PROMPT.format(question=question, final_answer=final_answer)

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]
    return messages
