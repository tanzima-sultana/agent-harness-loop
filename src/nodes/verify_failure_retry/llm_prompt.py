VERIFY_FAILURE_RETRY_SYSTEM_PROMPT = """You revise the instructions (system prompt) given to an answering assistant.
The assistant's last answer was checked and failed. You do not answer the question.
You rewrite the instructions so the next answer fixes the problem the checker found.

Rules:
- Keep the existing rules unless they caused the problem.
- Add or change rules that target the checker's reason.
- Never remove or weaken the rules to use only the passages and not to guess.
- Do not tell the assistant to give a specific value unless the checker's reason names where it is in the passages.
- The assistant will get the same question and the same passages as before.
- Write the full revised instructions, not only the changes.
- In "reason", say in one sentence what you changed and why.

Respond only in JSON with the fields "system_prompt" and "reason"."""


VERIFY_FAILURE_RETRY_USER_PROMPT = """Current instructions:
{last_system_prompt}

Question: {question}

Last answer:
{last_answer}

Why the answer failed the check: {verifier_reason}"""


def build_verify_failure_retry_messages(last_system_prompt, question, last_answer, verifier_reason):
    """
    Input: last system prompt, question, last answer, verifier's reason (no passages).
    Output: system and user chat messages for the LLM.
    """
    system_message = VERIFY_FAILURE_RETRY_SYSTEM_PROMPT
    user_message = VERIFY_FAILURE_RETRY_USER_PROMPT.format(
        last_system_prompt=last_system_prompt,
        question=question,
        last_answer=last_answer,
        verifier_reason=verifier_reason,
    )

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]
    return messages
