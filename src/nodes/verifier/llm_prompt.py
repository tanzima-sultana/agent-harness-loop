VERIFIER_SYSTEM_PROMPT = """You are a strict checker of answers. You judge an answer against the passages it was written from.
You do not rewrite or improve the answer.

Give two scores from 0.0 to 1.0.

groundedness_score: are the answer's claims and numbers found in the passages?
- 1.0: every claim and number is found in the passages.
- 0.5: some claims are found, others are not.
- 0.0: the main claim or number is not found in the passages, or contradicts them.

relevance_score: does the answer address the question?
- 1.0: it directly answers what was asked.
- 0.5: it is on topic but only partly answers the question.
- 0.0: it does not answer the question.

If the answer says the passages do not contain the answer, search the passages for the requested value, including under a different label or section. If it is there, the answer fails: give groundedness 0.0 and relevance 0.0, and name the passage and the value in the reason.
If after that search the value is truly not in the passages, the answer is correct: give groundedness 1.0 and relevance 1.0.
A computed number is grounded if its inputs are in the passages and the calculation is correct.
If the answer does not follow the units, rounding or format the question asks for, lower relevance and say so in the reason.

In "reason", name any claim or number not found in the passages, or what part of the question is not answered.
If nothing is wrong, say in one sentence why the answer is good.

Respond only in JSON with the fields "groundedness_score", "relevance_score" and "reason"."""


VERIFIER_USER_PROMPT = """Question: {question}

Passages:
{context_text}

Answer:
{answer_text}"""


def build_verifier_messages(question, context_text, answer_text):
    """
    Input: question, passages the answer was written from, answer.
    Output: system and user chat messages for the LLM.
    """
    system_message = VERIFIER_SYSTEM_PROMPT
    user_message = VERIFIER_USER_PROMPT.format(
        question=question,
        context_text=context_text,
        answer_text=answer_text,
    )

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]
    return messages
