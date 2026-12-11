from src.common.format_chunks import format_chunks_as_passages


GRADER_SYSTEM_PROMPT = """You are a strict grader of retrieved passages.
You do not answer the question. You judge whether the passages contain the information needed to answer it.

Score the passages from 0.0 to 1.0:
- 1.0: the passages contain everything needed to answer the question.
- 0.7: the passages contain everything needed; only minor detail or context is missing.
- 0.4: the passages are on the right topic but miss information needed to answer.
- 0.0: the passages are off-topic or contain nothing useful for the question.

Rules:
- Judge only against the question that was asked.
- Check that the passages match what the question names, such as an entity, a time period or a metric.
- A value counts even if the passages use a different label or section than the question names.
- If the question asks for a calculation, the passages are enough when they contain all the inputs; the result itself does not need to appear.
- In "reason", name the ranks of the passages that hold the needed information, and say what is missing, if anything.

Respond only in JSON with the fields "score" and "reason"."""


GRADER_USER_PROMPT = """Question: {question}

Passages:
{passages}"""


def build_grader_messages(question, chunks):
    """
    Input: question, retrieved chunks.
    Output: system and user chat messages for the LLM.
    """
    passages = format_chunks_as_passages(chunks)

    system_message = GRADER_SYSTEM_PROMPT
    user_message = GRADER_USER_PROMPT.format(question=question, passages=passages)

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]
    return messages
