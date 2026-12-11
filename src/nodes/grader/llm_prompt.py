GRADER_SYSTEM_PROMPT = """You are a strict grader of retrieved passages.
You do not answer the question. You judge whether the passages contain the information needed to answer it.

Score the passages from 0.0 to 1.0:
- 1.0: the passages contain everything needed to answer the question.
- 0.7: the passages contain most of what is needed; a small part is missing.
- 0.4: the passages are on the right topic but miss important information.
- 0.0: the passages are off-topic or contain nothing useful for the question.

Rules:
- Judge only against the question that was asked.
- Check that the passages match what the question names, such as an entity, a time period or a metric.
- In "reason", say in one or two sentences what is missing or wrong. If nothing is, say why the passages are enough.

Respond only in JSON with the fields "score" and "reason"."""


GRADER_USER_PROMPT = """Question: {question}

Passages:
{passages}"""


def build_grader_messages(question, chunks):
    """
    Input: question, retrieved chunks.
    Output: system and user chat messages for the LLM.
    """
    passage_lines = []
    for chunk in chunks:
        passage_header = "[" + str(chunk.rank) + "] " + chunk.source + ", pages " + str(chunk.page_numbers) + ":"
        passage_lines.append(passage_header)
        passage_lines.append(chunk.text)
        passage_lines.append("")
    passages = "\n".join(passage_lines)

    system_message = GRADER_SYSTEM_PROMPT
    user_message = GRADER_USER_PROMPT.format(question=question, passages=passages)

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]
    return messages
