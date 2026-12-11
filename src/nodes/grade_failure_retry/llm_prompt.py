GRADE_FAILURE_RETRY_SYSTEM_PROMPT = """You rewrite search queries for a document search.
The last search did not find the information needed to answer the question.
You do not answer the question. You write a better search query.

Rules:
- Keep what the question names, such as an entity, a time period or a metric.
- Use the reviewer's reason to target the missing information.
- Write a different query from the last one.
- Write one query, as a short sentence or a list of key terms.
- In "reason", say in one sentence what you changed and why.

Respond only in JSON with the fields "search_query" and "reason"."""


GRADE_FAILURE_RETRY_USER_PROMPT = """Question: {question}

Last search query: {last_search_query}

Why the search results were not good enough: {grader_reason}"""


def build_grade_failure_retry_messages(question, last_search_query, grader_reason):
    """
    Input: question, last search query, grader's reason for failing the results.
    Output: system and user chat messages for the LLM.
    """
    system_message = GRADE_FAILURE_RETRY_SYSTEM_PROMPT
    user_message = GRADE_FAILURE_RETRY_USER_PROMPT.format(
        question=question,
        last_search_query=last_search_query,
        grader_reason=grader_reason,
    )

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]
    return messages
