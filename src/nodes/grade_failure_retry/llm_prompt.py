GRADE_FAILURE_RETRY_SYSTEM_PROMPT = """You rewrite search queries for a document search.
The last search did not find the information needed to answer the question.
You do not answer the question. You write a better search query.

Rules:
- Keep what the question names, such as an entity, a time period or a metric.
- Use the reviewer's reason to target the missing information.
- Do not repeat any query already tried.
- Leave out instructions about answer format, rounding or units; search only for the information.
- If the question asks for a calculation, search for the values it needs.
- Write one query, as a short sentence or a list of key terms.
- In "reason", say in one sentence what you changed and why.

Respond only in JSON with the fields "search_query" and "reason"."""


GRADE_FAILURE_RETRY_USER_PROMPT = """Question: {question}

Queries already tried:
{tried_queries}

Why the search results were not good enough: {grader_reason}"""


def build_grade_failure_retry_messages(question, tried_search_queries, grader_reason):
    """
    Input: question, every search query tried so far (in order), grader's reason for failing the results.
    Output: system and user chat messages for the LLM.
    """
    tried_query_lines = []
    query_number = 0
    for tried_search_query in tried_search_queries:
        tried_query_lines.append(str(query_number) + ": " + tried_search_query)
        query_number = query_number + 1

    system_message = GRADE_FAILURE_RETRY_SYSTEM_PROMPT
    user_message = GRADE_FAILURE_RETRY_USER_PROMPT.format(
        question=question,
        tried_queries="\n".join(tried_query_lines),
        grader_reason=grader_reason,
    )

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]
    return messages
