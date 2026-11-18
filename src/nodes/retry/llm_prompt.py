RETRY_PROMPT_TEMPLATE = """Question: {question}

Your previous answer:
{previous_draft}

A reviewer said it was not good enough because:
{grader_reason}

Write an improved answer to the question that fixes this."""


def build_retry_prompt(question, previous_draft, grader_reason):
    """
    Input: the user's original question, the tool's last draft, and the grader's reason for failing it.
    Output: one prompt string for the tool's next attempt (sent as the tool's user message).
    Gives the tool the question, what it wrote before and what was wrong, so it can fix it.
    """
    retry_prompt = RETRY_PROMPT_TEMPLATE.format(
        question=question,
        previous_draft=previous_draft,
        grader_reason=grader_reason,
    )
    return retry_prompt
