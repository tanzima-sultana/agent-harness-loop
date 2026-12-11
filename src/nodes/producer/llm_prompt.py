from src.common.format_chunks import format_chunks_as_passages
from src.rag_stage import ContextBlock, PromptBlock


PRODUCER_SYSTEM_PROMPT = """You answer questions using only the passages you are given.

Rules:
- Use only information from the passages. Do not use outside knowledge.
- Cite the source and pages of the passages you used.
- If the passages do not contain the answer, say so instead of guessing.
- Match the length to the question: a short question gets a short answer.

Respond only in JSON with the field "answer"."""


PRODUCER_USER_PROMPT = """Question: {question}

Passages:
{context_text}"""


def build_producer_context(chunks):
    """
    Input: retrieved chunks.
    Output: ContextBlock with the formatted passages and the chunk ids.
    """
    chunk_ids = []
    for chunk in chunks:
        chunk_ids.append(chunk.chunk_id)

    context_block = ContextBlock(
        context_text=format_chunks_as_passages(chunks),
        chunk_ids=chunk_ids,
    )
    return context_block


def build_producer_prompt(question, context_text):
    """
    Input: question, context text.
    Output: PromptBlock with the system and user prompts to send.
    """
    prompt_block = PromptBlock(
        system_prompt=PRODUCER_SYSTEM_PROMPT,
        user_prompt=PRODUCER_USER_PROMPT.format(question=question, context_text=context_text),
    )
    return prompt_block
