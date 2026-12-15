from src.common.format_chunks import format_chunks_as_passages
from src.rag_stage import ContextBlock, PromptBlock
from src.state import format_chat_turns


PRODUCER_SYSTEM_PROMPT = """You answer questions using only the passages you are given.

Rules:
- Use only information from the passages. Do not use outside knowledge.
- Use the passage that matches the entity and time period in the question.
- If the passages do not use the exact term or section the question names but contain an equivalent value, answer with it and say which passage and label it came from.
- If the question asks for a calculation, compute it from values in the passages and show the inputs used.
- Follow the units, rounding and format the question asks for.
- Cite the source and pages of the passages you used.
- Say the information is missing only if no equivalent value or inputs are in the passages. Do not guess.
- Match the length to the question: a short question gets a short answer.
- If a conversation is given, use it only to understand what the question refers to. Facts still come only from the passages.

Respond only in JSON with the field "answer"."""


PRODUCER_USER_PROMPT = """Question: {question}

Passages:
{context_text}"""


PRODUCER_CONVERSATION_SECTION = """Conversation so far:
{conversation_text}

"""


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


def build_producer_prompt(question, context_text, chat_turns):
    """
    Input: question, context text, earlier turns (list of ChatTurn, may be empty).
    Output: PromptBlock with the system and user prompts to send.
    With earlier turns, the user prompt starts with a "Conversation so far" section.
    """
    user_prompt = PRODUCER_USER_PROMPT.format(question=question, context_text=context_text)
    if len(chat_turns) > 0:
        conversation_section = PRODUCER_CONVERSATION_SECTION.format(conversation_text=format_chat_turns(chat_turns))
        user_prompt = conversation_section + user_prompt

    prompt_block = PromptBlock(
        system_prompt=PRODUCER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
    )
    return prompt_block
