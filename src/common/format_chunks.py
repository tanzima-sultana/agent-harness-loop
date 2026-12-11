def format_chunks_as_passages(chunks):
    """
    Input: retrieved chunks.
    Output: one string with each chunk as "[rank] source, pages [..]:" then its text.
    Shared by every node that sends chunks to an LLM.
    """
    passage_lines = []
    for chunk in chunks:
        passage_header = "[" + str(chunk.rank) + "] " + chunk.source + ", pages " + str(chunk.page_numbers) + ":"
        passage_lines.append(passage_header)
        passage_lines.append(chunk.text)
        passage_lines.append("")
    passages = "\n".join(passage_lines)
    return passages
