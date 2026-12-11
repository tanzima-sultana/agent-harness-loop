from src.common.format_chunks import format_chunks_as_passages
from src.rag_stage import RetrievedChunk


FIRST_CHUNK = RetrievedChunk(
    rank=1, chunk_id="doc_1", document_id="doc", text="First chunk text.",
    chunk_size=4, chunk_type="fixed", source="data/doc.pdf", page_numbers=[3],
)
SECOND_CHUNK = RetrievedChunk(
    rank=2, chunk_id="doc_2", document_id="doc", text="Second chunk text.",
    chunk_size=4, chunk_type="fixed", source="data/doc.pdf", page_numbers=[4, 5],
)


def test_format_one_chunk():
    """
    Input: one chunk.
    Output: passes if it is written as header line, text line, blank line.
    """
    passages = format_chunks_as_passages([FIRST_CHUNK])

    assert passages == "[1] data/doc.pdf, pages [3]:\nFirst chunk text.\n"


def test_format_several_chunks_in_order():
    """
    Input: two chunks.
    Output: passes if both are written in order, separated by a blank line.
    """
    passages = format_chunks_as_passages([FIRST_CHUNK, SECOND_CHUNK])

    expected = (
        "[1] data/doc.pdf, pages [3]:\nFirst chunk text.\n\n"
        "[2] data/doc.pdf, pages [4, 5]:\nSecond chunk text.\n"
    )
    assert passages == expected


def test_format_no_chunks():
    """
    Input: no chunks.
    Output: passes if the result is an empty string.
    """
    assert format_chunks_as_passages([]) == ""
