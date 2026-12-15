from dataclasses import dataclass


@dataclass(frozen=True)
class CacheOutput:
    """
    Input: created by the cache lookup.
    Output: hit or miss, the best similarity found, the cached question it came from, the cached answer on a hit,
    and the question's embedding (reused when a verified answer is stored, so the question is not embedded twice).
    """
    is_hit: bool
    similarity: float             # best cosine similarity among valid entries; 0.0 when there are none
    matched_question: str         # cached standalone question with the best similarity; "" when there are none
    answer: str                   # the cached answer on a hit; "" on a miss
    question_embedding: list      # embedding of the standalone question
