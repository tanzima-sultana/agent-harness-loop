"""
Shared constant values used across the project.
Use these instead of typing the same strings in several files, so a typo becomes an import error instead of a silent bug.
"""

# ---------------------------------------------------------------
# Node names: used in history entries, LoopStatus.current_node and config lookups
# ---------------------------------------------------------------

QUESTION_REWRITE_NODE = "question_rewrite"
CACHE_NODE = "cache"
TOOL_NODE = "tool"
GRADER_NODE = "grader"
GRADE_FAILURE_RETRY_NODE = "grade_failure_retry"
PRODUCER_NODE = "producer"
VERIFIER_NODE = "verifier"
VERIFY_FAILURE_RETRY_NODE = "verify_failure_retry"
FALLBACK_NODE = "fallback"

# All nodes, in the order the loop runs them
ALL_NODES = [
    QUESTION_REWRITE_NODE,
    CACHE_NODE,
    TOOL_NODE,
    GRADER_NODE,
    GRADE_FAILURE_RETRY_NODE,
    PRODUCER_NODE,
    VERIFIER_NODE,
    VERIFY_FAILURE_RETRY_NODE,
    FALLBACK_NODE,
]

# Nodes that have a model entry under config models
NODES_WITH_MODEL_CONFIG = [
    QUESTION_REWRITE_NODE,
    GRADER_NODE,
    GRADE_FAILURE_RETRY_NODE,
    PRODUCER_NODE,
    VERIFIER_NODE,
    VERIFY_FAILURE_RETRY_NODE,
]

# ---------------------------------------------------------------
# Stop reasons: why a request ended (LoopStatus.stop_reason)
# ---------------------------------------------------------------

STOP_REASON_VERIFIED = "verified"
STOP_REASON_MAX_GRADE_FAILURE_RETRIES = "max_grade_failure_retries"
STOP_REASON_MAX_VERIFY_FAILURE_RETRIES = "max_verify_failure_retries"
STOP_REASON_TIME_LIMIT = "time_limit"
STOP_REASON_ERROR = "error"
STOP_REASON_CACHE_HIT = "cache_hit"
