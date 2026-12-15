import os
from dataclasses import dataclass

import yaml

from src.common.constants import (
    GRADE_FAILURE_RETRY_NODE,
    GRADER_NODE,
    NODES_WITH_MODEL_CONFIG,
    PRODUCER_NODE,
    QUESTION_REWRITE_NODE,
    VERIFIER_NODE,
    VERIFY_FAILURE_RETRY_NODE,
)


# ---------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------

@dataclass(frozen=True)
class ModelConfig:
    """
    Input: one entry under config models (e.g. models.grader).
    Output: the LiteLLM model string and temperature (None when left out of config) for one node.
    """
    model: str                # "<litellm provider prefix>/<actual model name>", e.g. "ollama_chat/llama3.1:8b"
    temperature: float | None # None = not sent; some models do not accept a temperature


@dataclass(frozen=True)
class LLMSettings:
    """
    Input: config sections llm and providers.
    Output: settings shared by every LLM call, plus per-provider extras.
    Lets call_llm work the same for local and paid providers.
    """
    timeout_seconds: int
    num_retries: int
    providers: dict           # provider prefix -> settings, e.g. {"ollama_chat": {"api_base": "http://localhost:11434"}}


@dataclass(frozen=True)
class LoopConfig:
    """
    Input: config section loop.
    Output: the loop's limits.
    loop.py compares LoopStatus counters with these.
    """
    max_grade_failure_retries: int
    max_verify_failure_retries: int
    request_time_limit_seconds: int


@dataclass(frozen=True)
class ChatMemoryConfig:
    """
    Input: config section chat_memory.
    Output: how many earlier turns of a conversation are kept.
    loop.py keeps only the last max_turns turns; 0 keeps none.
    """
    max_turns: int


@dataclass(frozen=True)
class EvalQuestionsConfig:
    """
    Input: config section eval_questions.
    Output: questions file path, how many to pick, random seed.
    """
    questions_file_path: str      # relative to the repo root
    number_of_questions: int
    random_seed: int


@dataclass(frozen=True)
class ResultsConfig:
    """
    Input: config section results.
    Output: the folder where main.py writes one results file per run.
    """
    directory: str


@dataclass(frozen=True)
class LoggingConfig:
    """
    Input: config section logging.
    Output: log level and the folder logs are written to.
    Used by the harness when logging each run.
    """
    level: str
    directory: str


# ---------------------------------------------------------------
# One config per node
# ---------------------------------------------------------------

@dataclass(frozen=True)
class QuestionRewriteConfig:
    """
    Input: config models.question_rewrite.
    Output: the model that turns a follow-up into a standalone question.
    """
    model: ModelConfig


@dataclass(frozen=True)
class CacheConfig:
    """
    Input: config section cache.
    Output: whether the semantic cache is on, its similarity threshold, entry lifetime, file and embedding model.
    loop.py looks up the cache first and stores only verified answers.
    """
    enabled: bool
    similarity_threshold: float   # cosine similarity a cached question must reach to count as a hit
    ttl_days: float               # entries older than this are ignored
    file_path: str                # relative to the repo root
    embedding_model: str          # "<litellm provider prefix>/<actual model name>", e.g. "openai/text-embedding-3-small"


@dataclass(frozen=True)
class ToolConfig:
    """
    Input: config section tool.
    Output: the MCP server command, the .env variable with its script path, and the tool name.
    """
    mcp_server_command: str
    mcp_server_script_env_var: str
    mcp_tool_name: str


@dataclass(frozen=True)
class GraderConfig:
    """
    Input: config models.grader and grader.pass_threshold.
    Output: the grader's model and the score needed to pass.
    """
    model: ModelConfig
    pass_threshold: float


@dataclass(frozen=True)
class GradeFailureRetryConfig:
    """
    Input: config models.grade_failure_retry.
    Output: the model that rewrites the search query.
    """
    model: ModelConfig


@dataclass(frozen=True)
class ProducerConfig:
    """
    Input: config models.producer.
    Output: the producer's model.
    """
    model: ModelConfig


@dataclass(frozen=True)
class VerifyFailureRetryConfig:
    """
    Input: config models.verify_failure_retry.
    Output: the model that revises the producer's system prompt.
    """
    model: ModelConfig


@dataclass(frozen=True)
class VerifierConfig:
    """
    Input: config models.verifier and verifier section.
    Output: the verifier's model and the two score thresholds.
    """
    model: ModelConfig
    groundedness_threshold: float
    relevance_threshold: float


@dataclass(frozen=True)
class FallbackConfig:
    """
    Input: config fallback.message.
    Output: the fixed message returned when a retry loop runs out.
    """
    message: str


# ---------------------------------------------------------------
# The whole config
# ---------------------------------------------------------------

@dataclass(frozen=True)
class AppConfig:
    """
    Input: built by load_config from config/config.yaml.
    Output: every setting, grouped so each node gets only its own part.
    Created once in main.py and passed down; frozen so nothing changes it at runtime.
    """
    loop: LoopConfig
    llm: LLMSettings
    chat_memory: ChatMemoryConfig
    question_rewrite: QuestionRewriteConfig
    cache: CacheConfig
    tool: ToolConfig
    grader: GraderConfig
    grade_failure_retry: GradeFailureRetryConfig
    producer: ProducerConfig
    verifier: VerifierConfig
    verify_failure_retry: VerifyFailureRetryConfig
    fallback: FallbackConfig
    eval_questions: EvalQuestionsConfig
    results: ResultsConfig
    logging: LoggingConfig


# ---------------------------------------------------------------
# Loading
# ---------------------------------------------------------------

def get_required_value(section, key, section_path):
    """
    Input: a dict from the YAML, the key to read, and the section's path (e.g. "models.grader") for error messages.
    Output: the value stored under that key.
    Stops with a clear error naming the missing setting, so config mistakes are caught at startup.
    """
    if not isinstance(section, dict):
        raise ValueError("Config section '" + section_path + "' is missing or is not a mapping.")
    if key not in section:
        raise ValueError("Config is missing '" + section_path + "." + key + "'.")
    return section[key]


def load_config(config_file_path):
    """
    Input: path to config/config.yaml.
    Output: AppConfig with every section turned into its dataclass.
    Reads the YAML once and checks every required setting is present.
    """
    if not os.path.isfile(config_file_path):
        raise FileNotFoundError("Config file not found: " + config_file_path)

    with open(config_file_path, "r", encoding="utf-8") as config_file:
        raw_config = yaml.safe_load(config_file)

    if raw_config is None:
        raise ValueError("Config file is empty: " + config_file_path)

    loop_section = get_required_value(raw_config, "loop", "config")
    llm_section = get_required_value(raw_config, "llm", "config")
    providers_section = get_required_value(raw_config, "providers", "config")
    models_section = get_required_value(raw_config, "models", "config")
    chat_memory_section = get_required_value(raw_config, "chat_memory", "config")
    cache_section = get_required_value(raw_config, "cache", "config")
    tool_section = get_required_value(raw_config, "tool", "config")
    grader_section = get_required_value(raw_config, "grader", "config")
    verifier_section = get_required_value(raw_config, "verifier", "config")
    fallback_section = get_required_value(raw_config, "fallback", "config")
    eval_questions_section = get_required_value(raw_config, "eval_questions", "config")
    results_section = get_required_value(raw_config, "results", "config")
    logging_section = get_required_value(raw_config, "logging", "config")

    model_configs = {}
    for node_name in NODES_WITH_MODEL_CONFIG:
        node_model_section = get_required_value(models_section, node_name, "models")
        # temperature is optional: left out of config means it is not sent to the model
        temperature = None
        if "temperature" in node_model_section:
            temperature = node_model_section["temperature"]
        model_configs[node_name] = ModelConfig(
            model=get_required_value(node_model_section, "model", "models." + node_name),
            temperature=temperature,
        )

    loop_config = LoopConfig(
        max_grade_failure_retries=get_required_value(loop_section, "max_grade_failure_retries", "loop"),
        max_verify_failure_retries=get_required_value(loop_section, "max_verify_failure_retries", "loop"),
        request_time_limit_seconds=get_required_value(loop_section, "request_time_limit_seconds", "loop"),
    )

    llm_settings = LLMSettings(
        timeout_seconds=get_required_value(llm_section, "timeout_seconds", "llm"),
        num_retries=get_required_value(llm_section, "num_retries", "llm"),
        providers=providers_section,
    )

    cache_config = CacheConfig(
        enabled=get_required_value(cache_section, "enabled", "cache"),
        similarity_threshold=get_required_value(cache_section, "similarity_threshold", "cache"),
        ttl_days=get_required_value(cache_section, "ttl_days", "cache"),
        file_path=get_required_value(cache_section, "file_path", "cache"),
        embedding_model=get_required_value(cache_section, "embedding_model", "cache"),
    )

    tool_config = ToolConfig(
        mcp_server_command=get_required_value(tool_section, "mcp_server_command", "tool"),
        mcp_server_script_env_var=get_required_value(tool_section, "mcp_server_script_env_var", "tool"),
        mcp_tool_name=get_required_value(tool_section, "mcp_tool_name", "tool"),
    )

    grader_config = GraderConfig(
        model=model_configs[GRADER_NODE],
        pass_threshold=get_required_value(grader_section, "pass_threshold", "grader"),
    )

    verifier_config = VerifierConfig(
        model=model_configs[VERIFIER_NODE],
        groundedness_threshold=get_required_value(verifier_section, "groundedness_threshold", "verifier"),
        relevance_threshold=get_required_value(verifier_section, "relevance_threshold", "verifier"),
    )

    fallback_config = FallbackConfig(
        message=get_required_value(fallback_section, "message", "fallback"),
    )

    eval_questions_config = EvalQuestionsConfig(
        questions_file_path=get_required_value(eval_questions_section, "questions_file_path", "eval_questions"),
        number_of_questions=get_required_value(eval_questions_section, "number_of_questions", "eval_questions"),
        random_seed=get_required_value(eval_questions_section, "random_seed", "eval_questions"),
    )

    logging_config = LoggingConfig(
        level=get_required_value(logging_section, "level", "logging"),
        directory=get_required_value(logging_section, "directory", "logging"),
    )

    app_config = AppConfig(
        loop=loop_config,
        llm=llm_settings,
        chat_memory=ChatMemoryConfig(max_turns=get_required_value(chat_memory_section, "max_turns", "chat_memory")),
        question_rewrite=QuestionRewriteConfig(model=model_configs[QUESTION_REWRITE_NODE]),
        cache=cache_config,
        tool=tool_config,
        grader=grader_config,
        grade_failure_retry=GradeFailureRetryConfig(model=model_configs[GRADE_FAILURE_RETRY_NODE]),
        producer=ProducerConfig(model=model_configs[PRODUCER_NODE]),
        verifier=verifier_config,
        verify_failure_retry=VerifyFailureRetryConfig(model=model_configs[VERIFY_FAILURE_RETRY_NODE]),
        fallback=fallback_config,
        eval_questions=eval_questions_config,
        results=ResultsConfig(directory=get_required_value(results_section, "directory", "results")),
        logging=logging_config,
    )
    return app_config
