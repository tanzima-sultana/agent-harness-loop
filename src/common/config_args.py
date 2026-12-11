import os
from dataclasses import dataclass

import yaml

from src.common.constants import (
    GRADER_NODE,
    NODES_WITH_MODEL_CONFIG,
    PRODUCER_NODE,
    ROUTER_NODE,
    TOOL_NODE,
    VERIFIER_NODE,
)


# ---------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------

@dataclass(frozen=True)
class ModelConfig:
    """
    Input: one entry under config models (e.g. models.router).
    Output: the LiteLLM model string and temperature for one node.
    Passed to call_llm so every node calls its model the same way.
    """
    model: str                # "<litellm provider prefix>/<actual model name>", e.g. "ollama_chat/llama3.1:8b"
    temperature: float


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
    max_retries: int
    max_verification_attempts: int
    request_time_limit_seconds: int


@dataclass(frozen=True)
class EvalQuestionsConfig:
    """
    Input: config section eval_questions.
    Output: where the eval questions file is, how many questions to pick, and the random seed.
    main.py uses it to pick the questions the agent answers.
    """
    questions_file_path: str      # relative to the repo root
    number_of_questions: int
    random_seed: int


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
class RouterConfig:
    """
    Input: config models.router and router.routes.
    Output: the router's model and the routes it can choose from.
    Everything the router node needs besides LLMSettings.
    """
    model: ModelConfig
    routes: dict              # route name -> {"description": "..."}


@dataclass(frozen=True)
class ToolConfig:
    """
    Input: config models.tool.
    Output: the tool's model.
    Everything the tool node needs besides LLMSettings.
    """
    model: ModelConfig


@dataclass(frozen=True)
class GraderConfig:
    """
    Input: config models.grader and grader.pass_threshold.
    Output: the grader's model and the score a draft needs to pass.
    Everything the grader node needs besides LLMSettings.
    """
    model: ModelConfig
    pass_threshold: float


@dataclass(frozen=True)
class ProducerConfig:
    """
    Input: config models.producer.
    Output: the producer's model.
    Everything the producer node needs besides LLMSettings.
    """
    model: ModelConfig


@dataclass(frozen=True)
class VerifierConfig:
    """
    Input: config models.verifier.
    Output: the verifier's model.
    Everything the verifier node needs besides LLMSettings.
    """
    model: ModelConfig


@dataclass(frozen=True)
class FallbackConfig:
    """
    Input: config fallback.message.
    Output: the safe message returned when verification fails.
    Everything the fallback node needs (it makes no LLM call).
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
    router: RouterConfig
    tool: ToolConfig
    grader: GraderConfig
    producer: ProducerConfig
    verifier: VerifierConfig
    fallback: FallbackConfig
    eval_questions: EvalQuestionsConfig
    logging: LoggingConfig


# ---------------------------------------------------------------
# Loading
# ---------------------------------------------------------------

def get_required_value(section, key, section_path):
    """
    Input: a dict from the YAML, the key to read, and the section's path (e.g. "models.router") for error messages.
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
    router_section = get_required_value(raw_config, "router", "config")
    grader_section = get_required_value(raw_config, "grader", "config")
    fallback_section = get_required_value(raw_config, "fallback", "config")
    eval_questions_section = get_required_value(raw_config, "eval_questions", "config")
    logging_section = get_required_value(raw_config, "logging", "config")

    model_configs = {}
    for node_name in NODES_WITH_MODEL_CONFIG:
        node_model_section = get_required_value(models_section, node_name, "models")
        model_configs[node_name] = ModelConfig(
            model=get_required_value(node_model_section, "model", "models." + node_name),
            temperature=get_required_value(node_model_section, "temperature", "models." + node_name),
        )

    loop_config = LoopConfig(
        max_retries=get_required_value(loop_section, "max_retries", "loop"),
        max_verification_attempts=get_required_value(loop_section, "max_verification_attempts", "loop"),
        request_time_limit_seconds=get_required_value(loop_section, "request_time_limit_seconds", "loop"),
    )

    llm_settings = LLMSettings(
        timeout_seconds=get_required_value(llm_section, "timeout_seconds", "llm"),
        num_retries=get_required_value(llm_section, "num_retries", "llm"),
        providers=providers_section,
    )

    router_config = RouterConfig(
        model=model_configs[ROUTER_NODE],
        routes=get_required_value(router_section, "routes", "router"),
    )

    grader_config = GraderConfig(
        model=model_configs[GRADER_NODE],
        pass_threshold=get_required_value(grader_section, "pass_threshold", "grader"),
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
        router=router_config,
        tool=ToolConfig(model=model_configs[TOOL_NODE]),
        grader=grader_config,
        producer=ProducerConfig(model=model_configs[PRODUCER_NODE]),
        verifier=VerifierConfig(model=model_configs[VERIFIER_NODE]),
        fallback=fallback_config,
        eval_questions=eval_questions_config,
        logging=logging_config,
    )
    return app_config
