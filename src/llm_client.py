import json
import time
from dataclasses import dataclass

import litellm


@dataclass(frozen=True)
class LLMUsage:
    """
    Input: filled in by the LLM client after each model call.
    Output: which model ran, tokens used, cost and time taken.
    Shared by every node's LLM response, so usage is recorded the same way everywhere.
    """
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float           # 0.0 for local Ollama models
    latency_seconds: float


@dataclass(frozen=True)
class LLMCallResult:
    """
    Input: built by call_llm after the model answers.
    Output: the raw text, the parsed JSON (None if no schema was given), and the usage.
    Nodes turn this into their own <Node>LLMResponse dataclass.
    """
    text: str
    parsed: dict | None
    usage: LLMUsage


def call_llm(model_config, messages, json_schema, llm_settings):
    """
    Input: the node's ModelConfig (model string + temperature), chat messages,
           an optional JSON schema (None for plain text), and the shared LLMSettings.
    Output: LLMCallResult with the model's text, the parsed JSON if a schema was given, and the usage.
    Temperature is sent only if set; provider extras (api_base, num_ctx) only if config providers lists them.
    """
    model_name = model_config.model

    request_arguments = {
        "model": model_name,
        "messages": messages,
        "timeout": llm_settings.timeout_seconds,
        "num_retries": llm_settings.num_retries,
    }
    if model_config.temperature is not None:
        request_arguments["temperature"] = model_config.temperature

    provider_name = model_name.split("/")[0]
    if provider_name in llm_settings.providers:
        provider_settings = llm_settings.providers[provider_name]
        if "api_base" in provider_settings:
            request_arguments["api_base"] = provider_settings["api_base"]
        if "num_ctx" in provider_settings:
            request_arguments["num_ctx"] = provider_settings["num_ctx"]

    if json_schema is not None:
        request_arguments["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "node_response", "schema": json_schema},
        }

    start_time = time.time()
    response = litellm.completion(**request_arguments)
    latency_seconds = time.time() - start_time

    response_text = response.choices[0].message.content

    try:
        cost_usd = litellm.completion_cost(completion_response=response)
    except Exception:
        cost_usd = 0.0          # local models have no price entry

    usage = LLMUsage(
        model=model_name,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
        cost_usd=cost_usd,
        latency_seconds=latency_seconds,
    )

    parsed_json = None
    if json_schema is not None:
        try:
            parsed_json = json.loads(response_text)
        except json.JSONDecodeError as error:
            raise ValueError("LLM answer is not valid JSON: " + response_text) from error

        for required_field in json_schema.get("required", []):
            if required_field not in parsed_json:
                raise ValueError("LLM answer is missing field '" + required_field + "': " + response_text)

    return LLMCallResult(text=response_text, parsed=parsed_json, usage=usage)
