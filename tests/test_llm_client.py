from types import SimpleNamespace
from unittest.mock import patch

from src.common.config_args import LLMSettings, ModelConfig
from src.llm_client import call_llm


MESSAGES = [{"role": "user", "content": "hello"}]


def make_fake_response():
    """
    Input: none.
    Output: an object shaped like a LiteLLM completion response.
    """
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="hi"))],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=1),
    )


def test_call_llm_sends_num_ctx_when_provider_has_it():
    """
    Input: an ollama_chat model whose provider settings have num_ctx.
    Output: passes if the request includes num_ctx and api_base.
    """
    llm_settings = LLMSettings(
        timeout_seconds=10,
        num_retries=0,
        providers={"ollama_chat": {"api_base": "http://localhost:11434", "num_ctx": 32768}},
    )
    model_config = ModelConfig(model="ollama_chat/llama3.1:8b", temperature=0)

    with patch("src.llm_client.litellm.completion", return_value=make_fake_response()) as fake_completion:
        call_llm(model_config, MESSAGES, None, llm_settings)

    request_arguments = fake_completion.call_args.kwargs
    assert request_arguments["num_ctx"] == 32768
    assert request_arguments["api_base"] == "http://localhost:11434"


def test_call_llm_does_not_send_num_ctx_for_other_providers():
    """
    Input: a model from a provider with no settings in config.
    Output: passes if the request has no num_ctx and no api_base.
    """
    llm_settings = LLMSettings(
        timeout_seconds=10,
        num_retries=0,
        providers={"ollama_chat": {"api_base": "http://localhost:11434", "num_ctx": 32768}},
    )
    model_config = ModelConfig(model="gemini/gemini-2.0-flash-lite", temperature=0)

    with patch("src.llm_client.litellm.completion", return_value=make_fake_response()) as fake_completion:
        call_llm(model_config, MESSAGES, None, llm_settings)

    request_arguments = fake_completion.call_args.kwargs
    assert "num_ctx" not in request_arguments
    assert "api_base" not in request_arguments


def test_call_llm_does_not_send_temperature_when_not_set():
    """
    Input: a ModelConfig with temperature None.
    Output: passes if the request has no temperature.
    """
    llm_settings = LLMSettings(timeout_seconds=10, num_retries=0, providers={})
    model_config = ModelConfig(model="gemini/gemini-3.5-flash-lite", temperature=None)

    with patch("src.llm_client.litellm.completion", return_value=make_fake_response()) as fake_completion:
        call_llm(model_config, MESSAGES, None, llm_settings)

    assert "temperature" not in fake_completion.call_args.kwargs


def test_call_llm_sends_temperature_when_set():
    """
    Input: a ModelConfig with temperature 0.
    Output: passes if the request has temperature 0.
    """
    llm_settings = LLMSettings(timeout_seconds=10, num_retries=0, providers={})
    model_config = ModelConfig(model="ollama_chat/llama3.1:8b", temperature=0)

    with patch("src.llm_client.litellm.completion", return_value=make_fake_response()) as fake_completion:
        call_llm(model_config, MESSAGES, None, llm_settings)

    assert fake_completion.call_args.kwargs["temperature"] == 0
