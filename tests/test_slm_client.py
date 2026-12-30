import pytest
from unittest.mock import patch

from src.models.slm_client import ask_model


def test_client_disables_retries():
    from src.models.slm_client import client

    assert client.max_retries == 0


@patch("src.models.slm_client.client.chat.completions.create")
def test_v2_selection(mock_create):
    ask_model("Hello", model="gate5-qwen2.5-3b-v2")
    assert mock_create.call_args.kwargs["model"] == "gate5-qwen2.5-3b-v2"


# Test a successful model response
@patch("src.models.slm_client.client.chat.completions.create")
def test_ask_model(mock_create):
    mock_create.return_value.choices[0].message.content = "Rome"

    result = ask_model("What is the capital of Italy?")

    assert result == "Rome"
    mock_create.assert_called_once()


# Test an unsupported model
def test_invalid_model():
    with pytest.raises(ValueError):
        ask_model("Hello", "unknown-model")


# Test a connection failure
@patch("src.models.slm_client.client.chat.completions.create")
def test_connection_failure(mock_create):
    mock_create.side_effect = ConnectionError("Server unavailable")

    with pytest.raises(ConnectionError):
        ask_model("Hello")

# Test that the configured default model is used
@patch("src.models.slm_client.client.chat.completions.create")
def test_default_model(mock_create):
    from src.models.slm_client import DEFAULT_MODEL

    mock_create.return_value.choices[0].message.content = "Rome"

    ask_model("Hello")

    assert mock_create.call_args.kwargs["model"] == DEFAULT_MODEL


# Test explicit model selection
@patch("src.models.slm_client.client.chat.completions.create")
def test_explicit_model(mock_create):
    mock_create.return_value.choices[0].message.content = "Rome"

    ask_model("Hello", model="llama-3.2-3b-instruct")

    assert mock_create.call_args.kwargs["model"] == "llama-3.2-3b-instruct"

# Test fine-tuned model selection
@patch("src.models.slm_client.client.chat.completions.create")
def test_finetuned_model(mock_create):
    mock_create.return_value.choices[0].message.content = "Rome"

    result = ask_model(
        "Hello",
        model="gate5-qwen2.5-3b-smoke"
    )

    assert result == "Rome"
    assert mock_create.call_args.kwargs["model"] == "gate5-qwen2.5-3b-smoke"

@patch("src.models.slm_client.client.chat.completions.create")
def test_ask_model_with_system_prompt(mock_create):
    mock_create.return_value.choices[0].message.content = "Rome"

    result = ask_model(
        "What is the capital of Italy?",
        system_prompt="Answer using only the city name."
    )

    assert result == "Rome"
    assert mock_create.call_args.kwargs["messages"] == [
        {
            "role": "system",
            "content": "Answer using only the city name."
        },
        {
            "role": "user",
            "content": "What is the capital of Italy?"
        }
    ]


@patch("src.models.slm_client.client.chat.completions.create")
def test_ask_model_without_system_prompt(mock_create):
    mock_create.return_value.choices[0].message.content = "Rome"

    ask_model("Hello")

    assert mock_create.call_args.kwargs["messages"] == [
        {"role": "user", "content": "Hello"}
    ]
    assert "max_tokens" not in mock_create.call_args.kwargs
    assert "response_format" not in mock_create.call_args.kwargs


@patch("src.models.slm_client.client.chat.completions.create")
def test_ask_model_with_max_tokens(mock_create):
    mock_create.return_value.choices[0].message.content = "Rome"

    result = ask_model("Hello", max_tokens=200)

    assert result == "Rome"
    assert mock_create.call_args.kwargs["max_tokens"] == 200


@patch("src.models.slm_client.client.chat.completions.create")
def test_ask_model_with_response_format(mock_create):
    mock_create.return_value.choices[0].message.content = '{"intent": "new_trip"}'
    schema = {"type": "json_schema", "json_schema": {"name": "intent", "schema": {"type": "object"}}}

    result = ask_model("Hello", response_format=schema)

    assert result == '{"intent": "new_trip"}'
    assert mock_create.call_args.kwargs["response_format"] == schema

@pytest.mark.parametrize(
    "env_value, expected",
    [
        ("gate5-qwen2.5-3b-v2", "gate5-qwen2.5-3b-v2"),
        (None, "qwen2.5-3b-instruct"),
        ("", "qwen2.5-3b-instruct"),
        ("   ", "qwen2.5-3b-instruct"),
        ("llama-3.2-3b-instruct", "llama-3.2-3b-instruct"),
        ("gate5-qwen2.5-3b-smoke", "gate5-qwen2.5-3b-smoke"),
        ("gate5-qwen2.5-3b-v1", "gate5-qwen2.5-3b-v1"),
    ]
)
def test_model_configuration(monkeypatch, tmp_path, env_value, expected):
    import sys
    import subprocess

    monkeypatch.setenv("GATE5_ENV_FILE", str(tmp_path / "missing.env"))
    if env_value is None:
        monkeypatch.delenv("GATE5_SLM_MODEL", raising=False)
    else:
        monkeypatch.setenv("GATE5_SLM_MODEL", env_value)

    result = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "from src.config import SLM_MODEL; print(SLM_MODEL)"
        ],
        text=True
    )

    assert result.strip() == expected


def test_model_configuration_reads_dotenv_file_and_respects_env_override(monkeypatch, tmp_path):
    import subprocess
    import sys

    env_file = tmp_path / ".env"
    env_file.write_text(
        '# Local Gate5 model config\n\nGATE5_SLM_MODEL="gate5-qwen2.5-3b-v2"\n',
        encoding="utf-8",
    )

    monkeypatch.setenv("GATE5_ENV_FILE", str(env_file))
    monkeypatch.delenv("GATE5_SLM_MODEL", raising=False)
    from_dotenv = subprocess.check_output(
        [sys.executable, "-c", "from src.config import SLM_MODEL; print(SLM_MODEL)"],
        text=True,
    )
    assert from_dotenv.strip() == "gate5-qwen2.5-3b-v2"

    # Explicit shell env var overrides .env
    monkeypatch.setenv("GATE5_SLM_MODEL", "gate5-qwen2.5-3b-v1")
    from_shell = subprocess.check_output(
        [sys.executable, "-c", "from src.config import SLM_MODEL; print(SLM_MODEL)"],
        text=True,
    )
    assert from_shell.strip() == "gate5-qwen2.5-3b-v1"