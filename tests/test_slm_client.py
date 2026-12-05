import pytest
from unittest.mock import patch

from src.models.slm_client import ask_model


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