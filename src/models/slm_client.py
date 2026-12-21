from openai import OpenAI
from src.config import SLM_MODEL

# Base models used for baseline evaluation
BASE_MODELS = [
    "qwen2.5-3b-instruct",
    "llama-3.2-3b-instruct",
]

# Fine-tuned models
FINETUNED_MODELS = [
    "gate5-qwen2.5-3b-smoke",
    "gate5-qwen2.5-3b-v1",
    "gate5-qwen2.5-3b-v2",
]

# All supported models
MODELS = BASE_MODELS + FINETUNED_MODELS

DEFAULT_MODEL = SLM_MODEL

# Connect to LM Studio
client = OpenAI(
    base_url="http://localhost:1234/v1",
    api_key="lm-studio",
    timeout=60.0,
    max_retries=0,
)


# Send a prompt to the selected model and return its response
def ask_model(
    prompt,
    model=DEFAULT_MODEL,
    *,
    system_prompt=None,
    max_tokens=None,
    response_format=None,
):
    if model not in MODELS:
        raise ValueError(f"Unknown model: {model}")

    messages = []

    if system_prompt is not None:
        messages.append({
            "role": "system",
            "content": system_prompt
        })

    messages.append({
        "role": "user",
        "content": prompt
    })

    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": 0,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if response_format is not None:
        kwargs["response_format"] = response_format

    response = client.chat.completions.create(**kwargs)

    return response.choices[0].message.content