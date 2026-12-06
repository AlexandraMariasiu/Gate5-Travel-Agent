import json
import re
from collections import Counter
from pathlib import Path

import pytest

from src.agent.guide_qa import INSUFFICIENT_CONTEXT_MARKER
from src.schemas import GoldenDataset, TripRequest


ROOT = Path(__file__).resolve().parents[1]
SFT_PATH = ROOT / "data" / "sft" / "sft_part1.jsonl"
GOLDEN_PATH = Path(__file__).with_name("golden_dataset.json")
EVAL_CASES_PATH = Path(__file__).with_name("extraction_eval_cases.json")

TASK_TYPES = {"extraction", "rag_qa"}
ROLES = ["system", "user", "assistant"]
CONTEXT_LABELS = ["[Source Type]:", "[Section]:", "[Source URL]:", "[Passage Text]:"]


# Lowercase and drop punctuation so small formatting changes still count as the same prompt
def normalize_prompt(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


# The prompt the model answers: the whole user message for extraction,
# only the question after the retrieved passages for RAG Q&A
def user_prompt(example):
    content = example["messages"][1]["content"]
    if example["task_type"] == "rag_qa":
        return content.split("User question:\n", 1)[1]
    return content


@pytest.fixture(scope="module")
def sft_examples():
    lines = SFT_PATH.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


@pytest.fixture(scope="module")
def evaluation_prompts():
    golden = GoldenDataset.model_validate_json(GOLDEN_PATH.read_bytes())
    eval_cases = json.loads(EVAL_CASES_PATH.read_text(encoding="utf-8"))["cases"]

    prompts = [case.user_request for case in golden.cases]
    prompts += [case["user_message"] for case in eval_cases]
    return prompts


def test_sft_dataset_size_and_task_mix(sft_examples):
    counts = Counter(example["task_type"] for example in sft_examples)

    assert 40 <= len(sft_examples) <= 70
    assert 25 <= counts["extraction"] <= 40
    assert 15 <= counts["rag_qa"] <= 30


def test_sft_lines_match_chat_template(sft_examples):
    for index, example in enumerate(sft_examples):
        assert set(example) == {"messages", "task_type", "city"}, f"line {index + 1}"
        assert example["task_type"] in TASK_TYPES, f"line {index + 1}"
        assert example["city"] is None or example["city"].strip(), f"line {index + 1}"

        assert [message["role"] for message in example["messages"]] == ROLES, f"line {index + 1}"
        for message in example["messages"]:
            assert set(message) == {"role", "content"}, f"line {index + 1}"
            assert isinstance(message["content"], str) and message["content"].strip(), f"line {index + 1}"


def test_sft_extraction_outputs_are_valid_trip_requests(sft_examples):
    extraction = [example for example in sft_examples if example["task_type"] == "extraction"]

    for example in extraction:
        output = example["messages"][2]["content"]
        request = TripRequest.model_validate_json(output)

        # Every field is written explicitly, missing values stay null
        assert set(json.loads(output)) == set(TripRequest.model_fields), output
        assert request.city == example["city"], output


def test_sft_extraction_covers_baseline_failure_modes(sft_examples):
    requests = [
        (example["messages"][1]["content"].casefold(), TripRequest.model_validate_json(example["messages"][2]["content"]))
        for example in sft_examples
        if example["task_type"] == "extraction"
    ]

    for word, pace in [("slow", "relaxed"), ("chill", "relaxed"), ("packed", "intensive"), ("fast", "intensive")]:
        assert any(word in message and request.pace == pace for message, request in requests), word
    for word, budget in [("student", "low"), ("tight budget", "low"), ("splurge", "high")]:
        assert any(word in message and request.budget == budget for message, request in requests), word

    assert any(message == message.lower() for message, _ in requests)
    assert any(request.city is None for _, request in requests)
    assert any(request.days is not None and request.days > 3 for _, request in requests)
    assert any(
        request.city and request.days is None and not request.interests and request.budget is None
        for _, request in requests
    )


def test_sft_rag_examples_use_context_format_and_cite_sources(sft_examples):
    rag = [example for example in sft_examples if example["task_type"] == "rag_qa"]

    refusals = 0
    for example in rag:
        user = example["messages"][1]["content"]
        answer = example["messages"][2]["content"]
        assert user.startswith("Retrieved passages:\n"), user
        assert "\n\nUser question:\n" in user, user
        for label in CONTEXT_LABELS:
            assert label in user, label

        if answer == INSUFFICIENT_CONTEXT_MARKER:
            refusals += 1
            continue

        # Grounded answers cite at least one retrieved source URL
        urls = re.findall(r"\[Source URL\]: (\S+)", user)
        assert any(url in answer for url in urls), answer
        assert INSUFFICIENT_CONTEXT_MARKER not in answer

    assert refusals >= 3


def test_sft_examples_cover_several_cities(sft_examples):
    cities = Counter(example["city"] for example in sft_examples if example["city"])

    assert len(cities) >= 6
    assert cities["Rome"] < len(sft_examples) / 3


def test_sft_prompts_do_not_overlap_evaluation_sets(sft_examples, evaluation_prompts):
    sft_prompts = [normalize_prompt(user_prompt(example)) for example in sft_examples]
    eval_prompts = [normalize_prompt(prompt) for prompt in evaluation_prompts]

    assert len(sft_prompts) == len(set(sft_prompts))
    for sft_prompt in sft_prompts:
        for eval_prompt in eval_prompts:
            assert eval_prompt not in sft_prompt and sft_prompt not in eval_prompt, (sft_prompt, eval_prompt)
