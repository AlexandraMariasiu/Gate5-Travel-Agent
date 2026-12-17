import asyncio
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import pytest

from scripts.check_training_overlap import (
    is_overlap,
    is_paraphrase,
    load_evaluation_prompts,
    load_training_examples,
    user_prompt as training_prompt,
)
from src.agent.guide_qa import GUIDE_SYSTEM_PROMPT, INSUFFICIENT_CONTEXT_MARKER
from src.agent.intents import INTENT_SYSTEM_PROMPT, parse_intent_response
from src.agent.models import Intent
from src.mcp_server import mcp
from src.models.edit_extractor import EDIT_SYSTEM_PROMPT
from src.models.request_extractor import EXTRACTION_SYSTEM_PROMPT
from src.models.tool_selector import build_mcp_tool_selection_prompt, parse_tool_selection
from src.schemas import EditAction, EditRequest, GoldenDataset, TripRequest


ROOT = Path(__file__).resolve().parents[1]
SFT_PATH = ROOT / "data" / "sft" / "sft_part1.jsonl"
SFT_PART2_PATH = ROOT / "data" / "sft" / "sft_part2.jsonl"
SFT_PART3_PATH = ROOT / "data" / "sft" / "sft_part3.jsonl"
GOLDEN_PATH = Path(__file__).with_name("golden_dataset.json")
EVAL_CASES_PATH = Path(__file__).with_name("extraction_eval_cases.json")
TOOL_CASES_PATH = Path(__file__).with_name("tool_selection_eval_cases.json")

TASK_TYPES = {"extraction", "rag_qa"}
PART2_TASK_TYPES = {"edit_extraction", "tool_selection", "extraction"}
ALL_TASK_TYPES = {"extraction", "rag_qa", "edit_extraction", "tool_selection", "intent_classification"}
ROLES = ["system", "user", "assistant"]
CONTEXT_LABELS = ["[Source Type]:", "[Section]:", "[Source URL]:", "[Passage Text]:"]
TOOLS = ["search_places", "get_place_details", "validate_day", "search_travel_notes", None]
PART2_CITIES = {"Rome", "Florence", "Paris", "Lisbon", "Vienna", "Kyoto", "Barcelona"}

# A place the user rules out, e.g. "I already saw the Colosseum" or "skip Sagrada Família"
NEGATED_PLACE = re.compile(
    r"\b(?:already\s+(?:seen|saw|visited|did)|been\s+to|skip|not\s+interested\s+in|avoid)\s+"
    r"(?:the\s+)?(?P<place>[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*)"
)


# Lowercase and drop punctuation so small formatting changes still count as the same prompt
def normalize_prompt(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


# The prompt the model answers: the whole user message for extraction, only the question after
# the retrieved passages for RAG Q&A, and only the request after the itinerary or candidate places
def user_prompt(example):
    content = example["messages"][1]["content"]
    if example["task_type"] == "rag_qa":
        return content.split("User question:\n", 1)[1]
    if example["task_type"] == "edit_extraction" or "\nUser request:\n" in content:
        return content.split("User request:\n", 1)[1]
    return content


def by_task(examples, task_type):
    return [example for example in examples if example["task_type"] == task_type]


def load_jsonl(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


@pytest.fixture(scope="module")
def sft_examples():
    return load_jsonl(SFT_PATH)


@pytest.fixture(scope="module")
def part2_examples():
    return load_jsonl(SFT_PART2_PATH)


@pytest.fixture(scope="module")
def part3_examples():
    return load_jsonl(SFT_PART3_PATH)


@pytest.fixture(scope="module")
def all_examples(sft_examples, part2_examples):
    return sft_examples + part2_examples


@pytest.fixture(scope="module")
def evaluation_prompts():
    golden = GoldenDataset.model_validate_json(GOLDEN_PATH.read_bytes())
    eval_cases = json.loads(EVAL_CASES_PATH.read_text(encoding="utf-8"))["cases"]
    tool_cases = json.loads(TOOL_CASES_PATH.read_text(encoding="utf-8"))["cases"]

    prompts = [case.user_request for case in golden.cases]
    prompts += [case["user_message"] for case in eval_cases]
    prompts += [case["user_message"] for case in tool_cases]
    return prompts


@pytest.fixture(scope="module")
def mcp_tool_prompt():
    # Same tool definitions MCPToolClient.list_tools() returns for scripts/eval_tool_selection.py
    tools = asyncio.run(mcp.list_tools())
    definitions = [
        {"name": tool.name, "description": tool.description or "", "inputSchema": tool.inputSchema or {}}
        for tool in tools
    ]
    return build_mcp_tool_selection_prompt(definitions)


def test_sft_dataset_size_and_task_mix(sft_examples):
    counts = Counter(example["task_type"] for example in sft_examples)

    assert 40 <= len(sft_examples) <= 70
    assert 25 <= counts["extraction"] <= 40
    assert 15 <= counts["rag_qa"] <= 30


def test_sft_part2_size_and_task_mix(sft_examples, part2_examples):
    counts = Counter(example["task_type"] for example in part2_examples)

    assert 45 <= len(part2_examples) <= 80
    assert 100 <= len(sft_examples) + len(part2_examples) <= 135
    assert 25 <= counts["edit_extraction"] <= 40
    assert 20 <= counts["tool_selection"] <= 35
    assert 5 <= counts["extraction"] <= 10


@pytest.mark.parametrize("path, task_types", [
    (SFT_PATH, TASK_TYPES), (SFT_PART2_PATH, PART2_TASK_TYPES), (SFT_PART3_PATH, ALL_TASK_TYPES),
])
def test_sft_lines_match_chat_template(path, task_types):
    for index, example in enumerate(load_jsonl(path)):
        assert set(example) == {"messages", "task_type", "city"}, f"{path.name} line {index + 1}"
        assert example["task_type"] in task_types, f"{path.name} line {index + 1}"
        assert example["city"] is None or example["city"].strip(), f"{path.name} line {index + 1}"

        assert [message["role"] for message in example["messages"]] == ROLES, f"{path.name} line {index + 1}"
        for message in example["messages"]:
            assert set(message) == {"role", "content"}, f"{path.name} line {index + 1}"
            assert isinstance(message["content"], str) and message["content"].strip(), f"{path.name} line {index + 1}"


def test_sft_extraction_outputs_are_valid_trip_requests(all_examples):
    extraction = by_task(all_examples, "extraction")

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


def test_sft_part2_extraction_keeps_negated_places_out_of_interests(part2_examples):
    for example in by_task(part2_examples, "extraction"):
        message = example["messages"][1]["content"]
        request = TripRequest.model_validate_json(example["messages"][2]["content"])

        assert example["messages"][0]["content"] == EXTRACTION_SYSTEM_PROMPT
        negated = [match.group("place") for match in NEGATED_PLACE.finditer(message)]
        assert negated, message
        interests = " ".join(request.interests).casefold()
        for place in negated:
            assert place.casefold() not in interests, (place, request.interests)
        assert request.interests, message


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


def test_sft_edit_examples_use_edit_extractor_prompt_and_valid_edit_requests(part2_examples):
    for example in by_task(part2_examples, "edit_extraction"):
        system, user, assistant = (message["content"] for message in example["messages"])
        itinerary = user.split("\n\nUser request:\n", 1)[0]
        edit = EditRequest.model_validate_json(assistant)

        # Same prompt as extract_edit_request(): system prompt + build_edit_user_prompt()
        assert system == EDIT_SYSTEM_PROMPT
        assert user.startswith("Current itinerary:\nCity: ") and "\n\nUser request:\n" in user
        assert itinerary.splitlines()[1] == f"City: {example['city']}"

        # Every field is written explicitly and pinned stops are always kept
        assert list(json.loads(assistant)) == list(EditRequest.model_fields), assistant
        assert edit.keep_pinned is True

        day_numbers = [int(day) for day in re.findall(r"^Day (\d):$", itinerary, re.MULTILINE)]
        if edit.target_day is not None:
            assert edit.target_day in day_numbers, assistant
        if edit.target_place is not None:
            # The stop to replace or remove exists in the itinerary and is not pinned
            assert re.search(rf": {re.escape(edit.target_place)}$", itinerary, re.MULTILINE), assistant
        if edit.place_name is not None:
            assert edit.place_name not in itinerary, assistant


def test_sft_edit_examples_cover_all_edit_types(part2_examples):
    edits = [
        (example["messages"][1]["content"], EditRequest.model_validate_json(example["messages"][2]["content"]))
        for example in by_task(part2_examples, "edit_extraction")
    ]
    actions = Counter(edit.action for _, edit in edits)

    assert all(actions[action] >= 5 for action in EditAction), actions
    # Indoor afternoon swap, museum near a landmark, relaxing a day, unverified place, pinned stops kept
    assert any(e.action == EditAction.REPLACE_ACTIVITY and e.indoor and e.target_slot == "afternoon" for _, e in edits)
    assert any(e.action == EditAction.ADD_ACTIVITY and e.category == "museums" and e.near_place for _, e in edits)
    assert any(e.action == EditAction.CHANGE_PACE and e.new_pace == "relaxed" for _, e in edits)
    assert sum(e.action == EditAction.ADD_ACTIVITY and e.place_name is not None for _, e in edits) >= 3
    assert sum(
        e.action == EditAction.REPLACE_ACTIVITY and "[PINNED]" in user and f"{e.target_place} [PINNED]" not in user
        for user, e in edits
    ) >= 3
    assert {slot for _, e in edits for slot in [e.target_slot] if slot} == {"morning", "afternoon", "evening"}
    assert any(e.target_day is None for _, e in edits)


def test_sft_tool_selection_examples_use_mcp_prompt_and_valid_outputs(part2_examples, mcp_tool_prompt):
    examples = by_task(part2_examples, "tool_selection")
    selected = Counter()

    for example in examples:
        system, user, assistant = (message["content"] for message in example["messages"])
        tool = parse_tool_selection(assistant)
        selected[tool] += 1

        # Same system prompt as scripts/eval_tool_selection.py and exactly {"tool": ...}
        assert system == mcp_tool_prompt
        assert assistant == json.dumps({"tool": tool})

        # Place-detail requests always carry the candidate provider and provider_id
        if tool == "get_place_details":
            assert user.startswith("Candidate places:\n"), user
        if user.startswith("Candidate places:\n"):
            assert re.search(r"provider: \w+, provider_id: \S+\)", user), user

    assert all(selected[tool] >= 5 for tool in TOOLS), selected
    # Candidate context also appears for other tools, so it does not decide the answer on its own
    with_candidates = {
        parse_tool_selection(example["messages"][2]["content"])
        for example in examples
        if example["messages"][1]["content"].startswith("Candidate places:\n")
    }
    assert with_candidates >= {"search_places", "get_place_details", "validate_day", None}


def test_sft_tool_selection_null_covers_unsupported_requests(part2_examples):
    null_prompts = [
        user_prompt(example).casefold()
        for example in by_task(part2_examples, "tool_selection")
        if parse_tool_selection(example["messages"][2]["content"]) is None
    ]

    for words in [("strike",), ("price", "cost"), ("reserve", "book", "passes", "tickets"), ("right now", "weather")]:
        assert any(word in prompt for prompt in null_prompts for word in words), words
    # Missing information: no city in the request
    assert any(example["city"] is None for example in by_task(part2_examples, "tool_selection"))


def test_sft_examples_cover_several_cities(sft_examples, all_examples):
    cities = Counter(example["city"] for example in sft_examples if example["city"])

    assert len(cities) >= 6
    assert cities["Rome"] < len(sft_examples) / 3

    all_cities = Counter(example["city"] for example in all_examples if example["city"])
    assert all_cities["Rome"] < len(all_examples) / 3


def test_sft_part2_covers_all_target_cities(part2_examples):
    for task_type in ("edit_extraction", "tool_selection"):
        cities = {example["city"] for example in by_task(part2_examples, task_type)}
        assert cities >= PART2_CITIES, (task_type, PART2_CITIES - cities)


def test_sft_prompts_do_not_overlap_evaluation_sets(all_examples, evaluation_prompts):
    sft_prompts = [normalize_prompt(user_prompt(example)) for example in all_examples]
    eval_prompts = [normalize_prompt(prompt) for prompt in evaluation_prompts]

    assert len(sft_prompts) == len(set(sft_prompts))
    for sft_prompt in sft_prompts:
        for eval_prompt in eval_prompts:
            assert eval_prompt not in sft_prompt and sft_prompt not in eval_prompt, (sft_prompt, eval_prompt)


def test_sft_part2_prompts_are_not_paraphrases_of_evaluation_sets(part2_examples, evaluation_prompts):
    eval_prompts = [normalize_prompt(prompt) for prompt in evaluation_prompts]

    for example in part2_examples:
        sft_prompt = normalize_prompt(user_prompt(example))
        for eval_prompt in eval_prompts:
            similarity = SequenceMatcher(None, sft_prompt, eval_prompt).ratio()
            assert similarity < 0.7, (similarity, sft_prompt, eval_prompt)


# --- Part 3: intent classification and fixes for the dev-set failures ---

INTENT_USER_PROMPT = re.compile(
    r"Has existing itinerary: (?P<trip>yes|no)\nAwaiting missing trip details: (?P<awaiting>yes|no)\nUser message: (?P<message>\S.*)"
)


def intent_examples(examples):
    rows = []
    for example in by_task(examples, "intent_classification"):
        match = INTENT_USER_PROMPT.fullmatch(example["messages"][1]["content"])
        assert match, example["messages"][1]["content"]
        rows.append((match, parse_intent_response(example["messages"][2]["content"])))
    return rows


def test_sft_part3_size_and_task_mix(part3_examples):
    counts = Counter(example["task_type"] for example in part3_examples)

    assert 30 <= len(part3_examples) <= 45
    assert 20 <= counts["intent_classification"] <= 25
    assert 10 <= len(part3_examples) - counts["intent_classification"] <= 20


# The model is trained on exactly the system prompts the app sends, for all 5 task types
def test_sft_system_prompts_match_the_app(mcp_tool_prompt):
    prompts = {
        "extraction": EXTRACTION_SYSTEM_PROMPT,
        "rag_qa": GUIDE_SYSTEM_PROMPT,
        "edit_extraction": EDIT_SYSTEM_PROMPT,
        "tool_selection": mcp_tool_prompt,
        "intent_classification": INTENT_SYSTEM_PROMPT,
    }
    examples = load_training_examples()

    assert {example["task_type"] for example in examples} == set(prompts)
    for example in examples:
        assert example["messages"][0]["content"] == prompts[example["task_type"]], user_prompt(example)[:80]


def test_sft_part3_intent_examples_match_app_format(part3_examples):
    for example in by_task(part3_examples, "intent_classification"):
        answer = example["messages"][2]["content"]
        assert answer == json.dumps({"intent": parse_intent_response(answer).value})
    for match, intent in intent_examples(part3_examples):
        # There is nothing to edit without an itinerary
        if intent == Intent.EDIT_TRIP:
            assert match["trip"] == "yes", match["message"]


def test_sft_part3_intent_examples_cover_boundary_cases(part3_examples):
    rows = intent_examples(part3_examples)
    counts = Counter(intent for _, intent in rows)

    assert all(counts[intent] >= 4 for intent in Intent), counts
    # Short follow-ups, start over with an existing trip, and a guide question while details are missing
    followups = [m for m, intent in rows if m["awaiting"] == "yes" and intent == Intent.NEW_TRIP]
    assert len(followups) >= 3 and any(m["message"].isdigit() for m in followups)
    assert any(m["trip"] == "yes" and intent == Intent.NEW_TRIP for m, intent in rows)
    assert any(m["awaiting"] == "yes" and intent == Intent.GUIDE_QUESTION for m, intent in rows)
    # "How do I buy" is advice, "buy for me" is a booking, opening hours of one place are a schedule check
    by_message = {m["message"].casefold(): intent for m, intent in rows}
    assert any("how do i pay" in text and intent == Intent.GUIDE_QUESTION for text, intent in by_message.items())
    assert any("buy our" in text and intent == Intent.OUT_OF_SCOPE for text, intent in by_message.items())
    assert any("open on" in text and intent == Intent.NEW_TRIP for text, intent in by_message.items())


def test_sft_part3_fix_outputs_are_valid(part3_examples):
    for example in by_task(part3_examples, "extraction"):
        output = json.loads(example["messages"][2]["content"])
        assert set(output) == set(TripRequest.model_fields)
        assert TripRequest.model_validate(output).city == example["city"]

    for example in by_task(part3_examples, "edit_extraction"):
        _, user, answer = (message["content"] for message in example["messages"])
        edit = EditRequest.model_validate_json(answer)
        assert list(json.loads(answer)) == list(EditRequest.model_fields) and edit.keep_pinned is True
        if edit.target_place is not None:
            assert re.search(rf": {re.escape(edit.target_place)}$", user, re.MULTILINE), answer
        # "a church" or "an indoor museum" is a category, not the name of a place
        assert edit.place_name is None, answer

    for example in by_task(part3_examples, "tool_selection"):
        answer = example["messages"][2]["content"]
        assert answer == json.dumps({"tool": parse_tool_selection(answer)})

    for example in by_task(part3_examples, "rag_qa"):
        _, user, answer = (message["content"] for message in example["messages"])
        assert any(url in answer for url in re.findall(r"\[Source URL\]: (\S+)", user)), answer
        assert not re.search(r"\bpassage\s*\d", answer, re.IGNORECASE), answer


# Part 2 always lists candidate places for get_place_details, but the app and the eval cases do not
def test_sft_part3_teaches_place_details_without_candidates(part3_examples):
    details = [
        example["messages"][1]["content"]
        for example in by_task(part3_examples, "tool_selection")
        if parse_tool_selection(example["messages"][2]["content"]) == "get_place_details"
    ]
    assert len(details) >= 3
    assert not any(text.startswith("Candidate places:") for text in details)


def test_sft_part3_covers_several_cities(part3_examples):
    for examples in (part3_examples, by_task(part3_examples, "intent_classification")):
        cities = Counter(example["city"] for example in examples if example["city"])
        assert len(cities) >= 6
        assert cities.most_common(1)[0][1] < len(examples) / 3


def test_sft_parts_have_no_prompt_overlap_with_evaluation_sets(part3_examples):
    evaluation = load_evaluation_prompts()
    assert {"GD01", "GD18", "EX01", "TS01"} <= set(evaluation)

    training = [training_prompt(example) for example in load_training_examples()]
    assert len({normalize_prompt(text) for text in training}) == len(training)
    for text in training:
        for case_id, prompt in evaluation.items():
            assert not is_overlap(text, prompt), (case_id, text)
    for text in map(training_prompt, part3_examples):
        for case_id, prompt in evaluation.items():
            assert not is_paraphrase(text, prompt), (case_id, text)


@pytest.mark.parametrize(
    "training, evaluation, expected",
    [
        ("Plan a two-day trip to Rome!", "plan a two day trip to rome", True),
        ("Please plan a trip to Rome with my family", "plan a trip to Rome", True),
        ("3", "Plan a 3 day trip to Rome", False),
        ("Two slow days in Vienna", "Can you plan a trip for me?", False),
    ],
)
def test_overlap_rule(training, evaluation, expected):
    assert is_overlap(training, evaluation) is expected
