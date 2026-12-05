import json
from pathlib import Path
from collections import Counter


DATASET_PATH = Path(__file__).parent / "tool_selection_eval_cases.json"

VALID_TOOLS = {
    "search_places",
    "get_place_details",
    "validate_day",
    "search_travel_notes",
    None
}


def load_cases():
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    return data["cases"]


# Check the number of evaluation cases
def test_dataset_size():
    assert len(load_cases()) == 15


# Check that case IDs are unique
def test_unique_case_ids():
    ids = [case["case_id"] for case in load_cases()]
    assert len(ids) == len(set(ids))


# Check required fields
def test_required_fields():
    for case in load_cases():
        assert case["case_id"]
        assert case["description"]
        assert case["tags"]
        assert case["user_message"].strip()
        assert "expected_tool" in case


# Check that expected tools are supported
def test_valid_tool_names():
    for case in load_cases():
        assert case["expected_tool"] in VALID_TOOLS


# Check that all tool categories are equally represented
def test_balanced_dataset():
    counts = Counter(
        case["expected_tool"] for case in load_cases()
    )

    assert set(counts) == VALID_TOOLS
    assert all(count == 3 for count in counts.values())