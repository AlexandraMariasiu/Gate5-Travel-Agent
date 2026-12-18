"""Check that no SFT prompt is also in an evaluation set (golden, extraction, tool selection, intent).

    python scripts/check_training_overlap.py

Prints the closest training prompt of every evaluation prompt. Exits with 1 if a prompt is in both sets;
paraphrases (same sentence with another city, for example) are only listed, so a person can decide.
"""

import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_intent_classification import load_eval_cases

SFT_PATHS = [ROOT / "data" / "sft" / f"sft_part{part}.jsonl" for part in (1, 2, 3)]
GOLDEN_PATH = ROOT / "tests" / "golden_dataset.json"
EXTRACTION_CASES_PATH = ROOT / "tests" / "extraction_eval_cases.json"
TOOL_CASES_PATH = ROOT / "tests" / "tool_selection_eval_cases.json"

MAX_SIMILARITY = 0.7
# Shorter prompts ("2 days", "Rome") are part of many sentences, so they only have to be different
MIN_CONTAINED_WORDS = 4


# Lowercase and drop punctuation so small formatting changes still count as the same prompt
def normalize_prompt(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


# Only the user's own words, without passages, itinerary, candidate places or conversation state
def user_prompt(example: dict) -> str:
    content = example["messages"][1]["content"]
    for marker in ("User question:\n", "User request:\n", "\nUser message: "):
        if marker in content:
            return content.split(marker, 1)[1]
    return content


def load_training_examples(paths=SFT_PATHS) -> list[dict]:
    return [
        json.loads(line)
        for path in paths
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# case id -> prompt for every evaluation set, held_out included: training must not contain those either
def load_evaluation_prompts() -> dict[str, str]:
    prompts = {}
    for case in json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["cases"]:
        prompts[case["test_id"]] = case["user_request"]
    for path in (EXTRACTION_CASES_PATH, TOOL_CASES_PATH):
        for case in json.loads(path.read_text(encoding="utf-8"))["cases"]:
            prompts[case["case_id"]] = case["user_message"]
    for case in load_eval_cases():
        prompts.setdefault(case["id"], case["message"])
    return prompts


def similarity(first: str, second: str) -> float:
    return SequenceMatcher(None, normalize_prompt(first), normalize_prompt(second)).ratio()


def is_overlap(training_prompt: str, eval_prompt: str) -> bool:
    training, evaluation = normalize_prompt(training_prompt), normalize_prompt(eval_prompt)
    if training == evaluation:
        return True
    shorter, longer = sorted((training, evaluation), key=len)
    return len(shorter.split()) >= MIN_CONTAINED_WORDS and f" {shorter} " in f" {longer} "


def is_paraphrase(training_prompt: str, eval_prompt: str) -> bool:
    return similarity(training_prompt, eval_prompt) >= MAX_SIMILARITY


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    training_prompts = [user_prompt(example) for example in load_training_examples()]
    evaluation_prompts = load_evaluation_prompts()

    overlaps, paraphrases = [], []
    for case_id, prompt in evaluation_prompts.items():
        closest = max(training_prompts, key=lambda text: similarity(text, prompt))
        print(f"\n{case_id} | Similarity: {similarity(closest, prompt):.1%}")
        print("Evaluation:", prompt)
        print("Training:  ", closest)
        for text in training_prompts:
            if is_overlap(text, prompt):
                overlaps.append((case_id, text))
            elif is_paraphrase(text, prompt):
                paraphrases.append((case_id, text))

    print(f"\n{len(training_prompts)} training prompts, {len(evaluation_prompts)} evaluation prompts, "
          f"{len(overlaps)} overlaps, {len(paraphrases)} paraphrases")
    for case_id, text in overlaps:
        print(f"OVERLAP {case_id}: {text}")
    for case_id, text in paraphrases:
        print(f"PARAPHRASE {case_id}: {text}")
    if overlaps:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
