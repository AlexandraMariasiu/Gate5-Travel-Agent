import json
from difflib import SequenceMatcher
from src.evaluation.results_format import load_eval_set

with open("data/sft/sft_part1.jsonl") as f:
    training = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

training_prompts = [
    example["messages"][1]["content"]
    for example in training
    if example["task_type"] == "extraction"
]

eval_set = load_eval_set()

for case in eval_set.cases:
    closest = max(
        training_prompts,
        key=lambda text: SequenceMatcher(
            None,
            case.user_message.lower(),
            text.lower()
        ).ratio()
    )

    similarity = SequenceMatcher(
        None,
        case.user_message.lower(),
        closest.lower()
    ).ratio()

    print(f"\n{case.case_id} | Similarity: {similarity:.1%}")
    print("Evaluation:", case.user_message)
    print("Training:  ", closest)
