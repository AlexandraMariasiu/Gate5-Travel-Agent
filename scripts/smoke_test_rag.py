import json
from pathlib import Path

from src.models.slm_client import ask_model
from src.agent.guide_qa import format_rag_context


DATASET_PATH = Path("data/sft/sft_part1.jsonl")

with DATASET_PATH.open(encoding="utf-8") as file:
    dataset = [json.loads(line) for line in file if line.strip()]

rag_example = next(
    item for item in dataset
    if item["task_type"] == "rag_qa"
)

system_prompt = rag_example["messages"][0]["content"]


cases = [
    {
        "name": "Grounded answer",
        "question": "Can I enter a church in Rome wearing shorts?",
        "results": [
            {
                "source_type": "local_guide",
                "section": "Church etiquette",
                "source_url": "test://rome-etiquette",
                "text": (
                    "Visitors should cover their shoulders and knees "
                    "when entering churches in Rome."
                ),
            }
        ],
    },
    {
        "name": "Missing information",
        "question": "How much does a metro ticket cost?",
        "results": [
            {
                "source_type": "local_guide",
                "section": "Church etiquette",
                "source_url": "test://rome-etiquette",
                "text": (
                    "Visitors should cover their shoulders and knees "
                    "when entering churches in Rome."
                ),
            }
        ],
    },
    {
        "name": "Different city",
        "question": "How should I get around Lisbon?",
        "results": [
            {
                "source_type": "local_guide",
                "section": "Rome transport",
                "source_url": "test://rome-transport",
                "text": (
                    "Rome has metro lines, buses and trams."
                ),
            }
        ],
    },
]


models = [
    "qwen2.5-3b-instruct",
    "gate5-qwen2.5-3b-v1",
]


def run_smoke(model):
    print("\nMODEL:", model)

    for case in cases:
        context = format_rag_context(case["results"])

        prompt = (
            f"Retrieved passages:\n{context}\n\n"
            f"User question:\n{case['question']}"
        )

        print("\nCASE:", case["name"])
        print("QUESTION:", case["question"])

        response = ask_model(
            prompt,
            model,
            system_prompt=system_prompt,
        )

        print("RESPONSE:", response)


if __name__ == "__main__":
    for model in models:
        input(f"Load only {model} in LM Studio and press Enter...")
        run_smoke(model)
