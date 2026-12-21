from src.models.edit_extractor import extract_edit_request
from src.schemas import Trip

trip = Trip(
    city="Rome",
    days=[
        {
            "day_number": 1,
            "activities": [
                {
                    "provider": "openstreetmap",
                    "provider_id": "1",
                    "name": "Pantheon",
                    "start": "09:00",
                    "end": "10:00",
                    "pinned": True,
                }
            ],
        },
        {
            "day_number": 2,
            "activities": [
                {
                    "provider": "openstreetmap",
                    "provider_id": "2",
                    "name": "Galleria Borghese",
                    "start": "14:00",
                    "end": "16:00",
                }
            ],
        },
    ],
)

models = [
    "qwen2.5-3b-instruct",
    "gate5-qwen2.5-3b-v1",
]

cases = [
    "Replace the afternoon activity on day 2 with an indoor museum.",
    "Make day 2 more relaxed.",
    "Remove Galleria Borghese.",
    "Add an indoor museum near the Pantheon on day 1.",
    "Add Museo dei Gladiatori Sommersi on day 1.",
    "Replace Galleria Borghese with another museum.",
]

def run_smoke(model):
    print("\nMODEL:", model)

    for message in cases:
        print("\nUser:", message)

        try:
            result = extract_edit_request(
                message,
                existing_trip=trip,
                model=model,
            )

            print(result.model_dump_json(indent=2))

        except Exception as exc:
            print("ERROR:", exc)


if __name__ == "__main__":
    for model in models:
        input(f"Load only {model} in LM Studio and press Enter...")
        run_smoke(model)
