import json

from src.models.slm_client import ask_model, DEFAULT_MODEL
from src.models.request_extractor import clean_response
from src.schemas import EditRequest, Trip


EDIT_SYSTEM_PROMPT = """You are an itinerary edit extraction assistant for Gate5.

Extract the requested modification from the user message and the current itinerary.

Return only a valid JSON object with the following fields:

- action: replace_activity, add_activity, remove_activity or change_pace
- target_day: day number from 1 to 3, or null
- target_slot: morning, afternoon, evening, or null
- target_place: existing activity to replace or remove, or null
- place_name: specific new place requested by the user, or null
- category: requested attraction category, or null
- indoor: true, false, or null
- near_place: landmark used as a proximity constraint, or null
- new_pace: relaxed, balanced, intensive, or null
- keep_pinned: true

Rules:
- Do not invent missing information.
- Use the existing itinerary to resolve references to activities.
- Morning is before 12:00.
- Afternoon is from 12:00 until 17:00.
- Evening starts at 17:00.
- Use null for unspecified optional fields.
- Preserve pinned activities.
- Never generate a new itinerary.
- Never execute the requested modification.
- Return only valid JSON without markdown or explanations.
"""


# Build a compact summary of the existing itinerary
def summarize_trip(existing_trip: Trip | None) -> str:
    if existing_trip is None:
        return "No existing itinerary provided."

    lines = [
        f"City: {existing_trip.city}",
        f"Pace: {existing_trip.pace.value}",
    ]

    for day in existing_trip.days:
        lines.append(f"Day {day.day_number}:")

        for activity in day.activities:
            pinned = " [PINNED]" if activity.pinned else ""

            lines.append(
                f"- {activity.start}-{activity.end}: "
                f"{activity.name}{pinned}"
            )

    return "\n".join(lines)


# Combine itinerary context with the user's modification request
def build_edit_user_prompt(
    user_message: str,
    existing_trip: Trip | None = None,
) -> str:
    return (
        f"Current itinerary:\n"
        f"{summarize_trip(existing_trip)}\n\n"
        f"User request:\n"
        f"{user_message}"
    )


# Extract a structured itinerary modification
def extract_edit_request(
    user_message: str,
    existing_trip: Trip | None = None,
    model=DEFAULT_MODEL,
) -> EditRequest:
    prompt = build_edit_user_prompt(
        user_message,
        existing_trip,
    )

    response = ask_model(
        prompt,
        model,
        system_prompt=EDIT_SYSTEM_PROMPT,
    )

    if not response or not response.strip():
        raise ValueError("Empty edit extraction response")

    cleaned = clean_response(response)

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        payload = None

    if isinstance(payload, dict):
        # The model often writes "keep_pinned": null; pins are always kept anyway (see below).
        payload.pop("keep_pinned", None)
        edit = EditRequest.model_validate(payload)
    else:
        # Keep the usual Pydantic error for invalid JSON
        edit = EditRequest.model_validate_json(cleaned)

    if edit.target_day is not None:
        if not 1 <= edit.target_day <= 3:
            raise ValueError("Target day must be between 1 and 3")

        if existing_trip is not None:
            available_days = {
                day.day_number for day in existing_trip.days
            }

            if edit.target_day not in available_days:
                raise ValueError("Target day does not exist")

    # Pinned activities are always protected by application policy.
    edit.keep_pinned = True

    return edit