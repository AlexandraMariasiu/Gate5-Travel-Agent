import json
import re
from datetime import date, timedelta

from src.models.slm_client import ask_model, DEFAULT_MODEL
from src.schemas.trip import TripRequest

EXTRACTION_SYSTEM_PROMPT = """You are a travel request extraction assistant.

Extract travel preferences from the user message.
Return only a valid JSON object with the following fields:
city, days, start_date, interests, pace, budget.

Rules:
- Do not invent missing information.
- Use null for unknown city, days, start_date and budget.
- Days must be an integer or null.
- Use YYYY-MM-DD for dates.
- Interests must be a list of strings.
- Pace must be relaxed, balanced or intensive.
- Use balanced if no pace is specified.
- Budget must be a string or null.
- Do not include explanations or markdown.
"""

# Remove markdown formatting from the model response
def clean_response(response):
    response = response.strip()

    if response.startswith("```json"):
        response = response[7:]
    elif response.startswith("```"):
        response = response[3:]

    if response.endswith("```"):
        response = response[:-3]

    return response.strip()


# Build the extraction prompt used by both the application and evaluation
def build_extraction_prompt(user_message):
    return f"""
You are a travel request extraction assistant.

Extract the travel preferences from the user message.
Return only a valid JSON object with the following fields:

{{
    "city": null,
    "days": null,
    "start_date": null,
    "interests": [],
    "pace": "balanced",
    "budget": null
}}

Rules:
- Do not invent missing information.
- Use null for unknown city, days, start_date and budget.
- Days must be an integer or null.
- Use YYYY-MM-DD for dates.
- Interests must be a list of strings.
- Pace must be relaxed, balanced or intensive.
- Use balanced if no pace is specified.
- Budget must be a string or null.
- Do not include explanations or markdown.

User message:
{user_message}
"""

MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

MONTH_PATTERN = "|".join(MONTHS)


# Resolve a date explicitly mentioned in the user message
def resolve_start_date(user_message, reference_date=None):
    if reference_date is None:
        reference_date = date.today()

    text = user_message.lower()

    # ISO date: 2027-01-10
    match = re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)

    if match:
        try:
            return date.fromisoformat(match.group())
        except ValueError:
            return None

    # Month first: December 15 or December 15, 2027
    match = re.search(
        rf"\b({MONTH_PATTERN})\s+"
        r"(\d{1,2})(?:st|nd|rd|th)?"
        r"(?:,?\s+(\d{4}))?\b",
        text
    )

    if match:
        month = MONTHS[match.group(1)]
        day = int(match.group(2))
        year = match.group(3)

    else:
        # Day first: 15 December or 15th December 2027
        match = re.search(
            r"\b(\d{1,2})(?:st|nd|rd|th)?\s+"
            rf"({MONTH_PATTERN})"
            r"(?:,?\s+(\d{4}))?\b",
            text
        )

        if match:
            day = int(match.group(1))
            month = MONTHS[match.group(2)]
            year = match.group(3)

    if match:
        try:
            if year:
                return date(int(year), month, day)

            # Find the next valid occurrence, including today.
            for candidate_year in range(
                reference_date.year,
                reference_date.year + 9
            ):
                try:
                    candidate = date(candidate_year, month, day)
                except ValueError:
                    continue

                if candidate >= reference_date:
                    return candidate

        except ValueError:
            return None

        return None

    # Relative dates
    if re.search(r"\bday after tomorrow\b", text):
        return reference_date + timedelta(days=2)

    if re.search(r"\btomorrow\b", text):
        return reference_date + timedelta(days=1)

    if re.search(r"\btoday\b", text):
        return reference_date

    # Missing or ambiguous date
    return None


# Extract structured trip preferences from a user message
def extract_trip_request(
    user_message,
    model=DEFAULT_MODEL,
    reference_date=None
):
    response = ask_model(
        user_message,
        model,
        system_prompt=EXTRACTION_SYSTEM_PROMPT
    )

    if not response:
        raise ValueError("Empty response from the model")

    response = clean_response(response)

    try:
        payload = json.loads(response)
    except json.JSONDecodeError:
        # Preserve the existing Pydantic validation error behaviour.
        return TripRequest.model_validate_json(response)

    if not isinstance(payload, dict):
        return TripRequest.model_validate_json(response)

    # Normalize missing interests.
    if payload.get("interests") is None:
        payload["interests"] = []
    elif isinstance(payload["interests"], list):
        payload["interests"] = [
            item for item in payload["interests"]
            if not (isinstance(item, str) and item.strip().lower() == "null")
        ]

    # Use the date mentioned by the user, not an invented model date.
    payload["start_date"] = resolve_start_date(
        user_message,
        reference_date
    )

    return TripRequest.model_validate(payload)