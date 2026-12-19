import logging
import re
from collections.abc import Callable

from pydantic import ValidationError

from src.models.edit_extractor import extract_edit_request
from src.places.place_service import search_places
from src.planner.itinerary_modifier import EditResult, SearchFn, ValidateFn, modify_trip
from src.schemas import EditAction, EditRequest, Trip
from src.validation.day_validator import validate_day

from .models import AgentResponse, Intent, ResponseStatus

logger = logging.getLogger(__name__)

DAY_MENTION = re.compile(
    r"\bday\s*\d\b|\b(first|second|third|last)\s+day\b|\bday\s+(one|two|three)\b",
    re.IGNORECASE,
)

LANDMARK_BEFORE = re.compile(r"\b(near|next\s+to|close\s+to|around|by)\s+(the\s+)?$")


def find_named_place(user_message: str, places: list, trip: Trip) -> str | None:
    text = user_message.casefold()
    planned = {a.name.casefold() for day in trip.days for a in day.activities}
    named = []
    for place in places:
        name = place.name.casefold()
        position = text.find(name)
        if position < 0 or name in planned or LANDMARK_BEFORE.search(text[:position]):
            continue
        named.append(place.name)
    return named[0] if len(named) == 1 else None

def description_as_filters(edit_request: EditRequest, user_message: str, places: list) -> EditRequest:
    name = edit_request.place_name
    if not name or name not in user_message or name != name.lower():
        return edit_request
    if any(place.name.casefold() == name.casefold() for place in places):
        return edit_request
    update = {"place_name": None, "category": edit_request.category or name}
    if "indoor" in name:
        update["indoor"] = True
    elif "outdoor" in name:
        update["indoor"] = False
    return edit_request.model_copy(update=update)


# Words users write for the kind of place, mapped to the dataset categories
KIND_WORDS = {
    "museum": "museums", "gallery": "museums",
    "church": "religion", "basilica": "religion", "cathedral": "religion",
    "ruins": "historic", "monument": "historic",
}
NEW_PLACE_PART = re.compile(r"\b(?:with|for)\b(?!.*\b(?:with|for)\b)(.*)", re.IGNORECASE | re.DOTALL)


# The model sometimes drops "indoor" or the kind of place ("an indoor museum", "a church").
# Read them from the part of the message that describes the new place
def filters_from_message(edit_request: EditRequest, user_message: str) -> EditRequest:
    if edit_request.place_name or edit_request.action not in (EditAction.ADD_ACTIVITY, EditAction.REPLACE_ACTIVITY):
        return edit_request
    text = user_message
    if edit_request.action == EditAction.REPLACE_ACTIVITY:
        match = NEW_PLACE_PART.search(user_message)
        if match:
            text = match.group(1)
    text = text.casefold()

    update = {}
    if edit_request.category is None:
        for word, category in KIND_WORDS.items():
            if re.search(rf"\b{word}(e?s)?\b", text):
                update["category"] = category
                break
    if edit_request.indoor is not True and re.search(r"\bindoors?\b", text) and "outdoor" not in text:
        update["indoor"] = True
    return edit_request.model_copy(update=update) if update else edit_request


ExtractEditFn = Callable[[str, Trip | None], EditRequest]

STATUS_BY_RESULT = {
    "applied": ResponseStatus.OK,
    "not_found": ResponseStatus.NOT_FOUND,
    "needs_info": ResponseStatus.NEEDS_INFO,
    "rejected": ResponseStatus.UNREALISTIC,
}

NO_TRIP_MESSAGE = "There is no itinerary to change yet. Ask for a trip first, e.g. “Plan 2 days in Rome, I love history”."
NOT_UNDERSTOOD_MESSAGE = (
    "I couldn't understand which change you want. Try for example: "
    "“Replace Galleria Borghese on Day 1 with another museum” or “Make Day 2 more relaxed”."
)


def edit_result_to_response(result: EditResult) -> AgentResponse:
    return AgentResponse(
        intent=Intent.EDIT_TRIP,
        status=STATUS_BY_RESULT[result.status],
        message=result.summary,
        trip=result.trip,
        request=result.trip.request,
        issues=result.issues,
        warnings=result.warnings,
    )


def make_edit_fn(
    *,
    extract_fn: ExtractEditFn = extract_edit_request,
    search_fn: SearchFn = search_places,
    validate_day_fn: ValidateFn = validate_day,
) -> Callable[[str, Trip | None], AgentResponse]:
    def edit_fn(user_message: str, existing_trip: Trip | None) -> AgentResponse:
        if existing_trip is None:
            return AgentResponse(intent=Intent.EDIT_TRIP, status=ResponseStatus.NEEDS_INFO, message=NO_TRIP_MESSAGE)
        try:
            edit_request = extract_fn(user_message, existing_trip)
        except (ValueError, ValidationError) as exc:
            logger.warning("Edit extraction failed for %r: %s", user_message, exc)
            return AgentResponse(
                intent=Intent.EDIT_TRIP,
                status=ResponseStatus.NEEDS_INFO,
                message=NOT_UNDERSTOOD_MESSAGE,
                trip=existing_trip,
            )
        if edit_request.target_day is not None and not DAY_MENTION.search(user_message):
            edit_request = edit_request.model_copy(update={"target_day": None})

        city_places = search_fn(existing_trip.city)

        def search_once(city, interests=None, **filters):
            if interests is None and not any(value is not None for value in filters.values()):
                return city_places
            return search_fn(city, interests, **filters)

        edit_request = description_as_filters(edit_request, user_message, city_places)
        edit_request = filters_from_message(edit_request, user_message)
        if edit_request.place_name is None and edit_request.action in (
            EditAction.ADD_ACTIVITY, EditAction.REPLACE_ACTIVITY
        ):
            named = find_named_place(user_message, city_places, existing_trip)
            if named:
                edit_request = edit_request.model_copy(update={"place_name": named})

        result = modify_trip(
            existing_trip, edit_request, search_fn=search_once, validate_day_fn=validate_day_fn
        )
        return edit_result_to_response(result)

    return edit_fn
