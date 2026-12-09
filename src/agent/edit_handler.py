import logging
from collections.abc import Callable

from pydantic import ValidationError

from src.models.edit_extractor import extract_edit_request
from src.places.place_service import search_places
from src.planner.itinerary_modifier import EditResult, SearchFn, ValidateFn, modify_trip
from src.schemas import EditRequest, Trip
from src.validation.day_validator import validate_day

from .models import AgentResponse, Intent, ResponseStatus

logger = logging.getLogger(__name__)

ExtractEditFn = Callable[[str, Trip | None], EditRequest]

STATUS_BY_RESULT = {
    "applied": ResponseStatus.OK,
    "not_found": ResponseStatus.NOT_FOUND,
    "needs_info": ResponseStatus.NEEDS_INFO,
    "rejected": ResponseStatus.UNREALISTIC,
}

NO_TRIP_MESSAGE = "There is no itinerary to change yet. Ask for a trip first, e.g. “2 days in Rome, I love history”."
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
        result = modify_trip(
            existing_trip, edit_request, search_fn=search_fn, validate_day_fn=validate_day_fn
        )
        return edit_result_to_response(result)

    return edit_fn
