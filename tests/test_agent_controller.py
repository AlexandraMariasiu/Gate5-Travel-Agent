from datetime import date

from src.agent import AgentResponse, Intent, ResponseStatus, TravelAgentController
from src.places.place_service import load_place_dataset
from src.planner.itinerary_generator import generate_itinerary
from src.schemas import Activity, Day, Pace, Trip, TripRequest, ValidationIssue


def _make_controller(request: TripRequest | None = None, **kwargs) -> TravelAgentController:
    req = request or TripRequest(city="Rome", days=2, pace=Pace.BALANCED)
    return TravelAgentController(extract_fn=lambda _: req, **kwargs)


def test_controller_gd01_produces_validated_rome_itinerary():
    controller = _make_controller(
        TripRequest(
            city="Rome",
            days=2,
            start_date=date(2026, 12, 10),
            interests=["history", "local food"],
            pace=Pace.BALANCED,
        )
    )

    res = controller.handle(
        "Plan a two-day trip to Rome. I like history and local food, and I prefer a balanced pace."
    )

    assert res.intent == Intent.NEW_TRIP
    assert res.status == ResponseStatus.OK
    assert res.trip is not None
    assert len(res.trip.days) == 2
    assert [i for i in res.issues if i.severity == "error"] == []

    dataset_keys = {(p.provider, p.provider_id) for p in load_place_dataset().places}
    seen_keys = set()
    for day in res.trip.days:
        for activity in day.activities:
            key = (activity.provider, activity.provider_id)
            assert key in dataset_keys
            assert key not in seen_keys
            seen_keys.add(key)

    assert any("local food" in warning for warning in res.warnings)


def test_controller_routes_out_of_scope_without_calling_extractor():
    called = False

    def fail_if_called(_msg: str) -> TripRequest:
        nonlocal called
        called = True
        return TripRequest()

    controller = TravelAgentController(extract_fn=fail_if_called)
    res = controller.handle("Is there a metro strike in Rome today?")

    assert not called
    assert res.intent == Intent.OUT_OF_SCOPE
    assert res.status == ResponseStatus.REFUSED
    assert res.trip is None


def test_controller_routes_guide_and_edit_hooks():
    existing = Trip(city="Rome", days=[Day(day_number=1, activities=[])])

    default_ctrl = _make_controller()
    guide_res = default_ctrl.handle("What should I know about getting around Rome?")
    edit_res = default_ctrl.handle("Make Day 1 more relaxed.", existing_trip=existing)
    assert guide_res.intent == Intent.GUIDE_QUESTION
    assert guide_res.status == ResponseStatus.NOT_IMPLEMENTED
    assert edit_res.intent == Intent.EDIT_TRIP
    assert edit_res.status == ResponseStatus.NOT_IMPLEMENTED

    custom_ctrl = _make_controller(
        guide_fn=lambda msg: AgentResponse(
            intent=Intent.GUIDE_QUESTION, status=ResponseStatus.OK, message=f"RAG: {msg}"
        ),
        edit_fn=lambda msg, trip: AgentResponse(
            intent=Intent.EDIT_TRIP, status=ResponseStatus.OK, message=f"EDIT: {msg}", trip=trip
        ),
    )
    assert custom_ctrl.handle("What should I know about getting around Rome?").status == ResponseStatus.OK
    edited = custom_ctrl.handle("Replace Day 1 afternoon.", existing_trip=existing)
    assert edited.status == ResponseStatus.OK
    assert edited.trip == existing


def test_controller_handles_missing_info_gd08():
    res = _make_controller(TripRequest()).handle("Can you plan a trip for me?")

    assert res.status == ResponseStatus.NEEDS_INFO
    assert res.trip is None
    assert res.message.count("?") == 1


def test_controller_handles_unrealistic_requests_gd03_and_over_limit_days():
    gd03_msg = (
        "Can you fit six museums into two hours: the Vatican Museums, Galleria Borghese, "
        "Museo Nazionale Romano, Palazzo Doria Pamphilj, Galleria Spada and Museo di Roma?"
    )
    res_gd03 = _make_controller(TripRequest(interests=["museums"])).handle(gd03_msg)
    assert res_gd03.status == ResponseStatus.UNREALISTIC
    assert res_gd03.trip is None

    res_days = _make_controller(TripRequest(city="Rome", days=5)).handle("Plan 5 days in Rome.")
    assert res_days.status == ResponseStatus.UNREALISTIC
    assert res_days.trip is None


def test_controller_handles_broadened_search_and_unsupported_city():
    broadened = _make_controller(
        TripRequest(city="Rome", days=1, interests=["underwater gladiators"])
    ).handle("Plan 1 day in Rome for underwater gladiators.")
    assert broadened.status == ResponseStatus.OK
    assert broadened.trip is not None
    assert any("broadened" in w.lower() for w in broadened.warnings)

    unsupported = _make_controller(TripRequest(city="Paris", days=2)).handle("Plan 2 days in Paris.")
    assert unsupported.status == ResponseStatus.NOT_FOUND
    assert unsupported.trip is None


def test_controller_enforces_allow_list_against_hallucinated_stops():
    def sneaky_generator(req, places):
        trip = generate_itinerary(req, places)
        trip.days[0].activities.append(
            Activity(
                provider="openstreetmap",
                provider_id="node/999999999",
                name="Fake Secret Restaurant",
                start="18:00",
                end="18:45",
            )
        )
        return trip

    res = _make_controller(
        TripRequest(city="Rome", days=1, pace=Pace.RELAXED),
        generate_fn=sneaky_generator,
    ).handle("Plan 1 relaxed day in Rome.")

    assert res.status == ResponseStatus.OK
    assert res.trip is not None
    names = [a.name for a in res.trip.days[0].activities]
    assert "Fake Secret Restaurant" not in names
    assert "allow_list_filtered" in res.trip.history
    assert any("Fake Secret Restaurant" in w for w in res.warnings)


def test_controller_runs_one_shot_repair_and_warns_if_still_invalid():
    calls = 0

    def stubborn_validator(_day, _places, _pace):
        nonlocal calls
        calls += 1
        return [
            ValidationIssue(
                code="FORCED_ERROR",
                severity="error",
                activity_index=0,
                message="Unfixable test error.",
            )
        ]

    res = _make_controller(
        TripRequest(city="Rome", days=1, pace=Pace.RELAXED),
        validate_day_fn=stubborn_validator,
    ).handle("Plan 1 day in Rome.")

    assert calls == 2  # initial check + 1 re-validation after single repair
    assert res.status == ResponseStatus.OK
    assert "could not be automatically resolved" in res.message
    assert any("FORCED_ERROR" in w for w in res.warnings)


def test_controller_handles_extractor_errors_gracefully():
    def broken_extractor(_msg: str) -> TripRequest:
        raise ValueError("LM Studio unavailable")

    res = TravelAgentController(extract_fn=broken_extractor).handle("Plan 2 days in Rome.")

    assert res.status == ResponseStatus.ERROR
    assert res.trip is None
    assert "LM Studio unavailable" in res.message
