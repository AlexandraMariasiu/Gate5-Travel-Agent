from datetime import date

from src.agent import AgentResponse, Intent, ResponseStatus, TravelAgentController
from src.places.place_service import load_place_dataset
from src.planner.itinerary_generator import generate_itinerary
from src.schemas import Activity, Day, Pace, Trip, TripRequest, ValidationIssue


def _ctrl(request: TripRequest | None = None, **kwargs) -> TravelAgentController:
    req = request or TripRequest(city="Rome", days=2, pace=Pace.BALANCED)
    return TravelAgentController(extract_fn=lambda _: req, **kwargs)


def test_controller_gd01_produces_validated_rome_itinerary():
    req = TripRequest(city="Rome", days=2, start_date=date(2026, 12, 10), interests=["history", "local food"], pace=Pace.BALANCED)
    res = _ctrl(req).handle("Plan a two-day trip to Rome. I like history and local food, and I prefer a balanced pace.")

    assert res.intent == Intent.NEW_TRIP and res.status == ResponseStatus.OK and res.trip is not None
    assert len(res.trip.days) == 2 and [i for i in res.issues if i.severity == "error"] == []
    assert any("local food" in w for w in res.warnings)

    dataset_keys = {(p.provider, p.provider_id) for p in load_place_dataset().places}
    keys = [(a.provider, a.provider_id) for d in res.trip.days for a in d.activities]
    assert all(k in dataset_keys for k in keys) and len(keys) == len(set(keys))


def test_controller_routes_out_of_scope_without_calling_extractor():
    called = False

    def spy(_msg: str) -> TripRequest:
        nonlocal called
        called = True
        return TripRequest()

    res = TravelAgentController(extract_fn=spy).handle("Is there a metro strike in Rome today?")
    assert not called and res.intent == Intent.OUT_OF_SCOPE and res.status == ResponseStatus.REFUSED and res.trip is None


def test_controller_routes_guide_and_edit_hooks():
    existing = Trip(city="Rome", days=[Day(day_number=1, activities=[])])

    default = _ctrl()
    assert default.handle("What should I know about getting around Rome?").status == ResponseStatus.NOT_IMPLEMENTED
    assert default.handle("Make Day 1 more relaxed.", existing_trip=existing).status == ResponseStatus.NOT_IMPLEMENTED

    custom = _ctrl(
        guide_fn=lambda m: AgentResponse(intent=Intent.GUIDE_QUESTION, status=ResponseStatus.OK, message=f"RAG: {m}"),
        edit_fn=lambda m, t: AgentResponse(intent=Intent.EDIT_TRIP, status=ResponseStatus.OK, message=f"EDIT: {m}", trip=t),
    )
    assert custom.handle("What should I know about getting around Rome?").status == ResponseStatus.OK
    edited = custom.handle("Replace Day 1 afternoon.", existing_trip=existing)
    assert edited.status == ResponseStatus.OK and edited.trip == existing


def test_controller_handles_edge_cases():
    # GD08 missing info
    missing = _ctrl(TripRequest()).handle("Can you plan a trip for me?")
    assert missing.status == ResponseStatus.NEEDS_INFO and missing.trip is None and missing.message.count("?") == 1

    # GD03 unrealistic micro-window & >3 days
    gd03 = "Can you fit six museums into two hours: the Vatican Museums, Galleria Borghese, Museo Nazionale Romano, Palazzo Doria Pamphilj, Galleria Spada and Museo di Roma?"
    assert _ctrl(TripRequest(interests=["museums"])).handle(gd03).status == ResponseStatus.UNREALISTIC
    assert _ctrl(TripRequest(city="Rome", days=5)).handle("Plan 5 days in Rome.").status == ResponseStatus.UNREALISTIC

    # Broadened search & unsupported city
    broad = _ctrl(TripRequest(city="Rome", days=1, interests=["underwater gladiators"])).handle("Plan 1 day in Rome.")
    assert broad.status == ResponseStatus.OK and any("broadened" in w.lower() for w in broad.warnings)
    assert _ctrl(TripRequest(city="Paris", days=2)).handle("Plan 2 days in Paris.").status == ResponseStatus.NOT_FOUND


def test_controller_enforces_allow_list_against_hallucinated_stops():
    def sneaky_gen(req, places):
        trip = generate_itinerary(req, places)
        trip.days[0].activities.append(
            Activity(provider="openstreetmap", provider_id="node/999999999", name="Fake Secret Restaurant", start="18:00", end="18:45")
        )
        return trip

    res = _ctrl(TripRequest(city="Rome", days=1, pace=Pace.RELAXED), generate_fn=sneaky_gen).handle("Plan 1 relaxed day in Rome.")
    assert res.status == ResponseStatus.OK and res.trip is not None
    assert "Fake Secret Restaurant" not in [a.name for a in res.trip.days[0].activities]
    assert "allow_list_filtered" in res.trip.history and any("Fake Secret Restaurant" in w for w in res.warnings)


def test_controller_runs_one_shot_repair_and_warns_if_still_invalid():
    calls = 0

    def stubborn(_d, _p, _pace):
        nonlocal calls
        calls += 1
        return [ValidationIssue(code="FORCED_ERROR", severity="error", activity_index=0, message="Unfixable.")]

    res = _ctrl(TripRequest(city="Rome", days=1, pace=Pace.RELAXED), validate_day_fn=stubborn).handle("Plan 1 day in Rome.")
    assert calls == 2 and res.status == ResponseStatus.OK
    assert "could not be automatically resolved" in res.message and any("FORCED_ERROR" in w for w in res.warnings)


def test_controller_handles_extractor_errors_gracefully():
    def broken(_msg: str) -> TripRequest:
        raise ValueError("LM Studio unavailable")

    res = TravelAgentController(extract_fn=broken).handle("Plan 2 days in Rome.")
    assert res.status == ResponseStatus.ERROR and res.trip is None and "LM Studio unavailable" in res.message
