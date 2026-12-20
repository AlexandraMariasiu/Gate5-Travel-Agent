from datetime import date

from src.agent import AgentResponse, Intent, ResponseStatus, TravelAgentController
from src.places.place_service import load_place_dataset
from src.planner.itinerary_generator import generate_itinerary
from src.schemas import Activity, Day, Pace, Trip, TripRequest, ValidationIssue


def _ctrl(request: TripRequest | None = None, **kwargs) -> TravelAgentController:
    req = request or TripRequest(city="Rome", days=2, pace=Pace.BALANCED)
    kwargs.setdefault("classify_fn", lambda _m, _t=None: Intent.NEW_TRIP)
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

    res = TravelAgentController(
        classify_fn=lambda _m, _t=None: Intent.OUT_OF_SCOPE,
        extract_fn=spy,
    ).handle("Is there a metro strike in Rome today?")
    assert not called and res.intent == Intent.OUT_OF_SCOPE and res.status == ResponseStatus.REFUSED and res.trip is None


def test_controller_routes_guide_and_edit_hooks():
    existing = Trip(city="Rome", days=[Day(day_number=1, activities=[])])

    default = _ctrl(classify_fn=lambda _m, _t=None: Intent.EDIT_TRIP)
    assert default.handle("Make Day 1 more relaxed.", existing_trip=existing).status == ResponseStatus.NOT_IMPLEMENTED

    custom_guide = _ctrl(
        classify_fn=lambda _m, _t=None: Intent.GUIDE_QUESTION,
        guide_fn=lambda m: AgentResponse(intent=Intent.GUIDE_QUESTION, status=ResponseStatus.OK, message=f"RAG: {m}"),
    )
    assert custom_guide.handle("What should I know about getting around Rome?").status == ResponseStatus.OK

    custom_edit = _ctrl(
        classify_fn=lambda _m, _t=None: Intent.EDIT_TRIP,
        edit_fn=lambda m, t: AgentResponse(intent=Intent.EDIT_TRIP, status=ResponseStatus.OK, message=f"EDIT: {m}", trip=t),
    )
    edited = custom_edit.handle("Replace Day 1 afternoon.", existing_trip=existing)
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

    res = TravelAgentController(
        classify_fn=lambda _m, _t=None: Intent.NEW_TRIP,
        extract_fn=broken,
    ).handle("Plan 2 days in Rome.")
    assert res.status == ResponseStatus.ERROR and res.trip is None and "LM Studio unavailable" in res.message


def test_controller_supports_injectable_classify_fn_and_blank_short_circuit():
    extracted = False

    def spy(_msg: str) -> TripRequest:
        nonlocal extracted
        extracted = True
        return TripRequest()

    ctrl = TravelAgentController(classify_fn=lambda _m, _t=None: Intent.OUT_OF_SCOPE, extract_fn=spy)
    refused = ctrl.handle("Plan 2 days in Rome.")
    assert refused.intent == Intent.OUT_OF_SCOPE
    assert refused.status == ResponseStatus.REFUSED
    assert not extracted

    blank = TravelAgentController(extract_fn=spy).handle("   ")
    assert blank.status == ResponseStatus.NEEDS_INFO
    assert not extracted


def test_controller_normalizes_whitespace_city_and_surfaces_not_enough_places():
    res = _ctrl(TripRequest(city=" Rome ", days=2)).handle("Plan 2 days in Rome.")
    assert res.status == ResponseStatus.OK
    assert res.trip is not None
    assert len(res.trip.days) == 2

    few = _ctrl(TripRequest(city="Rome", days=3, pace=Pace.INTENSIVE, interests=["religion"])).handle(
        "Plan 3 intensive religion days in Rome."
    )
    assert few.status == ResponseStatus.OK
    assert "NOT_ENOUGH_PLACES" in [i.code for i in few.issues]


def test_controller_warns_on_cross_day_duplicates():
    place = load_place_dataset().places[0]

    def dup_gen(req, _places):
        act = Activity(provider=place.provider, provider_id=place.provider_id, name=place.name, start="09:00", end="10:00")
        return Trip(
            city="Rome",
            pace=req.pace,
            request=req,
            days=[Day(day_number=1, activities=[act]), Day(day_number=2, activities=[act])],
        )

    res = _ctrl(TripRequest(city="Rome", days=2), generate_fn=dup_gen).handle("Plan 2 days in Rome.")
    assert any(i.code == "DUPLICATE_PLACE_ACROSS_DAYS" for i in res.issues)
    assert any(i.code == "DUPLICATE_PLACE_ACROSS_DAYS" for i in res.trip.days[1].issues)
    assert any("DUPLICATE_PLACE_ACROSS_DAYS" in w for w in res.warnings)


def test_controller_merges_existing_request_on_multi_turn_follow_up():
    extracted = {
        "Rome, relaxed": TripRequest(city="Rome", pace=Pace.RELAXED, interests=["history"]),
        "2": TripRequest(days=2, interests=["History", "museums"]),
    }
    ctrl = TravelAgentController(
        classify_fn=lambda _m, _t=None: Intent.NEW_TRIP,
        extract_fn=lambda msg: extracted[msg],
    )

    first = ctrl.handle("Rome, relaxed")
    assert first.status == ResponseStatus.NEEDS_INFO
    assert first.request is not None and first.request.city == "Rome" and first.request.days is None

    second = ctrl.handle("2", existing_request=first.request)
    assert second.status == ResponseStatus.OK
    assert second.trip is not None
    assert second.trip.city == "Rome"
    assert len(second.trip.days) == 2
    assert second.trip.pace == Pace.RELAXED
    assert second.request is not None and second.request.interests == ["history", "museums"]


def test_controller_does_not_merge_already_complete_existing_request():
    complete_prior = TripRequest(city="Rome", days=2, pace=Pace.RELAXED, interests=["history"])
    ctrl = TravelAgentController(
        classify_fn=lambda _m, _t=None: Intent.NEW_TRIP,
        extract_fn=lambda _msg: TripRequest(city="Rome", days=1),
    )

    res = ctrl.handle("Plan 1 day in Rome.", existing_request=complete_prior)
    assert res.status == ResponseStatus.OK
    assert res.trip is not None
    assert len(res.trip.days) == 1
    assert res.trip.pace == Pace.BALANCED
    assert res.request is not None and res.request.interests == []


def test_controller_parses_bare_number_when_days_missing_in_follow_up():
    extracted = {
        "plan me a trip to rome": TripRequest(city="Rome"),
        "2": TripRequest(),
    }
    ctrl = TravelAgentController(
        classify_fn=lambda _m, _t=None: Intent.NEW_TRIP,
        extract_fn=lambda msg: extracted[msg],
    )

    first = ctrl.handle("plan me a trip to rome")
    assert first.status == ResponseStatus.NEEDS_INFO

    second = ctrl.handle("2", existing_request=first.request)
    assert second.status == ResponseStatus.OK
    assert second.trip is not None
    assert second.trip.city == "Rome"
    assert len(second.trip.days) == 2


def test_controller_uses_injected_select_places_fn():
    called_with = []

    def reverse_selector(msg, req, places):
        called_with.append((msg, req.city, len(places)))
        return list(reversed(places))

    res = _ctrl(
        TripRequest(city="Rome", days=1, pace=Pace.RELAXED),
        select_places_fn=reverse_selector,
    ).handle("Plan 1 relaxed day in Rome.")

    assert res.status == ResponseStatus.OK
    assert called_with and called_with[0][1] == "Rome"


def test_cli_main_mcp_flag_uses_prewarmed_mcp_client_and_closes(monkeypatch):
    from src.agent import __main__ as cli

    events: list[str] = []

    class FakeClient:
        def __init__(self, *, prewarm: bool = False) -> None:
            events.append(f"init:prewarm={prewarm}")

        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, *_args):
            events.append("exit")

        def search_places(self, *_args, **_kwargs):
            return []

        def validate_day(self, *_args, **_kwargs):
            return []

        def search_travel_notes(self, *_args, **_kwargs):
            return {"status": "ok", "results": []}

    monkeypatch.setattr(cli, "MCPToolClient", FakeClient)
    monkeypatch.setattr(cli, "_run_chat", lambda ctrl: events.append(f"chat:mcp={ctrl._mcp_client is not None}"))

    cli.main(["--mcp"])
    assert events == ["init:prewarm=True", "enter", "chat:mcp=True", "exit"]


def test_slm_order_reaches_the_itinerary():
    from src.places.place_service import search_places

    places = search_places("Rome", ["history"])
    slm_order = list(reversed(places))
    controller = TravelAgentController(
        classify_fn=lambda message, trip: Intent.NEW_TRIP,
        extract_fn=lambda message: TripRequest(city="Rome", days=1, interests=["history"]),
        search_fn=lambda *args, **kwargs: places,
        generate_fn=generate_itinerary,
        select_places_fn=lambda message, request, found: slm_order,
    )

    response = controller.handle("1 day in Rome, I love history")

    assert response.trip.days[0].activities[0].name == slm_order[0].name


def test_generate_fn_without_keep_order_still_works_with_slm():
    calls = []

    def old_generate(request, places):
        calls.append([p.name for p in places])
        return generate_itinerary(request, places)

    from src.places.place_service import search_places

    places = search_places("Rome", ["history"])
    controller = TravelAgentController(
        classify_fn=lambda message, trip: Intent.NEW_TRIP,
        extract_fn=lambda message: TripRequest(city="Rome", days=1, interests=["history"]),
        search_fn=lambda *args, **kwargs: places,
        generate_fn=old_generate,
        select_places_fn=lambda message, request, found: list(found),
    )

    response = controller.handle("1 day in Rome")

    assert response.trip is not None
    assert len(calls) == 1


def test_controller_uses_injected_explain_fn_and_attaches_sources():
    seen = {}

    def fake_explainer(msg, trip, places, *, request=None, issues=()):
        seen["msg"] = msg
        seen["city"] = trip.city
        seen["places_count"] = len(places)
        seen["request"] = request
        return (
            "Day 1 blends ancient history around the Colosseum with nearby highlights.",
            [{"title": "Wikivoyage Rome: See", "source_type": "official_guide", "source_url": "https://en.wikivoyage.org/wiki/Rome#See"}],
        )

    res = _ctrl(
        TripRequest(city="Rome", days=1, pace=Pace.RELAXED, interests=["history"]),
        explain_fn=fake_explainer,
    ).handle("1 relaxed history day in Rome")

    assert res.status == ResponseStatus.OK
    assert res.trip is not None
    assert res.message == "Day 1 blends ancient history around the Colosseum with nearby highlights."
    assert len(res.sources) == 1 and res.sources[0]["title"] == "Wikivoyage Rome: See"
    assert seen["city"] == "Rome" and seen["places_count"] > 0


def test_controller_falls_back_when_explain_fn_fails():
    def broken_explainer(*_args, **_kwargs):
        raise RuntimeError("explainer crashed")

    res = _ctrl(
        TripRequest(city="Rome", days=1, pace=Pace.RELAXED),
        explain_fn=broken_explainer,
    ).handle("1 relaxed day in Rome")

    assert res.status == ResponseStatus.OK
    assert res.trip is not None
    assert "Planned a 1-day relaxed itinerary for Rome" in res.message
    assert res.sources == []


def test_controller_passes_existing_request_to_classify_fn():
    seen = {}
    partial = TripRequest(city="Rome")

    def state_aware_classify(msg, existing_trip=None, existing_request=None):
        seen["msg"] = msg
        seen["existing_request"] = existing_request
        return Intent.NEW_TRIP

    res = _ctrl(
        TripRequest(days=2),
        classify_fn=state_aware_classify,
    ).handle("2", existing_request=partial)

    assert res.status == ResponseStatus.OK
    assert seen["msg"] == "2"
    assert seen["existing_request"] == partial


def test_controller_handles_classifier_errors_gracefully():
    def broken_classify(*_args, **_kwargs):
        raise ConnectionError("LM Studio down")

    res = _ctrl(classify_fn=broken_classify).handle("Plan 2 days in Rome.")
    assert res.status == ResponseStatus.ERROR
    assert res.trip is None
    assert "LM Studio down" in res.message


def test_controller_gives_select_places_fn_full_city_pool_with_matches_first():
    seen_pools = []

    def spy_selector(_msg, _req, candidates):
        seen_pools.append(list(candidates))
        return list(candidates)

    res = _ctrl(
        TripRequest(city="Rome", days=2, pace=Pace.BALANCED, interests=["history"]),
        select_places_fn=spy_selector,
    ).handle("2 days in Rome, history, skip Colosseum")

    assert res.status == ResponseStatus.OK
    assert seen_pools and len(seen_pools[0]) == len(load_place_dataset().places)
    # Matched history places should appear before non-history places
    assert "history" in seen_pools[0][0].interest_tags or seen_pools[0][0].category == "historic"


def test_controller_excludes_skipped_places_with_and_without_smart_ranking():
    msg = "Plan a 2-day trip to Rome, skip the Colosseum, I love history"
    req = TripRequest(city="Rome", days=2, pace=Pace.BALANCED, interests=["history"])

    # Without Smart Ranking
    res_plain = _ctrl(req).handle(msg)
    assert res_plain.status == ResponseStatus.OK and res_plain.trip is not None
    plain_names = [a.name for d in res_plain.trip.days for a in d.activities]
    assert "Colosseum" not in plain_names

    # Even if Smart Ranking returns Colosseum first, controller keeps it excluded
    all_rome = load_place_dataset().places
    colosseum = next(p for p in all_rome if p.name == "Colosseum")
    res_ranked = _ctrl(
        req,
        select_places_fn=lambda _m, _r, candidates: [colosseum, *candidates],
    ).handle(msg)
    assert res_ranked.status == ResponseStatus.OK and res_ranked.trip is not None
    ranked_names = [a.name for d in res_ranked.trip.days for a in d.activities]
    assert "Colosseum" not in ranked_names


def test_controller_gd22_rainy_day_indoor_only_enforces_verified_indoor_stops():
    msg = "It is supposed to rain all day on Wednesday, so plan me one day in Rome with indoor places only."
    # Simulate model dropping days=None and putting "indoor" as an interest
    res = _ctrl(TripRequest(city="Rome", days=None, interests=["indoor"])).handle(msg)

    assert res.status == ResponseStatus.OK and res.trip is not None
    assert len(res.trip.days) == 1
    assert res.trip.days[0].date is not None and res.trip.days[0].date.weekday() == 2  # Wednesday
    assert res.trip.days[0].activities
    by_key = {(p.provider.value, p.provider_id): p for p in load_place_dataset().places}
    for act in res.trip.days[0].activities:
        place = by_key[(act.provider.value, act.provider_id)]
        assert place.indoor is True, f"{act.name} is not indoor=True"


def test_controller_short_subday_window_plans_within_requested_hours():
    msg = "I have four hours in Rome and want a relaxed, inexpensive afternoon."
    # Model may return days=None or days=0 because user gave hours instead of days
    for extracted_days in (None, 0):
        res = _ctrl(TripRequest(city="Rome", days=extracted_days, pace=Pace.RELAXED, budget="low")).handle(msg)

        assert res.status == ResponseStatus.OK and res.trip is not None
        assert len(res.trip.days) == 1
        acts = res.trip.days[0].activities
        assert 1 <= len(acts) <= 3
        assert acts[0].start >= "14:00"
        assert acts[-1].end <= "18:00"
        assert [i for i in res.issues if i.severity == "error"] == []
