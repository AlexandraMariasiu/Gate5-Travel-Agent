from datetime import date

from src.agent import Intent, ResponseStatus, TravelAgentController
from src.places.place_service import get_place_details, load_place_dataset, search_places
from src.schemas import TripRequest
from src.validation.day_validator import validate_day


def test_single_place_hours_gd04_galleria_borghese_closed_on_monday_morning():
    from src.agent.place_hours import check_single_place_hours_query

    details_calls = []
    validate_calls = []

    def spy_details(provider, provider_id):
        details_calls.append((str(provider), provider_id))
        return get_place_details(provider, provider_id)

    def spy_validate(day, places, pace):
        validate_calls.append(day)
        return validate_day(day, places, pace)

    res = check_single_place_hours_query(
        "I want to visit Galleria Borghese on Monday morning.",
        search_fn=search_places,
        get_place_details_fn=spy_details,
        validate_day_fn=spy_validate,
        reference_date=date(2026, 12, 14),
    )

    assert res is not None
    assert res.intent == Intent.NEW_TRIP
    assert res.trip is None
    assert details_calls == [("Provider.OPENSTREETMAP", "node/1440405490")] or details_calls == [("openstreetmap", "node/1440405490")]
    assert len(validate_calls) == 1
    assert validate_calls[0].date is not None and validate_calls[0].date.weekday() == 0  # Monday
    low = res.message.lower()
    assert "closed" in low
    assert "tu-su 09:00-19:00" in low
    # Suggests at least one verified Rome museum that IS open Monday morning
    dataset_names = {p.name for p in load_place_dataset().places if p.category == "museums" and p.name != "Galleria Borghese"}
    assert any(name in res.message for name in dataset_names)


def test_single_place_hours_gd24_galleria_colonna_closed_on_thursday_afternoon():
    from src.agent.place_hours import check_single_place_hours_query

    res = check_single_place_hours_query(
        "Can I see Galleria Colonna on Thursday afternoon?",
        search_fn=search_places,
        get_place_details_fn=get_place_details,
        validate_day_fn=validate_day,
        reference_date=date(2026, 12, 14),
    )

    assert res is not None
    assert res.trip is None
    low = res.message.lower()
    assert "closed" in low
    assert "sa 09:00-13:15" in low


def test_single_place_hours_gd25_catacomb_of_priscilla_midday_closure():
    from src.agent.place_hours import check_single_place_hours_query

    res = check_single_place_hours_query(
        "I want to be at the Catacomb of Priscilla from 1 PM to 2 PM on Friday.",
        search_fn=search_places,
        get_place_details_fn=get_place_details,
        validate_day_fn=validate_day,
        reference_date=date(2026, 12, 14),
    )

    assert res is not None
    assert res.trip is None
    low = res.message.lower()
    assert "closed" in low
    assert "09:30-13:00" in low and "14:00-17:00" in low


def test_single_place_hours_unknown_hours_reports_not_verified():
    from src.agent.place_hours import check_single_place_hours_query

    res = check_single_place_hours_query(
        "Can I visit the Cappella di Sant'Elena at 9 AM?",
        search_fn=search_places,
        get_place_details_fn=get_place_details,
        validate_day_fn=validate_day,
        reference_date=date(2026, 12, 14),
    )

    assert res is not None
    assert res.status == ResponseStatus.OK
    assert res.trip is None
    assert "not verified" in res.message.lower()


def test_single_place_hours_open_slot_confirms_availability():
    from src.agent.place_hours import check_single_place_hours_query

    res = check_single_place_hours_query(
        "Can I visit Galleria Borghese on Tuesday morning?",
        search_fn=search_places,
        get_place_details_fn=get_place_details,
        validate_day_fn=validate_day,
        reference_date=date(2026, 12, 14),
    )

    assert res is not None
    assert res.status == ResponseStatus.OK
    assert res.trip is None
    low = res.message.lower()
    assert "open" in low
    assert "tu-su 09:00-19:00" in low


def test_single_place_hours_ignores_multi_day_trips_and_multi_place_requests():
    from src.agent.place_hours import check_single_place_hours_query

    assert check_single_place_hours_query(
        "Plan a 2-day trip to Rome, skip the Colosseum, I love history",
        search_fn=search_places,
        get_place_details_fn=get_place_details,
        validate_day_fn=validate_day,
    ) is None
    assert check_single_place_hours_query(
        "Can you fit six museums into two hours: the Vatican Museums, Galleria Borghese, Museo Nazionale Romano, Palazzo Doria Pamphilj, Galleria Spada and Museo di Roma?",
        search_fn=search_places,
        get_place_details_fn=get_place_details,
        validate_day_fn=validate_day,
    ) is None


def test_controller_routes_single_place_hours_before_extractor_and_uses_mcp_get_place_details():
    extract_called = False
    details_called = []

    def spy_extract(_msg: str) -> TripRequest:
        nonlocal extract_called
        extract_called = True
        return TripRequest()

    def spy_details(provider, provider_id):
        details_called.append((getattr(provider, "value", str(provider)), provider_id))
        return get_place_details(provider, provider_id)

    ctrl = TravelAgentController(
        classify_fn=lambda _m, _t=None: Intent.NEW_TRIP,
        extract_fn=spy_extract,
        get_place_details_fn=spy_details,
    )

    res = ctrl.handle("Can I visit Galleria Borghese on Monday?")
    assert not extract_called
    assert details_called == [("openstreetmap", "node/1440405490")]
    assert res.intent == Intent.NEW_TRIP
    assert res.trip is None
    assert "closed" in res.message.lower()


def test_single_place_hours_handles_short_names_accents_and_typos_without_false_positives():
    from src.agent.place_hours import check_single_place_hours_query

    ref = date(2026, 6, 1)  # Monday

    # Short name & typos for Louvre Museum (closed Tuesday)
    for msg in (
        "Can I visit the Louvre on Tuesday?",
        "Can I visit the lovre on Tuesday?",
        "Can I visit louvr on Tuesday?",
    ):
        res = check_single_place_hours_query(msg, reference_date=ref)
        assert res is not None, f"Expected match for {msg!r}"
        assert "louvre museum" in res.message.lower()
        assert "closed" in res.message.lower()

    # Accent-stripped and typo queries across Paris, London, Rome
    opera = check_single_place_hours_query("Can I visit Opera Garnier on Tuesday morning?", reference_date=ref)
    assert opera is not None and "opéra garnier" in opera.message.lower()

    notre_dame = check_single_place_hours_query("Can I visit Notre-Dame on Wednesday morning?", reference_date=ref)
    assert notre_dame is not None and "notre dame" in notre_dame.message.lower()

    abbey_typo = check_single_place_hours_query("Is Westminster Abey open on Sunday?", reference_date=ref)
    assert abbey_typo is not None and "westminster abbey" in abbey_typo.message.lower() and "closed" in abbey_typo.message.lower()

    colosseum_typo = check_single_place_hours_query("Can I visit the Coloseum on Tuesday morning?", reference_date=ref)
    assert colosseum_typo is not None and "colosseum" in colosseum_typo.message.lower()

    # Generic guide / descriptive neighborhood questions (including GD16) must NOT false-positive
    for generic in (
        "Tell me about Trastevere. Is it worth going there in the evening?",
        "What etiquette should I follow in Rome, for example on buses or when visiting churches?",
        "Is Monday morning good for visiting museums in Paris?",
        "What should I know about getting around London on Sunday?",
        "Can I visit museums in the afternoon in Paris?",
        "Where should I go on a rainy morning in Rome?",
    ):
        assert check_single_place_hours_query(generic, reference_date=ref) is None, f"False positive on {generic!r}"


def test_controller_checks_verified_place_hours_before_rag_on_guide_question():
    rag_called = False
    details_called = []

    def spy_retrieve(*_args, **_kwargs):
        nonlocal rag_called
        rag_called = True
        return {"status": "ok", "results": []}

    def spy_details(provider, provider_id):
        details_called.append((getattr(provider, "value", str(provider)), provider_id))
        return get_place_details(provider, provider_id)

    ctrl = TravelAgentController(
        classify_fn=lambda _m, _t=None: Intent.GUIDE_QUESTION,
        get_place_details_fn=spy_details,
        retrieve_notes_fn=spy_retrieve,
        ask_model_fn=lambda _p, **_kw: "RAG answer",
    )

    res = ctrl.handle("Can I visit the Louvre on Tuesday?")
    assert not rag_called
    assert details_called == [("openstreetmap", "relation/7515426")]
    assert res.intent == Intent.GUIDE_QUESTION
    assert res.trip is None
    assert "louvre museum" in res.message.lower()
    assert "closed" in res.message.lower()
    assert "tu off" in res.message.lower()

    # Normal guide questions without a named attraction still route to RAG
    rag_res = ctrl.handle("What should I know about getting around Paris?")
    assert rag_called
    assert rag_res.intent == Intent.GUIDE_QUESTION
