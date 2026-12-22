from datetime import date

from src.agent.itinerary_explainer import (
    EXPLAINER_MAX_TOKENS,
    EXPLAINER_RAG_TOP_K,
    ITINERARY_EXPLAINER_SYSTEM_PROMPT,
    build_fallback_summary,
    build_itinerary_explanation_prompt,
    explain_itinerary,
)
from src.places.place_service import load_place_dataset
from src.schemas import Activity, Day, Pace, Trip, TripRequest, ValidationIssue


def _sample_trip_and_places():
    places = load_place_dataset().places[:3]
    activities = [
        Activity(
            provider=places[0].provider,
            provider_id=places[0].provider_id,
            name=places[0].name,
            start="09:00",
            end="11:00",
        ),
        Activity(
            provider=places[1].provider,
            provider_id=places[1].provider_id,
            name=places[1].name,
            start="11:30",
            end="14:30",
            note="hours not verified",
        ),
    ]
    req = TripRequest(city="Rome", days=1, interests=["history", "museums"], pace=Pace.RELAXED)
    day = Day(day_number=1, date=date(2026, 12, 10), activities=activities)
    trip = Trip(city="Rome", pace=Pace.RELAXED, request=req, days=[day])
    return trip, req, places


def test_build_fallback_summary_matches_expected_format():
    trip, _, _ = _sample_trip_and_places()
    assert build_fallback_summary(trip) == "Planned a 1-day relaxed itinerary for Rome with 2 verified stops."

    error_issue = ValidationIssue(code="OVERLAP", severity="error", activity_index=0, message="Overlap")
    with_error = build_fallback_summary(trip, issues=[error_issue])
    assert "could not be automatically resolved" in with_error


def test_build_prompt_includes_stops_metadata_and_rag_notes():
    trip, req, places = _sample_trip_and_places()
    rag = [
        {
            "title": "Wikivoyage Rome: See",
            "section": "Wikivoyage Rome: See",
            "source_type": "official_guide",
            "source_url": "https://en.wikivoyage.org/wiki/Rome#See",
            "text": "Wear comfortable shoes and cover shoulders for basilicas.",
            "chunk_id": "c1",
        }
    ]
    prompt = build_itinerary_explanation_prompt(
        "1 relaxed day in Rome for history and museums",
        trip,
        places,
        request=req,
        rag_results=rag,
    )
    assert places[0].name in prompt
    assert "09:00-11:00" in prompt
    assert places[1].name in prompt
    assert "hours not verified" in prompt
    assert "relaxed" in prompt
    assert "history, museums" in prompt
    assert "Wikivoyage Rome: See" in prompt
    assert "cover shoulders" in prompt


def test_explain_itinerary_uses_slm_with_max_tokens_and_returns_deduped_sources():
    trip, req, places = _sample_trip_and_places()
    captured = {}

    def fake_retrieve(query, *, city=None, topic=None, top_k=2):
        captured["retrieve"] = {"query": query, "city": city, "top_k": top_k}
        return {
            "status": "ok",
            "results": [
                {
                    "title": "Wikivoyage Rome: See",
                    "section": "See",
                    "source_type": "official_guide",
                    "source_url": "https://en.wikivoyage.org/wiki/Rome#See",
                    "text": "Great historic highlights in central Rome.",
                    "chunk_id": "c1",
                },
                {
                    "title": "Wikivoyage Rome: See",
                    "section": "See",
                    "source_type": "official_guide",
                    "source_url": "https://en.wikivoyage.org/wiki/Rome#See",
                    "text": "Duplicate source URL should be deduplicated.",
                    "chunk_id": "c2",
                },
            ],
        }

    def fake_ask(prompt, *, system_prompt=None, max_tokens=None):
        captured["ask"] = {
            "prompt": prompt,
            "system_prompt": system_prompt,
            "max_tokens": max_tokens,
        }
        return "This relaxed Rome day pairs the Colosseum with the Vatican Museums."

    text, sources = explain_itinerary(
        "1 relaxed day in Rome",
        trip,
        places,
        request=req,
        retrieve_fn=fake_retrieve,
        ask_fn=fake_ask,
    )

    assert text == "This relaxed Rome day pairs the Colosseum with the Vatican Museums."
    assert captured["retrieve"]["city"] == "Rome"
    assert captured["retrieve"]["top_k"] == EXPLAINER_RAG_TOP_K
    assert captured["ask"]["system_prompt"] == ITINERARY_EXPLAINER_SYSTEM_PROMPT
    assert captured["ask"]["max_tokens"] == EXPLAINER_MAX_TOKENS
    assert EXPLAINER_MAX_TOKENS >= 700
    assert "every stop" in ITINERARY_EXPLAINER_SYSTEM_PROMPT.lower()
    assert len(sources) == 1
    assert sources[0]["title"] == "Wikivoyage Rome: See"
    assert sources[0]["source_url"] == "https://en.wikivoyage.org/wiki/Rome#See"


def test_explain_itinerary_ignores_rag_errors_and_insufficient_context():
    trip, req, places = _sample_trip_and_places()

    def failing_retrieve(*_args, **_kwargs):
        raise RuntimeError("RAG unavailable")

    text, sources = explain_itinerary(
        "1 day in Rome",
        trip,
        places,
        request=req,
        retrieve_fn=failing_retrieve,
        ask_fn=lambda prompt, **_: "Day 1 covers iconic Rome stops.",
    )
    assert text == "Day 1 covers iconic Rome stops."
    assert sources == []

    text2, sources2 = explain_itinerary(
        "1 day in Rome",
        trip,
        places,
        request=req,
        retrieve_fn=lambda *a, **kw: {"status": "insufficient_local_context", "results": []},
        ask_fn=lambda prompt, **_: "Day 1 covers iconic Rome stops.",
    )
    assert text2 == "Day 1 covers iconic Rome stops."
    assert sources2 == []


def test_explain_itinerary_falls_back_on_slm_error_or_empty_reply():
    trip, req, places = _sample_trip_and_places()
    expected = build_fallback_summary(trip)

    def broken_ask(*_args, **_kwargs):
        raise ConnectionError("LM Studio down")

    text, sources = explain_itinerary(
        "1 day in Rome",
        trip,
        places,
        request=req,
        retrieve_fn=lambda *a, **kw: {
            "status": "ok",
            "results": [{"title": "Guide", "source_url": "https://example.org", "text": "Tip"}],
        },
        ask_fn=broken_ask,
    )
    assert text == expected
    assert sources == []

    empty_text, empty_sources = explain_itinerary(
        "1 day in Rome",
        trip,
        places,
        request=req,
        ask_fn=lambda *a, **kw: "   ",
    )
    assert empty_text == expected
    assert empty_sources == []


def test_explain_itinerary_appends_unresolved_issue_caveat_and_supports_one_arg_ask_fn():
    trip, req, places = _sample_trip_and_places()
    err = ValidationIssue(code="OVERLAP", severity="error", activity_index=0, message="Overlap")

    seen_prompts = []

    def one_arg_ask(prompt: str) -> str:
        seen_prompts.append(prompt)
        return "Day 1 visits the Colosseum and Vatican Museums."

    text, _ = explain_itinerary(
        "1 day in Rome",
        trip,
        places,
        request=req,
        issues=[err],
        ask_fn=one_arg_ask,
    )
    assert seen_prompts and ITINERARY_EXPLAINER_SYSTEM_PROMPT in seen_prompts[0]
    assert "could not be automatically resolved" in text


def test_build_prompt_explicitly_marks_empty_days_and_forbids_hallucinated_notes():
    trip, req, places = _sample_trip_and_places()
    trip_with_empty = trip.model_copy(
        update={"days": [*trip.days, Day(day_number=2, activities=[])]}
    )
    prompt = build_itinerary_explanation_prompt(
        "2 days in Rome",
        trip_with_empty,
        places,
        request=req,
    )
    assert "Day 2:\n- (no stops scheduled for this day)" in prompt
    lower_sys = ITINERARY_EXPLAINER_SYSTEM_PROMPT.lower()
    assert "no stops scheduled" in lower_sys
    assert "skip" in lower_sys


def test_build_prompt_includes_explicit_day_and_stop_counts():
    trip, req, places = _sample_trip_and_places()
    prompt = build_itinerary_explanation_prompt("1 relaxed day in Rome", trip, places, request=req)

    assert "Number of days: 1" in prompt
    assert "Total stops: 2" in prompt


def test_explain_itinerary_falls_back_to_grounded_overview_on_wrong_day_count():
    trip, req, places = _sample_trip_and_places()

    # Reproduce Audit Bug 6: SLM claims 3-day itinerary for a 1-day trip
    text, _ = explain_itinerary(
        "1 relaxed day in Rome",
        trip,
        places,
        request=req,
        ask_fn=lambda _p, **_kw: (
            "Here is your 3-day itinerary in Rome featuring Colosseum and Vatican Museums."
        ),
    )

    assert "3-day" not in text.lower()
    assert "1-day" in text.lower()
    assert places[0].name in text
    assert places[1].name in text


def test_explain_itinerary_falls_back_when_slm_drops_stops_or_invents_prices():
    trip, req, places = _sample_trip_and_places()

    # Drops Vatican Museums while listing Colosseum
    dropped_text, _ = explain_itinerary(
        "1 relaxed day in Rome",
        trip,
        places,
        request=req,
        ask_fn=lambda _p, **_kw: "Day 1:\n- 09:00-11:00: Colosseum (historic).",
    )
    assert places[0].name in dropped_text
    assert places[1].name in dropped_text

    # Invents an unverified ticket price
    price_text, _ = explain_itinerary(
        "1 relaxed day in Rome",
        trip,
        places,
        request=req,
        ask_fn=lambda _p, **_kw: "Visit Colosseum (€18) and Vatican Museums for a great day.",
    )
    assert "€18" not in price_text
    assert places[0].name in price_text
    assert places[1].name in price_text


def test_explain_itinerary_queries_practical_logistics_and_filters_sightseeing_directories():
    trip, req, places = _sample_trip_and_places()
    captured_queries: list[str] = []
    captured_prompts: list[str] = []

    def fake_retrieve(query, *, city=None, topic=None, top_k=2):
        captured_queries.append(query)
        return {
            "status": "ok",
            "results": [
                {
                    "title": "Wikivoyage Rome: See",
                    "section": "See",
                    "topic": "sightseeing",
                    "source_type": "official_guide",
                    "source_url": "https://en.wikivoyage.org/wiki/Rome#See",
                    "text": "- Unscheduled Museum A. - Unscheduled Monument B.",
                    "chunk_id": "see1",
                },
                {
                    "title": "Wikivoyage Rome: Get around",
                    "section": "Get around",
                    "topic": "getting_around",
                    "source_type": "official_guide",
                    "source_url": "https://en.wikivoyage.org/wiki/Rome#Get_around",
                    "text": "broken start fragment. Validate your bus ticket immediately after boarding.",
                    "chunk_id": "ga1",
                },
            ],
        }

    def fake_ask(prompt, *, system_prompt=None, max_tokens=None):
        captured_prompts.append(prompt)
        return "Day 1 covers the Colosseum and Vatican Museums. Tip: validate bus tickets (Wikivoyage Rome: Get around)."

    text, sources = explain_itinerary(
        "1 relaxed day in Rome",
        trip,
        places,
        request=req,
        retrieve_fn=fake_retrieve,
        ask_fn=fake_ask,
    )

    assert captured_queries
    q_low = captured_queries[0].lower()
    assert "sightseeing" not in q_low
    assert places[0].name.lower() not in q_low
    assert "transport" in q_low or "getting around" in q_low
    assert "Unscheduled Museum A" not in captured_prompts[0]
    assert "broken start fragment." not in captured_prompts[0]
    assert "Validate your bus ticket immediately after boarding." in captured_prompts[0]
    assert [s["title"] for s in sources] == ["Wikivoyage Rome: Get around"]
    assert "validate bus tickets" in text.lower()
