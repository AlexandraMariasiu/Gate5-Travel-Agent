"""End-to-end multi-city tests for Rome, Paris, and London (places, edits, hours, copy, RAG isolation)."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import pytest

from src.agent.controller import TravelAgentController
from src.agent.edge_cases import search_places_with_fallback
from src.agent.edit_handler import make_edit_fn
from src.agent.guide_qa import answer_guide_question, detect_query_city
from src.agent.models import Intent, ResponseStatus
from src.agent.place_hours import check_single_place_hours_query
from src.config import RAG_SOURCES_DIR
from src.places import place_service
from src.rag import ingestion, retrieval
from src.schemas import EditAction, EditRequest, Pace, PlaceDataset, TripRequest
from src.validation.day_validator import _opening_intervals


def test_supported_cities_lists_rome_london_and_paris_without_lisbon():
    cities = place_service.get_supported_cities()

    assert cities == ["Rome", "London", "Paris"]
    assert "Lisbon" not in cities
    assert place_service.search_places("Lisbon") == []


@pytest.mark.parametrize("city", ["Rome", "Paris", "London"])
def test_all_city_place_datasets_validate_and_have_clean_hours_and_indoor_coverage(city: str):
    places = place_service.search_places(city)

    assert len(places) >= 30
    assert all(place.city == city for place in places)

    indoor_places = place_service.search_places(city, indoor=True)
    assert len(indoor_places) >= 10, f"{city} needs >= 10 verified indoor=True places for rainy days"

    if city != "Rome":
        bad_hours = [
            (place.name, place.opening_hours)
            for place in places
            if place.opening_hours
            and any(
                _opening_intervals(place.opening_hours, dt) is None
                for dt in [None, *(date(2026, 6, d) for d in range(1, 8))]
            )
        ]
        assert bad_hours == [], f"Unparseable opening_hours in {city}: {bad_hours}"


def test_all_places_json_files_pass_schema_validation():
    paths = place_service.discover_place_dataset_paths()
    assert len(paths) >= 3
    for path in paths:
        dataset = PlaceDataset.model_validate_json(path.read_bytes())
        assert dataset.places


@pytest.mark.parametrize("city", ["Paris", "London"])
def test_multicity_planning_rainy_day_and_semantic_categories(city: str):
    all_city_places = {(p.provider, p.provider_id): p for p in place_service.search_places(city)}

    for days in (1, 2, 3):
        ctrl = TravelAgentController(
            classify_fn=lambda _m, _t=None: Intent.NEW_TRIP,
            extract_fn=lambda _m, c=city, d=days: TripRequest(city=c, days=d, pace=Pace.BALANCED),
        )
        res = ctrl.handle(f"Plan {days} days in {city}.")
        assert res.status == ResponseStatus.OK
        assert res.trip is not None
        assert res.trip.city == city
        assert len(res.trip.days) == days
        assert [i for i in res.issues if i.severity == "error"] == []
        for day in res.trip.days:
            assert day.activities
            for act in day.activities:
                assert (act.provider, act.provider_id) in all_city_places

    # Rainy day indoor-only constraint keeps every stop strictly indoor=True
    rainy_ctrl = TravelAgentController(
        classify_fn=lambda _m, _t=None: Intent.NEW_TRIP,
        extract_fn=lambda _m, c=city: TripRequest(city=c, days=2, pace=Pace.BALANCED),
    )
    rainy = rainy_ctrl.handle(f"It's pouring rain in {city}, plan 2 days of indoor places only.")
    assert rainy.status == ResponseStatus.OK and rainy.trip is not None
    assert [i for i in rainy.issues if i.severity == "error"] == []
    for day in rainy.trip.days:
        assert day.activities
        for act in day.activities:
            assert all_city_places[(act.provider, act.provider_id)].indoor is True

    # Semantic category matching works across new cities ("churches" -> religion, "parks" -> natural)
    churches = place_service.search_places(city, ["churches"])
    parks = place_service.search_places(city, ["parks"])
    assert churches and all(p.category == "religion" for p in churches)
    assert parks and all(p.category == "natural" for p in parks)


def test_multicity_single_place_hours_checks_for_paris_and_london():
    # Even without naming "Paris", search_fn is called only once for Paris (protecting the 8-call MCP budget)
    searched_cities: list[str] = []

    def spy_search(city: str, interests=None):
        searched_cities.append(city)
        return place_service.search_places(city, interests)

    # Louvre Museum is closed on Tuesdays (Tu off)
    louvre_tue = check_single_place_hours_query(
        "Can I visit the Louvre Museum on Tuesday?",
        search_fn=spy_search,
        reference_date=date(2026, 6, 1),
    )
    assert searched_cities == ["Paris"]
    assert louvre_tue is not None
    assert louvre_tue.status == ResponseStatus.UNREALISTIC
    assert "louvre museum" in louvre_tue.message.lower()
    assert "closed" in louvre_tue.message.lower()
    assert "paris" in louvre_tue.message.lower()

    # Louvre Museum is open on Wednesday afternoon
    louvre_wed = check_single_place_hours_query(
        "Can I visit the Louvre Museum on Wednesday at 14:00?",
        reference_date=date(2026, 6, 1),
    )
    assert louvre_wed is not None
    assert louvre_wed.status == ResponseStatus.OK
    assert "open" in louvre_wed.message.lower()

    # Westminster Abbey is closed to sightseeing on Sundays (Mo-Sa 09:30-16:00)
    abbey_sun = check_single_place_hours_query(
        "Is Westminster Abbey open on Sunday?",
        reference_date=date(2026, 6, 1),
    )
    assert abbey_sun is not None
    assert abbey_sun.status == ResponseStatus.UNREALISTIC
    assert "westminster abbey" in abbey_sun.message.lower()
    assert "closed" in abbey_sun.message.lower()


@pytest.mark.parametrize("city", ["Paris", "London"])
def test_multicity_targeted_edit_preserves_pinned_stops_and_untouched_days(city: str):
    plan_ctrl = TravelAgentController(
        classify_fn=lambda _m, _t=None: Intent.NEW_TRIP,
        extract_fn=lambda _m, c=city: TripRequest(city=c, days=2, pace=Pace.BALANCED),
    )
    initial = plan_ctrl.handle(f"Plan 2 days in {city}.")
    assert initial.status == ResponseStatus.OK and initial.trip is not None
    trip = initial.trip

    # Pin Day 2 stop 0; verify pinned-stop refusal, then replace Day 2's final stop with an indoor museum
    pinned_stop = trip.days[1].activities[0]
    replaced_stop = trip.days[1].activities[-1]
    day1_before = list(trip.days[0].activities)
    trip.days[1].activities[0] = pinned_stop.model_copy(update={"pinned": True})

    pinned_refusal_ctrl = TravelAgentController(
        classify_fn=lambda _m, _t=None: Intent.EDIT_TRIP,
        edit_fn=make_edit_fn(
            extract_fn=lambda _m, _t: EditRequest(
                action=EditAction.REPLACE_ACTIVITY,
                target_day=2,
                target_place=pinned_stop.name,
                category="museums",
                indoor=True,
            ),
        ),
    )
    refused = pinned_refusal_ctrl.handle(
        f"Replace {pinned_stop.name} on Day 2 with another museum.",
        existing_trip=trip,
    )
    assert refused.status == ResponseStatus.UNREALISTIC
    assert "pinned" in refused.message.lower()

    edit_fn = make_edit_fn(
        extract_fn=lambda _m, _t: EditRequest(
            action=EditAction.REPLACE_ACTIVITY,
            target_day=2,
            target_place=replaced_stop.name,
            category="museums",
            indoor=True,
        ),
    )
    edit_ctrl = TravelAgentController(
        classify_fn=lambda _m, _t=None: Intent.EDIT_TRIP,
        edit_fn=edit_fn,
    )
    edited = edit_ctrl.handle(
        f"Replace {replaced_stop.name} on Day 2 with an indoor museum.",
        existing_trip=trip,
    )
    assert edited.status == ResponseStatus.OK and edited.trip is not None
    assert edited.trip.days[0].activities == day1_before
    assert edited.trip.days[1].activities[0].provider_id == pinned_stop.provider_id
    assert edited.trip.days[1].activities[0].pinned is True
    assert all(a.provider_id != replaced_stop.provider_id for a in edited.trip.days[1].activities)


def test_dynamic_city_copy_lists_all_supported_cities():
    # Unsupported city fallback mentions Rome, London, and Paris (not "only support Rome")
    _, _, unsupported = search_places_with_fallback(TripRequest(city="Lisbon", days=2))
    assert unsupported is not None
    assert unsupported.status == ResponseStatus.NOT_FOUND
    assert "only support rome" not in unsupported.message.lower()
    for city in ("Lisbon", "Rome", "London", "Paris"):
        assert city in unsupported.message

    # Out-of-scope refusal lists all supported cities dynamically
    oos_ctrl = TravelAgentController(classify_fn=lambda _m, _t=None: Intent.OUT_OF_SCOPE)
    oos = oos_ctrl.handle("Book me a flight and check live metro strikes.")
    assert oos.status == ResponseStatus.REFUSED
    assert "1–3 day rome itinerary" not in oos.message.lower()
    for city in ("Rome", "London", "Paris"):
        assert city in oos.message

    # Guide Q&A insufficient context for unsupported city lists all supported cities
    guide_res = answer_guide_question(
        "What should I know about getting around Lisbon?",
        retrieve_fn=lambda q, **kw: {"status": "insufficient_local_context", "results": []},
        ask_fn=lambda _p, **_kw: "Should not be called",
    )
    assert guide_res.status == ResponseStatus.NOT_FOUND
    for city in ("Lisbon", "Rome", "London", "Paris"):
        assert city in guide_res.message


def test_detect_query_city_handles_paris_and_london_districts_and_landmarks():
    assert detect_query_city("What should I know about getting around Paris?") == "Paris"
    assert detect_query_city("What should I know about getting around London?") == "London"
    assert detect_query_city("What should I know about getting around Lisbon?") == "Lisbon"

    # Local Paris/London districts and verified landmarks must not be mistaken for unknown cities
    assert detect_query_city("What should I know about getting around Montmartre?") is None
    assert detect_query_city("What should I know about getting around Westminster?") is None
    assert detect_query_city("What should I know about getting around Bloomsbury?") is None
    assert detect_query_city("What should I know about getting around Louvre Museum?") is None
    assert detect_query_city("What should I know about getting around British Museum?") is None


def test_rag_manifest_and_frontmatter_cover_rome_paris_london_without_lisbon():
    manifest = json.loads((RAG_SOURCES_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["cities"] == ["London", "Paris", "Rome"]
    assert manifest["document_count"] == len(manifest["documents"])
    assert manifest["document_count"] >= 70

    cities_in_docs = {doc.get("city") for doc in manifest["documents"]}
    assert cities_in_docs == {"Rome", "Paris", "London"}
    assert "Lisbon" not in cities_in_docs

    # Every Markdown file in data/rag_sources parses cleanly with a valid city
    chunks = ingestion.load_and_chunk_documents(RAG_SOURCES_DIR)
    chunk_cities = {chunk.metadata.get("city") for chunk in chunks}
    assert chunk_cities == {"Rome", "Paris", "London"}


def test_rag_chroma_city_isolation_across_rome_paris_london_and_lisbon(tmp_path: Path, monkeypatch):
    persist_dir = tmp_path / "chroma"
    collection = ingestion.get_chroma_collection(
        persist_dir=persist_dir,
        collection_name="multicity_notes",
        reset=True,
    )
    collection.upsert(
        ids=["rome::0", "paris::0", "london::0"],
        documents=[
            "Validate ATAC bus tickets in Rome.",
            "Buy a Navigo pass or T+ ticket on the Paris Metro and RER.",
            "Tap a contactless card or Oyster card on the London Underground Tube.",
        ],
        metadatas=[
            {
                "document_id": "rome_transport",
                "title": "Wikivoyage Rome: Get around",
                "city": "Rome",
                "topic": "getting_around",
                "source_type": "official_guide",
                "source_url": "https://en.wikivoyage.org/wiki/Rome#Get_around",
                "file_path": "official_guide/rome_wikivoyage_get_around.md",
                "section": "Get around",
            },
            {
                "document_id": "paris_transport",
                "title": "Wikivoyage Paris: Get around",
                "city": "Paris",
                "topic": "getting_around",
                "source_type": "official_guide",
                "source_url": "https://en.wikivoyage.org/wiki/Paris#Get_around",
                "file_path": "official_guide/paris_wikivoyage_get_around.md",
                "section": "Get around",
            },
            {
                "document_id": "london_transport",
                "title": "Wikivoyage London: Get around",
                "city": "London",
                "topic": "getting_around",
                "source_type": "official_guide",
                "source_url": "https://en.wikivoyage.org/wiki/London#Get_around",
                "file_path": "official_guide/london_wikivoyage_get_around.md",
                "section": "Get around",
            },
        ],
        # Identical vectors -> ONLY metadata filtering separates the cities
        embeddings=[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    )
    monkeypatch.setattr(retrieval, "embed_texts", lambda texts, model_name=None: [[1.0, 0.0, 0.0]])

    def retrieve_fn(query: str, **kwargs):
        return retrieval.retrieve_travel_notes(
            query,
            persist_dir=persist_dir,
            collection_name="multicity_notes",
            **kwargs,
        )

    for city, expected_title in (
        ("Rome", "Wikivoyage Rome: Get around"),
        ("Paris", "Wikivoyage Paris: Get around"),
        ("London", "Wikivoyage London: Get around"),
    ):
        res = answer_guide_question(
            f"What should I know about getting around {city}?",
            retrieve_fn=retrieve_fn,
            ask_fn=lambda prompt, **_kw: f"Grounded answer from {prompt.splitlines()[1]}",
        )
        assert res.status == ResponseStatus.OK
        assert [s["title"] for s in res.sources] == [expected_title]

    # Lisbon is refused deterministically without calling the SLM
    slm_called = False

    def spy_ask(_prompt: str, **_kw) -> str:
        nonlocal slm_called
        slm_called = True
        return "Never called"

    lisbon = answer_guide_question(
        "What should I know about getting around Lisbon?",
        retrieve_fn=retrieve_fn,
        ask_fn=spy_ask,
    )
    assert not slm_called
    assert lisbon.status == ResponseStatus.NOT_FOUND
    assert lisbon.sources == []
    assert "lisbon" in lisbon.message.lower()


def test_write_manifest_records_sorted_cities_list(tmp_path: Path):
    from scripts.collectors.storage import write_manifest

    for slug, city in (("paris", "Paris"), ("london", "London"), ("rome", "Rome")):
        doc_path = tmp_path / "official_guide" / f"{slug}_guide.md"
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text(
            f"---\ndocument_id: {slug}_doc\ntitle: {city} Guide\ncity: {city}\n---\n\n# {city}\n",
            encoding="utf-8",
        )

    write_manifest(tmp_path, "London", "2026-12-22")
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["city"] == "London"
    assert manifest["cities"] == ["London", "Paris", "Rome"]
    assert manifest["document_count"] == 3
