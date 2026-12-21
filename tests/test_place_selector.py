import json

from src.agent.place_selector import select_candidate_places
from src.places.place_service import load_place_dataset
from src.schemas import TripRequest


def _sample_places():
    return load_place_dataset().places[:6]


def test_select_candidate_places_ranks_valid_indices_and_preserves_remaining():
    places = _sample_places()
    req = TripRequest(city="Rome", days=2, interests=["art"])

    def fake_ask(prompt: str, *, system_prompt: str | None = None) -> str:
        assert system_prompt is not None
        assert f"0 | {places[0].name}" in prompt
        return json.dumps({"ranked_ids": [3, 1], "exclude_ids": []})

    result = select_candidate_places("I love art", req, places, ask_fn=fake_ask)
    assert [p.provider_id for p in result[:2]] == [places[3].provider_id, places[1].provider_id]
    assert len(result) == len(places)


def test_select_candidate_places_applies_exclusions_and_filters_out_of_range_indices():
    places = _sample_places()
    req = TripRequest(city="Rome", days=2)

    def fake_ask(_prompt: str, *, system_prompt: str | None = None) -> str:
        return json.dumps({
            "ranked_ids": [999, -1, 2, 2],
            "exclude_ids": [0, 888],
        })

    result = select_candidate_places("Skip the first place", req, places, ask_fn=fake_ask)
    ids = [p.provider_id for p in result]
    assert places[0].provider_id not in ids
    assert ids[0] == places[2].provider_id
    assert len(ids) == len(places) - 1


def test_select_candidate_places_accepts_plain_json_array_and_code_fences():
    places = _sample_places()
    req = TripRequest(city="Rome", days=1)

    result = select_candidate_places(
        "Pick two",
        req,
        places,
        ask_fn=lambda _p: "```json\n[4, 1]\n```",
    )
    assert [p.provider_id for p in result[:2]] == [places[4].provider_id, places[1].provider_id]


def test_select_candidate_places_falls_back_on_bad_json_empty_or_error():
    places = _sample_places()
    req = TripRequest(city="Rome", days=2)

    assert select_candidate_places("Rome", req, places, ask_fn=lambda _p: "not json") == places
    assert select_candidate_places("Rome", req, places, ask_fn=lambda _p: '{"ranked_ids": [999], "exclude_ids": []}') == places

    def broken(_prompt: str) -> str:
        raise RuntimeError("LM Studio down")

    assert select_candidate_places("Rome", req, places, ask_fn=broken) == places


def test_format_place_candidates_labels_unknown_indoor_status_honestly():
    from src.agent.place_selector import format_place_candidates

    places = _sample_places()
    formatted = format_place_candidates(places)
    # Colosseum (index 0) has indoor=None, Vatican Museums (1) indoor=True, Piazza Navona (4) indoor=False
    assert "0 | Colosseum | historic | unknown" in formatted
    assert "1 | Vatican Museums | museums | indoor" in formatted
    assert "4 | Piazza Navona | cultural | outdoor" in formatted


def test_find_excluded_places_detects_skip_avoid_and_already_visited():
    from src.agent.place_selector import find_excluded_places

    places = load_place_dataset().places
    colosseum = next(p for p in places if p.name == "Colosseum")
    palatine = next(p for p in places if p.name == "Palatine Hill")
    vatican = next(p for p in places if p.name == "Vatican Museums")
    pantheon = next(p for p in places if p.name == "Pantheon")

    assert find_excluded_places("Plan a 2-day trip to Rome, skip the Colosseum, I love history", places) == {
        (colosseum.provider.value, colosseum.provider_id)
    }
    assert find_excluded_places("Avoid Palatine Hill and skip the Pantheon please", places) == {
        (palatine.provider.value, palatine.provider_id),
        (pantheon.provider.value, pantheon.provider_id),
    }
    assert find_excluded_places("I already saw the Vatican Museums on a previous trip", places) == {
        (vatican.provider.value, vatican.provider_id)
    }
    assert find_excluded_places("Plan a 2-day trip to Rome including the Colosseum", places) == set()


def test_select_candidate_places_enforces_deterministic_exclusions_when_slm_ignores_skip():
    places = _sample_places()
    req = TripRequest(city="Rome", days=2, interests=["history"])
    colosseum_id = places[0].provider_id

    # Reproduce Audit Bug 5: SLM ranks Colosseum first and returns empty exclude_ids
    result = select_candidate_places(
        "Plan a 2-day trip to Rome, skip the Colosseum, I love history",
        req,
        places,
        ask_fn=lambda _p, **_kw: json.dumps({"ranked_ids": [0, 1, 2], "exclude_ids": []}),
    )

    assert colosseum_id not in [p.provider_id for p in result]
    assert result[0].provider_id == places[1].provider_id
