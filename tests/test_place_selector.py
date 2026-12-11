import json

from src.agent.place_selector import select_candidate_places
from src.places.place_service import load_place_dataset
from src.schemas import TripRequest


def _sample_places():
    return load_place_dataset().places[:6]


def test_select_candidate_places_ranks_valid_ids_and_preserves_remaining():
    places = _sample_places()
    req = TripRequest(city="Rome", days=2, interests=["art"])

    def fake_ask(prompt: str, *, system_prompt: str | None = None) -> str:
        assert system_prompt is not None
        assert places[0].provider_id in prompt
        return json.dumps({"ranked_ids": [places[3].provider_id, places[1].provider_id], "exclude_ids": []})

    result = select_candidate_places("I love art", req, places, ask_fn=fake_ask)
    assert [p.provider_id for p in result[:2]] == [places[3].provider_id, places[1].provider_id]
    assert len(result) == len(places)


def test_select_candidate_places_applies_exclusions_and_filters_hallucinated_ids():
    places = _sample_places()
    req = TripRequest(city="Rome", days=2)

    def fake_ask(_prompt: str, *, system_prompt: str | None = None) -> str:
        return json.dumps({
            "ranked_ids": ["fake/999", places[2].provider_id, places[2].provider_id],
            "exclude_ids": [places[0].provider_id, "fake/888"],
        })

    result = select_candidate_places("Skip the first place", req, places, ask_fn=fake_ask)
    ids = [p.provider_id for p in result]
    assert "fake/999" not in ids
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
        ask_fn=lambda _p: f"```json\n[\"{places[4].provider_id}\", \"{places[1].provider_id}\"]\n```",
    )
    assert [p.provider_id for p in result[:2]] == [places[4].provider_id, places[1].provider_id]


def test_select_candidate_places_falls_back_on_bad_json_empty_or_error():
    places = _sample_places()
    req = TripRequest(city="Rome", days=2)

    assert select_candidate_places("Rome", req, places, ask_fn=lambda _p: "not json") == places
    assert select_candidate_places("Rome", req, places, ask_fn=lambda _p: '{"ranked_ids": ["fake/1"], "exclude_ids": []}') == places

    def broken(_prompt: str) -> str:
        raise RuntimeError("LM Studio down")

    assert select_candidate_places("Rome", req, places, ask_fn=broken) == places
