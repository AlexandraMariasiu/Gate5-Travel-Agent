from datetime import date

import pytest

from src.planner.itinerary_generator import generate_itinerary
from src.schemas import Place, TripRequest

def make_place(pid, name, category, tags, minutes=60, city="Rome", hours="unknown", lat=41.9, lon=12.5):
    return Place(
        provider="opentripmap",
        provider_id=pid,
        name=name,
        city=city,
        category=category,
        interest_tags=tags,
        lat=lat,
        lon=lon,
        source_url=f"https://opentripmap.com/en/card/{pid}",
        opening_hours="Tu-Su 09:00-19:00" if hours == "known" else None,
        hours_status=hours,
        est_visit_minutes=minutes,
        retrieved_at=date(2026, 11, 19),
    )


@pytest.fixture
def places():
    return [
        make_place("P1", "Colosseum", "historic", ["history"], 120, hours="known"),
        make_place("P2", "Roman Forum", "historic", ["history"], 90),
        make_place("P3", "Vatican Museums", "museums", ["art", "history"], 180),
        make_place("P4", "Trevi Fountain", "monuments", ["architecture"], 30),
        make_place("P5", "Campo de' Fiori", "foods", ["food"], 60),
        make_place("P6", "Villa Borghese", "parks", ["nature"], 90),
        make_place("X1", "Eiffel Tower", "monuments", ["architecture"], 60, city="Paris"),
    ]


def all_activities(trip):
    return [a for day in trip.days for a in day.activities]


def test_creates_requested_number_of_days(places):
    trip = generate_itinerary(TripRequest(city="Rome", days=2), places)
    assert len(trip.days) == 2
    assert [d.day_number for d in trip.days] == [1, 2]


def test_uses_only_supplied_places(places):
    trip = generate_itinerary(TripRequest(city="Rome", days=3), places)
    supplied = {(p.provider, p.provider_id) for p in places}
    for a in all_activities(trip):
        assert (a.provider, a.provider_id) in supplied


def test_ignores_places_from_other_cities(places):
    trip = generate_itinerary(TripRequest(city="Rome", days=3), places)
    assert "X1" not in [a.provider_id for a in all_activities(trip)]


def test_interests_come_first(places):
    trip = generate_itinerary(TripRequest(city="Rome", days=1, interests=["food"]), places)
    assert trip.days[0].activities[0].name == "Campo de' Fiori"


def test_no_place_is_used_twice(places):
    trip = generate_itinerary(TripRequest(city="Rome", days=3, pace="intensive"), places)
    ids = [a.provider_id for a in all_activities(trip)]
    assert len(ids) == len(set(ids))


def test_pace_limits_stops_per_day(places):
    trip = generate_itinerary(TripRequest(city="Rome", days=1, pace="relaxed"), places)
    assert len(trip.days[0].activities) <= 3


def test_activities_do_not_overlap(places):
    trip = generate_itinerary(TripRequest(city="Rome", days=2), places)
    for day in trip.days:
        for prev, nxt in zip(day.activities, day.activities[1:]):
            assert prev.end <= nxt.start


def test_unknown_hours_are_marked(places):
    trip = generate_itinerary(TripRequest(city="Rome", days=3), places)
    for a in all_activities(trip):
        if a.provider_id == "P1":
            assert a.note is None
        else:
            assert a.note == "hours not verified"


def test_dates_follow_start_date(places):
    req = TripRequest(city="Rome", days=2, start_date=date(2026, 12, 1))
    trip = generate_itinerary(req, places)
    assert [d.date for d in trip.days] == [date(2026, 12, 1), date(2026, 12, 2)]


def test_same_input_gives_same_output(places):
    req = TripRequest(city="Rome", days=2, interests=["history"])
    assert generate_itinerary(req, places) == generate_itinerary(req, places)

def test_long_place_is_skipped_and_shorter_one_still_fits():
    places = [
        make_place("A1", "A Long Museum", "museums", ["art"], 400),
        make_place("A2", "B Long Gallery", "museums", ["art"], 300),
        make_place("A3", "C Short Fountain", "monuments", ["art"], 30),
    ]
    trip = generate_itinerary(TripRequest(city="Rome", days=1, interests=["art"]), places)
    names = [a.name for a in trip.days[0].activities]
    assert names == ["A Long Museum", "C Short Fountain"]


def test_place_that_does_not_fit_moves_to_next_day():
    places = [
        make_place("A1", "A Long Museum", "museums", ["art"], 400),
        make_place("A2", "B Long Gallery", "museums", ["art"], 300),
        make_place("A3", "C Short Fountain", "monuments", ["art"], 30),
    ]
    trip = generate_itinerary(TripRequest(city="Rome", days=2, interests=["art"]), places)
    assert [a.name for a in trip.days[1].activities] == ["B Long Gallery"]

def test_few_places_are_spread_evenly(places):
    trip = generate_itinerary(TripRequest(city="Rome", days=3, pace="intensive"), places)
    assert [len(day.activities) for day in trip.days] == [2, 2, 2]


def test_not_enough_places_adds_warning(places):
    trip = generate_itinerary(TripRequest(city="Rome", days=2), places)
    for day in trip.days:
        assert [issue.code for issue in day.issues] == ["NOT_ENOUGH_PLACES"]
        assert day.issues[0].severity == "warning"


def test_enough_places_adds_no_warning(places):
    trip = generate_itinerary(TripRequest(city="Rome", days=1), places)
    assert len(trip.days[0].activities) == 4
    assert trip.days[0].issues == []

def _minutes(hhmm):
    hours, mins = hhmm.split(":")
    return int(hours) * 60 + int(mins)


@pytest.mark.parametrize(("pace", "gap"), [("relaxed", 45), ("balanced", 30), ("intensive", 15)])
def test_break_length_depends_on_pace(places, pace, gap):
    trip = generate_itinerary(TripRequest(city="Rome", days=1, pace=pace), places)
    first, second = trip.days[0].activities[:2]
    assert _minutes(second.start) - _minutes(first.end) == gap


def test_stops_follow_nearest_neighbor_order():
    places = [
        make_place("G1", "A Start", "historic", ["history"], lat=41.900, lon=12.500),
        make_place("G2", "M Far", "historic", ["history"], lat=41.950, lon=12.550),
        make_place("G3", "Z Near", "historic", ["history"], lat=41.901, lon=12.501),
    ]
    trip = generate_itinerary(TripRequest(city="Rome", days=1, pace="relaxed"), places)
    assert [a.name for a in trip.days[0].activities] == ["A Start", "Z Near", "M Far"]


def test_gap_uses_walking_time_when_longer_than_break():
    # 0.03 degrees of latitude is about 3.34 km; x1.3 at 4 km/h -> 65.05 min, rounded up to 66, + 5 buffer
    places = [
        make_place("W1", "A Here", "historic", ["history"], lat=41.90, lon=12.5),
        make_place("W2", "B There", "historic", ["history"], lat=41.93, lon=12.5),
    ]
    trip = generate_itinerary(TripRequest(city="Rome", days=1, pace="balanced"), places)
    first, second = trip.days[0].activities
    assert _minutes(second.start) - _minutes(first.end) == 71


def test_walking_gap_never_shorter_than_pace_break():
    places = [
        make_place("W1", "A Here", "historic", ["history"], lat=41.900, lon=12.5),
        make_place("W2", "B Next Door", "historic", ["history"], lat=41.901, lon=12.5),
    ]
    trip = generate_itinerary(TripRequest(city="Rome", days=1, pace="relaxed"), places)
    first, second = trip.days[0].activities
    assert _minutes(second.start) - _minutes(first.end) == 45


def test_days_are_geographically_grouped():
    north = (41.930, 12.480)
    south = (41.870, 12.520)
    places = [
        make_place("N1", "A North", "historic", [], lat=north[0], lon=north[1]),
        make_place("S1", "B South", "historic", [], lat=south[0], lon=south[1]),
        make_place("N2", "C North", "historic", [], lat=north[0] + 0.001, lon=north[1]),
        make_place("S2", "D South", "historic", [], lat=south[0] + 0.001, lon=south[1]),
        make_place("N3", "E North", "historic", [], lat=north[0], lon=north[1] + 0.001),
        make_place("S3", "F South", "historic", [], lat=south[0], lon=south[1] + 0.001),
    ]
    trip = generate_itinerary(TripRequest(city="Rome", days=2, pace="relaxed"), places)
    assert {a.provider_id for a in trip.days[0].activities} == {"N1", "N2", "N3"}
    assert {a.provider_id for a in trip.days[1].activities} == {"S1", "S2", "S3"}


def test_far_stop_that_would_end_after_day_end_is_skipped():
    # 0.5 degrees of latitude is about 55 km -> more than 12 hours of walking
    places = [
        make_place("F1", "A Here", "historic", ["history"], lat=41.9, lon=12.5),
        make_place("F2", "B Too Far", "historic", ["history"], lat=42.4, lon=12.5),
    ]
    trip = generate_itinerary(TripRequest(city="Rome", days=1), places)
    assert [a.provider_id for a in trip.days[0].activities] == ["F1"]
    assert trip.days[0].issues[0].code == "NOT_ENOUGH_PLACES"


@pytest.mark.parametrize("req", [
    TripRequest(days=2),
    TripRequest(city="Rome"),
    TripRequest(city="Rome", days=5),
    TripRequest(city="Milan", days=1),
])
def test_invalid_requests_raise_clear_errors(req, places):
    with pytest.raises(ValueError):
        generate_itinerary(req, places)


def test_ties_prefer_verified_hours_then_input_order():
    tied = [
        make_place("A1", "Zeta Church", "religion", ["history"]),
        make_place("A2", "Alpha Chapel", "religion", ["history"]),
        make_place("A3", "Mid Basilica", "religion", ["history"], hours="known"),
    ]
    trip = generate_itinerary(TripRequest(city="Rome", days=1, pace="relaxed"), tied)
    names = [a.name for a in trip.days[0].activities]
    assert names == ["Mid Basilica", "Zeta Church", "Alpha Chapel"]


def test_input_order_is_kept_for_equal_places():
    ordered = [
        make_place("B1", "Pantheon", "historic", ["history"], hours="known"),
        make_place("B2", "Colosseum", "historic", ["history"], hours="known"),
    ]
    trip = generate_itinerary(TripRequest(city="Rome", days=1, pace="relaxed"), ordered)
    assert [a.name for a in trip.days[0].activities] == ["Pantheon", "Colosseum"]


def test_interest_matches_place_name(places):
    request = TripRequest(city="Rome", days=1, interests=["Vatican"], pace="relaxed")
    trip = generate_itinerary(request, places)
    assert trip.days[0].activities[0].name == "Vatican Museums"


def test_name_match_needs_a_whole_word():
    candidates = [
        make_place("C1", "San Martino", "religion", ["religion"], hours="known"),
        make_place("C2", "Art Gallery", "museums", ["museums"]),
    ]
    request = TripRequest(city="Rome", days=1, interests=["art"], pace="relaxed")
    trip = generate_itinerary(request, candidates)
    assert trip.days[0].activities[0].name == "Art Gallery"

def test_keep_order_follows_the_given_order():
    from src.places.place_service import search_places

    request = TripRequest(city="Rome", days=1, interests=["history"])
    places = search_places("Rome", ["history"])
    chosen = list(reversed(places))

    default = generate_itinerary(request, chosen)
    kept = generate_itinerary(request, chosen, keep_order=True)

    assert [a.name for a in kept.days[0].activities][0] == chosen[0].name
    assert [a.name for a in default.days[0].activities] != [a.name for a in kept.days[0].activities]
