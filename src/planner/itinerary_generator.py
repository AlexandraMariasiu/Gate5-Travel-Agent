import math
import re
from datetime import timedelta

from src.places.geo import haversine_distance_km, walking_time_minutes
from src.schemas import Activity, Day, HoursStatus, Pace, Place, Trip, TripRequest, ValidationIssue

STOPS_PER_DAY = {
    Pace.RELAXED: 3,
    Pace.BALANCED: 4,
    Pace.INTENSIVE: 5,
}

DAY_START = 9 * 60      
DAY_END = 19 * 60       
BREAK_MINUTES = {
    Pace.RELAXED: 45,
    Pace.BALANCED: 30,
    Pace.INTENSIVE: 15,
}

def _to_hhmm(minutes: int) -> str:
    hours = minutes // 60
    mins = minutes % 60
    return f"{hours:02d}:{mins:02d}"


def _score(place: Place, interests: list[str]) -> int:
    place_tags = [tag.lower() for tag in place.interest_tags]
    place_tags.append(place.category.lower())
    name = place.name.lower()

    score = 0
    for interest in interests:
        interest = interest.lower().strip()
        if not interest:
            continue
        in_name = re.search(rf"\b{re.escape(interest)}\b", name) is not None
        if interest in place_tags or in_name:
            score += 1
    return score


def _rank_places(places: list[Place], request: TripRequest, keep_order: bool = False) -> list[Place]:
    if keep_order:
        return [place for place in places if place.city.lower() == request.city.lower()]

    rows = []
    for index, place in enumerate(places):
        if place.city.lower() == request.city.lower():
            score = _score(place, request.interests)
            unverified = 0 if place.hours_status == HoursStatus.KNOWN else 1
            rows.append((-score, unverified, index, place))

    rows.sort(key=lambda row: row[:3])

    ranked = []
    for row in rows:
        ranked.append(row[-1])  
    return ranked


def _gap_minutes(previous: Place, place: Place, pace: Pace) -> int:
    return max(BREAK_MINUTES[pace], walking_time_minutes(previous, place))

def _build_day(day_number: int, remaining: list[Place], request: TripRequest, max_stops: int):
    activities = []
    used = []
    previous = None
    previous_end = DAY_START
    while len(activities) < max_stops:
        best = None
        best_key = None
        best_start = 0
        for index, place in enumerate(remaining):
            if place in used:
                continue
            if previous is None:
                start = DAY_START
                distance = 0.0
            else:
                start = previous_end + _gap_minutes(previous, place, request.pace)
                distance = haversine_distance_km(
                    previous.lat, previous.lon, place.lat, place.lon
                )
            if start + place.est_visit_minutes > DAY_END:
                continue
            key = (-_score(place, request.interests), distance, index)
            if best_key is None or key < best_key:
                best = place
                best_key = key
                best_start = start
        if best is None:
            break

        end = best_start + best.est_visit_minutes
        note = None
        if best.hours_status.value == "unknown":
            note = "hours not verified"
        activities.append(
            Activity(
                provider=best.provider,
                provider_id=best.provider_id,
                name=best.name,
                start=_to_hhmm(best_start),
                end=_to_hhmm(end),
                note=note,
            )
        )
        used.append(best)
        previous = best
        previous_end = end

    date = None
    if request.start_date:
        date = request.start_date + timedelta(days=day_number - 1)
    day = Day(day_number=day_number, date=date, activities=activities)
    return day, used


def generate_itinerary(request: TripRequest, places:list[Place], keep_order: bool = False)->Trip:
    if not request.city:
        raise ValueError("Missing city: ask the user where they want to go.")

    if not request.days:
        raise ValueError("Missing number of days: ask the user how long the trip is.")

    if not 1<=request.days<=3:
        raise ValueError("Only trips of 1-3 days are supported.")

    ranked = _rank_places(places, request, keep_order)
    if not ranked:
        raise ValueError(f"No places available for {request.city}.")

    target = STOPS_PER_DAY[request.pace]
    not_enough = len(ranked) < target * request.days
    per_day = min(target, math.ceil(len(ranked) / request.days))

    remaining = list(ranked)
    days = []
    for i in range(request.days):
        day, used = _build_day(i + 1, remaining, request, per_day)
        for place in used:
            remaining.remove(place)
        if not_enough and len(day.activities) < target:
            day.issues.append(
                ValidationIssue(
                    code="NOT_ENOUGH_PLACES",
                    severity="warning",
                    message=f"Only {len(day.activities)} of {target} stops could be planned from the available places.",
                )
            )
        days.append(day)

    return Trip(
        city=request.city,
        pace=request.pace,
        request=request,
        days=days,
        history=["plan_created"],
    )