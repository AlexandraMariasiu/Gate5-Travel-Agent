import math
from datetime import timedelta
from src.schemas import Activity, Day, Pace, Place, Trip, TripRequest, ValidationIssue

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

# Conservative walking estimate; keep in sync with the walking check in validate_day
EARTH_RADIUS_KM = 6371.0
WALKING_SPEED_KMH = 4.0
STREET_FACTOR = 1.3          # streets are longer than the straight Haversine line
WALK_BUFFER_MINUTES = 5      # time to find the entrance, cross roads, etc.


# Convert minutes from midnight to HH:MM (for example 570 -> 09:30)
def _to_hhmm(minutes: int) -> str:
    hours = minutes // 60
    mins = minutes % 60
    return f"{hours:02d}:{mins:02d}"


def _score(place: Place, interests: list[str]) -> int:
    place_tags = [tag.lower() for tag in place.interest_tags]
    place_tags.append(place.category.lower())

    score = 0
    for interest in interests:
        if interest.lower() in place_tags:
            score += 1
    return score


def _rank_places(places: list[Place], request: TripRequest) -> list[Place]:
    rows = []
    for index, place in enumerate(places):
        if place.city.lower() == request.city.lower():
            score = _score(place, request.interests)
            rows.append((-score, place.name, place.provider_id, index, place))

    rows.sort()

    ranked = []
    for row in rows:
        ranked.append(row[-1])  
    return ranked


# Great-circle distance in km between two places (Haversine formula)
def _distance_km(a: Place, b: Place) -> float:
    lat1 = math.radians(a.lat)
    lat2 = math.radians(b.lat)
    d_lat = lat2 - lat1
    d_lon = math.radians(b.lon - a.lon)
    h = math.sin(d_lat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(d_lon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


# Conservative walking time in whole minutes: Haversine x street factor at 4 km/h, plus a buffer
def _walking_minutes(a: Place, b: Place) -> int:
    street_km = _distance_km(a, b) * STREET_FACTOR
    return math.ceil(street_km / WALKING_SPEED_KMH * 60) + WALK_BUFFER_MINUTES


# Gap between two stops: the pace break, or the walk if it takes longer
def _gap_minutes(previous: Place, place: Place, pace: Pace) -> int:
    return max(BREAK_MINUTES[pace], _walking_minutes(previous, place))


# Build one day with nearest-neighbor ordering: after the first stop, the next stop is the
# closest place (among equally interesting ones) that still fits before DAY_END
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
                distance = _distance_km(previous, place)
            if start + place.est_visit_minutes > DAY_END:
                continue
            # Interest match first, then proximity, then original rank (deterministic)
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


def generate_itinerary(request: TripRequest, places:list[Place])->Trip:
    if not request.city:
        raise ValueError("Missing city: ask the user where they want to go.")

    if not request.days:
        raise ValueError("Missing number of days: ask the user how long the trip is.")

    if not 1<=request.days<=3:
        raise ValueError("Only trips of 1-3 days are supported.")

    ranked = _rank_places(places, request)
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