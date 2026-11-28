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


def _build_day(day_number: int, remaining: list[Place], request: TripRequest, max_stops: int):
    activities = []
    used = []
    current = DAY_START
    break_minutes = BREAK_MINUTES[request.pace]
    for place in remaining:
        if len(activities) == max_stops:
            break
        end = current + place.est_visit_minutes
        if end > DAY_END:
            continue
        note = None
        if place.hours_status.value == "unknown":
            note = "hours not verified"
        activities.append(
            Activity(
                provider=place.provider,
                provider_id=place.provider_id,
                name=place.name,
                start=_to_hhmm(current),
                end=_to_hhmm(end),
                note=note,
            )
        )
        used.append(place)
        current = end + break_minutes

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