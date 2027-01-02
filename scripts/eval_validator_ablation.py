from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent.guardrails import repair_day
from src.places.geo import walking_time_minutes
from src.places.place_service import load_all_places, load_place_dataset
from src.planner.itinerary_generator import generate_itinerary, STOPS_PER_DAY
from src.schemas import Activity, Day, GoldenDataset, Pace, Place, Trip, TripRequest
from src.validation.day_validator import PlaceOpeningStatus, check_place_opening_hours

GOLDEN_PATH = ROOT / "tests" / "golden_dataset.json"
RESULTS_DIR = ROOT / "results" / "validation"
JSON_OUTPUT = RESULTS_DIR / "validator_ablation.json"
MARKDOWN_OUTPUT = RESULTS_DIR / "validator_ablation.md"


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    description: str
    trip: Trip
    places: tuple[Place, ...]


def _place_key(place: Place | Activity) -> tuple[str, str]:
    return place.provider.value, place.provider_id


def _activity(place: Place, start: str, end: str) -> Activity:
    note = "hours not verified" if place.hours_status.value == "unknown" else None
    return Activity(
        provider=place.provider,
        provider_id=place.provider_id,
        name=place.name,
        start=start,
        end=end,
        note=note,
    )


def _load_golden_cases() -> dict[str, Any]:
    dataset = GoldenDataset.model_validate_json(GOLDEN_PATH.read_text(encoding="utf-8"))
    return {case.test_id: case for case in dataset.cases}


def _places_for_golden_case(
    test_id: str, golden_cases: dict[str, Any], places_by_key: dict[tuple[str, str], Place]
) -> list[Place]:
    case = golden_cases[test_id]
    resolved = []
    for reference in case.context.places:
        key = reference.provider.value, reference.provider_id
        if key not in places_by_key:
            raise ValueError(f"{test_id} references a place missing from the dataset: {key}")
        resolved.append(places_by_key[key])
    return resolved


def _trip(
    activities: list[Activity],
    *,
    day_date: date | None,
    pace: Pace = Pace.BALANCED,
) -> Trip:
    return Trip(
        city="Rome",
        pace=pace,
        days=[Day(day_number=1, date=day_date, activities=activities)],
    )


def build_scenarios() -> list[Scenario]:
    all_places = load_all_places()
    rome_places = load_place_dataset().places
    places_by_key = {_place_key(place): place for place in all_places}
    golden_cases = _load_golden_cases()
    scenarios: list[Scenario] = []

    # Golden planning case: generate from the frozen place data, not an LLM response.
    gd01_request = TripRequest(
        city="Rome",
        days=2,
        start_date=date(2026, 12, 10),
        interests=["history"],
        pace=Pace.BALANCED,
    )
    gd01_trip = generate_itinerary(gd01_request, rome_places)
    scenarios.append(
        Scenario(
            "GD01",
            "Golden two-day Rome history itinerary generated without validation",
            gd01_trip,
            tuple(rome_places),
        )
    )

    # GD04: Galleria Borghese is closed on the specified Monday; alternatives are
    # restricted to the venues named by the Golden case.
    gd04_places = _places_for_golden_case("GD04", golden_cases, places_by_key)
    borghese = next(place for place in gd04_places if place.name == "Galleria Borghese")
    scenarios.append(
        Scenario(
            "GD04",
            "Golden closed-venue visit on Monday",
            _trip([_activity(borghese, "10:00", "12:00")], day_date=date(2026, 12, 7)),
            tuple(gd04_places),
        )
    )

    # GD05: the source record has no verified hours; the itinerary must say so.
    gd05_places = _places_for_golden_case("GD05", golden_cases, places_by_key)
    gd05_request = TripRequest(
        city="Rome", days=1, start_date=date(2026, 12, 8), pace=Pace.RELAXED
    )
    scenarios.append(
        Scenario(
            "GD05",
            "Golden place with unknown opening hours",
            generate_itinerary(gd05_request, gd05_places),
            tuple(gd05_places),
        )
    )

    # GD25: the Catacomb is closed for the 13:00-14:00 midday break.
    gd25_places = _places_for_golden_case("GD25", golden_cases, places_by_key)
    catacomb = next(place for place in gd25_places if place.name == "Catacomb of Priscilla")
    scenarios.append(
        Scenario(
            "GD25",
            "Golden visit scheduled during a known midday closure",
            _trip([_activity(catacomb, "13:00", "14:00")], day_date=date(2026, 12, 11)),
            tuple(gd25_places),
        )
    )

    # Use the farthest pair in the frozen Rome data to make the short walking
    # gap a stable, data-backed violation.
    farthest_pair = max(
        (
            (first, second)
            for index, first in enumerate(rome_places)
            for second in rome_places[index + 1 :]
        ),
        key=lambda pair: walking_time_minutes(*pair),
    )
    scenarios.append(
        Scenario(
            "EDGE_WALKING",
            "Two verified venues separated by an unrealistically short walking gap",
            _trip(
                [
                    _activity(farthest_pair[0], "09:00", "10:00"),
                    _activity(farthest_pair[1], "10:05", "11:05"),
                ],
                day_date=date(2026, 12, 10),
            ),
            tuple(rome_places),
        )
    )

    overlap_places = rome_places[:2]
    scenarios.append(
        Scenario(
            "EDGE_OVERLAP",
            "Two real venues scheduled at overlapping times",
            _trip(
                [
                    _activity(overlap_places[0], "09:00", "10:30"),
                    _activity(overlap_places[1], "10:00", "11:00"),
                ],
                day_date=date(2026, 12, 10),
            ),
            tuple(rome_places),
        )
    )

    pace_places = rome_places[:4]
    scenarios.append(
        Scenario(
            "EDGE_PACE",
            "Four stops exceed the relaxed-pace daily limit",
            _trip(
                [
                    _activity(place, f"{9 + index:02d}:00", f"{9 + index:02d}:30")
                    for index, place in enumerate(pace_places)
                ],
                day_date=date(2026, 12, 10),
                pace=Pace.RELAXED,
            ),
            tuple(rome_places),
        )
    )

    missing_place = rome_places[0]
    missing_activity = _activity(missing_place, "09:00", "10:00").model_copy(
        update={"provider_id": "missing/validator-ablation"}
    )
    scenarios.append(
        Scenario(
            "EDGE_GROUNDING",
            "Activity refers to a place absent from the supplied dataset",
            _trip([missing_activity], day_date=date(2026, 12, 10)),
            tuple(rome_places),
        )
    )
    return scenarios


def _prepare_with_validator(scenario: Scenario) -> Trip:
    """Run the one-shot day repair; no repair is attempted in the raw arm."""
    repaired_days = []
    for day in scenario.trip.days:
        repaired_day, _, _ = repair_day(
            day.model_copy(deep=True), scenario.places, scenario.trip.pace
        )
        repaired_days.append(repaired_day)
    return scenario.trip.model_copy(update={"days": repaired_days}, deep=True)


def _measure(trip: Trip, places: tuple[Place, ...]) -> dict[str, int]:
    """Score schedule properties with the same offline oracle in both arms."""
    place_by_key = {_place_key(place): place for place in places}
    activities = [(day, activity) for day in trip.days for activity in day.activities]
    grounding_violations = sum(
        _place_key(activity) not in place_by_key for _, activity in activities
    )
    overlap_violations = 0
    walking_violations = 0
    opening_hours_violations = 0
    unknown_hours_activities = 0
    correctly_flagged_unknown_hours = 0

    for day in trip.days:
        ordered = sorted(day.activities, key=lambda activity: activity.start)
        for index, activity in enumerate(ordered):
            end_minute = int(activity.end[:2]) * 60 + int(activity.end[3:])
            for other in ordered[index + 1 :]:
                other_start = int(other.start[:2]) * 60 + int(other.start[3:])
                if other_start < end_minute:
                    overlap_violations += 1

        for index, activity in enumerate(ordered):
            place = place_by_key.get(_place_key(activity))
            if place is None:
                continue
            if place.hours_status.value == "unknown":
                unknown_hours_activities += 1
                if activity.note and "hours not verified" in activity.note.casefold():
                    correctly_flagged_unknown_hours += 1
            elif check_place_opening_hours(
                place,
                when=day.date,
                start=activity.start,
                end=activity.end,
            ) == PlaceOpeningStatus.CLOSED:
                opening_hours_violations += 1

            if index == 0:
                continue
            previous = ordered[index - 1]
            previous_end = int(previous.end[:2]) * 60 + int(previous.end[3:])
            current_start = int(activity.start[:2]) * 60 + int(activity.start[3:])
            if current_start < previous_end:
                continue
            previous_place = place_by_key.get(_place_key(previous))
            if (
                previous_place is not None
                and current_start - previous_end
                < walking_time_minutes(previous_place, place)
            ):
                walking_violations += 1

    pace_violations = sum(
        max(0, len(day.activities) - STOPS_PER_DAY[trip.pace]) for day in trip.days
    )
    return {
        "activities": len(activities),
        "place_grounding_violations": grounding_violations,
        "schedule_overlaps": overlap_violations,
        "walking_time_violations": walking_violations,
        "known_opening_hours_violations": opening_hours_violations,
        "pace_violations": pace_violations,
        "unknown_hours_activities": unknown_hours_activities,
        "correctly_flagged_unknown_hours": correctly_flagged_unknown_hours,
    }


def _aggregate(scenarios: list[dict[str, Any]], mode: str) -> dict[str, int]:
    keys = (
        "activities",
        "place_grounding_violations",
        "schedule_overlaps",
        "walking_time_violations",
        "known_opening_hours_violations",
        "pace_violations",
        "unknown_hours_activities",
        "correctly_flagged_unknown_hours",
    )
    return {
        key: sum(result[mode][key] for result in scenarios)
        for key in keys
    }


def evaluate_ablation(
    scenarios: list[Scenario] | None = None,
) -> dict[str, Any]:
    """Return deterministic scenario-level and aggregate A/B metrics."""
    scenario_results = []
    for scenario in scenarios or build_scenarios():
        raw_trip = scenario.trip.model_copy(deep=True)
        repaired_trip = _prepare_with_validator(scenario)
        raw_metrics = _measure(raw_trip, scenario.places)
        repaired_metrics = _measure(repaired_trip, scenario.places)
        scenario_results.append(
            {
                "scenario_id": scenario.scenario_id,
                "description": scenario.description,
                "without_validator": {
                    **raw_metrics,
                    "itinerary": raw_trip.model_dump(mode="json"),
                },
                "with_validator": {
                    **repaired_metrics,
                    "itinerary": repaired_trip.model_dump(mode="json"),
                },
            }
        )
    return {
        "experiment": "validator_ablation",
        "place_dataset_version": load_place_dataset().version,
        "mode_definitions": {
            "without_validator": (
                "Raw generated or constructed itinerary; no validation, repair, "
                "or availability-based changes."
            ),
            "with_validator": (
                "Run validate_day and at most one repair_day pass for every day. "
                "Opening-hours availability is then scored independently."
            ),
            "scoring_note": (
                "The same offline scoring checks are applied to both outputs; "
                "they do not modify the without-validator itinerary."
            ),
        },
        "scenarios": scenario_results,
        "aggregate": {
            "without_validator": _aggregate(scenario_results, "without_validator"),
            "with_validator": _aggregate(scenario_results, "with_validator"),
        },
    }


def _metric_cell(metrics: dict[str, int]) -> str:
    unknown_count = metrics["unknown_hours_activities"]
    flagged_count = metrics["correctly_flagged_unknown_hours"]
    flag_rate = (
        f"{flagged_count}/{unknown_count} ({flagged_count / unknown_count:.0%})"
        if unknown_count
        else "n/a"
    )
    return (
        f"Grounding {metrics['place_grounding_violations']}; "
        f"overlaps {metrics['schedule_overlaps']}; "
        f"walking {metrics['walking_time_violations']}; "
        f"hours {metrics['known_opening_hours_violations']}; "
        f"pace {metrics['pace_violations']}; "
        f"unknown-hours flags {flag_rate}"
    )


def format_markdown(report: dict[str, Any]) -> str:
    """Format aggregate and per-scenario A/B results as a Markdown comparison."""
    raw = report["aggregate"]["without_validator"]
    validated = report["aggregate"]["with_validator"]
    metric_labels = (
        ("place_grounding_violations", "Place-grounding violations"),
        ("schedule_overlaps", "Schedule overlaps"),
        ("walking_time_violations", "Walking-time violations"),
        ("known_opening_hours_violations", "Known opening-hours violations"),
        ("pace_violations", "Excess stops over pace limit"),
    )
    lines = [
        "# Validator Ablation Comparison",
        "",
        f"- Place dataset version: `{report['place_dataset_version']}`",
        f"- Scenarios: {len(report['scenarios'])}",
        "",
        "Lower violation counts are better. Unknown-hours flagging is shown as "
        "correctly flagged activities / unknown-hours activities.",
        "",
        "| Metric | Without validator | With validator | Change |",
        "|---|---:|---:|---:|",
    ]
    for key, label in metric_labels:
        before, after = raw[key], validated[key]
        lines.append(f"| {label} | {before} | {after} | {after - before:+d} |")

    raw_unknown = raw["unknown_hours_activities"]
    raw_flagged = raw["correctly_flagged_unknown_hours"]
    checked_unknown = validated["unknown_hours_activities"]
    checked_flagged = validated["correctly_flagged_unknown_hours"]
    raw_rate = f"{raw_flagged}/{raw_unknown}" if raw_unknown else "n/a"
    checked_rate = f"{checked_flagged}/{checked_unknown}" if checked_unknown else "n/a"
    lines.append(
        f"| Honest `hours not verified` flagging | {raw_rate} | {checked_rate} | - |"
    )
    lines += [
        "",
        "## Per-scenario comparison",
        "",
        "| Scenario | Without validator | With validator |",
        "|---|---|---|",
    ]
    for scenario in report["scenarios"]:
        lines.append(
            f"| {scenario['scenario_id']} | "
            f"{_metric_cell(scenario['without_validator'])} | "
            f"{_metric_cell(scenario['with_validator'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    report = evaluate_ablation()
    markdown = format_markdown(report)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_OUTPUT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    MARKDOWN_OUTPUT.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"\nSaved raw results to {JSON_OUTPUT.relative_to(ROOT)}")
    print(f"Saved comparison table to {MARKDOWN_OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
