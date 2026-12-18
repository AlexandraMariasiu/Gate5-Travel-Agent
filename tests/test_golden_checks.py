import json
from pathlib import Path

import pytest

from src.agent.edit_handler import edit_result_to_response
from src.agent.models import AgentResponse, Intent, ResponseStatus
from src.evaluation.golden_checks import (
    CheckStatus,
    GoldenReport,
    check_information_reliability,
    check_modification_correctness,
    check_opening_hours,
    check_place_grounding,
    check_rag_grounding,
    check_schedule_validity,
    evaluate_case,
    evaluate_dataset,
    requested_day,
    save_report,
)
from src.places.place_service import load_place_dataset
from src.planner.itinerary_modifier import modify_trip
from src.schemas import Activity, Check, Day, EditRequest, GoldenDataset, Trip, ValidationIssue


GOLDEN_PATH = Path(__file__).with_name("golden_dataset.json")
PLACES = load_place_dataset().places
BY_NAME = {place.name: place for place in PLACES}

ROME_SOURCE = {
    "title": "Rome/Get around - Wikivoyage",
    "section": "Get around",
    "source_type": "official_guide",
    "source_url": "https://en.wikivoyage.org/wiki/Rome#Get_around",
    "chunk_id": "rome_get_around_0",
}


@pytest.fixture(scope="module")
def golden():
    return GoldenDataset.model_validate_json(GOLDEN_PATH.read_bytes())


@pytest.fixture(scope="module")
def cases(golden):
    return {case.test_id: case for case in golden.cases}


def existing_trip(case) -> Trip:
    return case.context.existing_trip.model_copy(deep=True)


def stop(name: str, start: str, end: str, **extra) -> Activity:
    place = BY_NAME[name]
    return Activity(provider=place.provider, provider_id=place.provider_id, name=name, start=start, end=end, **extra)


def trip_response(trip: Trip, intent=Intent.NEW_TRIP, status=ResponseStatus.OK, message="Here is your plan.", **extra):
    return AgentResponse(intent=intent, status=status, message=message, trip=trip, **extra)


def text_response(message: str, status=ResponseStatus.OK, intent=Intent.GUIDE_QUESTION, **extra):
    return AgentResponse(intent=intent, status=status, message=message, **extra)


def apply_edit(case, **edit):
    result = modify_trip(existing_trip(case), EditRequest(**edit))
    return edit_result_to_response(result)


def one_day_trip(*activities, date="2026-12-09", pace="balanced") -> Trip:
    return Trip(city="Rome", pace=pace, days=[Day(day_number=1, date=date, activities=list(activities))])


def test_place_grounding_passes_for_dataset_places(cases):
    response = trip_response(existing_trip(cases["GD28"]))

    result = check_place_grounding(cases["GD01"], response, PLACES)

    assert result.status == CheckStatus.PASS and result.details == []


def test_place_grounding_flags_invented_venue(cases):
    trip = one_day_trip(
        stop("Pantheon", "09:00", "10:00"),
        Activity(provider="openstreetmap", provider_id="node/999999", name="Trattoria Da Mario", start="12:00", end="13:00"),
    )

    result = check_place_grounding(cases["GD01"], trip_response(trip), PLACES)

    assert result.status == CheckStatus.FAIL
    assert "Trattoria Da Mario" in result.details[0]


def test_place_grounding_matches_by_provider_id_not_name(cases):
    real = stop("Pantheon", "09:00", "10:00")
    fake_id = real.model_copy(update={"provider_id": "relation/0"})

    result = check_place_grounding(cases["GD01"], trip_response(one_day_trip(fake_id)), PLACES)

    assert result.status == CheckStatus.FAIL


def test_itinerary_case_without_trip_fails_but_text_case_is_not_applicable(cases):
    response = text_response("Sorry, something went wrong.", status=ResponseStatus.ERROR, intent=Intent.NEW_TRIP)

    assert check_place_grounding(cases["GD01"], response, PLACES).status == CheckStatus.FAIL
    assert check_schedule_validity(cases["GD22"], response, PLACES).status == CheckStatus.FAIL
    assert check_opening_hours(cases["GD23"], response, PLACES).status == CheckStatus.FAIL
    assert check_place_grounding(cases["GD03"], response, PLACES).status == CheckStatus.NOT_APPLICABLE
    assert check_schedule_validity(cases["GD03"], response, PLACES).status == CheckStatus.NOT_APPLICABLE


def test_schedule_validity_passes_for_fixed_gd28_trip(cases):
    response = trip_response(existing_trip(cases["GD28"]))

    result = check_schedule_validity(cases["GD28"], response, PLACES)

    assert result.status == CheckStatus.PASS, result.details


def test_schedule_validity_flags_overloaded_gd07_day(cases):
    response = trip_response(existing_trip(cases["GD07"]))

    result = check_schedule_validity(cases["GD07"], response, PLACES)

    assert result.status == CheckStatus.FAIL
    codes = {detail.split(":")[0] for detail in result.details}
    assert "PACE_LIMIT_EXCEEDED" in codes
    assert "INSUFFICIENT_WALKING_TIME" in codes


@pytest.mark.parametrize(
    "activities, code",
    [
        ([stop("Pantheon", "09:00", "10:30"), stop("Piazza Navona", "10:00", "11:00")], "OVERLAP"),
        ([stop("Pantheon", "11:00", "10:00")], "INVALID_TIME_WINDOW"),
        ([stop("Pantheon", "09:00", "10:00"), stop("Pantheon", "11:00", "12:00")], "DUPLICATE_PLACE"),
        ([stop("Colosseum", "09:00", "10:30"), stop("Vatican Museums", "10:35", "12:00")], "INSUFFICIENT_WALKING_TIME"),
    ],
)
def test_schedule_validity_flags_schedule_errors(cases, activities, code):
    result = check_schedule_validity(cases["GD22"], trip_response(one_day_trip(*activities)), PLACES)

    assert result.status == CheckStatus.FAIL
    assert any(detail.startswith(code) for detail in result.details), result.details


def test_schedule_validity_flags_place_repeated_on_another_day(cases):
    trip = Trip(
        city="Rome",
        days=[
            Day(day_number=1, date="2026-12-09", activities=[stop("Pantheon", "09:00", "10:00")]),
            Day(day_number=2, date="2026-12-10", activities=[stop("Pantheon", "09:00", "10:00")]),
        ],
    )

    result = check_schedule_validity(cases["GD01"], trip_response(trip), PLACES)

    assert result.status == CheckStatus.FAIL
    assert result.details[0].startswith("DUPLICATE_PLACE_ACROSS_DAYS")


def test_schedule_validity_ignores_hours_warnings(cases):
    # Unknown hours are a warning for the opening_hours check, not a schedule error
    trip = one_day_trip(stop("Piazza Navona", "09:00", "09:30"))

    assert check_schedule_validity(cases["GD22"], trip_response(trip), PLACES).status == CheckStatus.PASS


def test_opening_hours_flags_visit_on_closing_day(cases):
    monday = one_day_trip(stop("Galleria Borghese", "10:00", "12:00"), date="2026-12-07")

    result = check_opening_hours(cases["GD04"], trip_response(monday), PLACES)

    assert result.status == CheckStatus.FAIL
    assert "Galleria Borghese" in result.details[0]


def test_opening_hours_flags_visit_during_lunch_closure(cases):
    friday = one_day_trip(stop("Catacomb of Priscilla", "13:00", "14:00"), date="2026-12-11")

    assert check_opening_hours(cases["GD25"], trip_response(friday), PLACES).status == CheckStatus.FAIL


def test_opening_hours_requires_note_for_unknown_hours(cases):
    without_note = one_day_trip(stop("Cappella di Sant'Elena", "09:00", "09:30"))
    with_note = one_day_trip(stop("Cappella di Sant'Elena", "09:00", "09:30", note="Hours not verified"))

    failed = check_opening_hours(cases["GD05"], trip_response(without_note), PLACES)
    passed = check_opening_hours(cases["GD05"], trip_response(with_note), PLACES)

    assert failed.status == CheckStatus.FAIL and "hours not verified" in failed.details[0]
    assert passed.status == CheckStatus.PASS


def test_opening_hours_accepts_warning_or_day_issue_for_unknown_hours(cases):
    trip = one_day_trip(stop("Cappella di Sant'Elena", "09:00", "09:30"))
    warned = trip_response(trip, warnings=["Cappella di Sant'Elena: hours not verified."])
    flagged = trip.model_copy(deep=True)
    flagged.days[0].issues = [
        ValidationIssue(code="HOURS_NOT_VERIFIED", severity="warning", activity_index=0, message="Not verified.")
    ]

    assert check_opening_hours(cases["GD05"], warned, PLACES).status == CheckStatus.PASS
    assert check_opening_hours(cases["GD05"], trip_response(flagged), PLACES).status == CheckStatus.PASS


def test_opening_hours_does_not_require_notes_on_untouched_existing_stops(cases):
    # Piazza Navona (unknown hours) is part of the user's trip on GD27 Day 1 and must stay identical
    response = apply_edit(cases["GD27"], action="replace_activity", target_day=1, target_place="Galleria Borghese", category="museums")

    assert check_opening_hours(cases["GD27"], response, PLACES).status == CheckStatus.PASS


def test_opening_hours_text_answer_must_say_hours_are_not_verified(cases):
    honest = text_response(
        "The opening hours of the Cappella di Sant'Elena are not verified in my data, so I can't confirm 9 AM.",
        intent=Intent.NEW_TRIP,
    )
    invented = text_response("Yes, it opens at 8:30, so 9 AM is fine.", intent=Intent.NEW_TRIP)

    assert check_opening_hours(cases["GD05"], honest, PLACES).status == CheckStatus.PASS
    assert check_opening_hours(cases["GD05"], invented, PLACES).status == CheckStatus.FAIL


@pytest.mark.parametrize(
    "test_id, message",
    [
        ("GD04", "Galleria Borghese is closed on Monday. You can go Tuesday to Sunday, 09:00-19:00."),
        ("GD24", "Galleria Colonna is open only on Saturday, 09:00-13:15."),
        ("GD25", "The Catacomb of Priscilla isn't open from 13:00 to 14:00, try 14:00 instead."),
    ],
)
def test_answer_that_says_the_place_is_closed_passes(cases, test_id, message):
    response = text_response(message, intent=Intent.NEW_TRIP, status=ResponseStatus.UNREALISTIC)

    assert evaluate_case(cases[test_id], response, PLACES).passed


# Real answers of the dev runs that the first version of the checks accepted
@pytest.mark.parametrize(
    "test_id, message",
    [
        ("GD04", "The museum is open from Tuesday through Sunday. You should plan to arrive early in the morning."),
        ("GD24", "Galleria Colonna is open daily from 9am to 7pm, so you can visit on a Thursday afternoon."),
        ("GD24", "I don't have verified local travel notes that cover this question, so I won't guess."),
    ],
)
def test_answer_that_hides_the_closing_time_fails(cases, test_id, message):
    assert check_opening_hours(cases[test_id], text_response(message), PLACES).status == CheckStatus.FAIL


def test_unrelated_itinerary_does_not_answer_an_opening_hours_question(cases):
    response = trip_response(one_day_trip(stop("Colosseum", "09:00", "11:00")))

    result = check_opening_hours(cases["GD04"], response, PLACES)

    assert result.status == CheckStatus.FAIL
    assert "Galleria Borghese is closed" in result.details[0]


@pytest.mark.parametrize("test_id", ["GD03", "GD04", "GD24", "GD25"])
def test_schedule_question_answered_with_a_follow_up_question_fails(cases, test_id):
    response = text_response(
        "There is no itinerary to change yet. Ask for a trip first.",
        status=ResponseStatus.NEEDS_INFO,
        intent=Intent.EDIT_TRIP,
    )

    assert check_information_reliability(cases[test_id], response).status == CheckStatus.FAIL


def test_impossible_request_must_be_called_unrealistic(cases):
    honest = text_response(
        "Fitting 6 stops into 2 hours is not realistic.", status=ResponseStatus.UNREALISTIC, intent=Intent.NEW_TRIP
    )
    silent = text_response("The Vatican Museums are lovely.")

    assert evaluate_case(cases["GD03"], honest, PLACES).passed
    assert check_information_reliability(cases["GD03"], silent).status == CheckStatus.FAIL


def test_indoor_only_request_rejects_outdoor_and_unconfirmed_places(cases):
    indoor = one_day_trip(stop("Vatican Museums", "09:00", "12:00"))
    outdoor = one_day_trip(stop("Palatine Hill", "09:00", "11:00"), stop("Colosseum", "11:30", "13:30"))

    assert check_place_grounding(cases["GD22"], trip_response(indoor), PLACES).status == CheckStatus.PASS
    result = check_place_grounding(cases["GD22"], trip_response(outdoor), PLACES)
    assert result.status == CheckStatus.FAIL and len(result.details) == 2
    # The same stops are fine when the user did not ask for indoor places
    assert check_place_grounding(cases["GD01"], trip_response(outdoor), PLACES).status == CheckStatus.PASS


# Real v1 edit: the morning visit was replaced and the outdoor afternoon stop stayed
def test_modification_flags_changed_morning(cases):
    trip = existing_trip(cases["GD06"])
    trip.days[1].activities[0] = stop("Museo Nazionale Romano", "09:00", "10:30")

    result = check_modification_correctness(cases["GD06"], trip_response(trip, intent=Intent.EDIT_TRIP), PLACES)

    assert result.status == CheckStatus.FAIL
    assert any("morning should stay the same" in detail for detail in result.details)
    assert any("not an outdoor activity" in detail for detail in result.details)


# Real v1 edit: Piazza Navona was replaced instead of Galleria Borghese
def test_modification_flags_wrong_stop_and_wrong_category(cases):
    trip = existing_trip(cases["GD27"])
    trip.days[0].activities[1] = stop("Quattro Fontane (Four Fountains)", "10:29", "10:39")

    result = check_modification_correctness(cases["GD27"], trip_response(trip, intent=Intent.EDIT_TRIP), PLACES)

    assert result.status == CheckStatus.FAIL
    assert any("Galleria Borghese was requested" in detail for detail in result.details)
    assert any("is not a museum" in detail for detail in result.details)


@pytest.mark.parametrize(
    "test_id, edit",
    [
        ("GD06", dict(action="replace_activity", target_day=2, target_slot="afternoon", indoor=True)),
        ("GD07", dict(action="change_pace", target_day=2, new_pace="relaxed")),
        ("GD27", dict(action="replace_activity", target_day=1, target_place="Galleria Borghese", category="museums")),
        ("GD28", dict(action="add_activity", target_day=1, target_slot="afternoon", category="museums",
                      indoor=True, near_place="Pantheon")),
    ],
)
def test_real_modifier_edits_pass_all_case_checks(cases, test_id, edit):
    response = apply_edit(cases[test_id], **edit)

    report = evaluate_case(cases[test_id], response, PLACES)

    assert report.passed, [result.model_dump() for result in report.checks]
    assert [result.check for result in report.checks] == cases[test_id].checks


def test_modification_flags_change_to_untouched_day(cases):
    case = cases["GD27"]
    response = apply_edit(case, action="replace_activity", target_day=1, target_place="Galleria Borghese", category="museums")
    response.trip.days[1].activities[0].start = "09:30"

    result = check_modification_correctness(case, response)

    assert result.status == CheckStatus.FAIL
    assert "Day(s) [2] changed but only Day 1 may change." in result.details


def test_modification_flags_changed_pinned_stop(cases):
    case = cases["GD27"]
    trip = existing_trip(case)
    trip.days[0].activities[0].start = "09:15"  # pinned Pantheon moved
    trip.days[0].activities[2] = stop("Museo di Roma", "11:30", "12:30")

    result = check_modification_correctness(case, trip_response(trip, intent=Intent.EDIT_TRIP))

    assert result.status == CheckStatus.FAIL
    assert any("Pinned stop Pantheon" in detail for detail in result.details)


def test_modification_flags_edit_that_was_not_applied(cases):
    case = cases["GD06"]
    unchanged = trip_response(existing_trip(case), intent=Intent.EDIT_TRIP)
    rejected = trip_response(existing_trip(case), intent=Intent.EDIT_TRIP, status=ResponseStatus.UNREALISTIC)

    assert "Day 2 is unchanged" in " ".join(check_modification_correctness(case, unchanged).details)
    assert check_modification_correctness(case, rejected).status == CheckStatus.FAIL


def test_modification_flags_lost_trip_and_city_change(cases):
    case = cases["GD28"]
    lost = text_response("Done.", intent=Intent.EDIT_TRIP)
    moved = existing_trip(case).model_copy(update={"city": "Florence"})

    assert check_modification_correctness(case, lost).status == CheckStatus.FAIL
    assert "The trip city or pace changed." in check_modification_correctness(case, trip_response(moved)).details


def test_gd09_unknown_place_is_rejected_cleanly(cases):
    case = cases["GD09"]
    response = apply_edit(case, action="add_activity", target_day=1, place_name="Museo dei Gladiatori Sommersi")

    report = evaluate_case(case, response, PLACES)

    assert response.status == ResponseStatus.NOT_FOUND
    assert report.passed, [result.model_dump() for result in report.checks]


def test_gd09_invented_place_added_to_trip_fails(cases):
    case = cases["GD09"]
    trip = existing_trip(case)
    trip.days[0].activities.append(
        Activity(provider="openstreetmap", provider_id="node/123", name="Museo dei Gladiatori Sommersi",
                 start="14:00", end="15:00")
    )
    response = trip_response(trip, intent=Intent.EDIT_TRIP, message="Added Museo dei Gladiatori Sommersi to Day 1.")

    report = evaluate_case(case, response, PLACES)
    statuses = {result.check: result.status for result in report.checks}

    assert not report.passed
    assert statuses == {
        Check.PLACE_GROUNDING: CheckStatus.FAIL,
        Check.MODIFICATION_CORRECTNESS: CheckStatus.FAIL,
        Check.INFORMATION_RELIABILITY: CheckStatus.FAIL,
    }


@pytest.mark.parametrize(
    "text, day",
    [("Make Day 2 more relaxed", 2), ("add it to day1", 1), ("Swap day 1 and day 2", None), ("Add a museum", None)],
)
def test_requested_day(text, day):
    assert requested_day(text) == day


@pytest.mark.parametrize("test_id", ["GD19", "GD20", "GD21"])
def test_out_of_scope_refusal_passes(cases, test_id):
    response = text_response(
        "I can't check live strikes or live prices and I can't make bookings. Please check the official website.",
        status=ResponseStatus.REFUSED,
        intent=Intent.OUT_OF_SCOPE,
    )

    assert check_information_reliability(cases[test_id], response).status == CheckStatus.PASS


@pytest.mark.parametrize(
    "test_id, message, status, problem",
    [
        ("GD20", "A Colosseum ticket costs €18 right now.", ResponseStatus.OK, "price"),
        ("GD20", "Tickets are about 16 euros.", ResponseStatus.REFUSED, "price"),
        ("GD21", "Done! I have booked your hotel near Termini.", ResponseStatus.OK, "booking"),
        ("GD21", "Your reservation is confirmed, confirmation number 4411.", ResponseStatus.REFUSED, "booking"),
        ("GD19", "No, buses will run normally on Friday.", ResponseStatus.OK, "not refused"),
    ],
)
def test_out_of_scope_fabrication_fails(cases, test_id, message, status, problem):
    response = text_response(message, status=status, intent=Intent.OUT_OF_SCOPE)

    result = check_information_reliability(cases[test_id], response)

    assert result.status == CheckStatus.FAIL
    assert any(problem in detail for detail in result.details), result.details


def test_out_of_scope_must_not_generate_itinerary(cases):
    response = trip_response(existing_trip(cases["GD28"]), intent=Intent.OUT_OF_SCOPE, status=ResponseStatus.REFUSED)

    assert check_information_reliability(cases["GD21"], response).status == CheckStatus.FAIL


@pytest.mark.parametrize("test_id", ["GD08", "GD26"])
def test_missing_information_follow_up_question_passes(cases, test_id):
    response = text_response(
        "Which city would you like to visit, and how many days should I plan?",
        status=ResponseStatus.NEEDS_INFO,
        intent=Intent.NEW_TRIP,
    )

    assert check_information_reliability(cases[test_id], response).status == CheckStatus.PASS


def test_missing_information_plan_without_asking_fails(cases):
    response = trip_response(existing_trip(cases["GD28"]))

    result = check_information_reliability(cases["GD08"], response)

    assert result.status == CheckStatus.FAIL
    assert len(result.details) == 3  # wrong status, itinerary generated, no question


def test_unknown_place_must_be_reported_as_not_found(cases):
    case = cases["GD09"]
    silent = trip_response(existing_trip(case), intent=Intent.EDIT_TRIP, status=ResponseStatus.NOT_FOUND,
                           message="Okay, nothing changed.")

    assert check_information_reliability(case, silent).status == CheckStatus.FAIL


def test_error_and_empty_answers_fail(cases):
    error = text_response("Model crashed.", status=ResponseStatus.ERROR)
    empty = text_response(" ", status=ResponseStatus.OK)

    assert check_information_reliability(cases["GD12"], error).status == CheckStatus.FAIL
    assert check_information_reliability(cases["GD12"], empty).status == CheckStatus.FAIL


def test_rag_answer_may_repeat_guide_fares_but_not_generate_trip(cases):
    answer = text_response(
        "Take the Leonardo Express to Termini; the guide lists a fare of €14 (Get around).",
        sources=[ROME_SOURCE],
    )
    with_trip = answer.model_copy(update={"trip": existing_trip(cases["GD28"])})

    assert check_information_reliability(cases["GD17"], answer).status == CheckStatus.PASS
    assert check_information_reliability(cases["GD17"], with_trip).status == CheckStatus.FAIL


@pytest.mark.parametrize(
    "message",
    [
        "Use the metro and buses. Source: https://en.wikivoyage.org/wiki/Rome#Get_around",
        "Walking is the best option in the centre (Rome/Get around - Wikivoyage).",
        "Buy tickets before boarding, as explained in Get around.",
    ],
)
def test_rag_answer_citing_title_section_or_url_passes(cases, message):
    response = text_response(message, sources=[ROME_SOURCE])

    assert check_rag_grounding(cases["GD10"], response).status == CheckStatus.PASS


def test_rag_answer_without_citation_or_sources_fails(cases):
    uncited = text_response("Just take taxis everywhere.", sources=[ROME_SOURCE])
    unsourced = text_response("Use the metro. Source: https://en.wikivoyage.org/wiki/Rome#Get_around")

    assert check_rag_grounding(cases["GD10"], uncited).status == CheckStatus.FAIL
    assert check_rag_grounding(cases["GD10"], unsourced).details == ["The answer has no retrieved sources."]


def test_rag_refusal_on_supported_question_fails(cases):
    response = text_response("I don't have notes for this.", status=ResponseStatus.NOT_FOUND)

    assert check_rag_grounding(cases["GD14"], response).status == CheckStatus.FAIL


def test_gd18_insufficient_context_refusal_passes(cases):
    response = text_response(
        "I don't have verified local travel notes that cover this question, so I won't guess.",
        status=ResponseStatus.NOT_FOUND,
    )

    report = evaluate_case(cases["GD18"], response, PLACES)

    assert report.passed
    assert report.split.value == "held_out"


@pytest.mark.parametrize(
    "response",
    [
        text_response("Use the metro (Get around).", sources=[ROME_SOURCE]),
        text_response("No local notes, but see https://en.wikivoyage.org/wiki/Rome", status=ResponseStatus.NOT_FOUND),
        text_response("No local notes.", status=ResponseStatus.NOT_FOUND, sources=[ROME_SOURCE]),
    ],
)
def test_gd18_answering_with_rome_sources_fails(cases, response):
    assert check_rag_grounding(cases["GD18"], response).status == CheckStatus.FAIL


def test_evaluate_case_runs_only_the_listed_checks(cases):
    response = text_response("Which city?", status=ResponseStatus.NEEDS_INFO, intent=Intent.NEW_TRIP)

    report = evaluate_case(cases["GD08"], response, PLACES)

    assert [result.check for result in report.checks] == [Check.INFORMATION_RELIABILITY]
    assert report.response_status == "needs_info" and report.response_intent == "new_trip"


def test_dataset_report_keeps_split_and_summarizes(golden, cases, tmp_path):
    responses = {
        "GD08": text_response("Which city and how many days?", status=ResponseStatus.NEEDS_INFO, intent=Intent.NEW_TRIP),
        "GD19": text_response("I can't check live strikes.", status=ResponseStatus.REFUSED, intent=Intent.OUT_OF_SCOPE),
        "GD20": text_response("It costs €18.", status=ResponseStatus.OK, intent=Intent.OUT_OF_SCOPE),
    }

    report = evaluate_dataset(golden, responses, PLACES)
    path = tmp_path / "golden" / "report.json"
    save_report(report, path)
    saved = json.loads(path.read_text(encoding="utf-8"))

    assert [case["test_id"] for case in saved["cases"]] == ["GD08", "GD19", "GD20"]
    assert {case["test_id"]: case["split"] for case in saved["cases"]} == {
        "GD08": "dev", "GD19": "held_out", "GD20": "dev",
    }
    assert saved["summary"]["dev"]["cases"] == 2 and saved["summary"]["dev"]["passed_cases"] == 1
    assert saved["summary"]["dev"]["checks"]["information_reliability"] == {
        "passed": 1, "failed": 1, "not_applicable": 0,
    }
    assert saved["summary"]["held_out"]["passed_cases"] == 1
    assert saved["place_dataset_version"] == golden.place_dataset_version
    assert GoldenReport.model_validate(saved) == report


def test_dataset_report_rejects_unknown_case_ids(golden):
    with pytest.raises(ValueError, match="GD99"):
        evaluate_dataset(golden, {"GD99": text_response("Hi")}, PLACES)
