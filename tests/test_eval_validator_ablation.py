from scripts.eval_validator_ablation import _aggregate, format_markdown


METRIC_KEYS = (
    "activities",
    "place_grounding_violations",
    "schedule_overlaps",
    "walking_time_violations",
    "known_opening_hours_violations",
    "pace_violations",
    "unknown_hours_activities",
    "correctly_flagged_unknown_hours",
)


def metrics(**overrides):
    values = {key: 0 for key in METRIC_KEYS}
    values.update(overrides)
    return values


def test_aggregate_sums_each_metric_for_the_requested_mode():
    scenarios = [
        {
            "without_validator": metrics(
                activities=3,
                place_grounding_violations=1,
                unknown_hours_activities=2,
                correctly_flagged_unknown_hours=1,
            ),
            "with_validator": metrics(activities=2, correctly_flagged_unknown_hours=1),
        },
        {
            "without_validator": metrics(
                activities=4,
                schedule_overlaps=2,
                walking_time_violations=1,
                known_opening_hours_violations=1,
                pace_violations=1,
                unknown_hours_activities=1,
                correctly_flagged_unknown_hours=1,
            ),
            "with_validator": metrics(
                activities=3,
                unknown_hours_activities=1,
                correctly_flagged_unknown_hours=1,
            ),
        },
    ]

    assert _aggregate(scenarios, "without_validator") == metrics(
        activities=7,
        place_grounding_violations=1,
        schedule_overlaps=2,
        walking_time_violations=1,
        known_opening_hours_violations=1,
        pace_violations=1,
        unknown_hours_activities=3,
        correctly_flagged_unknown_hours=2,
    )
    assert _aggregate(scenarios, "with_validator") == metrics(
        activities=5,
        unknown_hours_activities=1,
        correctly_flagged_unknown_hours=2,
    )


def test_aggregate_of_no_scenarios_is_zeroed():
    assert _aggregate([], "without_validator") == metrics()


def test_format_markdown_renders_changes_unknown_hours_and_scenario_rows():
    report = {
        "place_dataset_version": "test-version",
        "aggregate": {
            "without_validator": metrics(
                place_grounding_violations=1,
                schedule_overlaps=2,
                walking_time_violations=1,
                known_opening_hours_violations=1,
                pace_violations=1,
                unknown_hours_activities=2,
                correctly_flagged_unknown_hours=1,
            ),
            "with_validator": metrics(
                place_grounding_violations=0,
                unknown_hours_activities=2,
                correctly_flagged_unknown_hours=2,
            ),
        },
        "scenarios": [
            {
                "scenario_id": "GD05",
                "without_validator": metrics(
                    unknown_hours_activities=1,
                    correctly_flagged_unknown_hours=0,
                ),
                "with_validator": metrics(
                    unknown_hours_activities=1,
                    correctly_flagged_unknown_hours=1,
                ),
            }
        ],
    }

    markdown = format_markdown(report)

    assert "- Place dataset version: `test-version`" in markdown
    assert "| Place-grounding violations | 1 | 0 | -1 |" in markdown
    assert "| Schedule overlaps | 2 | 0 | -2 |" in markdown
    assert "| Honest `hours not verified` flagging | 1/2 | 2/2 | - |" in markdown
    assert "| GD05 |" in markdown
    assert "unknown-hours flags 0/1 (0%)" in markdown
    assert "unknown-hours flags 1/1 (100%)" in markdown


def test_format_markdown_shows_n_a_when_there_are_no_unknown_hours():
    report = {
        "place_dataset_version": "test-version",
        "aggregate": {
            "without_validator": metrics(),
            "with_validator": metrics(),
        },
        "scenarios": [
            {
                "scenario_id": "GD04",
                "without_validator": metrics(),
                "with_validator": metrics(),
            }
        ],
    }

    markdown = format_markdown(report)

    assert "| Honest `hours not verified` flagging | n/a | n/a | - |" in markdown
    assert "unknown-hours flags n/a" in markdown
