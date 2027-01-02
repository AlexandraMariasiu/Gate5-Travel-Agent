# E2: Itinerary Validation Ablation

**Reproducible command:** `python scripts/eval_validator_ablation.py`  
**Raw scenario data:** [validator_ablation.json](../../results/validation/validator_ablation.json)  
**A/B comparison table:** [validator_ablation.md](../../results/validation/validator_ablation.md)  
**Place data:** Rome dataset version `2026-11-15`

## Method

The experiment compares two deterministic modes over eight cases. `Without validator` uses a raw itinerary: GD01 and GD05 are generated directly by `generate_itinerary()`, while the closed-venue, schedule-edge, and grounding cases are fixed inputs. This mode does not validate or repair the itinerary. `With validator` runs `repair_day()` for each day, which calls `validate_day()` and performs at most one repair pass. The opening-hours status of each resulting activity is then checked with `check_place_opening_hours()`.

The same offline scoring checks are applied to both outputs; they do not change the raw arm. Place grounding and overlaps count offending activities/pairs; walking violations count adjacent chronological pairs with insufficient walking time; opening-hours violations count activities known to be closed; pace violations count stops above the day's limit. Unknown-hours honesty is reported as correctly flagged activities divided by activities whose place record has unknown hours.

The set includes Golden planning case GD01, Golden schedule cases GD04/GD05/GD25, plus fixed edge cases for walking time, overlaps, pace, and grounding. The A/B result is **not** an evaluation of SLM output.

## Aggregate results

| Metric | Without validator | With validator | Change |
|---|---:|---:|---:|
| Place-grounding violations | 1 | 0 | -1 |
| Schedule overlaps | 1 | 0 | -1 |
| Walking-time violations | 3 | 0 | -3 |
| Known opening-hours violations | 3 | 0 | -3 |
| Excess stops over pace limit | 1 | 0 | -1 |
| Honest `hours not verified` flagging | 5/5 | 5/5 | unchanged |

The per-scenario breakdown and complete before/after trip JSON are in the [comparison table](../../results/validation/validator_ablation.md) and [raw output](../../results/validation/validator_ablation.json).

## Before/after examples

1. **GD04 — closed venue:** The raw Monday plan schedules Galleria Borghese, `10:00–12:00`, despite its stored Tuesday–Sunday hours. The validator replaces it with Galleria Spada at `09:00–10:00`, which is open Monday; the known-hours violation falls from 1 to 0.
2. **GD25 — midday closure:** The raw plan puts the Catacomb of Priscilla visit in its `13:00–14:00` closure. The validator reflows it to `09:30–10:30`, and the opening-hours violation falls from 1 to 0. The repair picks the earliest available slot, rather than preserving the requested afternoon timing.
3. **Walking-time edge case:** Two distant catacombs are scheduled five minutes apart in the raw plan. The repaired plan places them at `09:30–10:30` and `13:16–14:16`; the walking-time violation falls from 1 to 0. The raw schedule also starts before the first venue's known opening time.

The separate GD05 case keeps Cappella di Sant'Elena and its `hours not verified` note in both modes (1/1 correctly flagged).

## Limitations

- This is a small, curated Rome-only sample, not a representative distribution of user requests. GD01 uses the deterministic planner, not an SLM-generated itinerary; invalid edge schedules are intentionally constructed.
- Results depend on the frozen place data and its OSM-derived opening hours. The validator and opening-hours scoring share the project's opening-hours parser, so this experiment cannot independently establish that the source hours or parser are correct.
- Walking time uses the project's distance-based estimate, not a routed pedestrian network. Real traffic, access restrictions, ticketing, and reservation requirements are not modeled.
- `repair_day()` may drop or replace stops and can move a visit earlier than the original requested time, as GD25 demonstrates. Passing these measured checks does not guarantee that the itinerary is useful or preserves every user preference.
- Unknown-hour honesty measures presence of the exact `hours not verified` note for unknown-hour records; it does not assess other factual claims.
