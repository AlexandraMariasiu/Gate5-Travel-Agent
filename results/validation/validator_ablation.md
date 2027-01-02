# Validator Ablation Comparison

- Place dataset version: `2026-11-15`
- Scenarios: 8

Lower violation counts are better. Unknown-hours flagging is shown as correctly flagged activities / unknown-hours activities.

| Metric | Without validator | With validator | Change |
|---|---:|---:|---:|
| Place-grounding violations | 1 | 0 | -1 |
| Schedule overlaps | 1 | 0 | -1 |
| Walking-time violations | 3 | 0 | -3 |
| Known opening-hours violations | 3 | 0 | -3 |
| Excess stops over pace limit | 1 | 0 | -1 |
| Honest `hours not verified` flagging | 5/5 | 5/5 | - |

## Per-scenario comparison

| Scenario | Without validator | With validator |
|---|---|---|
| GD01 | Grounding 0; overlaps 0; walking 0; hours 0; pace 0; unknown-hours flags 4/4 (100%) | Grounding 0; overlaps 0; walking 0; hours 0; pace 0; unknown-hours flags 4/4 (100%) |
| GD04 | Grounding 0; overlaps 0; walking 0; hours 1; pace 0; unknown-hours flags n/a | Grounding 0; overlaps 0; walking 0; hours 0; pace 0; unknown-hours flags n/a |
| GD05 | Grounding 0; overlaps 0; walking 0; hours 0; pace 0; unknown-hours flags 1/1 (100%) | Grounding 0; overlaps 0; walking 0; hours 0; pace 0; unknown-hours flags 1/1 (100%) |
| GD25 | Grounding 0; overlaps 0; walking 0; hours 1; pace 0; unknown-hours flags n/a | Grounding 0; overlaps 0; walking 0; hours 0; pace 0; unknown-hours flags n/a |
| EDGE_WALKING | Grounding 0; overlaps 0; walking 1; hours 1; pace 0; unknown-hours flags n/a | Grounding 0; overlaps 0; walking 0; hours 0; pace 0; unknown-hours flags n/a |
| EDGE_OVERLAP | Grounding 0; overlaps 1; walking 0; hours 0; pace 0; unknown-hours flags n/a | Grounding 0; overlaps 0; walking 0; hours 0; pace 0; unknown-hours flags n/a |
| EDGE_PACE | Grounding 0; overlaps 0; walking 2; hours 0; pace 1; unknown-hours flags n/a | Grounding 0; overlaps 0; walking 0; hours 0; pace 0; unknown-hours flags n/a |
| EDGE_GROUNDING | Grounding 1; overlaps 0; walking 0; hours 0; pace 0; unknown-hours flags n/a | Grounding 0; overlaps 0; walking 0; hours 0; pace 0; unknown-hours flags n/a |
