# Week 12 dev-set audit: Base Qwen vs. Fine-Tune v1

Run on 17 December 2026 on the 21 `dev` golden cases. The 7 `held_out` cases were not run.

## In short

- Base Qwen passes 12 of 21 cases, Fine-Tune v1 passes 13 of 21. v1 cites sources better but is worse at edits.
- Most failures come from three places: questions about one place's opening hours, requests sent to the wrong flow
  (for example a new trip treated as an edit), and edits that change the wrong stop.
- Using the app by hand showed 10 bugs, listed [below](#bugs-found-by-using-the-app).

## What each person needs to do

"Bug 3" is row 3 of the [bug table](#bugs-found-by-using-the-app). "GD04" is a case in `tests/golden_dataset.json`.
"Planned" means it is already in the Week 12 tasks. "New" means this audit found it.

| Person | To do | Status |
|---|---|---|
| **Nati** | Answer questions about one place's opening hours from the stored hours (bug 2, GD04, GD24, GD25) | Planned |
| **Nati** | Use only indoor places when the user asks for that (GD22) | Planned |
| **Nati** | Leave out places the user wants to skip (bug 5) | New |
| **Nati** | Match "churches" to the tag `religion` (bug 7) | New |
| **Nati** | Keep the overview to the planned stops and known facts (bug 8) | New |
| **Nati** | Tell Alexandra whether opening-hours questions stay `new_trip`, before v2 is trained | New |
| **Amalia** | Remove the false `OPENING_HOURS_UNSUPPORTED` warning on trips without a date (bug 9) | Planned |
| **Alexandra** | Set `max_retries=0`, so the app fails faster when LM Studio is off (bug 10) | Planned |
| **Alexandra** | Drop the interest `"null"` when the model returns it (bug 6, `request_extractor.py`) | New |
| **Alexandra** | Train v2 with `sft_part3.jsonl` included, then run `eval_golden.py` on v2 and compare with 13/21 | Planned, the golden run is new |
| **Denisa** | Replace a stop with the kind of place the user asked for, or say that none was found (bugs 3 and 4, `edit_handler.py`) | New |
| **Denisa** | Show the red banner as soon as a message fails because LM Studio is off (bug 10) | New |
| **Denisa** | Before the demo, try the sidebar example with the demo model: it fails on Base Qwen (bug 1) | New |

To check a fix, type the input from the bug table in the app, or run the dev cases again (LM Studio must be running):

```bash
python scripts/eval_golden.py --model gate5-qwen2.5-3b-v1 --mcp
```

## Setup

| Component | Value |
|---|---|
| Models | `qwen2.5-3b-instruct`, `gate5-qwen2.5-3b-v1` (both Q4_K_M) |
| Backend | LM Studio, full GPU offload (Intel Arc), `n_ctx=4096`, temperature 0 |
| Tools | FastMCP stdio server, as in the app |
| RAG index | Default `heading_aware` chunks (before the Week 12 upgrade) |
| Intent classifier | SLM classifier from the `slm-for-intent` branch |

```bash
python scripts/eval_golden.py --model qwen2.5-3b-instruct --mcp
python scripts/eval_golden.py --model gate5-qwen2.5-3b-v1 --mcp
python scripts/eval_intent_classification.py --model <model>
```

Reports with every answer: [`results/golden/dev/`](../../results/golden/dev/).

## Results

| Metric | Base Qwen | Fine-Tune v1 |
|---|---:|---:|
| Golden cases passed | 12/21 | 13/21 |
| place_grounding failures | 1 | 1 |
| schedule_validity failures | 1 | 0 |
| opening_hours failures | 4 | 3 |
| modification_correctness failures | 0 | 2 |
| information_reliability failures | 3 | 2 |
| rag_grounding failures | 3 | 1 |
| Intent accuracy (21 dev + 8 extra cases) | 24/29 | 26/29 |
| Average latency per case | 8.1s | 8.3s |

One case is within noise: GD14 passed in one v1 run and failed in another, even at temperature 0.

### The checks were too weak

With the Week 11 checks the same answers scored 16/21 (base) and 20/21 (v1). Reading the answers showed wrong
ones among the passes, so `golden_checks.py` now also enforces these `validation_criteria` of the dataset:

- The answer says that a place is closed at the requested time (GD04, GD24, GD25).
- An impossible request is called unrealistic (GD03), and a complete schedule question is not answered with a question.
- "Indoor places only" means every stop is a verified indoor place (GD22).
- An edit changes the stop the user named, keeps "the morning" and adds the requested kind of place (GD06, GD27, GD28).

The saved answers were scored again, the models were not run again. The golden dataset itself did not change.

## Failed dev cases

| Case | Base | v1 | What happened |
|---|---|---|---|
| GD03 | fail | fail | Routed to `edit_trip`: "There is no itinerary to change yet" |
| GD04 | fail | fail | Base recommends going on Monday. v1 plans a day without Galleria Borghese |
| GD06 | pass | fail | v1 replaces the Vatican Museums in the morning, Trastevere stays |
| GD11, GD15, GD16 | fail | pass | Base cites "Passage 4" or nothing instead of the source |
| GD17 | pass | fail | v1 explains how to get to Ciampino, not from Fiumicino, and cites no source |
| GD21 | fail | pass | Base routes a hotel and flight booking to `edit_trip` |
| GD22 | fail | fail | Base asks for the number of days. v1 plans Palatine Hill and other places that are not indoor |
| GD24 | fail | fail | Base says "open daily from 9am to 7pm" (stored hours: Saturday 09:00-13:15). v1 finds no notes |
| GD25 | fail | fail | Routed to `edit_trip`: "There is no itinerary to change yet" |
| GD27 | pass | fail | v1 replaces Piazza Navona, Galleria Borghese stays |

Passing cases can still have problems the checks do not see. In GD14 both models tell visitors to take off their shoes
in churches, which is invented. This needs the manual rubric in Week 13.

## Bugs found by using the app

Streamlit was driven in a real browser (Edge) with both models, and the CLI was run with `--mcp`.

| # | Input | Actual behaviour | Suggested owner |
|---|---|---|---|
| 1 | "2 relaxed days in Rome from 12 January, I love history" (like the README example) | Base answers as a travel guide, no trip is planned. "2 days in Rome, I love history", the example in our own sidebar, fails too. v1 is correct | Nati, Alexandra (v2) |
| 2 | "Can I visit Galleria Borghese on Monday?" | v1: "Yes. The Galleria Borghese is open on Mondays". The stored hours are Tu-Su | Nati |
| 3 | "Replace Palatine Hill with an indoor museum" | Base adds Porta Magica (outdoor, historic) and reports success. The model returned `category: null, indoor: false` | Denisa, Alexandra (v2) |
| 4 | "Swap Castle of the Holy Angel for a church" | v1 adds Porta Magica and reports success | Denisa, Alexandra (v2) |
| 5 | "Plan a 2-day trip to Rome, skip the Colosseum, I love history" with Smart ranking on | The Colosseum is still planned: the model ranks it first and does not exclude it | Nati |
| 6 | "Plan me a trip", "Rome", "2" | Base extracts the interest `"null"` from "2", so the plan has only small cultural stops. The overview also says "3-day itinerary" for 2 days | Alexandra, Nati (overview) |
| 7 | Interest "churches" (GD23) | "No verified places matched churches", because the tag is `religion` | Nati |
| 8 | Any planned trip | The overview can invent facts: lunch at "Café Greco", "free on the first Sunday", Castle of the Holy Angel "on the Aventine Hill". It can also skip planned stops | Nati |
| 9 | Trip without a date | `OPENING_HOURS_UNSUPPORTED` for the Colosseum and Palatine Hill | Amalia (already planned) |
| 10 | Message sent while LM Studio is off | "I couldn't classify your request (Connection error.)" after about 20s. The red banner shows only after the next page refresh | Denisa, Alexandra (`max_retries=0`) |

Worked as expected: pin and unpin, refusing to remove a pinned stop, pace limits, unknown places, 5-day trips, Paris,
bookings, start over, Reset, the LM Studio banner on page load, and switching models with `GATE5_SLM_MODEL`.

For 3 and 4, the modifier could read "museum", "church" and "indoor" from the user's message when the model leaves
them out, as `find_named_place()` already does for place names. For 5, places named after "skip" or "avoid" can be
removed without the model.

## SFT part 3

[`data/sft/sft_part3.jsonl`](../../data/sft/sft_part3.jsonl) has 45 examples based on these failures:

| Task | Examples | Failure it targets |
|---|---:|---|
| intent_classification | 25 | Short trip requests, opening hours of one place, how to buy vs. buy for me, follow-ups, start over |
| tool_selection | 7 | `get_place_details` for a named venue without candidate places (TS05, TS06), missed notes, `null` cases |
| edit_extraction | 6 | Wrong target stop, lost "indoor museum", "a church" taken as a place name |
| extraction | 5 | Interests invented from short follow-ups, "indoor" taken as an interest |
| rag_qa | 2 | Citing the source instead of "Passage N", saying which part the notes do not answer |

Opening-hours questions about one place are labelled `new_trip`, as in `eval_intent_classification.py`. If the agent
gets another route for them, these 3 labels have to change before training v2.

`python scripts/check_training_overlap.py` finds no prompt of the three parts in an evaluation set. It lists one
paraphrase from part 1 ("How does public transport work in Prague?", 81% similar to TS10), which v1 was already trained on.
