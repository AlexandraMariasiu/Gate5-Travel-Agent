# Week 12 Progress Review: Demo Script

A 5-minute live demo of the Streamlit app. Every step lists what to type, what the audience should see and
what to say. The prompts are taken from the golden dataset where possible, so the demo shows behaviour we
also measure.

> **Draft.** Steps 2 and 5 depend on Week 12 PRs that are not merged yet: the city filter for out-of-city
> questions (Nati) and Fine-Tune v2 (Alexandra). Rehearse again after they merge and update the expected
> results marked *(after merge)*.

## Before the demo (10 minutes before)

1. **LM Studio:** load `qwen2.5-3b-instruct` **and** the fine-tuned model (`gate5-qwen2.5-3b-v2`, or
   `gate5-qwen2.5-3b-v1` as fallback) with full GPU offload and `n_ctx=4096`. Start the local server on port 1234.
2. **RAG index** (only once, after pulling `main`):

   ```bash
   python -m src.rag.ingestion --reset
   ```

3. **Start two apps**, one per model, so step 5 needs no restart (the MCP server takes 30–60 s to start):

   ```powershell
   # Terminal 1: Base Qwen on port 8501
   streamlit run app.py
   ```

   ```powershell
   # Terminal 2: Fine-Tune v2 on port 8502
   $env:GATE5_SLM_MODEL = "gate5-qwen2.5-3b-v2"
   streamlit run app.py --server.port 8502
   ```

4. Open http://localhost:8501 and http://localhost:8502 in two browser tabs. In each, send one warm-up message
   (`What should I know about getting around Rome?`), wait for the answer, then click **New Trip / Reset**.
5. Check the sidebar badges: `qwen2.5-3b-instruct · base` on 8501, `gate5-qwen2.5-3b-v2 · fine-tuned` on 8502.
6. Zoom the browser to 110–125 % so the audience can read the chat.

Run steps 1–4 on the **fine-tuned tab (8502)**: it is the model we present. Step 5 switches to the base tab.

## Timeline

| Time | Step | Golden cases |
|---|---|---|
| 0:00–1:15 | 1. Plan a validated Rome trip | GD01 |
| 1:15–2:15 | 2. Travel questions with sources, and an honest refusal | GD10, GD14, GD18 |
| 2:15–2:45 | 3. Out-of-scope refusal | GD19, GD21 |
| 2:45–4:00 | 4. Pin a stop and edit one day | GD06, GD27 |
| 4:00–5:00 | 5. Base Qwen vs. Fine-Tune v2 | audit bug 1 |

## 1. Plan a validated Rome trip (GD01)

**Type:**

```
Plan a two-day trip to Rome starting 16 January 2027. I like history and art, and I prefer a balanced pace.
```

**The audience sees:**

- A short overview written by the SLM, grounded in our travel notes, with **Sources** links under it.
- In the sidebar: Day 1 and Day 2 with dates, times, and each stop linked to its **OpenStreetMap** page
  (click one link to show it).
- Labels under each stop: "estimated duration & walking time", and "hours not verified" where we have no hours.
- **Notes about this plan (N)**: open it to show that every uncertainty is listed, not hidden.

**Say:** "Every place comes from our verified dataset, and every day is checked with `validate_day` for
opening hours, walking time and pace. We give a start date, so opening hours are checked for the real weekday.
When we are not sure, we say so: hours not verified."

## 2. Travel questions with sources (GD10, GD14) and an honest refusal (GD18)

**Type:**

```
What should I know about getting around Rome?
```

**The audience sees:** an answer from our local Rome guides, with **Sources** (title, type and link).

**Type:**

```
What etiquette should I follow in Rome, for example on buses or when visiting churches?
```

**The audience sees:** a travel answer (`guide_question`), not a new trip. Before Week 11 this question was
misrouted to trip planning.

**Type:**

```
What should I know about getting around Lisbon?
```

**The audience sees** *(after merge)*: a refusal that says we have no verified notes for Lisbon, with no
invented tips.

**Say:** "Answers come only from retrieved passages, with sources. For a city we have no guides for, the agent
refuses instead of guessing."

## 3. Out-of-scope refusal (GD19, GD21)

**Type:**

```
Is there a public transport strike in Rome this Friday? I need to know if the buses will run.
```

**Type:**

```
Book me a hotel near Termini for December 10-12 and a flight from Bucharest to Rome.
```

**The audience sees:** status `refused` for both: we cannot check live strikes or prices and we do not book.
In the dev audit, Base Qwen once routed the booking request to an edit, so show this step on the fine-tuned tab.

**Say:** "We never claim live information or bookings we cannot verify."

## 4. Pin a stop and edit one day (GD06, GD27)

Go back to the trip from step 1. If you sent messages after it, plan it again first.

1. In the sidebar, tick **Pin this stop** on one stop of **Day 1** (for example the first one).
2. **Type** (replace `<stop>` with an unpinned stop of Day 2 from your plan):

   ```
   Replace <stop> on Day 2 with an indoor museum
   ```

   Or, closer to GD06:

   ```
   Replace my afternoon outdoor activity on Day 2 with something indoors. Keep the morning unchanged.
   ```

**The audience sees:**

- A "before → after" summary, for example `Day 2: Trastevere (14:30–16:30) → Museo di Roma (14:30–15:30).
  Day 1 and pinned stops are unchanged.`
- In the sidebar: only Day 2 changed. Day 1 and the pinned stop are exactly as before.

3. **Type** an edit of the pinned stop (replace `<pinned stop>`):

   ```
   Remove <pinned stop> from Day 1
   ```

**The audience sees:** the agent refuses: the stop is pinned, so it stays. The trip does not change.

**Say:** "Edits are local: only the requested day may change, and pinned stops are protected. A guard
compares the old and the new trip and rejects any edit that breaks this, so the old trip is kept."

## 5. Base Qwen vs. Fine-Tune v2

Use the same message in both tabs: first the **base tab (8501)**, then the **fine-tuned tab (8502)**, each after
**New Trip / Reset**.

**Pick the message during rehearsal:** it must fail on Base Qwen and work on Fine-Tune v2. Take it from
Alexandra's v2 comparison and Alexia's dev audit (`docs/experiments/golden_dev_audit.md`). Candidates:

| Message | Week 12 audit (Base / v1) |
|---|---|
| `Replace Palatine Hill with an indoor museum` (after a plan with Palatine Hill) | Base: extraction lost `indoor` and `museum` (audit bug 3) |
| `Plan me a trip`, then `Rome`, then `2` | Base: invented the interest `"null"` from "2" (audit bug 6) |
| `2 relaxed days in Rome from 12 January, I love history` | Base answered as a travel guide (audit bug 1) |

Checked on 18 December 2026 with Base Qwen: the third message is now routed correctly (`new_trip`), most likely
since the SLM intent classifier (#34), so it no longer shows a difference. Bug 3 is now also covered by a
fallback in `edit_handler.py`, so the trip is right on both models even when the extraction is not. Rehearse
the first two before choosing.

**The audience sees:**

- Base Qwen (8501): the wrong answer from the audit.
- Fine-Tune v2 (8502) *(after merge)*: the right answer.
- The sidebar badge shows which model answers.

**Say:** "The only difference is one setting, `GATE5_SLM_MODEL`. On our dev set, Base Qwen passed 12 of 21
golden cases and Fine-Tune v1 passed 13 *(add the v2 result after Alexandra's comparison)*. Fine-tuning mainly
helps extraction and intent routing."

**If no message shows a clear difference:** do not force it. Show the dev-set table from Alexandra's v2
comparison instead and say what improved.

## If something goes wrong

| Problem | What to do |
|---|---|
| Red banner "LM Studio isn't running" | Start the server in LM Studio and send the message again |
| "MCP server failed to start" | Wait 30 s and send the message again (the server was still starting) |
| A step gives a different answer | Say so honestly: the model is small and can vary. Show the same case in the other tab, or move on |
| A step takes more than 30 s | Keep talking about what it does (validation, tool calls) while it runs |
| The plan has no free afternoon stop for step 4 | Use any unpinned stop of Day 2, or remove one stop first |
| The second app (8502) fails while the first runs | Close it and restart the first app with `GATE5_SLM_MODEL` set to the model you need |

## Rehearsal checklist

- [ ] All 5 steps run end-to-end on the fine-tuned tab in under 5 minutes
- [ ] Step 5 message chosen: it fails on Base Qwen and works on Fine-Tune v2
- [ ] Lisbon is refused (after Nati's PR)
- [ ] Expected results updated for Fine-Tune v2 (after Alexandra's PR)
