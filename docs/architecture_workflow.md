# Gate5 Agent Workflow & Failure Paths

This document addresses the [Milestone 2 instructor feedback](milestones/milestone2-feedback.md) for **`docs/milestones/LLM Plan.docx` (§4.5 & §4.7)**. It traces how a single user request moves through the Gate5 agent from input to response — showing every **SLM decision**, **MCP tool call**, and **application check** — and explicitly documents every **failure and fallback path** along with what the user sees in the UI.

> **Core architectural principle (`LLM Plan.docx §4.1`):** *The local SLM decides what the user wants; the FastMCP tools and deterministic Python validators decide what is true.*

---

## 1. End-to-End Request Workflow (All Intents & Guardrails)

Every user message enters `TravelAgentController.handle()` (`src/agent/controller.py`), which resets the per-turn MCP budget (**max 8 tool calls/turn**, **10 s per-call timeout**) and delegates narrow, schema-checked decisions to the local SLM (`qwen2.5-3b-instruct`, `gate5-qwen2.5-3b-v1`, or `gate5-qwen2.5-3b-v2` via `GATE5_SLM_MODEL`). All factual lookups and schedule checks run over the persistent **FastMCP stdio server** (`src/mcp_server.py`) exposing 4 tools: `search_places`, `get_place_details`, `validate_day`, and `search_travel_notes`.

![End-to-End Agent Workflow](diagrams/workflow_end_to_end.png)

<details>
<summary>Mermaid source — End-to-End Request Workflow</summary>

```mermaid
flowchart TD
    U(["User Message<br/>Streamlit UI / CLI"]) --> CTRL["TravelAgentController.handle()<br/>Reset MCP budget: max 8 calls, 10s/call"]
    CTRL --> EMPTY{"Blank<br/>message?"}
    EMPTY -- Yes --> NEED0["NEEDS_INFO<br/>Ask city & days (1-3)"]
    EMPTY -- No --> INTENT["SLM: classify_intent()<br/>Constrained JSON enum"]

    INTENT -- "SLM / network error" --> ERR0["ERROR<br/>Red error box, trip kept"]
    INTENT -- "out_of_scope" --> OOS["REFUSED<br/>No bookings, live prices,<br/>strikes, or live schedules"]

    %% GUIDE_QUESTION branch
    INTENT -- "guide_question" --> GHRS{"Single-place<br/>hours query?"}
    GHRS -- Yes --> HRS["MCP: search_places -> get_place_details<br/>-> validate_day (1-stop Day)"]
    GHRS -- No --> CITY["App check: detect_query_city()<br/>or active Trip city"]
    CITY --> RAG["MCP: search_travel_notes()<br/>ChromaDB cosine >= 0.40 + city filter"]
    RAG --> RAGOK{"Passages<br/>found?"}
    RAGOK -- "No / insufficient_local_context<br/>(SLM skipped)" --> RAGNF["NOT_FOUND<br/>Honest no-notes refusal,<br/>zero fabricated citations"]
    RAGOK -- Yes --> RAGSLM["SLM: answer_guide_question()<br/>Grounded ONLY in passages"]
    RAGSLM --> RAGCHK{"SLM returned<br/>INSUFFICIENT_LOCAL_CONTEXT?"}
    RAGCHK -- Yes --> RAGNF
    RAGCHK -- No --> RAGOUT(["OK + Answer &<br/>Deduplicated Source Links"])

    %% EDIT_TRIP branch
    INTENT -- "edit_trip" --> HAST{"Existing<br/>trip?"}
    HAST -- No --> EDITNF["NEEDS_INFO<br/>Ask user to plan a trip first"]
    HAST -- Yes --> EDEX["SLM: extract_edit_request()<br/>+ filters_from_message()"]
    EDEX --> EDSRC["MCP: search_places()<br/>(city, category, indoor, near)"]
    EDSRC --> MOD["modify_trip(): pin guard,<br/>fit target day only"]
    MOD --> EDVAL["MCP: validate_day()<br/>(target day only)"]
    EDVAL --> LOC{"verify_edit_locality()<br/>Untouched days & pins intact?"}
    LOC -- "Fail / Pin locked / No fit" --> EDREJ["UNREALISTIC or NOT_FOUND<br/>Old Trip preserved unchanged"]
    LOC -- Pass --> EDOUT(["OK + Before -> After Summary<br/>& Updated TripState"])

    %% NEW_TRIP branch
    INTENT -- "new_trip" --> NHRS{"Single-place<br/>hours query?"}
    NHRS -- Yes --> HRS
    HRS --> HRSOUT(["OK or UNREALISTIC<br/>Verified open/closed verdict<br/>+ open alternatives or 'not verified'"])
    NHRS -- No --> EX["SLM: extract_trip_request()<br/>+ _merge_requests()"]
    EX --> UNR{"App check:<br/>Unrealistic (>3d,<br/><1d, packed window)?"}
    UNR -- Yes --> UNROUT["UNREALISTIC<br/>Explain limit & suggest<br/>verified alternative"]
    UNR -- No --> MISS{"App check:<br/>Missing city<br/>or days?"}
    MISS -- Yes --> MISSOUT["NEEDS_INFO<br/>1 follow-up question;<br/>save partial TripRequest"]
    MISS -- No --> SRCH["MCP: search_places()<br/>Literal + MiniLM semantic match;<br/>strict indoor=True if rainy"]
    SRCH --> FND{"Places<br/>found?<br/>(broaden once)"}
    FND -- No --> NOPL["NOT_FOUND<br/>List supported cities:<br/>Rome, London, Paris"]
    FND -- Yes --> GEN["Optional SLM rank + exclusions<br/>-> generate_itinerary()<br/>-> enforce_allow_list()"]
    GEN --> VAL["Per-day MCP: validate_day()<br/>Overlap, walk time, hours, pace"]
    VAL --> HASERR{"Validation<br/>errors?"}
    HASERR -- "Yes (max 1 attempt)" --> REP["repair_day(): shift -> swap -> drop<br/>-> MCP: validate_day() re-check"]
    HASERR -- No --> EXP
    REP --> EXP["MCP: search_travel_notes() (logistics)<br/>-> SLM: explain_itinerary()<br/>-> _is_grounded_explanation()"]
    EXP --> FIN(["OK + Grounded Overview,<br/>Sidebar OSM Links, Labels & Notes"])

    classDef slm fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef mcp fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    classDef check fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef fail fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef out fill:#f0fdf4,stroke:#15803d,color:#14532d

    class INTENT,RAGSLM,EDEX,EX slm
    class HRS,RAG,EDSRC,EDVAL,SRCH,VAL mcp
    class CTRL,CITY,MOD,LOC,UNR,MISS,GEN,REP,EXP check
    class NEED0,ERR0,OOS,RAGNF,EDITNF,EDREJ,UNROUT,MISSOUT,NOPL fail
    class RAGOUT,EDOUT,HRSOUT,FIN out
```

</details>

**Legend:** Blue = Local SLM decision/generation · Purple = FastMCP tool call · Green = Deterministic Python check/guardrail · Red = Failure/refusal exit path.

---

## 2. Concrete Request Trace (Plan + Repair + Targeted Edit)

To trace one end-to-end trip concretely (aligned with `LLM Plan.docx §4.7`), the sequence diagram below follows two consecutive turns:
1. **Turn 1 (`new_trip`):** *"Plan 2 days in Rome from 15 December, I love history"* — showing intent routing, request extraction, MCP place search, schedule generation, allow-list enforcement, MCP validation catching a timing/hours conflict on Day 2, the single bounded repair pass, and grounded RAG-assisted explanation.
2. **Turn 2 (`edit_trip`):** User pins Stop 1 on Day 1 in the sidebar and asks *"Replace the afternoon stop on Day 1 with an indoor museum"* — showing targeted MCP search, pin protection, single-day validation, and the code-enforced `verify_edit_locality()` check.

![Concrete Request Trace Sequence](diagrams/workflow_request_trace.png)

<details>
<summary>Mermaid source — Concrete Request Trace</summary>

```mermaid
sequenceDiagram
    actor User as User / Streamlit UI
    participant Ctrl as TravelAgentController
    participant SLM as Local SLM (LM Studio)
    participant MCP as FastMCP Server (stdio)
    participant App as Planner & Guardrails

    Note over User,App: Turn 1 — New 2-day trip with 1-shot validation repair
    User->>Ctrl: "Plan 2 days in Rome from 15 Dec, I love history"
    Ctrl->>Ctrl: reset_turn() (budget = 8 MCP calls, 10s timeout)
    Ctrl->>SLM: classify_intent(message, has_trip=no)
    SLM-->>Ctrl: {"intent": "new_trip"}
    Ctrl->>SLM: extract_trip_request(message)
    SLM-->>Ctrl: TripRequest(city="Rome", days=2, start_date=2026-12-15, interests=["history"])
    Ctrl->>App: check_unrealistic_request() & check_missing_info()
    App-->>Ctrl: Valid request (1-3 days, city present)
    Ctrl->>MCP: call_tool("search_places", {city:"Rome", interests:["history"]})
    MCP-->>Ctrl: Verified Rome historic places (from data/places.json)
    Ctrl->>App: generate_itinerary() + enforce_allow_list()
    App-->>Ctrl: Draft 2-day Trip (100% verified provider_ids)
    Ctrl->>MCP: call_tool("validate_day", Day 1)
    MCP-->>Ctrl: Day 1 issues: [] (0 errors)
    Ctrl->>MCP: call_tool("validate_day", Day 2)
    MCP-->>Ctrl: Day 2 issues: [OUTSIDE_OPENING_HOURS (error), HOURS_NOT_VERIFIED (warning)]
    Ctrl->>App: repair_day(Day 2) — shift / swap / drop (max 1 attempt)
    Ctrl->>MCP: call_tool("validate_day", Repaired Day 2)
    MCP-->>Ctrl: Repaired Day 2: 0 errors, 1 warning (HOURS_NOT_VERIFIED)
    Ctrl->>MCP: call_tool("search_travel_notes", {city:"Rome", query:"getting around etiquette tips"})
    MCP-->>Ctrl: Practical local logistics chunks + source URLs
    Ctrl->>SLM: explain_itinerary(validated_trip, local_notes)
    SLM-->>Ctrl: Grounded overview (checked by _is_grounded_explanation)
    Ctrl-->>User: OK — 2-day plan, OSM links, "hours not verified" labels, collapsible Notes

    Note over User,App: Turn 2 — User pins Day 1 Stop 1, then requests targeted edit
    User->>Ctrl: "Replace the afternoon stop on Day 1 with an indoor museum"
    Ctrl->>Ctrl: reset_turn() (budget = 8 MCP calls)
    Ctrl->>SLM: classify_intent(message, has_trip=yes)
    SLM-->>Ctrl: {"intent": "edit_trip"}
    Ctrl->>SLM: extract_edit_request(message, existing_trip)
    SLM-->>Ctrl: EditRequest(action="replace_activity", target_day=1, slot="afternoon", category="museums", indoor=true)
    Ctrl->>MCP: call_tool("search_places", {city:"Rome", category:"museums", indoor:true})
    MCP-->>Ctrl: Verified indoor Rome museums
    Ctrl->>App: modify_trip() — skips pinned Stop 1, replaces afternoon stop
    Ctrl->>MCP: call_tool("validate_day", Updated Day 1)
    MCP-->>Ctrl: 0 new errors
    Ctrl->>App: verify_edit_locality(old_trip, new_trip, target_day=1)
    App-->>Ctrl: PASS (Day 2 identical, pinned stops untouched)
    Ctrl-->>User: OK — "Day 1: Old Stop (14:00-15:00) -> New Museum (14:00-15:30)"
```

</details>

---

## 3. Explicit Failure & Fallback Paths

Whenever evidence is missing, a user constraint conflicts with real opening hours, a tool returns nothing, or a guardrail fails, Gate5 takes an explicit deterministic fallback instead of guessing or fabricating venues, prices, or citations.

![Failure and Fallback Paths](diagrams/workflow_failure_paths.png)

<details>
<summary>Mermaid source — Failure and Fallback Paths</summary>

```mermaid
flowchart LR
    subgraph Triggers["Failure / Conflict Triggers"]
        T1["Missing city or days<br/>(GD08)"]
        T2["Impossible window or<br/>closed venue (GD03/04/24/25)"]
        T3["Unknown place or<br/>unsupported city (GD09)"]
        T4["Unknown opening hours<br/>(GD05, hours_status=unknown)"]
        T5["validate_day() fails<br/>(overlap, walk, closed)"]
        T6["Edit touches pinned stop<br/>or leaks to other day (GD06/07)"]
        T7["RAG empty / out-of-city<br/>(GD18 Lisbon) or score < 0.40"]
        T8["Live strikes/prices/booking<br/>(GD19/21) or MCP/SLM error"]
    end

    subgraph Agent["Agent Guardrail & Recovery Action"]
        A1["check_missing_info()<br/>Save partial TripRequest;<br/>skip MCP tools"]
        A2["check_unrealistic_request() or<br/>MCP get_place_details + validate_day"]
        A3["search_places() broadens once;<br/>never invents venues;<br/>keep existing Trip"]
        A4["validate_day() emits warning<br/>HOURS_NOT_VERIFIED<br/>(never guesses hours)"]
        A5["repair_day() max 1 attempt<br/>(shift -> swap -> drop)<br/>+ validate_day() re-check"]
        A6["Pin guard +<br/>verify_edit_locality()<br/>rejects entire mutation"]
        A7["ChromaDB city filter returns<br/>insufficient_local_context;<br/>SLM not called"]
        A8["OUT_OF_SCOPE refusal /<br/>MCPToolLimitError graceful stop /<br/>SLM offline catch"]
    end

    subgraph UserSees["What the User Sees in UI"]
        U1["NEEDS_INFO (orange badge)<br/>1 concise follow-up question"]
        U2["UNREALISTIC (orange badge)<br/>Reason + stored hours +<br/>verified open alternatives"]
        U3["NOT_FOUND (orange badge)<br/>Lists Rome, London, Paris or<br/>similar verified places"]
        U4["OK (green badge)<br/>'hours not verified' stop label<br/>+ collapsible Notes box"]
        U5["OK + repaired shorter plan,<br/>OR red 'Problems with this plan'<br/>box if errors remain"]
        U6["UNREALISTIC (orange badge)<br/>Old Trip unchanged;<br/>explains pin / fit conflict"]
        U7["NOT_FOUND (orange badge)<br/>Honest no-notes reply,<br/>zero fabricated links"]
        U8["REFUSED / ERROR (red box)<br/>Clear boundary or LM Studio<br/>offline banner; Trip kept"]
    end

    T1 --> A1 --> U1
    T2 --> A2 --> U2
    T3 --> A3 --> U3
    T4 --> A4 --> U4
    T5 --> A5 --> U5
    T6 --> A6 --> U6
    T7 --> A7 --> U7
    T8 --> A8 --> U8

    classDef trig fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef act fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef seen fill:#fee2e2,stroke:#dc2626,color:#7f1d1d

    class T1,T2,T3,T4,T5,T6,T7,T8 trig
    class A1,A2,A3,A4,A5,A6,A7,A8 act
    class U1,U2,U3,U4,U5,U6,U7,U8 seen
```

</details>

---

## 4. Failure Path Reference Table (Code → User-Visible Outcome)

| Failure / Conflict Scenario | Golden Cases | Guardrail / Module | What the Agent Does | Status & What the User Sees |
|---|---|---|---|---|
| **Missing city or duration** | `GD08` | `check_missing_info()` (`src/agent/edge_cases.py`) | Stops before calling MCP tools; stores partial `TripRequest` in `TripState` and merges the follow-up reply (`_merge_requests()`). | `needs_info` (orange badge) — asks one short clarifying question (e.g., *"Which city would you like to visit, and how many days (1–3) should I plan?"*). |
| **Unrealistic request** (`>3` days, `<1` day, or too many stops in a short window) | `GD03` | `check_unrealistic_request()` (`src/agent/edge_cases.py`) | Computes realistic visit + walking minimums against verified dataset durations; rejects without generating an invalid schedule. | `unrealistic` (orange badge) — explains why it doesn't fit and proposes a grounded subset or spreading across more days. |
| **Single venue closed at requested day/time** | `GD04`, `GD24`, `GD25` | `check_single_place_hours_query()` (`src/agent/place_hours.py`) | Resolves landmark (including short names/typos), calls MCP `get_place_details` + `validate_day` on a 1-stop `Day`, and searches same-category open alternatives. | `unrealistic` (orange badge) — cites stored `opening_hours`, explains closure (weekday or midday break), and suggests verified open alternatives. |
| **Unknown opening hours** (`hours_status == "unknown"`) | `GD05`, date-less seasonal stops | `validate_day()` (`src/validation/day_validator.py`) & `place_hours.py` | Emits `HOURS_NOT_VERIFIED` or `HOURS_DATE_UNKNOWN` warning (never fabricates hours); on single-place checks reports hours cannot be confirmed. | `ok` (green badge) — stop shows `hours not verified` caption in sidebar + collapsible **Notes about this plan (N)** box; single-place query asks user to verify locally. |
| **Unverified venue or unsupported city** | `GD09`, Tokyo/Lisbon trips | `search_places_with_fallback()`, `enforce_allow_list()`, `modify_trip()` | Broadens unmatched interests at most once; strips any stop whose `(provider, provider_id)` is not in the turn's tool output; rejects unknown edit targets. | `not_found` (orange badge) — explicitly states it won't invent attractions, lists supported cities (`Rome, London, and Paris`) or similar verified places, and leaves existing trips unchanged. |
| **Schedule validation fails** (overlap, insufficient walking time, closed hours, pace limit) | `GD01–GD05`, `GD27` | `repair_day()` (`src/agent/guardrails.py`) + MCP `validate_day` | Runs **at most 1 repair attempt** (shift → swap verified unused place → drop unfixable stop), then re-validates via MCP `validate_day`. | `ok` — returns repaired valid schedule (or shorter day); if any `error` remains after 1 attempt, appends warning and UI displays red **Problems with this plan** box. |
| **Edit-locality or pinned-stop violation** | `GD06`, `GD07` | `modify_trip()` & `verify_edit_locality()` (`src/planner/itinerary_modifier.py`) | Refuses to modify/remove pinned stops; compares full old vs. new `Trip` after every edit and discards the entire edit if any untouched day or pinned stop changed. | `unrealistic` (orange badge) — keeps the previous itinerary untouched and explains why (e.g., *"[Place] is pinned, so I left it unchanged. Unpin it first."*). |
| **Missing/out-of-city RAG evidence or low similarity** | `GD18` (Lisbon), off-topic Q&A | `detect_query_city()` + ChromaDB `where` city filter + `RAG_MIN_SCORE = 0.40` (`guide_qa.py`, `retrieval.py`) | Returns `insufficient_local_context` before calling the SLM (or catches `INSUFFICIENT_LOCAL_CONTEXT` marker if the SLM declines to answer). | `not_found` (orange badge) — honestly says no verified local notes cover the question/city, lists supported guide cities, and shows **zero** sources. |
| **Out-of-scope live/booking request** | `GD19`, `GD21` | `classify_intent()` → `Intent.OUT_OF_SCOPE` (`controller.py`) | Refuses immediately before invoking any MCP tool or planner. | `refused` (red badge) — states Gate5 cannot check live strikes, protests, real-time schedules, or live prices, and cannot make bookings/reservations. |
| **SLM summary hallucination** (wrong day count, dropped stop, invented price/booking) | All `new_trip` turns | `_is_grounded_explanation()` (`src/agent/itinerary_explainer.py`) | Rejects ungrounded SLM prose and swaps in deterministic `build_grounded_itinerary_overview()` built directly from the validated `Trip`. | `ok` (green badge) — user always receives an accurate Markdown schedule matching the sidebar stops 1-to-1. |
| **MCP turn limit (`>8` calls), tool timeout (`10s`), or LM Studio offline** | Operational guardrails | `MCPToolClient` (`src/agent/mcp_client.py`), `_make_turn_search_fn()`, `app.py` | Deduplicates identical `search_places` calls within a turn; catches `MCPToolLimitError` gracefully on late-day repairs; checks LM Studio health before calling the agent (`max_retries=0`). | Warning note on skipped extra validation, or red `error` banner (*"LM Studio isn't running..."*) while keeping the current itinerary visible in the sidebar. |

---

## 5. Code-Enforced Guardrails & MCP Contract Summary (`LLM Plan.docx §4.3 & §4.5`)

| Control | Enforced Value / Rule | Implementation |
|---|---|---|
| **MCP Tools (stdio)** | `search_places`, `get_place_details`, `validate_day`, `search_travel_notes` | `src/mcp_server.py` (FastMCP adapter) |
| **Per-Turn MCP Call Limit** | Max **8** tool calls per user turn (+ per-turn `search_places` deduplication) | `MCP_MAX_TOOL_CALLS_PER_TURN = 8` (`src/config.py`, `src/agent/mcp_client.py`) |
| **Per-Tool Timeout** | **10 seconds** per MCP call (60 s one-time server prewarm) | `MCP_TOOL_TIMEOUT_SECONDS = 10.0` (`src/config.py`, `src/agent/mcp_client.py`) |
| **Repair Bound** | At most **1** repair pass per day (`shift → swap → drop`) | `repair_day()` (`src/agent/guardrails.py`) |
| **Place Allow-List** | Every scheduled stop must match a `(provider, provider_id)` returned in the turn | `enforce_allow_list()` (`src/agent/guardrails.py`) |
| **Edit Locality & Pins** | Untouched days and pinned stops verified byte-for-byte after every edit | `verify_edit_locality()` (`src/planner/itinerary_modifier.py`) |
| **RAG Isolation & Threshold** | `fixed_words` (300w / 50 overlap), `all-MiniLM-L6-v2`, cosine `>= 0.40`, `city` metadata pre-filter | `src/config.py`, `src/rag/retrieval.py`, `src/agent/guide_qa.py` |
| **Verified Cities** | **Rome** (35 places), **Paris** (33 places), **London** (31 places); **Lisbon** intentionally excluded (`GD18`) | `data/places*.json`, `src/places/place_service.py` |
