# Extraction Evaluation

How we measure how well an SLM turns a user message into a `TripRequest` (Week 9, used for the Qwen 2.5 3B vs. Llama 3.2 3B comparison).

| Part | File |
|---|---|
| Test prompts with expected output | `tests/extraction_eval_cases.json` |
| File formats (Pydantic) | `src/evaluation/results_format.py` |
| Parsing, metrics and command line | `src/evaluation/extraction_metrics.py` |
| Unit tests | `tests/test_extraction_metrics.py` |

---

## 1. Evaluation cases

`tests/extraction_eval_cases.json` has 15 cases (`EX01`–`EX15`): complete requests, missing city/days, all three paces (including synonyms like "slow", "chill", "fast"), numeric and qualitative budgets, ISO/natural/relative dates, a non-Rome city, more than 3 days, and a guide question. Three cases reuse golden prompts (`source: "golden:GD01"`, `GD08`, `GD10`).

```json
{
  "case_id": "EX05",
  "description": "City missing; 'slow' must be mapped to the relaxed pace.",
  "tags": ["missing_city", "pace_synonym", "relaxed"],
  "user_message": "I have 3 days and I love museums. Please keep the pace slow.",
  "expected": {
    "city": null,
    "days": 3,
    "start_date": null,
    "interests": ["museums"],
    "pace": "relaxed",
    "budget": null
  }
}
```

Rules (checked by the tests):
- `case_id` looks like `EX01` and is unique.
- `expected` lists **all six** `TripRequest` fields; misspelled keys are rejected.
- Expected values follow the extractor prompt: nothing is invented (unknown → `null` / `[]`), pace is `balanced` when not stated, days are reported as written (`5` stays `5`, the agent handles the 1–3 day limit), relative dates such as "next month" give `start_date: null`.
- A case with a `source` must use exactly the golden `user_request`.

---

## 2. Results format (one file per model run)

Save each run with `save_run(...)`; suggested location: `results/extraction/<model>_<YYYY-MM-DD>.json`.

```json
{
  "format_version": "1.0",
  "model": "qwen2.5-3b-instruct",
  "run_at": "2026-12-01T10:00:00",
  "cases_file": "tests/extraction_eval_cases.json",
  "prompt_version": "week8-extractor",
  "settings": {"temperature": 0, "quantization": "Q4_K_M"},
  "notes": null,
  "results": [
    {
      "case_id": "EX05",
      "user_message": "I have 3 days and I love museums. Please keep the pace slow.",
      "raw_output": "{\"city\": null, \"days\": 3, \"interests\": [\"museums\"], \"pace\": \"slow\"}",
      "parsed": null,
      "json_valid": false,
      "error": "pace: Input should be 'relaxed', 'balanced' or 'intensive'",
      "latency_seconds": 1.84
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `format_version` | Always `"1.0"` for now |
| `model` | LM Studio model name, e.g. `qwen2.5-3b-instruct`, `llama-3.2-3b-instruct` |
| `run_at` | When the run started (ISO date-time) |
| `cases_file`, `prompt_version`, `settings`, `notes` | Optional; describe how the run was made so runs are comparable |
| `results[].case_id` | Case from the evaluation file (unique within a run) |
| `results[].user_message` | Optional copy of the prompt, handy for failure examples |
| `results[].raw_output` | Exact model text (`null` if the request failed) |
| `results[].parsed` | The `TripRequest`, or `null` when invalid |
| `results[].json_valid` | `true` if `TripRequest.model_validate_json` succeeded (after removing a Markdown code fence, exactly like `extract_trip_request`) |
| `results[].error` | Required when `json_valid` is `false` (parse error, or the request error such as a timeout); `null` otherwise |
| `results[].latency_seconds` | Time for the model call, `>= 0` |

`make_case_result(...)` fills `parsed`, `json_valid` and `error` from the raw text, so they are always consistent:

```python
import time
from datetime import datetime

from src.evaluation.extraction_metrics import make_case_result
from src.evaluation.results_format import ExtractionRun, load_eval_set, save_run
from src.models.slm_client import ask_model

model = "qwen2.5-3b-instruct"
results = []
for case in load_eval_set().cases:
    prompt = ...  # the same prompt extract_trip_request builds for case.user_message
    start = time.perf_counter()
    try:
        raw_output, error = ask_model(prompt, model), None
    except Exception as exc:  # LM Studio not running, timeout, ...
        raw_output, error = None, str(exc)
    latency = time.perf_counter() - start
    results.append(make_case_result(case.case_id, raw_output, latency, case.user_message, error=error))

save_run(
    ExtractionRun(model=model, run_at=datetime.now(), settings={"temperature": 0}, results=results),
    f"results/extraction/{model}.json",
)
```

---

## 3. Metrics

Score saved runs from the command line (one column per model):

```bash
python -m src.evaluation.extraction_metrics results/extraction/qwen2.5-3b-instruct.json results/extraction/llama-3.2-3b-instruct.json --output results/extraction/summary.json
```

or from Python with `score_run(load_run(path), load_eval_set())`, which returns an `ExtractionSummary` (overall numbers plus one `CaseScore` per case).

| Metric | Definition |
|---|---|
| JSON validity rate | Share of results with `json_valid: true` |
| Field accuracy | Per field: correct cases / all scored cases (invalid JSON counts as wrong). `accuracy_valid_only` uses only valid cases |
| Overall field accuracy | Correct fields / (cases × 6) |
| Exact match rate | Share of cases where all six fields are correct |
| Missing fields | Expected a value, model returned `null` / `[]` |
| Hallucinated fields | Expected `null` / `[]`, model returned a value |
| Interests F1 | Per case, precision/recall of individual interests (valid cases only) |
| Average / median latency | Over results that have `latency_seconds` (invalid answers included) |

Each field of a valid answer is one of `correct`, `wrong` (both have values but they differ), `missing` or `hallucinated`; invalid answers get `invalid_json` for every field. `pace` always has a value, so a pace error is always `wrong`.

How values are compared:
- **city**: case-insensitive, ignoring extra spaces and anything after a comma (`"Rome, Italy"` = `"Rome"`).
- **days**, **start_date**, **pace**: exact.
- **interests**: case-insensitive and singular/plural-insensitive; an interest matches when its words are contained in the other one (`"local food"` = `"food"`, `"Roman history"` = `"history"`). The field is correct only if every expected interest is matched and no extra interest is returned.
- **budget**: if the expected budget has amounts, the amounts must be equal and the currencies too when both are given (`"300 EUR"` = `"€300"` = `"300 euros"` = `"300"`). Otherwise words are mapped to a level (`cheap`, `tight budget`, `inexpensive` → `low`; `moderate`, `mid-range` → `medium`; `luxury`, `expensive` → `high`) and compared. Anything else is compared as normalised text.

Results whose `case_id` is not in the evaluation file raise an error; cases without a result are listed in `unscored_case_ids`.
