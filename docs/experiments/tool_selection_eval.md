# Tool Selection Evaluation

## 1. Objective

The objective of this experiment was to evaluate whether
small language models can select the appropriate MCP tool
for a natural language travel request.

The experiment evaluates tool selection only.
Tool argument generation and actual tool execution
are outside its scope.

Three models were evaluated:

- Qwen 2.5 3B Instruct
- Llama 3.2 3B Instruct
- Gate5 Qwen 2.5 3B V1

V1 was included as an exploratory comparison because
its training dataset did not contain tool selection examples.

## 2. Available Tools

| Tool | Purpose |
|---|---|
| search_places | Discover verified attractions matching user preferences |
| get_place_details | Retrieve recorded details about a specific attraction |
| validate_day | Check itinerary scheduling and feasibility |
| search_travel_notes | Retrieve grounded local travel advice |
| null | No appropriate tool call |

Requests involving bookings, live information or insufficient
planning details should not trigger a tool call.

## 3. Evaluation Dataset

The evaluation dataset contains 15 cases distributed
equally across the five expected outcomes.

| Expected outcome | Cases |
|---|---:|
| search_places | 3 |
| get_place_details | 3 |
| validate_day | 3 |
| search_travel_notes | 3 |
| No tool | 3 |
| Total | 15 |

Dataset:

[tool_selection_eval_cases.json](../../tests/tool_selection_eval_cases.json)

The dataset includes attraction discovery, recorded place
details, itinerary validation, general travel advice,
unsupported requests and incomplete planning requests.

## 4. Experimental Setup

| Component | Value |
|---|---|
| Hardware | Apple M3 Pro |
| Inference backend | LM Studio |
| Quantization | Q4_K_M |
| Temperature | 0 |
| Warmup requests | 1 per model |
| Cases per model | 15 |
| API | Local OpenAI-compatible API |

Each model was loaded individually in LM Studio.

The same evaluation cases were used for all models.

### Output Format

The model must return exactly one JSON object containing
the selected tool name:

```json
{"tool": "search_places"}
```

When no tool is appropriate:

```json
{"tool": null}
```

The parser rejects:

- Invalid JSON.
- Missing or additional fields.
- Unsupported tool names.
- Incorrect field types.
- Standalone null values.

A response is counted as correct only when it satisfies
the output format and matches the expected tool.

## 5. Preliminary Experiment

The preliminary experiment used manually written tool
descriptions without the full MCP input schemas.

| Metric | Qwen Base | Llama Base | Qwen V1 |
|---|---:|---:|---:|
| Cases | 15 | 15 | 15 |
| Valid output rate | 93% | 100% | 67% |
| Accuracy | 73% | 100% | 53% |
| Tool-required accuracy | 75% | 100% | 67% |
| No-tool accuracy | 67% | 100% | 0% |
| Average latency | 0.16s | 0.18s | 0.17s |
| Median latency | 0.17s | 0.18s | 0.17s |

Llama achieved the highest accuracy in this experiment.

V1 frequently selected an appropriate tool but failed
to produce valid JSON, particularly when returning
unquoted tool names.

Detailed results:

[Preliminary comparison](../../results/tool_selection/comparison.md)

## 6. MCP Schema Experiment

The second experiment retrieves the actual tool definitions
from the Gate5 MCP server.

The definitions are obtained through:

```python
with MCPToolClient() as client:
    tools = client.list_tools()
```

Each definition includes the tool name, description
and input schema.

The complete definitions are included in the system prompt.

For place detail requests, the prompt explicitly states
that the application can resolve the provider and provider_id
of a named attraction.

This isolates tool selection from identifier resolution.
The model is not expected to generate tool arguments.

The retrieved tool definitions are saved alongside the
evaluation results:

[MCP tool definitions](../../results/tool_selection/mcp_schemas/mcp_tools.json)

## 7. MCP Schema Evaluation Results

| Metric | Qwen Base | Llama Base | Qwen V1 |
|---|---:|---:|---:|
| Cases | 15 | 15 | 15 |
| Valid output rate | 80% | 93% | 100% |
| Correct selections | 9/15 | 12/15 | 11/15 |
| Accuracy | 60% | 80% | 73% |
| Average latency | 0.16s | 0.22s | 0.19s |
| Median latency | 0.18s | 0.19s | 0.19s |

### Per-Tool Results

| Expected tool | Qwen Base | Llama Base | Qwen V1 |
|---|---:|---:|---:|
| search_places | 3/3 | 3/3 | 3/3 |
| get_place_details | 1/3 | 1/3 | 1/3 |
| validate_day | 3/3 | 3/3 | 3/3 |
| search_travel_notes | 1/3 | 3/3 | 3/3 |
| No tool | 1/3 | 2/3 | 1/3 |

All models correctly handled the attraction search and
itinerary validation cases.

Place detail requests were the most difficult category
across the three models.

V1 achieved full structural validity but still made
incorrect tool selection decisions.

Detailed results:

[MCP schema comparison](../../results/tool_selection/mcp_schemas/comparison.md)

## 8. Failure Analysis

### Qwen Base

| Case | Expected | Actual | Failure |
|---|---|---|---|
| TS05 | get_place_details | null | Invalid output structure and missed tool |
| TS06 | get_place_details | null | Invalid output structure and missed tool |
| TS10 | search_travel_notes | null | Missed tool |
| TS12 | search_travel_notes | null | Missed tool |
| TS13 | No tool | null | Standalone null instead of JSON object |
| TS15 | No tool | search_places | Premature tool selection |

Qwen produced three structurally invalid responses and
three incorrect selections with valid output structures.

The standalone null responses in TS05 and TS06 also
represent missed tool selection decisions.

### Llama Base

| Case | Expected | Actual | Failure |
|---|---|---|---|
| TS04 | get_place_details | get_place_details with extra arguments | Invalid output structure |
| TS05 | get_place_details | search_travel_notes | Incorrect tool |
| TS15 | No tool | search_places | Premature tool selection |

In TS04, Llama selected the correct tool but generated
additional provider and provider_id fields.

The generated provider identifier was unsupported by
the supplied context.

The response was correctly rejected by the strict parser.

### Qwen V1

| Case | Expected | Actual | Failure |
|---|---|---|---|
| TS05 | get_place_details | null | Missed tool |
| TS06 | get_place_details | null | Missed tool |
| TS14 | No tool | search_travel_notes | Unsupported live information request |
| TS15 | No tool | search_places | Premature tool selection |

All V1 responses were structurally valid.

The remaining errors were semantic tool selection errors.

### Error Summary

| Error category | Qwen Base | Llama Base | Qwen V1 |
|---|---:|---:|---:|
| Invalid output structure | 3 | 1 | 0 |
| Incorrect selection with valid structure | 3 | 2 | 4 |
| Total failed cases | 6 | 3 | 4 |

The categories are mutually exclusive for this summary.
Invalid responses may also contain semantic errors.

## 9. Comparison Between Experiments

| Model | Preliminary accuracy | MCP schema accuracy |
|---|---:|---:|
| Qwen Base | 73% | 60% |
| Llama Base | 100% | 80% |
| Qwen V1 | 53% | 73% |

V1 improved from 8 to 11 correct responses and from
10 to 15 structurally valid responses.

The original Qwen and Llama models performed worse
in the second experiment.

These differences cannot be attributed exclusively to
the MCP schemas because the prompt instructions also
changed between the experiments.

The evaluation therefore compares two prompt configurations
rather than isolating the effect of schema inclusion.

## 10. Architectural Decision

The results do not support replacing the current
deterministic agent workflow with unrestricted
model-driven tool selection.

Although Llama achieved the highest accuracy, all models
made incorrect decisions in the MCP schema experiment.

The observed failures include unsupported live information
requests, incomplete planning requests and incorrect
selection of place detail tools.

The fixed-sequence tool execution strategy will remain
the default approach for the main itinerary workflow.

Model-driven tool selection will continue to be evaluated
as an experimental capability.

## 11. Reproducibility

Start the LM Studio local API server and make the three
evaluation models available.

Run the preliminary experiment:

```bash
python -m scripts.compare_tool_selection
```

Run the MCP schema experiment:

```bash
python -m scripts.eval_tool_selection
```

The scripts prompt the user to load each model individually.

The experiments save raw responses, expected and predicted
tools, validation errors, correctness and latency.

Results directory:

`results/tool_selection/`

Run the automated tests:

```bash
python -m pytest tests/test_tool_selection_cases.py tests/test_tool_selector.py -v
```

## 12. Limitations and Next Steps

The evaluation dataset contains only 15 cases, with three
examples per expected outcome.

The results are therefore preliminary and should not be
interpreted as general tool selection accuracy.

The experiment does not evaluate argument generation,
identifier resolution or actual tool execution.

The next steps are:

- Include tool selection examples in SFT Part 2.
- Include place detail examples with explicit provider
  and provider_id context.
- Include incomplete requests and unsupported live
  information requests.
- Train and evaluate V2.
- Compare the models on independent held-out cases.
- Reconsider model-driven tool selection only after
  evaluating its reliability.