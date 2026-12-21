# Gate5-Travel-Agent

A local travel-planning assistant for short city trips (1–3 days). It plans itineraries only from verified
places, checks opening hours and walking times, answers travel questions from local travel guides with
sources, and edits an existing trip without touching the days you did not ask to change.

Everything runs locally: a small language model in LM Studio, a FastMCP tool server and a ChromaDB index.

**Cities:** Rome (more cities are being added in Week 12). Lisbon is kept unsupported on purpose: the golden
case `GD18` checks that the agent refuses questions about cities it has no guides for.

## Quick start

1. Install the dependencies (Python 3.12):

   ```bash
   pip install -r requirements.txt
   ```

2. Set up LM Studio and load a model (see [Models](#models)).
3. Build the travel-guide index once (see [RAG ingestion](#rag-ingestion-and-retrieval)):

   ```bash
   python -m src.rag.ingestion --reset
   ```

4. Start the app and open http://localhost:8501:

   ```bash
   streamlit run app.py
   ```

5. Run the tests:

   ```bash
   python -m pytest -v
   ```

## Models

### LM Studio setup

1. Install [LM Studio](https://lmstudio.ai/).
2. Download a model (see the table below).
3. When loading the model, set **GPU offload** to the maximum your GPU allows (CUDA on NVIDIA) and
   **context length (`n_ctx`) to 4096**. With the model fully on the GPU an answer takes a few seconds
   instead of 20+.
4. Open **Developer → Local Server** and start the server on port `1234`. Check that it answers:

   ```bash
   curl http://localhost:1234/v1/models
   ```

More details and screenshots: [Local SLM setup](docs/model_setup.md).

| Model | Identifier in LM Studio | Where to get it |
|---|---|---|
| Base Qwen 2.5 3B Instruct (Q4_K_M) | `qwen2.5-3b-instruct` | Search for it in LM Studio |
| Fine-Tune v1 (Q4_K_M) | `gate5-qwen2.5-3b-v1` | [Hugging Face](https://huggingface.co/alemariasiu/gate5-qwen2.5-3b-v1-GGUF) |
| Fine-Tune v2 (Q4_K_M) | `gate5-qwen2.5-3b-v2` | [Hugging Face](https://huggingface.co/alemariasiu/gate5-qwen2.5-3b-v2-GGUF) (access may be required) |

For a fine-tuned model: download the `.gguf` file from Hugging Face, import it into LM Studio, keep the native
Qwen chat template and load it with the identifier from the table
([details](docs/experiments/finetuning_pipeline.md)).

### Switching models

The app, the CLI and the evaluation scripts use the model named in one environment variable,
`GATE5_SLM_MODEL` (default `qwen2.5-3b-instruct`). No code change is needed.

```powershell
# Windows PowerShell
$env:GATE5_SLM_MODEL = "gate5-qwen2.5-3b-v1"
streamlit run app.py
```

```bash
# macOS / Linux
GATE5_SLM_MODEL=gate5-qwen2.5-3b-v1 streamlit run app.py
```

The sidebar shows which model is answering (`base` or `fine-tuned`).

## Chat UI (Streamlit)

```bash
streamlit run app.py
```

All tools run over the persistent FastMCP server, which starts in the background when the page opens.
Loading the embedding model takes 30–60 seconds, so wait a moment before the first message.

Things to try:

- **Plan a trip:** "2 relaxed days in Rome from 15 December, I love history"
- **Ask a travel question:** "What should I know about getting around Rome?" (answer with sources)
- **Edit the trip:** pin a stop in the sidebar, then "Replace the afternoon stop on Day 2 with something indoors"
- **Start over:** the **New Trip / Reset** button

What you see:

- **Chat:** your messages, the replies, an intent/status badge, real problems in a red box and the
  uncertainty notes (for example `HOURS_NOT_VERIFIED`) in a collapsible **Notes about this plan (N)** box.
- **Sidebar:** the active model, each stop with its time, a link to its OpenStreetMap source,
  "estimated duration & walking time" / "hours not verified" labels and a pin checkbox.
- **Edits:** a short "before → after" summary. Only the requested day changes and pinned stops are never touched.
- **Smart place ranking (SLM)** toggle: the model ranks the places and handles "skip the Colosseum".
  It is slower (20–40 s per plan), so it is off by default.
- A red banner when LM Studio is not running.

The session is kept in `TripState` (`src/schemas/state.py`) inside `st.session_state`.

## Command line

The same agent as a chat in the terminal. With `--mcp` the tools run over the FastMCP server, like in the app:

```bash
python -m src.agent --mcp
```

Type `quit` or press Enter on an empty line to exit. Without `--mcp` the tools run in the same process.

From Python:

```python
from src.agent import handle_request

response = handle_request("Plan a 2-day trip to Rome focused on history at a balanced pace.")
print(response.status, response.message)
```

## FastMCP tools

The four travel tools (`search_places`, `get_place_details`, `validate_day`, `search_travel_notes`) are exposed
over stdio. The app and the CLI start the server themselves; to run it on its own:

```bash
python -m src.mcp_server
```

Limits per user turn: at most 8 tool calls and 10 seconds per call.

## RAG ingestion and retrieval

Chunk the travel guides in `data/rag_sources/`, embed them with `all-MiniLM-L6-v2` and store them in ChromaDB
(`chroma_db/`). Run this once after cloning, and again after adding guides:

```bash
python -m src.rag.ingestion --reset
```

Query the index directly:

```bash
python -m src.rag.retrieval "What should I know about getting around Rome?"
python -m src.rag.retrieval "Getting around Lisbon" --city Lisbon
```

The chunking and embedding comparison (RAG-E1, RAG-E2) is in
[RAG experiments](docs/experiments/rag_experiments.md):

```bash
python scripts/eval_rag.py
```

### Collecting travel guides

```bash
# All sources for a city (skips existing files)
python scripts/collect_guides.py --city Rome --sources all

# Preview without writing files
python scripts/collect_guides.py --sources all --dry-run
```

- `wikivoyage` (`official_guide`): main guide and district pages
- `blogs` (`travel_blog`): neighbourhood, food, transport and rainy-day articles
- `reddit` (`community_forum`): `r/ItalyTravel` and `r/rome` (uses Reddit OAuth when `REDDIT_CLIENT_ID` and
  `REDDIT_CLIENT_SECRET` are set, otherwise the public Arctic Shift archive)

Each file is Markdown with YAML frontmatter (`document_id`, `title`, `city`, `topic`, `source_type`,
`source_url`, `license`, …), listed in `data/rag_sources/manifest.json`. See
`python scripts/collect_guides.py --help` for all options.

## Evaluation

| What | Command | Results |
|---|---|---|
| Golden dataset, 6 checks (dev split) | `python scripts/eval_golden.py --model gate5-qwen2.5-3b-v1 --mcp` | `results/golden/dev/` |
| Intent classification | `python scripts/eval_intent_classification.py --model <model>` | `results/golden/dev/` |
| Request extraction | `python scripts/compare_models.py` | `results/extraction/` |
| MCP tool selection | `python scripts/eval_tool_selection.py` | `results/tool_selection/mcp_schemas/` |
| RAG retrieval | `python scripts/eval_rag.py` | `results/rag/` |
| SFT vs. evaluation overlap | `python scripts/check_training_overlap.py` | printed |

The golden runner uses only the 21 `dev` cases. The 7 `held_out` cases stay frozen for the final Week 13
evaluation; running them needs `--allow-held-out`.

LM Studio must be running for every command except the overlap check.

## Running tests

```bash
python -m pytest -v
```

The tests never need LM Studio: the model and the MCP server are replaced by fakes.

## Repository structure

| Path | What it contains |
|---|---|
| `app.py` | Streamlit chat UI |
| `src/agent/controller.py` | Routes each message: new trip, edit, travel question or refusal |
| `src/agent/intents.py` | Intent classification |
| `src/agent/edit_handler.py` | Chat edits: edit extraction → `modify_trip` → reply |
| `src/agent/guide_qa.py` | Travel questions answered from the RAG index, with sources |
| `src/agent/itinerary_explainer.py` | Short SLM overview of a planned trip, grounded in travel notes |
| `src/agent/place_selector.py` | Optional SLM place ranking and exclusions |
| `src/agent/mcp_client.py` | Persistent FastMCP client with call limits and timeouts |
| `src/mcp_server.py` | FastMCP server with the four travel tools |
| `src/models/` | LM Studio client, trip request and edit request extraction |
| `src/planner/itinerary_generator.py` | Builds a day-by-day itinerary from verified places |
| `src/planner/itinerary_modifier.py` | Targeted edits with the edit-locality guard and pinned stops |
| `src/places/` | Verified place search and walking distances |
| `src/validation/` | Opening hours, walking time, overlap and pace checks |
| `src/rag/` | Guide ingestion, retrieval and the RAG experiments |
| `src/evaluation/golden_checks.py` | The 6 automated golden checks |
| `src/schemas/` | Shared data structures (`Place`, `Trip`, `TripRequest`, `EditRequest`, `TripState`, …) |
| `data/` | Verified places (`places.json`), travel guides, SFT datasets |
| `scripts/` | Data collection and evaluation scripts |
| `tests/` | Unit tests, golden dataset and evaluation cases |
| `notebooks/` | Fine-tuning notebooks |
| `results/` | Evaluation results and training metrics |
| `docs/` | Documentation (see below) |

## Documentation

### Project milestones

- [RFC](docs/milestones/RFC.docx)
- [Milestone 2 - Project Plan](docs/milestones/LLM%20Plan.docx)
- [Project timeline and task distribution](docs/milestones/tasks_and_timeline.md)
- [Milestone 1 feedback](docs/milestones/milestone1-feedback.md)
- [Milestone 2 feedback](docs/milestones/milestone2-feedback.md)

### Technical documentation

- [Shared data structures](docs/data_structures.md). Do not change a shared format without telling the team.
- [Local SLM setup](docs/model_setup.md)
- [Week 12 Progress Review demo script](docs/progress_review_demo.md)
- Agent workflow diagram (`docs/architecture_workflow.md`, Week 12)

### Experiments and evaluation

- [SLM baseline comparison](docs/experiments/slm_baseline.md)
- [Extraction evaluation framework](docs/experiments/extraction_evaluation.md)
- [QLoRA smoke test](docs/experiments/qlora_smoke_test.md)
- [Fine-tuning pipeline and V1 evaluation](docs/experiments/finetuning_pipeline.md)
- [Multi-task QLoRA V2 and comparative evaluation](docs/experiments/finetuning_pipeline_v2.md)
- [Tool selection evaluation](docs/experiments/tool_selection_eval.md)
- [RAG experiments (RAG-E1, RAG-E2)](docs/experiments/rag_experiments.md)
- [Week 12 dev-set audit](docs/experiments/golden_dev_audit.md)
