# Gate5-Travel-Agent

## Prototype city

**Rome** (one city, trips of 1–3 days in v1).

## Repository structure

```
src/
  agent/        agent orchestration, intent routing, and guardrails
  evaluation/   extraction evaluation: results format and metrics
  models/       local SLM client and request extractor (Task 4)
  mcp_server.py FastMCP stdio server for the core travel tools
  places/       validated place search and geographic helpers
  planner/      basic itinerary generator (Task 5)
  rag/          RAG ingestion and ChromaDB retrieval (Task 2)
  schemas/      shared data structures (Place, Trip, Day, Activity, golden test case)
  validation/   itinerary schedule and place validation
  config.py     project settings (prototype city and RAG defaults)
data/           place data (Task 1) and RAG sources (Task 2)
scripts/        data collection scripts
tests/          golden dataset and unit tests
docs/           project documentation
  milestones/   project proposals, timeline and instructor feedback
  experiments/  model evaluation and fine-tuning documentation
  images/       documentation screenshots
notebooks/      training and experimental notebooks
results/        evaluation results and training metrics
```

## Documentation

### Project milestones

- [RFC](docs/milestones/RFC.docx)
- [Milestone 2 - Project Plan](docs/milestones/LLM%20Plan.docx)
- [Project timeline and task distribution](docs/milestones/tasks_and_timeline.md)
- [Milestone 1 feedback](docs/milestones/milestone1-feedback.md)
- [Milestone 2 feedback](docs/milestones/milestone2-feedback.md)

### Technical documentation

- [Shared data structures](docs/data_structures.md)
- [Local SLM setup](docs/model_setup.md)

### Experiments and evaluation

- [SLM baseline comparison](docs/experiments/slm_baseline.md)
- [Extraction evaluation framework](docs/experiments/extraction_evaluation.md)
- [QLoRA smoke test](docs/experiments/qlora_smoke_test.md)
- [Fine-tuning pipeline and V1 evaluation](docs/experiments/finetuning_pipeline.md)
- [Tool selection evaluation](docs/experiments/tool_selection_eval.md)

## Setup

```bash
pip install -r requirements.txt
```

## FastMCP tools

The four core travel tools are exposed over stdio for an MCP-compatible client:

```bash
python -m src.mcp_server
```

The server is designed to be started by an MCP client, which communicates with it
over standard input and output. Run its scripted client test with:

```bash
python -m pytest -v tests/test_mcp_server.py
```

## Collecting RAG sources

Collect clean, traceable Markdown travel documents for the prototype city (`Rome`) into `data/rag_sources/`:

```bash
# Collect all sources (skips existing files by default)
python scripts/collect_guides.py --city Rome --sources all

# Preview without writing files
python scripts/collect_guides.py --sources all --dry-run

# Refresh specific sources and overwrite existing Markdown files
python scripts/collect_guides.py --sources wikivoyage blogs reddit --overwrite
```

- **Sources**:
  - `wikivoyage` (`official_guide`) — Rome main guide and district pages via the MediaWiki API
  - `blogs` (`travel_blog`) — curated Rome neighborhood, food, transit, and rainy-day articles via `trafilatura` / `BeautifulSoup`
  - `reddit` (`community_forum`) — `r/ItalyTravel` and `r/rome` discussions (uses official Reddit OAuth when `REDDIT_CLIENT_ID` and `REDDIT_CLIENT_SECRET` are set, otherwise falls back to the public Arctic Shift archive API)
- **Outputs**: Markdown files with YAML frontmatter (`document_id`, `title`, `city`, `topic`, `source_type`, `source_url`, `updated_at`, `retrieved_at`, `license`) grouped under `data/rag_sources/<source_type>/`, indexed in `data/rag_sources/manifest.json`.
- **Options**: see `python scripts/collect_guides.py --help` (`--city`, `--output-dir`, `--sources`, `--min-reddit-score`, `--overwrite`, `--dry-run`).

## RAG ingestion & retrieval

Chunk the collected Markdown documents in `data/rag_sources/`, generate `all-MiniLM-L6-v2` embeddings, and store them in ChromaDB (`chroma_db/`):

```bash
# Build (or rebuild) the local ChromaDB index
python -m src.rag.ingestion --reset

# Query the top 4 matching chunks with traceable source metadata
python -m src.rag.retrieval "What should I know about getting around Rome?"
```

From Python:

```python
from src.rag.retrieval import search_travel_notes

results = search_travel_notes("What should I know about getting around Rome?")
```

## Extraction evaluation

Score saved model runs on `tests/extraction_eval_cases.json` (JSON validity, per-field accuracy, missing/hallucinated fields, latency):

```bash
python -m src.evaluation.extraction_metrics results/extraction/qwen2.5-3b-instruct.json results/extraction/llama-3.2-3b-instruct.json
```

The results file format and metric definitions are in [`docs/experiments/extraction_evaluation.md`](docs/experiments/extraction_evaluation.md).

## Agent controller

Run the end-to-end itinerary pipeline (intent routing, SLM extraction, verified place search, itinerary generation, allow-list check, and 1-shot validation repair) with LM Studio running `qwen2.5-3b-instruct`:

```bash
# Interactive chat loop
python -m src.agent
```

Or from Python:

```python
from src.agent import handle_request

response = handle_request("Plan a 2-day trip to Rome focused on history at a balanced pace.")
print(response.status, response.message)
```

## Chat UI (Streamlit)

A small local chat prototype on top of the agent controller.

1. Start LM Studio, load `qwen2.5-3b-instruct` and start the local server (`http://localhost:1234`).
2. From the repository root run:

```bash
streamlit run app.py
```

3. Open http://localhost:8501 and ask for a trip, e.g. "2 relaxed days in Rome from 15 December, I love history".

What you get:

- **Chat**: your messages, the assistant's replies, an intent/status badge and every warning (e.g. `HOURS_NOT_VERIFIED`).
- **Sidebar itinerary**: each stop's time, a link to its source, "estimated duration & walking time" / "hours not verified" labels and a pin checkbox (saved in `TripState` for later edits).
- **Sources**: travel-guide links (title, type, URL) under replies that have them.
- **New Trip / Reset** button, and a red banner if LM Studio is not running.

The session is kept in `TripState` (`src/schemas/state.py`) inside `st.session_state`.

## Running tests

```bash
python -m pytest -v
```

## Shared data formats

See [`docs/data_structures.md`](docs/data_structures.md). Do not change a shared format without telling the team.