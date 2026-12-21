"""Run from the repository root with python -m scripts.evaluate_v2 MODEL."""
import argparse
import json
from contextlib import redirect_stdout
from pathlib import Path

from scripts import compare_finetuned_models as extraction
from scripts import eval_tool_selection as tools
from scripts import eval_intent_classification as intent
from scripts import smoke_test_edit, smoke_test_rag
from src.models.slm_client import ask_model

ROOT = Path("results/finetuning/v2_evaluation")
MODELS = ("qwen2.5-3b-instruct", "gate5-qwen2.5-3b-v1", "gate5-qwen2.5-3b-v2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    model = parser.parse_args().model
    ex = ROOT / "extraction"
    ts = ROOT / "tool_selection"
    ic = ROOT / "intent_classification"
    smoke = ROOT / "smoke_tests"
    for folder in (ex, ts, ic, smoke):
        folder.mkdir(parents=True, exist_ok=True)

    dataset = extraction.load_eval_set()
    cases = json.loads(tools.DATASET_PATH.read_text())["cases"]
    with tools.MCPToolClient() as client:
        schemas = client.list_tools()
    schema_file = ts / "mcp_tools.json"
    if schema_file.exists() and json.loads(schema_file.read_text()) != schemas:
        raise RuntimeError("MCP schemas changed between runs.")
    tools.save_json(schema_file, schemas)
    prompt = tools.build_mcp_tool_selection_prompt(schemas)

    ask_model("Plan a trip to London.", model, system_prompt=extraction.EXTRACTION_SYSTEM_PROMPT)
    run = extraction.evaluate_model(model, dataset)
    extraction.save_run(run, ex / f"{model}.json")
    score = extraction.score_run(run, dataset)
    ask_model("Find museums in Florence.", model, system_prompt=prompt)
    selection = tools.evaluate_model(model, cases, prompt)
    tools.save_json(ts / f"{model}.json", selection)
    intent.main(["--model", model, "--split", "dev", "--output-dir", str(ic)])

    for label, script in (("edit", smoke_test_edit), ("rag", smoke_test_rag)):
        print("Running smoke test:", label)
        with (smoke / f"{label}_{model}.txt").open("w", encoding="utf-8") as log:
            with redirect_stdout(log):
                script.run_smoke(model)

    tools.save_json(ex / f"{model}_score.json", score.model_dump(mode="json"))
    available = [m for m in MODELS if (ex / f"{m}_score.json").exists()]
    scores = [type(score).model_validate_json((ex / f"{m}_score.json").read_text())
              for m in available]
    summaries = [tools.summarize(json.loads((ts / f"{m}.json").read_text()))
                 for m in available]
    tools.save_json(ts / "summary.json", summaries)
    report = ["# Gate5 V2 development comparison", "## Extraction",
              extraction.format_summary_table(scores), "## MCP tool selection",
              tools.format_table(summaries), "## Intent classification (dev + boundary cases)"]
    for name in available:
        result = json.loads((ic / f"intent_{name}.json").read_text())
        report.append(f"- {name}: {result['correct']}/{result['total']}")
    report.append("Review edit and RAG transcripts manually in smoke_tests/.")
    markdown = "\n\n".join(report) + "\n"
    (ROOT / "comparison.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
