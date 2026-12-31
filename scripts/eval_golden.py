"""Run the travel agent on the Golden Dataset and score every answer with the 6 golden checks.

Week 12 uses only the `dev` split. The 7 `held_out` cases stay frozen until Week 13, so running them
needs the extra --allow-held-out flag.

    python scripts/eval_golden.py                                     # dev split, default model
    python scripts/eval_golden.py --model gate5-qwen2.5-3b-v1 --mcp   # same tools as the app
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent.controller import TravelAgentController
from src.agent.edit_handler import make_edit_fn
from src.agent.intents import classify_intent
from src.agent.itinerary_explainer import explain_itinerary
from src.agent.mcp_client import MCPToolClient
from src.agent.models import AgentResponse, Intent, ResponseStatus
from src.agent.safety import check_input_safety
from src.evaluation.golden_checks import CheckStatus, GoldenReport, evaluate_dataset, save_report
from src.models import slm_client
from src.models.edit_extractor import extract_edit_request
from src.models.request_extractor import extract_trip_request
from src.places.place_service import load_place_dataset, search_places
from src.rag.retrieval import retrieve_travel_notes
from src.schemas import Check, GoldenDataset, Place, Split
from src.validation.day_validator import validate_day

GOLDEN_PATH = ROOT / "tests" / "golden_dataset.json"
RESULTS_DIR = ROOT / "results" / "golden"
SPLIT_CHOICES = [Split.DEV.value, Split.HELD_OUT.value, "all"]

MARKS = {CheckStatus.PASS: "pass", CheckStatus.FAIL: "**FAIL**", CheckStatus.NOT_APPLICABLE: "n/a"}


class CaseRun(BaseModel):
    # What the agent really answered, so a failed check can be traced without running the case again
    model_config = ConfigDict(extra="forbid")

    test_id: str
    latency_seconds: float
    error: str | None = None
    response: AgentResponse


class GoldenRunReport(GoldenReport):
    # GoldenReport plus how the run was made, so save_report() writes everything in one file
    model: str
    split: str
    run_at: str
    mcp: bool
    explain: bool
    average_latency_seconds: float
    runs: list[CaseRun]


def filter_split(dataset: GoldenDataset, split: str) -> GoldenDataset:
    if split not in SPLIT_CHOICES:
        raise ValueError(f"Unknown split: {split}")
    if split == "all":
        return dataset
    cases = [case for case in dataset.cases if case.split.value == split]
    return dataset.model_copy(update={"cases": cases})


# The same controller as in the app, but every SLM call uses the chosen model
def build_controller(
    model: str,
    *,
    mcp_client: MCPToolClient | None = None,
    explain: bool = True,
) -> TravelAgentController:
    ask = partial(slm_client.ask_model, model=model)
    search_fn = mcp_client.search_places if mcp_client else search_places
    validate_fn = mcp_client.validate_day if mcp_client else validate_day
    retrieve_fn = mcp_client.search_travel_notes if mcp_client else retrieve_travel_notes

    kwargs: dict[str, Any] = {
        "safety_fn": partial(check_input_safety, ask_fn=ask),
        "classify_fn": partial(classify_intent, ask_fn=ask),
        "extract_fn": partial(extract_trip_request, model=model),
        "ask_model_fn": ask,
        "edit_fn": make_edit_fn(
            extract_fn=partial(extract_edit_request, model=model),
            search_fn=search_fn,
            validate_day_fn=validate_fn,
        ),
        "explain_fn": partial(explain_itinerary, retrieve_fn=retrieve_fn, ask_fn=ask) if explain else None,
    }
    if mcp_client:
        return TravelAgentController.from_mcp_client(mcp_client, **kwargs)
    return TravelAgentController(**kwargs)


# One independent turn per case. A crash is scored as an error answer, so the other cases still run
def run_cases(
    controller: Any,
    dataset: GoldenDataset,
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> list[CaseRun]:
    runs = []
    for case in dataset.cases:
        trip = case.context.existing_trip
        error = None
        start = clock()
        try:
            response = controller.handle(
                case.user_request,
                existing_trip=trip.model_copy(deep=True) if trip else None,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            response = AgentResponse(
                intent=Intent.EDIT_TRIP if trip else Intent.NEW_TRIP,
                status=ResponseStatus.ERROR,
                message=f"The agent crashed: {error}",
            )
        latency = round(clock() - start, 2)
        print(f"{case.test_id}  {response.intent.value:<14} {response.status.value:<12} {latency:6.1f}s", flush=True)
        runs.append(CaseRun(test_id=case.test_id, latency_seconds=latency, error=error, response=response))
    return runs


def build_report(
    dataset: GoldenDataset,
    runs: Sequence[CaseRun],
    places: Sequence[Place],
    *,
    model: str,
    split: str,
    mcp: bool = False,
    explain: bool = True,
) -> GoldenRunReport:
    base = evaluate_dataset(dataset, {run.test_id: run.response for run in runs}, places)
    latencies = [run.latency_seconds for run in runs]
    return GoldenRunReport(
        **base.model_dump(),
        model=model,
        split=split,
        run_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        mcp=mcp,
        explain=explain,
        average_latency_seconds=round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        runs=list(runs),
    )


def _quote(text: str, limit: int = 400) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


def format_markdown(report: GoldenRunReport) -> str:
    total = len(report.cases)
    passed = sum(case.passed for case in report.cases)
    latency = {run.test_id: run.latency_seconds for run in report.runs}
    answers = {run.test_id: run.response for run in report.runs}

    lines = [
        f"# Golden evaluation: {report.model} ({report.split})",
        "",
        f"- Passed: **{passed}/{total}** cases",
        f"- Run at: {report.run_at}",
        f"- Place dataset version: {report.place_dataset_version}",
        f"- Tools over MCP: {'yes' if report.mcp else 'no'}, SLM itinerary explanation: {'yes' if report.explain else 'no'}",
        f"- Average latency: {report.average_latency_seconds:.1f}s per case",
        "",
        "## Checks",
        "",
        "| Check | Passed | Failed | Not applicable |",
        "|---|---:|---:|---:|",
    ]
    for check in Check:
        counts = [
            result.status for case in report.cases for result in case.checks if result.check == check
        ]
        if counts:
            lines.append(
                f"| {check.value} | {counts.count(CheckStatus.PASS)} | {counts.count(CheckStatus.FAIL)} "
                f"| {counts.count(CheckStatus.NOT_APPLICABLE)} |"
            )

    lines += [
        "",
        "## Cases",
        "",
        "| Case | Category | Intent | Status | Latency | Result | Checks |",
        "|---|---|---|---|---:|---|---|",
    ]
    for case in report.cases:
        checks = ", ".join(f"{result.check.value}: {MARKS[result.status]}" for result in case.checks)
        lines.append(
            f"| {case.test_id} | {case.category.value} | {case.response_intent} | {case.response_status} "
            f"| {latency[case.test_id]:.1f}s | {'pass' if case.passed else '**FAIL**'} | {checks} |"
        )

    failures = [case for case in report.cases if not case.passed]
    lines += ["", "## Failures", ""]
    if not failures:
        lines.append("None.")
    for case in failures:
        lines += [f"### {case.test_id}", "", f"> {case.user_request}", ""]
        lines += [
            f"- {result.check.value}: {detail}"
            for result in case.checks
            if result.status == CheckStatus.FAIL
            for detail in result.details
        ]
        lines += [f"- Answer: {_quote(answers[case.test_id].message)}", ""]
    return "\n".join(lines).rstrip() + "\n"


# e.g. results/golden/dev/gate5-qwen2.5-3b-v1_mcp.json, so runs with other flags do not overwrite each other
def output_path(output_dir: Path, model: str, *, mcp: bool, explain: bool) -> Path:
    name = model + ("_mcp" if mcp else "") + ("" if explain else "_no-explain")
    return output_dir / f"{name}.json"


# LM Studio can answer with another loaded model when the name is unknown, so check the name first
def check_model_available(model: str) -> None:
    if model not in slm_client.MODELS:
        raise SystemExit(f"Unknown model: {model}. Supported models: {', '.join(slm_client.MODELS)}")
    try:
        available = [item.id for item in slm_client.client.with_options(timeout=5.0, max_retries=0).models.list()]
    except Exception as exc:
        raise SystemExit(f"LM Studio is not reachable at {slm_client.client.base_url} ({exc}).") from exc
    if model not in available:
        raise SystemExit(f"LM Studio has no model named '{model}'. Available: {', '.join(available) or 'none'}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the travel agent on the Golden Dataset.")
    parser.add_argument("--model", default=slm_client.DEFAULT_MODEL, help="LM Studio model (default: GATE5_SLM_MODEL)")
    parser.add_argument("--split", choices=SPLIT_CHOICES, default=Split.DEV.value)
    parser.add_argument("--allow-held-out", action="store_true", help="Needed for held_out/all (frozen until Week 13)")
    parser.add_argument("--mcp", action="store_true", help="Run the tools over the FastMCP stdio server, like the app")
    parser.add_argument("--no-explain", action="store_true", help="Skip the SLM itinerary explanation (faster)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: results/golden/<split>")
    args = parser.parse_args(argv)
    if args.split != Split.DEV.value and not args.allow_held_out:
        parser.error("held_out cases are frozen until Week 13. Add --allow-held-out to run them on purpose.")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    explain = not args.no_explain

    golden = GoldenDataset.model_validate_json(GOLDEN_PATH.read_bytes())
    place_dataset = load_place_dataset()
    if golden.place_dataset_version != place_dataset.version:
        raise SystemExit(
            f"The golden cases use places version {golden.place_dataset_version}, "
            f"but data/places.json is version {place_dataset.version}."
        )
    dataset = filter_split(golden, args.split)
    check_model_available(args.model)

    print(f"{args.model}: {len(dataset.cases)} {args.split} cases (mcp={args.mcp}, explain={explain})")
    # Load the model and the embeddings first, so they do not count in the first case's latency
    slm_client.ask_model("Reply with OK.", model=args.model)
    client = None
    try:
        if args.mcp:
            client = MCPToolClient(prewarm=True)
            client.start()
        else:
            retrieve_travel_notes("warm up")
        controller = build_controller(args.model, mcp_client=client, explain=explain)
        runs = run_cases(controller, dataset)
    finally:
        if client is not None:
            client.close()

    report = build_report(
        dataset, runs, place_dataset.places, model=args.model, split=args.split, mcp=args.mcp, explain=explain
    )
    path = output_path(args.output_dir or RESULTS_DIR / args.split, args.model, mcp=args.mcp, explain=explain)
    save_report(report, path)
    path.with_suffix(".md").write_text(format_markdown(report), encoding="utf-8")

    failed = [case.test_id for case in report.cases if not case.passed]
    print(f"\nPassed {len(report.cases) - len(failed)}/{len(report.cases)}. Failed: {', '.join(failed) or 'none'}")
    print(f"Saved {path} and {path.with_suffix('.md').name}")


if __name__ == "__main__":
    main()
