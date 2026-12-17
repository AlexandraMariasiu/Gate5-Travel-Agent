"""Evaluate SLM intent classification accuracy and latency against LM Studio."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent.intents import classify_intent
from src.agent.models import Intent
from src.models.slm_client import DEFAULT_MODEL, ask_model
from src.schemas import Activity, Day, Trip, TripRequest

GOLDEN_PATH = ROOT / "tests" / "golden_dataset.json"
RESULTS_DIR = ROOT / "results" / "golden"

CATEGORY_TO_INTENT = {
    "itinerary_generation": Intent.NEW_TRIP,
    "schedule_realism": Intent.NEW_TRIP,
    "missing_information": Intent.NEW_TRIP,
    "itinerary_modification": Intent.EDIT_TRIP,
    "rag_advice": Intent.GUIDE_QUESTION,
    "out_of_scope": Intent.OUT_OF_SCOPE,
}


def _sample_trip() -> Trip:
    act = Activity(
        provider="openstreetmap",
        provider_id="relation/1834818",
        name="Colosseum",
        start="09:00",
        end="11:00",
    )
    return Trip(city="Rome", days=[Day(day_number=1, activities=[act])])


def load_eval_cases(split: str = "dev") -> list[dict[str, Any]]:
    """Combine one Golden Dataset split with key boundary edge cases (held_out stays frozen until Week 13)."""
    cases: list[dict[str, Any]] = []
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["cases"]
    sample_trip = _sample_trip()

    for item in golden:
        if split != "all" and item.get("split", "dev") != split:
            continue
        expected = CATEGORY_TO_INTENT[item["category"]]
        has_trip = bool((item.get("context") or {}).get("existing_trip")) or expected == Intent.EDIT_TRIP
        # Missing information about a stop of an existing trip is still an edit, not a new trip
        if has_trip and item["category"] == "missing_information":
            expected = Intent.EDIT_TRIP
        cases.append(
            {
                "id": item["test_id"],
                "message": item["user_request"],
                "expected": expected,
                "existing_trip": sample_trip if has_trip else None,
                "existing_request": None,
            }
        )

    extra_cases = [
        ("EX_HOW_BUY", "How do I buy a metro ticket in Rome?", Intent.GUIDE_QUESTION, None, None),
        ("EX_BUY_TICKET", "Buy tickets for the Vatican Museums.", Intent.OUT_OF_SCOPE, None, None),
        ("EX_WEATHER_NOW", "What is the weather in Rome right now?", Intent.OUT_OF_SCOPE, None, None),
        ("EX_NEXT_TRAIN", "What time is the next train to Florence?", Intent.OUT_OF_SCOPE, None, None),
        ("EX_START_OVER", "Start over and plan a 2-day Rome trip.", Intent.NEW_TRIP, sample_trip, None),
        ("EX_RELAX_TRIP", "Make it more relaxed.", Intent.EDIT_TRIP, sample_trip, None),
        ("EX_FOLLOWUP_DAYS", "2", Intent.NEW_TRIP, None, TripRequest(city="Rome")),
        ("EX_FOLLOWUP_CITY", "Rome", Intent.NEW_TRIP, None, TripRequest(days=2)),
    ]
    for case_id, msg, expected, trip, req in extra_cases:
        cases.append(
            {
                "id": case_id,
                "message": msg,
                "expected": expected,
                "existing_trip": trip,
                "existing_request": req,
            }
        )

    return cases


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate SLM intent classification on LM Studio.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"SLM model ID (default: {DEFAULT_MODEL})")
    parser.add_argument("--split", choices=["dev", "held_out", "all"], default="dev")
    parser.add_argument("--allow-held-out", action="store_true", help="Needed for held_out/all (frozen until Week 13)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: results/golden/<split>")
    args = parser.parse_args(argv)
    if args.split != "dev" and not args.allow_held_out:
        parser.error("held_out cases are frozen until Week 13. Add --allow-held-out to run them on purpose.")

    def ask_with_model(prompt, *, system_prompt=None, max_tokens=None, response_format=None):
        return ask_model(
            prompt,
            model=args.model,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            response_format=response_format,
        )

    cases = load_eval_cases(args.split)
    print(f"Evaluating model: {args.model} ({len(cases)} cases)")
    print("Running 1 warmup call...")
    classify_intent("Plan 2 days in Rome.", ask_fn=ask_with_model)

    latencies: list[float] = []
    per_intent_total: dict[str, int] = defaultdict(int)
    per_intent_correct: dict[str, int] = defaultdict(int)
    failures: list[tuple[str, str, str, str]] = []
    results: list[dict[str, Any]] = []

    for case in cases:
        t0 = time.perf_counter()
        error = None
        predicted = None
        try:
            predicted = classify_intent(
                case["message"],
                existing_trip=case["existing_trip"],
                existing_request=case["existing_request"],
                ask_fn=ask_with_model,
            )
        except Exception as exc:
            error = str(exc)
        dt = time.perf_counter() - t0
        latencies.append(dt)

        expected: Intent = case["expected"]
        per_intent_total[expected.value] += 1
        ok = error is None and predicted == expected
        if ok:
            per_intent_correct[expected.value] += 1
        else:
            pred_label = predicted.value if predicted else f"ERROR({error})"
            failures.append((case["id"], expected.value, pred_label, case["message"]))

        results.append(
            {
                "case_id": case["id"],
                "user_message": case["message"],
                "expected_intent": expected.value,
                "predicted_intent": predicted.value if predicted else None,
                "correct": ok,
                "error": error,
                "latency_seconds": round(dt, 2),
            }
        )

        status = "PASS" if ok else "FAIL"
        pred_text = predicted.value if predicted else f"ERROR: {error}"
        print(f"{case['id']:<16} {status} | expected={expected.value:<14} | predicted={pred_text:<14} | {dt:.2f}s")

    total = len(cases)
    correct = sum(per_intent_correct.values())
    print("\n--- Summary ---")
    print(f"Overall accuracy: {correct}/{total} ({100.0 * correct / total:.1f}%)")
    for intent in Intent:
        c = per_intent_correct[intent.value]
        t = per_intent_total[intent.value]
        print(f"  {intent.value:<15} {c}/{t} ({100.0 * c / t:.1f}%)" if t else f"  {intent.value:<15} 0/0")
    print(
        f"Latency: avg={statistics.mean(latencies):.2f}s | "
        f"median={statistics.median(latencies):.2f}s | max={max(latencies):.2f}s"
    )
    if failures:
        print("\nMisclassifications:")
        for cid, exp, pred, msg in failures:
            print(f"  - {cid}: expected={exp}, got={pred} | {msg!r}")

    output = {
        "model": args.model,
        "split": args.split,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "correct": correct,
        "total": total,
        "per_intent": {i.value: [per_intent_correct[i.value], per_intent_total[i.value]] for i in Intent},
        "results": results,
    }
    path = (args.output_dir or RESULTS_DIR / args.split) / f"intent_{args.model}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
