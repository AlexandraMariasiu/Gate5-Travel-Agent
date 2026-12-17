"""Evaluate SLM intent classification accuracy and latency against LM Studio."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.agent.intents import classify_intent
from src.agent.models import Intent
from src.models.slm_client import DEFAULT_MODEL, ask_model
from src.schemas import Activity, Day, Trip, TripRequest

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "tests" / "golden_dataset.json"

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


def load_eval_cases() -> list[dict[str, Any]]:
    """Combine Golden Dataset cases with key boundary edge cases."""
    cases: list[dict[str, Any]] = []
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["cases"]
    sample_trip = _sample_trip()

    for item in golden:
        expected = CATEGORY_TO_INTENT[item["category"]]
        has_trip = bool((item.get("context") or {}).get("existing_trip")) or expected == Intent.EDIT_TRIP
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
    args = parser.parse_args(argv)

    def ask_with_model(prompt, *, system_prompt=None, max_tokens=None, response_format=None):
        return ask_model(
            prompt,
            model=args.model,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            response_format=response_format,
        )

    cases = load_eval_cases()
    print(f"Evaluating model: {args.model} ({len(cases)} cases)")
    print("Running 1 warmup call...")
    classify_intent("Plan 2 days in Rome.", ask_fn=ask_with_model)

    latencies: list[float] = []
    per_intent_total: dict[str, int] = defaultdict(int)
    per_intent_correct: dict[str, int] = defaultdict(int)
    failures: list[tuple[str, str, str, str]] = []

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


if __name__ == "__main__":
    main()
