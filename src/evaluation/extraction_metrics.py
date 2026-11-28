import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Iterable, Literal, Optional, Sequence

from pydantic import BaseModel, ValidationError

from src.models.request_extractor import clean_response
from src.schemas.trip import TripRequest

from .results_format import (
    EVAL_CASES_PATH,
    ExtractionCaseResult,
    ExtractionEvalCase,
    ExtractionEvalSet,
    ExtractionRun,
    load_eval_set,
    load_run,
)

FIELDS = ("city", "days", "start_date", "interests", "pace", "budget")

FieldOutcome = Literal["correct", "wrong", "missing", "hallucinated", "invalid_json"]


def _format_validation_error(error: ValidationError) -> str:
    parts = []
    for detail in error.errors():
        location = ".".join(str(part) for part in detail["loc"]) or "<root>"
        parts.append(f"{location}: {detail['msg']}")
    return "; ".join(parts)


# Parse a raw model answer the same way extract_trip_request does
# Returns (TripRequest, None) or (None, error message)
def parse_model_output(raw_output: Optional[str]) -> tuple[Optional[TripRequest], Optional[str]]:
    if raw_output is None or not raw_output.strip():
        return None, "Empty response from the model"

    try:
        return TripRequest.model_validate_json(clean_response(raw_output)), None
    except ValidationError as error:
        return None, _format_validation_error(error)


# Build one result record from a raw model answer
# error is for requests that failed completely (timeout, LM Studio not running)
def make_case_result(
    case_id: str,
    raw_output: Optional[str],
    latency_seconds: Optional[float] = None,
    user_message: Optional[str] = None,
    error: Optional[str] = None,
) -> ExtractionCaseResult:
    if error is not None:
        return ExtractionCaseResult(
            case_id=case_id,
            user_message=user_message,
            raw_output=raw_output,
            json_valid=False,
            error=error,
            latency_seconds=latency_seconds,
        )

    parsed, parse_error = parse_model_output(raw_output)
    return ExtractionCaseResult(
        case_id=case_id,
        user_message=user_message,
        raw_output=raw_output,
        parsed=parsed,
        json_valid=parsed is not None,
        error=parse_error,
        latency_seconds=latency_seconds,
    )


def normalize_text(value: str) -> str:
    return " ".join(value.casefold().split())


# "Rome", " rome " and "Rome, Italy" all become "rome"
def normalize_city(city: Optional[str]) -> Optional[str]:
    if city is None:
        return None
    city = normalize_text(city.split(",")[0])
    return city or None


# Simple plural removal (museums -> museum, churches -> church, galleries -> gallery)
def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _interest_tokens(interest: str) -> frozenset[str]:
    return frozenset(_singular(word) for word in re.findall(r"[^\W_]+", interest.casefold()))


# Two interests match if the words of one are all in the other ("local food" and "food")
def _interests_match(first: frozenset[str], second: frozenset[str]) -> bool:
    return first <= second or second <= first


def _clean_interests(interests: Iterable[str]) -> list[tuple[str, frozenset[str]]]:
    cleaned = []
    for interest in interests:
        tokens = _interest_tokens(interest)
        if tokens:
            cleaned.append((interest, tokens))
    return cleaned


# Returns (expected interests not found, returned interests not expected, F1 score)
def compare_interests(expected: Iterable[str], predicted: Iterable[str]) -> tuple[list[str], list[str], float]:
    expected_items = _clean_interests(expected)
    predicted_items = _clean_interests(predicted)

    missing = [
        name for name, tokens in expected_items
        if not any(_interests_match(tokens, other) for _, other in predicted_items)
    ]
    extra = [
        name for name, tokens in predicted_items
        if not any(_interests_match(tokens, other) for _, other in expected_items)
    ]

    if not expected_items and not predicted_items:
        return missing, extra, 1.0
    if not expected_items or not predicted_items:
        return missing, extra, 0.0

    recall = (len(expected_items) - len(missing)) / len(expected_items)
    precision = (len(predicted_items) - len(extra)) / len(predicted_items)
    f1 = 0.0 if recall + precision == 0 else 2 * precision * recall / (precision + recall)
    return missing, extra, f1


CURRENCY_WORDS = {
    "eur": "eur", "euro": "eur", "euros": "eur",
    "usd": "usd", "dollar": "usd", "dollars": "usd",
    "gbp": "gbp", "pound": "gbp", "pounds": "gbp",
    "ron": "ron", "lei": "ron",
}
CURRENCY_SYMBOLS = {"€": "eur", "$": "usd", "£": "gbp"}
BUDGET_LEVELS = {
    "low": "low", "cheap": "low", "cheaply": "low", "inexpensive": "low",
    "affordable": "low", "tight": "low", "budget": "low", "frugal": "low",
    "medium": "medium", "moderate": "medium", "mid": "medium", "midrange": "medium",
    "average": "medium",
    "high": "high", "luxury": "high", "luxurious": "high", "expensive": "high",
    "premium": "high", "splurge": "high",
}


class BudgetInfo(BaseModel):
    amounts: tuple[str, ...] = ()
    currency: Optional[str] = None
    level: Optional[str] = None
    text: str


# "1,500" -> "1500", "150.00" -> "150"
def _normalize_amount(amount: str) -> str:
    amount = re.sub(r",(?=\d{3}(?!\d))", "", amount).replace(",", ".")
    try:
        value = float(amount)
    except ValueError:
        return amount
    return str(int(value)) if value.is_integer() else str(value)


# Split a budget text into amounts, currency and level (low / medium / high)
# For example "€300", "300 EUR" and "300 euros" all give amounts ("300",) and currency "eur"
def parse_budget(budget: str) -> BudgetInfo:
    text = normalize_text(budget)
    amounts = tuple(_normalize_amount(amount) for amount in re.findall(r"\d+(?:[.,]\d+)*", text))

    words = re.findall(r"[^\W\d_]+", text)
    currencies = {CURRENCY_WORDS[word] for word in words if word in CURRENCY_WORDS}
    currencies |= {code for symbol, code in CURRENCY_SYMBOLS.items() if symbol in text}
    currency = "/".join(sorted(currencies)) or None

    # "mid-range" is split into "mid" and "range", so it still counts as medium
    levels = {BUDGET_LEVELS[word] for word in words if word in BUDGET_LEVELS}
    level = levels.pop() if len(levels) == 1 else None

    return BudgetInfo(amounts=amounts, currency=currency, level=level, text=text)


# Compare amounts (and currency if both have one), otherwise the level, otherwise the text
def budgets_match(expected: str, predicted: str) -> bool:
    expected_info = parse_budget(expected)
    predicted_info = parse_budget(predicted)

    if expected_info.amounts:
        same_currency = (
            expected_info.currency is None
            or predicted_info.currency is None
            or expected_info.currency == predicted_info.currency
        )
        return predicted_info.amounts == expected_info.amounts and same_currency

    if expected_info.level is not None:
        return not predicted_info.amounts and predicted_info.level == expected_info.level

    return predicted_info.text == expected_info.text


def _is_empty(field: str, value) -> bool:
    if value is None:
        return True
    if field == "interests":
        return not _clean_interests(value)
    if isinstance(value, str):
        return not value.strip()
    return False


def _values_match(field: str, expected, predicted) -> bool:
    if field == "city":
        return normalize_city(expected) == normalize_city(predicted)
    if field == "interests":
        missing, extra, _ = compare_interests(expected, predicted)
        return not missing and not extra
    if field == "budget":
        return budgets_match(expected, predicted)
    return expected == predicted


# Classify one field as correct, wrong, missing or hallucinated
# pace always has a value, so a pace error is always "wrong"
def compare_field(field: str, expected: TripRequest, predicted: TripRequest) -> FieldOutcome:
    if field not in FIELDS:
        raise ValueError(f"Unknown field: {field}")

    expected_value = getattr(expected, field)
    predicted_value = getattr(predicted, field)
    expected_empty = _is_empty(field, expected_value)
    predicted_empty = _is_empty(field, predicted_value)

    if expected_empty and predicted_empty:
        return "correct"
    if predicted_empty:
        return "missing"
    if expected_empty:
        return "hallucinated"
    return "correct" if _values_match(field, expected_value, predicted_value) else "wrong"


class CaseScore(BaseModel):
    case_id: str
    json_valid: bool
    fields: dict[str, FieldOutcome]
    exact_match: bool
    interests_f1: Optional[float] = None
    missing_interests: list[str] = []
    extra_interests: list[str] = []
    latency_seconds: Optional[float] = None
    error: Optional[str] = None


class FieldStats(BaseModel):
    correct: int
    wrong: int
    missing: int
    hallucinated: int
    invalid_json: int
    accuracy: float
    accuracy_valid_only: Optional[float] = None


class ExtractionSummary(BaseModel):
    model: str
    total_cases: int
    json_valid_count: int
    json_valid_rate: float
    exact_match_rate: float
    overall_field_accuracy: float
    fields: dict[str, FieldStats]
    missing_field_count: int
    hallucinated_field_count: int
    mean_interests_f1: Optional[float] = None
    avg_latency_seconds: Optional[float] = None
    median_latency_seconds: Optional[float] = None
    unscored_case_ids: list[str] = []
    cases: list[CaseScore]


def score_case(case: ExtractionEvalCase, result: ExtractionCaseResult) -> CaseScore:
    if case.case_id != result.case_id:
        raise ValueError(f"Result {result.case_id} does not belong to case {case.case_id}")

    if not result.json_valid:
        return CaseScore(
            case_id=case.case_id,
            json_valid=False,
            fields={field: "invalid_json" for field in FIELDS},
            exact_match=False,
            latency_seconds=result.latency_seconds,
            error=result.error,
        )

    expected = case.expected
    predicted = result.parsed
    fields = {field: compare_field(field, expected, predicted) for field in FIELDS}
    missing, extra, f1 = compare_interests(expected.interests, predicted.interests)

    return CaseScore(
        case_id=case.case_id,
        json_valid=True,
        fields=fields,
        exact_match=all(outcome == "correct" for outcome in fields.values()),
        interests_f1=f1,
        missing_interests=missing,
        extra_interests=extra,
        latency_seconds=result.latency_seconds,
    )


def _require_items(items: Sequence, name: str) -> None:
    if not items:
        raise ValueError(f"No {name} to score")


def json_validity_rate(results: Sequence[ExtractionCaseResult]) -> float:
    _require_items(results, "results")
    return sum(result.json_valid for result in results) / len(results)


# Share of cases where the field is correct (invalid JSON counts as wrong)
# With valid_only=True only the cases with valid JSON are counted
def field_accuracy(scores: Sequence[CaseScore], field: str, valid_only: bool = False) -> Optional[float]:
    if field not in FIELDS:
        raise ValueError(f"Unknown field: {field}")
    _require_items(scores, "case scores")

    counted = [score for score in scores if score.json_valid] if valid_only else list(scores)
    if not counted:
        return None
    return sum(score.fields[field] == "correct" for score in counted) / len(counted)


# How many times each field got the given outcome (for example "missing")
def outcome_counts(scores: Iterable[CaseScore], outcome: FieldOutcome) -> dict[str, int]:
    counts = {field: 0 for field in FIELDS}
    for score in scores:
        for field, field_outcome in score.fields.items():
            if field_outcome == outcome:
                counts[field] += 1
    return counts


def average_latency(results: Iterable[ExtractionCaseResult]) -> Optional[float]:
    latencies = [result.latency_seconds for result in results if result.latency_seconds is not None]
    return statistics.fmean(latencies) if latencies else None


def median_latency(results: Iterable[ExtractionCaseResult]) -> Optional[float]:
    latencies = [result.latency_seconds for result in results if result.latency_seconds is not None]
    return statistics.median(latencies) if latencies else None


# Score every result of a run against its case from the evaluation set
# Cases without a result are listed in unscored_case_ids
def score_run(run: ExtractionRun, eval_set: ExtractionEvalSet) -> ExtractionSummary:
    cases = {case.case_id: case for case in eval_set.cases}
    unknown = [result.case_id for result in run.results if result.case_id not in cases]
    if unknown:
        raise ValueError(f"Results reference unknown case_id values: {unknown}")

    results = list(run.results)
    scores = [score_case(cases[result.case_id], result) for result in results]
    scored_ids = {result.case_id for result in results}

    fields = {}
    for field in FIELDS:
        counts = {
            outcome: sum(score.fields[field] == outcome for score in scores)
            for outcome in ("correct", "wrong", "missing", "hallucinated", "invalid_json")
        }
        fields[field] = FieldStats(
            **counts,
            accuracy=field_accuracy(scores, field),
            accuracy_valid_only=field_accuracy(scores, field, valid_only=True),
        )

    f1_scores = [score.interests_f1 for score in scores if score.interests_f1 is not None]
    total_correct = sum(stats.correct for stats in fields.values())

    return ExtractionSummary(
        model=run.model,
        total_cases=len(scores),
        json_valid_count=sum(score.json_valid for score in scores),
        json_valid_rate=json_validity_rate(results),
        exact_match_rate=sum(score.exact_match for score in scores) / len(scores),
        overall_field_accuracy=total_correct / (len(scores) * len(FIELDS)),
        fields=fields,
        missing_field_count=sum(outcome_counts(scores, "missing").values()),
        hallucinated_field_count=sum(outcome_counts(scores, "hallucinated").values()),
        mean_interests_f1=statistics.fmean(f1_scores) if f1_scores else None,
        avg_latency_seconds=average_latency(results),
        median_latency_seconds=median_latency(results),
        unscored_case_ids=[case_id for case_id in cases if case_id not in scored_ids],
        cases=scores,
    )


def _percent(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.0%}"


def _seconds(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.2f}s"


# Markdown table with one column per model
def format_summary_table(summaries: Sequence[ExtractionSummary]) -> str:
    rows = [
        ("Cases scored", [str(summary.total_cases) for summary in summaries]),
        ("JSON valid", [_percent(summary.json_valid_rate) for summary in summaries]),
        ("Exact match", [_percent(summary.exact_match_rate) for summary in summaries]),
        ("Field accuracy", [_percent(summary.overall_field_accuracy) for summary in summaries]),
    ]
    for field in FIELDS:
        rows.append((f"  {field}", [_percent(summary.fields[field].accuracy) for summary in summaries]))
    rows += [
        ("Missing fields", [str(summary.missing_field_count) for summary in summaries]),
        ("Hallucinated fields", [str(summary.hallucinated_field_count) for summary in summaries]),
        ("Interests F1", [_percent(summary.mean_interests_f1) for summary in summaries]),
        ("Avg latency", [_seconds(summary.avg_latency_seconds) for summary in summaries]),
        ("Median latency", [_seconds(summary.median_latency_seconds) for summary in summaries]),
    ]

    header = ["Metric"] + [summary.model for summary in summaries]
    widths = [max(len(header[0]), *(len(label) for label, _ in rows))]
    for index, name in enumerate(header[1:]):
        widths.append(max(len(name), *(len(values[index]) for _, values in rows)))

    def line(cells):
        return "| " + " | ".join(cell.ljust(width) for cell, width in zip(cells, widths)) + " |"

    lines = [line(header), "|" + "|".join("-" * (width + 2) for width in widths) + "|"]
    lines += [line([label, *values]) for label, values in rows]
    return "\n".join(lines)


# Usage: python -m src.evaluation.extraction_metrics results/extraction/qwen.json results/extraction/llama.json
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score saved extraction runs.")
    parser.add_argument("runs", nargs="+", type=Path, help="Run result JSON files (one per model)")
    parser.add_argument("--cases", type=Path, default=EVAL_CASES_PATH, help="Evaluation cases JSON file")
    parser.add_argument("--output", type=Path, help="Optional path to save the summaries as JSON")
    args = parser.parse_args(argv)

    eval_set = load_eval_set(args.cases)
    summaries = [score_run(load_run(path), eval_set) for path in args.runs]

    print(format_summary_table(summaries))
    for summary in summaries:
        if summary.unscored_case_ids:
            print(f"\n{summary.model}: no result for {', '.join(summary.unscored_case_ids)}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps([summary.model_dump(mode="json") for summary in summaries], indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
