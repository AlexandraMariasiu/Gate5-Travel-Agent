import datetime as dt
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.trip import TripRequest

RESULTS_FORMAT_VERSION = "1.0"
ROOT = Path(__file__).resolve().parents[2]
EVAL_CASES_PATH = ROOT / "tests" / "extraction_eval_cases.json"


def _find_duplicates(ids: list[str]) -> list[str]:
    seen = set()
    duplicates = []
    for case_id in ids:
        if case_id in seen and case_id not in duplicates:
            duplicates.append(case_id)
        seen.add(case_id)
    return duplicates


class ExpectedTripRequest(TripRequest):
    # Rejects unknown keys, so a typo like "citty" in the expected output is caught
    model_config = ConfigDict(extra="forbid")


class ExtractionEvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(pattern=r"^EX\d{2}$")
    description: str
    tags: list[str] = []
    source: Optional[str] = None
    user_message: str = Field(min_length=1)
    expected: ExpectedTripRequest


class ExtractionEvalSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    cases: list[ExtractionEvalCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_case_ids(self):
        duplicates = _find_duplicates([case.case_id for case in self.cases])
        if duplicates:
            raise ValueError(f"Duplicate case_id values: {duplicates}")
        return self


class ExtractionCaseResult(BaseModel):
    # One model answer for one evaluation case
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    user_message: Optional[str] = None
    raw_output: Optional[str] = None
    parsed: Optional[TripRequest] = None
    json_valid: bool
    error: Optional[str] = None
    latency_seconds: Optional[float] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_consistency(self):
        if self.json_valid:
            if self.parsed is None:
                raise ValueError("json_valid is true, so parsed must be set")
            if self.error is not None:
                raise ValueError("json_valid is true, so error must be null")
        else:
            if self.parsed is not None:
                raise ValueError("json_valid is false, so parsed must be null")
            if not self.error:
                raise ValueError("json_valid is false, so error must explain the failure")
        return self


class ExtractionRun(BaseModel):
    # All results of one model run (saved as one JSON file per run)
    model_config = ConfigDict(extra="forbid")

    format_version: Literal["1.0"] = RESULTS_FORMAT_VERSION
    model: str = Field(min_length=1)
    run_at: dt.datetime
    cases_file: Optional[str] = None
    prompt_version: Optional[str] = None
    settings: dict[str, Any] = {}
    notes: Optional[str] = None
    results: list[ExtractionCaseResult] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_case_ids(self):
        duplicates = _find_duplicates([result.case_id for result in self.results])
        if duplicates:
            raise ValueError(f"Duplicate case_id values: {duplicates}")
        return self


def load_eval_set(path: Path = EVAL_CASES_PATH) -> ExtractionEvalSet:
    return ExtractionEvalSet.model_validate_json(Path(path).read_bytes())


def load_run(path: Path) -> ExtractionRun:
    return ExtractionRun.model_validate_json(Path(path).read_bytes())


def save_run(run: ExtractionRun, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(run.model_dump_json(indent=2), encoding="utf-8")
