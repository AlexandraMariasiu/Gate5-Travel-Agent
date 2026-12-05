from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from src.schemas import Trip, TripRequest, ValidationIssue


class Intent(str, Enum):
    NEW_TRIP = "new_trip"
    GUIDE_QUESTION = "guide_question"
    EDIT_TRIP = "edit_trip"
    OUT_OF_SCOPE = "out_of_scope"


class ResponseStatus(str, Enum):
    OK = "ok"
    NEEDS_INFO = "needs_info"
    UNREALISTIC = "unrealistic"
    NOT_FOUND = "not_found"
    REFUSED = "refused"
    NOT_IMPLEMENTED = "not_implemented"
    ERROR = "error"


class AgentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Intent
    status: ResponseStatus
    message: str
    trip: Optional[Trip] = None
    request: Optional[TripRequest] = None
    issues: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
