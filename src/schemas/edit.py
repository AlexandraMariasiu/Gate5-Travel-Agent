from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict

from .trip import Pace


class EditAction(str, Enum):
    REPLACE_ACTIVITY = "replace_activity"
    ADD_ACTIVITY = "add_activity"
    REMOVE_ACTIVITY = "remove_activity"
    CHANGE_PACE = "change_pace"


class TimeSlot(str, Enum):
    MORNING = "morning"
    AFTERNOON = "afternoon"
    EVENING = "evening"


class EditRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: EditAction
    target_day: Optional[int] = None
    target_slot: Optional[TimeSlot] = None
    target_place: Optional[str] = None
    place_name: Optional[str] = None
    category: Optional[str] = None
    indoor: Optional[bool] = None
    near_place: Optional[str] = None
    new_pace: Optional[Pace] = None
    keep_pinned: bool = True