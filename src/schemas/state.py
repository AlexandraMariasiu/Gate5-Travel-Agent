from typing import Any, Optional

from pydantic import BaseModel, Field

from .trip import Activity, Trip, TripRequest


# Turn a value (enum, Pydantic model, dict, ...) into plain JSON-friendly data
def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "value"):
        return value.value
    return value


# The (provider, provider_id) key that identifies the place behind an activity
def _stop_key(activity: Activity) -> tuple[str, str]:
    return (_plain(activity.provider), activity.provider_id)


class TripState(BaseModel):
    """Everything the chat session remembers between turns (kept in st.session_state)."""

    request: Optional[TripRequest] = None
    trip: Optional[Trip] = None
    pinned_stops: list[tuple[str, str]] = Field(default_factory=list)
    messages: list[dict] = Field(default_factory=list)
    history: list[str] = Field(default_factory=list)

    # Record a message typed by the user
    def add_user_message(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})
        self.history.append("user_message")

    # Update the state from an AgentResponse (read by field name, so new fields like `sources` just work)
    def apply_response(self, response: Any) -> None:
        intent = _plain(response.intent)
        status = _plain(response.status)

        warnings = list(getattr(response, "warnings", None) or [])
        issues = []
        for issue in getattr(response, "issues", None) or []:
            issues.append(_plain(issue))
        sources = []
        for source in getattr(response, "sources", None) or []:
            sources.append(_plain(source))

        self.messages.append(
            {
                "role": "assistant",
                "content": response.message,
                "intent": intent,
                "status": status,
                "warnings": warnings,
                "issues": issues,
                "sources": sources,
            }
        )

        if response.request is not None:
            self.request = response.request
        if response.trip is not None:
            # A brand-new plan starts without pins; edits keep the pins the user set
            if intent == "new_trip":
                self.pinned_stops = []
            self.trip = response.trip
            self._sync_pins()

        self.history.append(f"{intent}:{status}")

    # An unexpected failure is kept in the chat like a normal reply, so it survives reruns
    def add_error_message(self, text: str) -> None:
        self.messages.append(
            {
                "role": "assistant",
                "content": text,
                "intent": "",
                "status": "error",
                "warnings": [],
                "issues": [],
                "sources": [],
            }
        )
        self.history.append("error")

    # Find one activity in the current trip by day number and position in that day
    def get_activity(self, day_number: int, activity_index: int) -> Activity:
        if self.trip is None:
            raise ValueError("There is no trip to pin stops in yet.")
        for day in self.trip.days:
            if day.day_number == day_number:
                if 0 <= activity_index < len(day.activities):
                    return day.activities[activity_index]
                raise ValueError(f"Day {day_number} has no stop number {activity_index}.")
        raise ValueError(f"The trip has no day {day_number}.")

    # Pin or unpin one stop; keeps Activity.pinned and pinned_stops in sync
    def set_pin(self, day_number: int, activity_index: int, pinned: bool) -> None:
        activity = self.get_activity(day_number, activity_index)
        key = _stop_key(activity)
        activity.pinned = pinned
        if pinned and key not in self.pinned_stops:
            self.pinned_stops.append(key)
            self.history.append(f"pin:{key[0]}:{key[1]}")
        if not pinned and key in self.pinned_stops:
            self.pinned_stops.remove(key)
            self.history.append(f"unpin:{key[0]}:{key[1]}")

    # Flip the pin of one stop and return its new value
    def toggle_pin(self, day_number: int, activity_index: int) -> bool:
        activity = self.get_activity(day_number, activity_index)
        self.set_pin(day_number, activity_index, not activity.pinned)
        return activity.pinned

    # True if the place is pinned somewhere in the trip
    def is_pinned(self, provider: str, provider_id: str) -> bool:
        return (_plain(provider), provider_id) in self.pinned_stops

    # Make Activity.pinned match pinned_stops and drop pins for places no longer in the trip
    def _sync_pins(self) -> None:
        in_trip = []
        for day in self.trip.days:
            for activity in day.activities:
                key = _stop_key(activity)
                if activity.pinned and key not in self.pinned_stops:
                    self.pinned_stops.append(key)
                activity.pinned = key in self.pinned_stops
                in_trip.append(key)

        kept = []
        for key in self.pinned_stops:
            if key in in_trip:
                kept.append(key)
        self.pinned_stops = kept

    # Start a new session: forget the trip, the request, pins and the chat
    def reset(self) -> None:
        self.request = None
        self.trip = None
        self.pinned_stops = []
        self.messages = []
        self.history = []

    # Save the whole state as a JSON string
    def to_json(self) -> str:
        return self.model_dump_json()

    # Load a state saved with to_json
    @classmethod
    def from_json(cls, text: str) -> "TripState":
        return cls.model_validate_json(text)
