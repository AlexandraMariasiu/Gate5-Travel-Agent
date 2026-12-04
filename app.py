import streamlit as st

from src.agent.controller import TravelAgentController
from src.places.place_service import get_place_details
from src.schemas import Activity, Day, Place, TripState

STATUS_COLORS = {
    "ok": "green",
    "needs_info": "orange",
    "unrealistic": "orange",
    "not_found": "orange",
    "refused": "red",
    "not_implemented": "gray",
    "error": "red",
}

# Simple outline icons instead of Streamlit's default colored avatars
AVATARS = {
    "user": ":material/person:",
    "assistant": ":material/location_on:",
}


# One controller for the whole app (it keeps no per-user data)
@st.cache_resource
def get_controller() -> TravelAgentController:
    return TravelAgentController()


# The TripState of this browser session, created on the first run
def get_state() -> TripState:
    if "trip_state" not in st.session_state:
        st.session_state.trip_state = TripState()
    return st.session_state.trip_state


# Small colored label with the detected intent and the reply status
def show_badge(message: dict) -> None:
    status = message.get("status", "")
    intent = message.get("intent", "")
    color = STATUS_COLORS.get(status, "gray")
    st.markdown(f":{color}[**{status}**] · intent: `{intent}`")


# Warnings and validation issues are always shown (one box each for errors and warnings), never hidden
def show_notes(message: dict) -> None:
    errors = []
    warnings = list(message.get("warnings", []))
    for issue in message.get("issues", []):
        text = f"**{issue['code']}**: {issue['message']}"
        if issue.get("severity") == "error":
            errors.append(text)
        else:
            warnings.append(text)

    if errors:
        st.error("\n".join(f"- {text}" for text in errors))
    if warnings:
        st.warning("\n".join(f"- {text}" for text in warnings))


# Draw one chat message (user or assistant)
def show_message(message: dict) -> None:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_badge(message)
            show_notes(message)


# Look up a verified place once and reuse it (places.json does not change while the app runs)
@st.cache_data
def find_place(provider: str, provider_id: str) -> Place | None:
    return get_place_details(provider, provider_id)


# Called when a pin checkbox changes: store the new value in TripState
def on_pin_change(day_number: int, activity_index: int, widget_key: str) -> None:
    get_state().set_pin(day_number, activity_index, st.session_state[widget_key])


# The honest labels shown under a stop
def stop_labels(activity: Activity) -> list[str]:
    labels = ["estimated duration & walking time"]
    if activity.note:
        labels.append(activity.note)
    return labels


# One stop: time, name with its source link, labels and a pin checkbox
def show_stop(day: Day, activity_index: int, activity: Activity) -> None:
    provider = getattr(activity.provider, "value", activity.provider)
    place = find_place(provider, activity.provider_id)

    name = activity.name
    if place is not None:
        name = f"[{activity.name}]({place.source_url})"
    st.markdown(f"**{activity.start}–{activity.end}** · {name}")
    st.caption(" · ".join(stop_labels(activity)))

    # TripState is the source of truth, so copy its value into the checkbox before drawing it
    widget_key = f"pin_{day.day_number}_{activity_index}_{provider}_{activity.provider_id}"
    st.session_state[widget_key] = activity.pinned
    st.checkbox(
        "Pin this stop",
        key=widget_key,
        on_change=on_pin_change,
        args=(day.day_number, activity_index, widget_key),
    )


# The day-by-day itinerary in the sidebar
def show_itinerary(state: TripState) -> None:
    with st.sidebar:
        st.header("Your itinerary")
        if state.trip is None:
            st.caption("No trip yet. Ask for one in the chat, e.g. “2 days in Rome, I love history”.")
            return

        st.caption(f"{state.trip.city} · {state.trip.pace.value} pace · {len(state.trip.days)} day(s)")
        for day in state.trip.days:
            title = f"Day {day.day_number}"
            if day.date:
                title += f" — {day.date.strftime('%a %d %b %Y')}"
            st.subheader(title)
            if not day.activities:
                st.caption("No stops planned for this day.")
            for activity_index, activity in enumerate(day.activities):
                show_stop(day, activity_index, activity)


# Send the user's text to the agent and store the reply in the state
def handle_user_text(state: TripState, user_text: str) -> None:
    state.add_user_message(user_text)
    show_message(state.messages[-1])
    with st.spinner("Planning..."):
        response = get_controller().handle(user_text, existing_trip=state.trip)
    state.apply_response(response)
    show_message(state.messages[-1])


def main() -> None:
    st.set_page_config(page_title="Gate5 Travel Agent", page_icon=":material/location_on:")
    st.title("Gate5 Travel Agent")
    st.caption("Plan a 1–3 day trip to Rome. Every place comes from our verified dataset.")

    state = get_state()
    for message in state.messages:
        show_message(message)

    user_text = st.chat_input("e.g. 2 relaxed days in Rome, I love history and food")
    if user_text:
        handle_user_text(state, user_text)

    # Drawn last so it already shows the trip from this turn's reply
    show_itinerary(state)


main()
