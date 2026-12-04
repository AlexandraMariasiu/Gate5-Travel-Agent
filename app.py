import streamlit as st

from src.agent.controller import TravelAgentController
from src.schemas import TripState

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


main()
