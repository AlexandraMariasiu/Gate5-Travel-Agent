import argparse
from collections.abc import Sequence
from functools import partial

from src.rag.retrieval import retrieve_travel_notes

from .controller import TravelAgentController
from .edit_handler import make_edit_fn
from .itinerary_explainer import explain_itinerary
from .mcp_client import MCPToolClient
from .models import ResponseStatus
from .safety import check_input_safety


def _run_chat(ctrl: TravelAgentController) -> None:
    trip = None
    pending_request = None
    print("Gate5 Travel Agent (type 'quit' or press Enter to exit)")

    while True:
        try:
            msg = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if msg.casefold() in ("", "quit", "exit"):
            break

        res = ctrl.handle(msg, existing_trip=trip, existing_request=pending_request)
        print(f"[{res.intent.value} | {res.status.value}] {res.message}")
        for warning in res.warnings:
            print(f"  ! {warning}")
        if res.sources:
            print("  Sources:")
            for src in res.sources:
                url = src.get("source_url") or ""
                print(f"    - {src.get('title', 'Source')} ({src.get('source_type', '')}) {url}".strip())
        if res.status == ResponseStatus.NEEDS_INFO and res.request is not None:
            pending_request = res.request
        elif res.status not in (ResponseStatus.REFUSED, ResponseStatus.ERROR) and res.trip is not None:
            trip = res.trip
            pending_request = None
            for day in res.trip.days:
                date_str = f" ({day.date})" if day.date else ""
                print(f"  Day {day.day_number}{date_str}:")
                for act in day.activities:
                    note = f" ({act.note})" if act.note else ""
                    print(f"    {act.start}-{act.end} {act.name}{note}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate5 Travel Agent CLI")
    parser.add_argument(
        "--mcp",
        action="store_true",
        help="Run travel tools over the persistent FastMCP stdio server.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mcp:
        with MCPToolClient(prewarm=True) as client:
            ctrl = TravelAgentController.from_mcp_client(
                client,
                edit_fn=make_edit_fn(
                    search_fn=client.search_places,
                    validate_day_fn=client.validate_day,
                ),
                explain_fn=partial(explain_itinerary, retrieve_fn=client.search_travel_notes),
                safety_fn=check_input_safety,
            )
            _run_chat(ctrl)
        return

    _run_chat(
        TravelAgentController(
            edit_fn=make_edit_fn(),
            explain_fn=partial(explain_itinerary, retrieve_fn=retrieve_travel_notes),
            safety_fn=check_input_safety,
        )
    )


if __name__ == "__main__":
    main()
