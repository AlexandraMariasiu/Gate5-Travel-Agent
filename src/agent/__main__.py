from .controller import TravelAgentController


def main() -> None:
    ctrl = TravelAgentController()
    trip = None
    print("Gate5 Travel Agent (type 'quit' or press Enter to exit)")

    while True:
        try:
            msg = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if msg.casefold() in ("", "quit", "exit"):
            break

        res = ctrl.handle(msg, existing_trip=trip)
        print(f"[{res.intent.value} | {res.status.value}] {res.message}")
        for warning in res.warnings:
            print(f"  ! {warning}")
        if res.trip:
            trip = res.trip
            for day in res.trip.days:
                date_str = f" ({day.date})" if day.date else ""
                print(f"  Day {day.day_number}{date_str}:")
                for act in day.activities:
                    note = f" ({act.note})" if act.note else ""
                    print(f"    {act.start}-{act.end} {act.name}{note}")


if __name__ == "__main__":
    main()
