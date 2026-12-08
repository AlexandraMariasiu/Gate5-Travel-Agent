import json

from src.models.slm_client import ask_model, DEFAULT_MODEL
from src.models.request_extractor import clean_response


VALID_TOOLS = {
    "search_places",
    "get_place_details",
    "validate_day",
    "search_travel_notes",
    None,
}


TOOL_SELECTION_SYSTEM_PROMPT = """You are a tool selection assistant for Gate5, a travel planning application.

Select the most appropriate tool for the user's request.

Available tools:

- search_places: Find attractions by city, interests, category, indoor status or proximity.
- get_place_details: Retrieve recorded information about a specific attraction, including opening hours, coordinates and estimated visit duration.
- validate_day: Check an existing itinerary day for scheduling conflicts, walking time and opening hours.
- search_travel_notes: Retrieve general travel advice about transport, etiquette, safety and local recommendations.

Rules:
- Select exactly one tool when appropriate.
- Return null if essential information is missing.
- Return null for booking requests, live prices, current strikes or other real-time information.
- Do not answer the travel question.
- Do not execute any tool.
- Return only a valid JSON object with exactly one field: tool.

Example output format:
{"tool": "search_places"}

If no tool is appropriate:
{"tool": null}
"""


def parse_tool_selection(response):
    if not response or not response.strip():
        raise ValueError("Empty tool selection response")

    data = json.loads(clean_response(response))

    if not isinstance(data, dict) or set(data) != {"tool"}:
        raise ValueError("Invalid tool selection structure")

    tool = data["tool"]

    if tool is not None and not isinstance(tool, str):
        raise ValueError("Invalid tool selection type")

    if tool not in VALID_TOOLS:
        raise ValueError(f"Unknown tool: {tool}")

    return tool


def select_tool(user_message, model=DEFAULT_MODEL):
    response = ask_model(
        user_message,
        model,
        system_prompt=TOOL_SELECTION_SYSTEM_PROMPT,
    )

    return parse_tool_selection(response)

def build_mcp_tool_selection_prompt(tools: list[dict]) -> str:
    tool_definitions = json.dumps(
        tools,
        ensure_ascii=False,
        indent=2,
    )

    return f"""You are a tool selection assistant for Gate5, a travel planning application.

Select the most appropriate tool for the user's request.

Available MCP tools:

{tool_definitions}

Tool selection rules:
- Use search_places to discover attractions matching user preferences.
- Use get_place_details when the user asks for recorded details about a specific named attraction. Assume its provider and provider_id can be resolved by the application.
- Use validate_day to check an existing itinerary day for scheduling problems.
- Use search_travel_notes for general travel advice, transport, etiquette and safety.
- Return null for booking requests, live prices, current strikes, other real-time information or insufficient user information.
- Select exactly one tool when appropriate.
- Select the tool name only. Do not generate tool arguments.
- Do not execute any tool.
- Do not answer the travel question.
- Return only a valid JSON object with exactly one field: tool.

Example:
{{"tool": "search_places"}}

If no tool is appropriate:
{{"tool": null}}
"""