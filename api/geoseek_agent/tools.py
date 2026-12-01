"""The four tools as JSON schemas, in the formats the common model APIs take. `Episode.call(name, args)` runs them."""

from __future__ import annotations

from typing import Any

from .guidance import MODALITIES

_AREA = {
    "east_km": {"type": "number", "description": "centre of the area, km east of the start point (negative = west)"},
    "north_km": {"type": "number", "description": "centre of the area, km north of the start point (negative = south)"},
    "width_km": {"type": "number", "description": "width of the area (west to east), km; 0.002 to 4000"},
    "height_km": {"type": "number", "description": "height of the area (south to north), km; 0.002 to 4000"},
}
_SENSOR = {"type": "string", "enum": MODALITIES}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_days",
        "description": "Which days have a picture over an area, per sensor, between two days (offsets from day 0). "
        "Free: it is a catalogue lookup, not a picture.",
        "parameters": {
            "type": "object",
            "properties": {
                "modalities": {"type": "array", "items": _SENSOR, "description": "the sensors to list"},
                **_AREA,
                "from_day": {"type": "integer", "description": "first day (offset from day 0; negative = before)"},
                "to_day": {"type": "integer", "description": "last day (offset from day 0)"},
            },
            "required": ["modalities", "east_km", "north_km", "width_km", "height_km", "from_day", "to_day"],
        },
    },
    {
        "name": "fetch_image",
        "description": "One picture: one sensor, one area, one day. Costs one picture of the budget if a picture "
        "comes back; nothing if not. A sensor already received, or already empty, for the same area and day is not "
        "asked again; a day the catalogue has no scene for is not asked.",
        "parameters": {
            "type": "object",
            "properties": {
                "modality": _SENSOR,
                **_AREA,
                "day": {"type": "integer", "description": "the day (offset from day 0; negative = before)"},
            },
            "required": ["modality", "east_km", "north_km", "width_km", "height_km", "day"],
        },
    },
    {
        "name": "view_map",
        "description": "The map: all pictures you have of one day, drawn together where they belong, over any area "
        "(the blue dot is the start point). Free: it shows only pictures you already received.",
        "parameters": {
            "type": "object",
            "properties": {
                **_AREA,
                "day": {"type": "integer", "description": "the day whose pictures are shown (offset from day 0)"},
                "modalities": {
                    "type": "array",
                    "items": _SENSOR,
                    "description": "sensors to show (default all); a sensor named later is drawn on top",
                },
            },
            "required": ["east_km", "north_km", "width_km", "height_km", "day"],
        },
    },
    {
        "name": "answer",
        "description": "Your final answer. It ends the case.",
        "parameters": {
            "type": "object",
            "properties": {
                "cause_class": {"type": "string", "description": "one of the cause options, or cannot_tell"},
                "location": {
                    "type": "object",
                    "description": "one point on the cause (required unless cannot_tell): either "
                    '{"east_km": E, "north_km": N}, or a pixel {"image": ID, "x": X, "y": Y} of a picture '
                    "(p1, p2, ...) "
                    "or of a map (m1, m2, ...); pixel (0, 0) is the top-left corner",
                    "properties": {
                        "east_km": {"type": "number"},
                        "north_km": {"type": "number"},
                        "image": {"type": "string"},
                        "x": {"type": "number"},
                        "y": {"type": "number"},
                    },
                },
                "day_from": {"type": "integer", "description": "the day of the cause (offset from day 0)"},
                "day_to": {
                    "type": "integer",
                    "description": "last day of a window, only when your pictures bracket the event "
                    "(default: day_from)",
                },
                "confidence": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "1 = a guess, 10 = certain",
                },
            },
            "required": ["cause_class", "day_from"],
        },
    },
]


def openai_tools() -> list[dict[str, Any]]:
    """For OpenAI-compatible chat APIs (OpenAI, vLLM, SGLang, ...): `tools=openai_tools()`."""
    return [{"type": "function", "function": t} for t in TOOLS]


def anthropic_tools() -> list[dict[str, Any]]:
    """For the Anthropic Messages API: `tools=anthropic_tools()`."""
    return [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in TOOLS]
