"""Render bridge events into the text state that Planner and Jev read.

The Jev preflight (2026-11-24) showed rendered text discriminates better than a
raw JSON dump, so every decision-layer prompt builds on this renderer instead of
handing the model the event object. The field layout mirrors the Critic's
observation so all layers describe the world the same way.
"""

from __future__ import annotations

from typing import Any


def last_observe(events: list) -> dict[str, Any] | None:
    """Return the payload of the final ``observe`` event, or None."""
    for name, payload in reversed(events):
        if name == "observe":
            return payload
    return None


def inventory_of(events: list) -> dict[str, int]:
    """Item counts from the final observation."""
    payload = last_observe(events) or {}
    return dict(payload.get("inventory") or {})


def position_of(events: list) -> dict | None:
    """Position from the final observation."""
    payload = last_observe(events) or {}
    return (payload.get("status") or {}).get("position")


def health_of(events: list) -> float:
    """Health from the final observation; 20 when unknown."""
    payload = last_observe(events) or {}
    return float((payload.get("status") or {}).get("health", 20.0))


def blocks_of(events: list) -> list[str]:
    """Block names seen this step: voxels plus blockRecords, deduplicated."""
    seen: dict[str, None] = {}
    for _, payload in events:
        for block in payload.get("blockRecords") or []:
            seen.setdefault(block, None)
    payload = last_observe(events) or {}
    for block in payload.get("voxels") or []:
        seen.setdefault(block, None)
    return list(seen)


def render_text(events: list, chest_observation: str = "") -> str:
    """Render the final observation as the text state for Planner / Jev.

    Args:
        events: Events returned by one ``env.step`` (or a whole attempt).
        chest_observation: The Action agent's chest summary, if available.

    Returns:
        A compact text block; ``"(no observation)"`` when events carry none.
    """
    payload = last_observe(events)
    if payload is None:
        return "(no observation)"
    status = payload.get("status") or {}
    position = status.get("position") or {}
    inventory = payload.get("inventory") or {}
    blocks = blocks_of(events)
    lines = [
        f"Biome: {status.get('biome')}",
        f"Time: {status.get('timeOfDay')}",
        f"Nearby blocks: {', '.join(blocks) if blocks else 'None'}",
        f"Health: {float(status.get('health', 0)):.1f}/20",
        f"Hunger: {float(status.get('food', 0)):.1f}/20",
        f"Position: x={position.get('x', 0):.1f}, y={position.get('y', 0):.1f}, z={position.get('z', 0):.1f}",
        f"Equipment: {status.get('equipment')}",
        f"Inventory ({status.get('inventoryUsed', 0)}/36): {inventory if inventory else 'Empty'}",
    ]
    if chest_observation:
        lines.append(chest_observation.strip())
    problems = []
    for name, event in events:
        if name == "onError" and event.get("onError"):
            problems.append(f"JS error: {str(event['onError'])[:200]}")
        elif name == "onStuck":
            problems.append("Stuck: the bot stopped making progress while moving.")
    if problems:
        lines.append("Recent problems: " + " | ".join(problems))
    return "\n".join(lines)
