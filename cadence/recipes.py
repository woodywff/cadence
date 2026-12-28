"""Precise recipe knowledge injected into the Cadence runtime.

Crafting recipes come from ``minecraft/recipes-1.19.json``, exported from
``minecraft-data``. ``mcData.recipes`` holds no smelting recipes, so the few
smelting facts the tech tree needs are a human-verified 1.19 table here.
Only entries relevant to the current inventory / focus are rendered, so the
prompt stays small. The coach cannot edit this channel: it is game data, not
book content, and v1 holds it identical across arms.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from cadence.playbook import MenuOption, Playbook

# Human-verified Minecraft 1.19 smelting facts (mcData.recipes has no furnace data).
SMELTING: tuple[dict[str, Any], ...] = (
    {"result": "iron_ingot", "count": 1, "ingredients": ["raw_iron"], "station": "furnace"},
    {"result": "charcoal", "count": 1, "ingredients": ["oak_log"], "station": "furnace"},
    {"result": "charcoal", "count": 1, "ingredients": ["spruce_log"], "station": "furnace"},
    {"result": "charcoal", "count": 1, "ingredients": ["birch_log"], "station": "furnace"},
    {"result": "charcoal", "count": 1, "ingredients": ["jungle_log"], "station": "furnace"},
    {"result": "charcoal", "count": 1, "ingredients": ["acacia_log"], "station": "furnace"},
    {"result": "charcoal", "count": 1, "ingredients": ["dark_oak_log"], "station": "furnace"},
)
FUEL_NOTE = "Furnace fuel: coal or charcoal; 1 coal smelts 8 items."


def _norm(name: str) -> str:
    """Collapse wood variants so six near-identical recipes render as one."""
    if name.endswith("_log"):
        return "log(any)"
    if name.endswith("_planks"):
        return "planks(any)"
    return name


def option_targets(option: MenuOption) -> set[str]:
    """Item / block names an option's ``done_when`` refers to."""
    out: set[str] = set()
    _walk(option.done_when, out)
    return out


def book_targets(book: Playbook) -> set[str]:
    """Union of every menu option's target names."""
    out: set[str] = set()
    for option in book.menu.values():
        _walk(option.done_when, out)
    return out


def _walk(node: Any, out: set[str]) -> None:
    """Collect names from item / item_any / block_nearby predicates."""
    if isinstance(node, dict):
        for key, arg in node.items():
            if key == "item":
                out.add(arg["name"])
            elif key == "item_any":
                out.update(arg["names"])
            elif key == "block_nearby":
                out.add(arg["name"])
            elif key in ("all", "any"):
                for child in arg:
                    _walk(child, out)
    elif isinstance(node, list):
        for child in node:
            _walk(child, out)


class RecipeKnowledge:
    """Name-based recipe table with a relevance filter.

    Attributes:
        recipes: Crafting entries (exported JSON) plus the smelting table.
    """

    def __init__(self, recipes: list[dict[str, Any]]) -> None:
        """Store crafting recipes and append the fixed smelting facts.

        Args:
            recipes: Entries with ``result``, ``count``, ``ingredients`` and
                either ``table`` (bool) or ``station`` (str).
        """
        self.recipes: list[dict[str, Any]] = []
        for entry in recipes:
            station = entry.get("station") or ("crafting table" if entry.get("table") else "inventory 2x2")
            self.recipes.append({**entry, "station": station})
        self.recipes.extend(SMELTING)

    @classmethod
    def load(cls, path: Path) -> RecipeKnowledge:
        """Read the exported crafting-recipe JSON.

        Args:
            path: Recipe table, normally ``minecraft/recipes-1.19.json``.

        Returns:
            The knowledge table.

        Raises:
            FileNotFoundError: If the export has not been run yet.
        """
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def text_for(
        self,
        inventory: dict[str, int],
        targets: set[str],
        focus_targets: set[str] | None = None,
        limit: int = 16,
    ) -> str:
        """Render recipes relevant to the inventory and the current focus.

        An entry is relevant when its result is a menu target and either an
        ingredient is already in the inventory or the result is what the current
        focus option aims for. Wood variants collapse into one line.

        Args:
            inventory: Current item counts.
            targets: All menu target names (from ``book_targets``).
            focus_targets: Target names of the option the Planner focused on.
            limit: Maximum number of recipe lines.

        Returns:
            Text block starting with ``Relevant recipes:``, or ``""`` if none.
        """
        focus_targets = focus_targets or set()
        lines: list[str] = []
        seen: set[tuple] = set()
        furnace_shown = False
        for entry in self.recipes:
            result = entry["result"]
            if result not in targets:
                continue
            ingredients = entry["ingredients"]
            have_any = any(inventory.get(name, 0) > 0 for name in ingredients)
            if not have_any and result not in focus_targets:
                continue
            counts = Counter(_norm(name) for name in ingredients)
            station = entry["station"]
            key = (result, entry["count"], tuple(sorted(counts.items())), station)
            if key in seen:
                continue
            seen.add(key)
            parts = " + ".join(f"{name} x{n}" for name, n in sorted(counts.items()))
            verb = "smelt" if station == "furnace" else "craft"
            lines.append(f"{verb} {result} x{entry['count']} <- {parts} ({station})")
            if station == "furnace" or result == "furnace":
                furnace_shown = True
            if len(lines) >= limit:
                break
        if not lines:
            return ""
        if furnace_shown:
            lines.append(FUEL_NOTE)
        return "Relevant recipes:\n" + "\n".join(lines)
