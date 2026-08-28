# datacore/tools/registry.py
"""
Loads tool definitions from the standard package (``tools.json`` at the project root)
or from a bring-your-own toolset file. Mirrors datacore/personas/loader.py.

tools.json shape (dict keyed by tool name):

    {
      "web_search": {
        "description": "...",
        "parameters": { ...JSON Schema... },
        "domain": "web",
        "tags": ["search", "read"]
      },
      ...
    }
"""

import json
import os
from typing import Dict, List, Optional

from datacore.tools.schema import ToolDefinition


def _find_project_root(start_path: str) -> Optional[str]:
    """Find the project root by looking for webapp.py (same heuristic as personas loader)."""
    path = os.path.abspath(start_path)
    while True:
        if os.path.exists(os.path.join(path, "webapp.py")):
            return path
        parent = os.path.dirname(path)
        if parent == path:
            return None
        path = parent


def _load_raw(file_path: Optional[str] = None) -> Dict[str, dict]:
    """Load the raw tools dict from a given file or the project-root tools.json."""
    if file_path and os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)

    project_root = _find_project_root(os.getcwd()) or _find_project_root(__file__)
    if not project_root:
        raise FileNotFoundError("Could not find project root to locate tools.json.")

    tools_path = os.path.join(project_root, "tools.json")
    if not os.path.exists(tools_path):
        raise FileNotFoundError(f"tools.json not found at the project root: {tools_path}")

    with open(tools_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_tool(name: str, file_path: Optional[str] = None) -> ToolDefinition:
    """Retrieve a single tool definition by name."""
    raw = _load_raw(file_path)
    if name not in raw:
        raise ValueError(f"Tool '{name}' not found in tools file.")
    return ToolDefinition.from_dict(name, raw[name])


def list_tools(
    domain: Optional[str] = None,
    tags: Optional[List[str]] = None,
    file_path: Optional[str] = None,
) -> List[ToolDefinition]:
    """List tool definitions, optionally filtered by domain and/or tags (any-match)."""
    raw = _load_raw(file_path)
    out: List[ToolDefinition] = []
    for name, spec in raw.items():
        td = ToolDefinition.from_dict(name, spec)
        if domain and td.domain != domain:
            continue
        if tags and not (set(tags) & set(td.tags)):
            continue
        out.append(td)
    return out


def all_tool_names(file_path: Optional[str] = None) -> List[str]:
    """Return the names of all tools in the catalog."""
    return list(_load_raw(file_path).keys())


def load_toolset(path: str) -> List[ToolDefinition]:
    """Load a bring-your-own toolset from a JSON file in the standard tools.json shape."""
    raw = _load_raw(path)
    return [ToolDefinition.from_dict(name, spec) for name, spec in raw.items()]
