"""Tool-contract compatibility with the previous QNAP jira-mcp deployment.

The previous deployment ran the SharkyND/massukio fork (based on upstream
v0.11.9). Clients (lapras plugin, VS Code) were written against its
``tools/list`` contract. This module keeps that contract on top of upstream:

* ``tools/list`` serves the frozen production ``inputSchema`` for every tool
  in :file:`baseline_tools.json` (descriptions and annotations stay
  upstream's).
* ``tools/call`` arguments written against the old schema are translated to
  what the upstream implementation accepts: renamed parameters, object values
  for parameters that upstream takes as JSON strings, and the old defaults
  where upstream changed them. Parameters that only the fork had are
  handled by :data:`POST_PROCESSORS`.

Set ``MCP_ATLASSIAN_COMPAT_SCHEMAS=false`` for upstream behaviour: upstream
schemas and defaults, and upstream's listing rules (no full catalogue for
requests without service headers, cloud-only tools hidden on Server/DC).
Renamed-parameter and object-to-JSON-string translation stays on; it only
accepts more inputs.
"""

from __future__ import annotations

import copy
import functools
import json
import logging
from collections.abc import Callable
from importlib import resources
from typing import Any

from mcp_atlassian.utils.env import is_env_truthy

logger = logging.getLogger("mcp-atlassian.compat")

COMPAT_SCHEMAS_ENV = "MCP_ATLASSIAN_COMPAT_SCHEMAS"

#: Old parameter name -> upstream parameter name, per tool.
ARG_RENAMES: dict[str, dict[str, str]] = {
    "jira_add_comment": {"comment": "body"},
    "confluence_add_comment": {"content": "body"},
    "jira_create_sprint": {"sprint_name": "name"},
    "jira_update_sprint": {"sprint_name": "name"},
}

#: Fork-only parameters consumed by a post-processor (removed before the call).
FORK_ONLY_ARGS: dict[str, tuple[str, ...]] = {
    "confluence_get_page": ("sample",),
}


@functools.cache
def baseline_schemas() -> dict[str, dict[str, Any]]:
    data = json.loads(
        resources.files(__package__).joinpath("baseline_tools.json").read_text("utf-8")
    )
    return data["tools"]


def compat_schemas_enabled() -> bool:
    return is_env_truthy(COMPAT_SCHEMAS_ENV, "true")


def is_baseline_tool(name: str) -> bool:
    return name in baseline_schemas()


def apply_baseline_schema(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Return the schema to list for ``name``."""
    if compat_schemas_enabled() and name in baseline_schemas():
        return copy.deepcopy(baseline_schemas()[name])
    return schema


def _types(prop: dict[str, Any]) -> set[str]:
    if "anyOf" in prop:
        return {t.get("type", "") for t in prop["anyOf"] if isinstance(t, dict)}
    t = prop.get("type")
    if isinstance(t, list):
        return set(t)
    return {t} if t else set()


def translate_arguments(
    name: str,
    arguments: dict[str, Any] | None,
    actual_schema: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate old-contract ``arguments`` for upstream's tool ``name``.

    Args:
        name: Registered tool name.
        arguments: Arguments as sent by the client.
        actual_schema: The upstream tool's real ``inputSchema``.

    Returns:
        ``(arguments_for_upstream, fork_only_arguments)``.
    """
    args = dict(arguments or {})
    baseline = baseline_schemas().get(name)
    if baseline is None:
        return args, {}
    actual_props: dict[str, Any] = (actual_schema or {}).get("properties", {}) or {}
    base_props: dict[str, Any] = baseline.get("properties", {}) or {}

    for old, new in ARG_RENAMES.get(name, {}).items():
        if old in args and new not in args:
            args[new] = args.pop(old)

    fork_only = {k: args.pop(k) for k in FORK_ONLY_ARGS.get(name, ()) if k in args}

    for key, value in list(args.items()):
        prop = actual_props.get(key)
        if prop is None:
            continue
        # Old schema took an object/array where upstream takes a JSON string.
        if isinstance(value, dict | list) and not (_types(prop) & {"object", "array"}):
            if "string" in _types(prop):
                args[key] = json.dumps(value, ensure_ascii=False)

    # Keep the old default where upstream changed it and the client relied on it
    # (only while the old schemas are served, since they advertise those defaults).
    for key, bprop in base_props.items() if compat_schemas_enabled() else ():
        if key in args or "default" not in bprop or key not in actual_props:
            continue
        if bprop["default"] is None and "default" not in actual_props[key]:
            continue
        if bprop["default"] != actual_props[key].get("default"):
            args[key] = copy.deepcopy(bprop["default"])

    return args, fork_only


def _truncate_lines(value: Any, n: int) -> Any:
    if isinstance(value, str):
        return "\n".join(value.splitlines()[:n])
    if isinstance(value, dict) and isinstance(value.get("value"), str):
        value = dict(value)
        value["value"] = "\n".join(value["value"].splitlines()[:n])
    return value


def _sample_page(result_text: str, fork_args: dict[str, Any]) -> str:
    """``confluence_get_page(sample=N)``: keep only the first N content lines."""
    sample = fork_args.get("sample", -1)
    try:
        sample = int(sample)
    except (TypeError, ValueError):
        return result_text
    if sample <= 0:
        return result_text
    try:
        data = json.loads(result_text)
    except ValueError:
        return _truncate_lines(result_text, sample)

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            return {
                k: (_truncate_lines(v, sample) if k == "content" else walk(v))
                for k, v in node.items()
            }
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return json.dumps(walk(data), indent=2, ensure_ascii=False)


#: Post-processors for tool results that depend on fork-only arguments.
POST_PROCESSORS: dict[str, Callable[[str, dict[str, Any]], str]] = {
    "confluence_get_page": _sample_page,
}


def post_process(name: str, result: Any, fork_args: dict[str, Any]) -> Any:
    """Apply the fork-only argument behaviour to a tool result in place."""
    processor = POST_PROCESSORS.get(name)
    if processor is None or not fork_args:
        return result
    content = getattr(result, "content", result)
    if isinstance(content, tuple | list):
        for item in content:
            text = getattr(item, "text", None)
            if isinstance(text, str):
                try:
                    item.text = processor(text, fork_args)
                except Exception:  # noqa: BLE001 - never fail the call here
                    logger.debug("compat post-processing failed", exc_info=True)
    return result
