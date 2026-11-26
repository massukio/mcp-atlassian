"""Attachment tools from the SharkyND/massukio fork, on upstream internals.

Registers on ``jira_mcp`` (so the tools keep their ``jira_`` names):

* ``download_attachments`` (replaces upstream's) -- fork signature
  ``issue_key, target_dir, return_content``. ``return_content`` caches the
  files (per caller) for the resource templates and the helper tools below;
  ``target_dir`` saves on the server, confined to upstream's file root
  (``MCP_ATLASSIAN_FILES_DIR``, default ``~/.mcp-atlassian/files``).
* ``save_attachment_to_disk`` -- writes a cached file under the file root.
* ``list_cached_attachments`` -- the caller's cached files only.
* ``construct_download_endpoint`` -- short-lived ``/download/{token}`` URL.
* ``upload_attachment`` -- base64 upload (massukio commit 27c4348).
* resource templates ``jira://jira/attachments/{issue_key}/{filename}`` and
  ``jira://jira/attachment/{cache_key}/{filename}``.

Security differences from the fork are documented in
:mod:`mcp_atlassian.jira.attachment_cache` and in the tool docstrings.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
from typing import Annotated
from urllib.parse import quote, unquote

from fastmcp import Context
from pydantic import Field
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from mcp_atlassian.jira.attachment_cache import current_owner, get_attachment_cache
from mcp_atlassian.servers.async_utils import run_fetcher_call
from mcp_atlassian.servers.dependencies import get_jira_fetcher
from mcp_atlassian.servers.jira import jira_mcp
from mcp_atlassian.utils.decorators import check_write_access
from mcp_atlassian.utils.io import get_file_root, open_confined, validate_safe_path

logger = logging.getLogger("mcp-atlassian.server.jira_attachments_compat")

# Same bound upstream uses for inline attachment content.
UPLOAD_MAX_BYTES = 50 * 1024 * 1024


def _resource_uris(issue_key: str, filename: str, cache_key: str) -> dict[str, str]:
    encoded = quote(filename, safe="")
    return {
        "static_resource_uri": f"jira://jira/attachments/{issue_key}/{encoded}",
        "resource_uri": f"jira://jira/attachment/{cache_key}/{encoded}",
    }


def _external_base_url() -> str:
    """Base URL for ``/download/{token}`` links.

    ``MCP_SERVER_BASE_URL`` when set (operator controlled). Otherwise the
    request's own scheme/host as seen by the server; the fork's
    ``http://localhost:8932`` default is not useful on a shared server.
    """
    configured = os.environ.get("MCP_SERVER_BASE_URL", "").strip()
    if configured:
        return configured.rstrip("/")
    try:
        from fastmcp.server.dependencies import get_http_request

        request = get_http_request()
        return str(request.base_url).rstrip("/")
    except RuntimeError:
        return "http://localhost:8000"


# Replace upstream's download_attachments with the fork-compatible one.
jira_mcp.local_provider.remove_tool("download_attachments")


@jira_mcp.tool(
    tags={"jira", "read", "toolset:jira_attachments"},
    annotations={"title": "Download Attachments", "readOnlyHint": True},
)
async def download_attachments(
    ctx: Context,
    issue_key: Annotated[str, Field(description="Jira issue key (e.g., 'PROJ-123')")],
    target_dir: Annotated[
        str | None,
        Field(
            description=(
                "(Optional) Directory where attachments should be saved on the server. "
                "Preserves the legacy jira_download_attachments behavior."
            )
        ),
    ] = None,
    return_content: Annotated[
        bool | None,
        Field(
            description=(
                "(Optional) Cache attachments as MCP resources. Defaults to true when "
                "target_dir is omitted and false when target_dir is provided."
            )
        ),
    ] = None,
) -> str:
    """Download attachments from a Jira issue to disk, MCP resources, or both.

    With resource caching (default when ``target_dir`` is omitted) each
    attachment is readable for 10 minutes, by the caller only, via
    ``jira://jira/attachments/{issue_key}/{filename}``. ``target_dir`` is
    confined to the server's file root.

    Returns:
        JSON with ``success``, ``issue_key``, ``total``, ``downloaded`` (each
        with ``filename``, ``size`` and ``path`` and/or ``cache_key``,
        ``static_resource_uri``, ``resource_uri``, ``mime_type``) and
        ``failed``.
    """
    should_cache = return_content if return_content is not None else not target_dir
    if not target_dir and not should_cache:
        raise ValueError(
            "Either target_dir must be provided or return_content must be true."
        )
    jira = await get_jira_fetcher(ctx)
    result: dict = {"success": True, "issue_key": issue_key, "downloaded": [], "failed": []}
    by_name: dict[str, dict] = {}

    if target_dir:
        disk = await run_fetcher_call(
            jira.download_issue_attachments, issue_key=issue_key, target_dir=target_dir
        )
        if not disk.get("success"):
            return json.dumps(disk, indent=2, ensure_ascii=False)
        result["total"] = disk.get("total", len(disk.get("downloaded", [])))
        for item in disk.get("downloaded", []):
            entry = dict(item)
            by_name[entry.get("filename", "")] = entry
            result["downloaded"].append(entry)
        result["failed"].extend(disk.get("failed", []))
        if disk.get("message"):
            result["message"] = disk["message"]

    if should_cache:
        owner = current_owner()
        cache = get_attachment_cache()
        fetched = await run_fetcher_call(
            jira.get_issue_attachment_contents, issue_key=issue_key
        )
        if not fetched.get("success"):
            return json.dumps(fetched, indent=2, ensure_ascii=False)
        result.setdefault("total", fetched.get("total", 0))
        if not target_dir:
            result["failed"].extend(fetched.get("failed", []))
        for att in fetched.get("attachments", []):
            data = att.pop("data", b"") or b""
            filename = att.get("filename", "")
            mime_type = att.get("content_type") or "application/octet-stream"
            entry = by_name.get(filename)
            if entry is None:
                entry = {"filename": filename, "size": att.get("size", len(data))}
                result["downloaded"].append(entry)
            try:
                key = cache.store(owner, issue_key, filename, data, mime_type)
            except ValueError as e:
                if target_dir:
                    entry["resource_error"] = str(e)
                else:
                    result["downloaded"].remove(entry)
                    result["failed"].append({"filename": filename, "error": str(e)})
                continue
            entry.update(_resource_uris(issue_key, filename, key))
            entry["cache_key"] = key
            entry["mime_type"] = mime_type
    if not result["downloaded"] and not result["failed"]:
        result["message"] = result.get(
            "message", f"No attachments found for issue {issue_key}"
        )
    return json.dumps(result, indent=2, ensure_ascii=False)


@jira_mcp.resource("jira://attachments/{issue_key}/{filename}")
def get_attachment_by_issue_resource(issue_key: str, filename: str) -> bytes:
    """Serve a cached Jira attachment by issue key and filename (10-minute TTL).

    Only attachments cached by the same caller via jira_download_attachments
    are readable.
    """
    actual = unquote(filename).split("?")[0]
    item = get_attachment_cache().get_by_issue_and_filename(
        current_owner(), issue_key, actual
    )
    if not item:
        raise ValueError(
            f"Attachment '{actual}' for issue '{issue_key}' not found. It may have "
            "expired (10-minute TTL). Re-run download_attachments to refresh."
        )
    return item["content"]


@jira_mcp.resource("jira://attachment/{cache_key}/{filename}")
def get_attachment_resource(cache_key: str, filename: str) -> bytes:
    """Serve a cached Jira attachment by cache key (legacy URI)."""
    item = get_attachment_cache().get(current_owner(), cache_key)
    if not item:
        raise ValueError(
            f"Attachment not found. Cache key '{cache_key}' may have expired or is invalid."
        )
    return item["content"]


@jira_mcp.tool(tags={"jira", "utility", "toolset:jira_attachments"})
async def save_attachment_to_disk(
    ctx: Context,
    cache_key: Annotated[
        str,
        Field(description="The cache key from download_attachments response"),
    ],
    target_path: Annotated[
        str,
        Field(
            description="Full path on MCP SERVER filesystem (e.g., '/tmp/file.pdf' or 'C:/server/downloads/file.pdf')"
        ),
    ],
) -> str:
    """Save a cached attachment to the MCP SERVER's filesystem.

    WARNING: this writes on the SERVER, not on your machine. The path must be
    inside the server's file root (MCP_ATLASSIAN_FILES_DIR); relative paths
    resolve against it. Use the resource URIs from download_attachments to
    fetch a file to the client instead.
    """
    del ctx
    item = get_attachment_cache().get(current_owner(), cache_key)
    if not item:
        return json.dumps(
            {
                "success": False,
                "error": f"Attachment not found in cache. Cache key '{cache_key}' may have expired or is invalid.",
            },
            indent=2,
        )
    try:
        root = get_file_root()
        root.mkdir(parents=True, exist_ok=True)
        # Create missing parent directories (as the fork did) only inside the
        # root; open_confined re-checks every component without following links.
        validate_safe_path(target_path, root).parent.mkdir(parents=True, exist_ok=True)
        with open_confined(target_path, "wb", root) as fh:
            fh.write(item["content"])
            saved_to = fh.name
        return json.dumps(
            {
                "success": True,
                "filename": item["filename"],
                "saved_to": str(saved_to),
                "size_bytes": len(item["content"]),
                "issue_key": item["issue_key"],
            },
            indent=2,
        )
    except (ValueError, OSError) as e:
        logger.warning("save_attachment_to_disk refused: %s", e)
        return json.dumps({"success": False, "error": str(e)}, indent=2)


@jira_mcp.tool(tags={"jira", "utility", "toolset:jira_attachments"})
async def list_cached_attachments(ctx: Context) -> str:
    """List the attachments you have cached via jira_download_attachments.

    Each entry has a static_resource_uri (jira://jira/attachments/{issue_key}/{filename})
    readable in the MCP resource browser. Entries expire after 10 minutes and
    are only visible to the caller that cached them.
    """
    del ctx
    owner = current_owner()
    cache = get_attachment_cache()
    items = sorted(cache.list_for(owner), key=lambda i: i["created_at"], reverse=True)
    stats = cache.stats_for(owner)
    return json.dumps(
        {
            "cache_stats": {
                "total_items": stats["item_count"],
                "total_size_bytes": stats["total_size_bytes"],
                "total_size_mb": round(stats["total_size_bytes"] / (1024 * 1024), 2),
                "utilization_percent": stats["utilization_percent"],
                "ttl_minutes": cache.ttl_minutes,
            },
            "cached_attachments": [
                {
                    "cache_key": i["cache_key"],
                    "filename": i["filename"],
                    "issue_key": i["issue_key"],
                    "size_bytes": i["size"],
                    "mime_type": i["mime_type"],
                    **_resource_uris(i["issue_key"], i["filename"], i["cache_key"]),
                    "created_at": i["created_at"].isoformat(),
                    "expires_at": i["expires_at"].isoformat(),
                }
                for i in items
            ],
            "usage_instructions": {
                "open_in_browser": "Click static_resource_uri in the MCP resource browser",
                "images": "PNG/JPEG files render inline automatically",
                "expiry": "Resources expire after 10 minutes — re-run download_attachments to refresh",
            },
        },
        indent=2,
        ensure_ascii=False,
    )


@jira_mcp.tool(tags={"jira", "utility", "toolset:jira_attachments"})
async def construct_download_endpoint(
    ctx: Context,
    issue_key: Annotated[
        str,
        Field(description="Jira issue key for the cached attachment (e.g., 'PROJ-123')"),
    ],
    filename: Annotated[
        str,
        Field(
            description=(
                "Attachment filename exactly as returned by jira_download_attachments "
                "or list_cached_attachments."
            )
        ),
    ],
    ttl_minutes: Annotated[
        int,
        Field(
            description="Lifetime for the generated download URL in minutes.",
            default=5,
            ge=1,
            le=10,
        ),
    ] = 5,
) -> str:
    """Return a short-lived download URL for one of your cached Jira attachments.

    The attachment must be in your cache (jira_download_attachments with
    return_content=true). Anyone holding the URL can download that file until
    it expires (max 10 minutes).
    """
    del ctx
    info = get_attachment_cache().create_download_token(
        current_owner(), issue_key, filename, ttl_minutes
    )
    return json.dumps(
        {
            "download_url": f"{_external_base_url()}/download/{info['token']}",
            "expires_at": info["expires_at"].isoformat(),
            "issue_key": info["issue_key"],
            "filename": info["filename"],
            "mime_type": info["mime_type"],
            "instructions": (
                "Open the URL before it expires to download the cached attachment. "
                "If the URL has expired, generate a new one."
            ),
        },
        indent=2,
        ensure_ascii=False,
    )


@jira_mcp.tool(tags={"jira", "write", "toolset:jira_attachments"})
@check_write_access
async def upload_attachment(
    ctx: Context,
    issue_key: Annotated[str, Field(description="Jira issue key (e.g., 'PROJ-123')")],
    filename: Annotated[
        str,
        Field(description="Desired filename for the attachment (e.g., 'report.pdf')"),
    ],
    content: Annotated[
        str,
        Field(
            description=(
                "Base64-encoded file content. Use this tool when the MCP server "
                "runs remotely and cannot access client-side file paths."
            )
        ),
    ],
) -> str:
    """Upload a file attachment to a Jira issue using base64-encoded content.

    Designed for remote MCP deployments where the server cannot read
    client-side paths: the client base64-encodes the file and passes it here.
    """
    try:
        raw = base64.b64decode(content, validate=True)
    except (binascii.Error, ValueError) as e:
        return json.dumps(
            {"success": False, "error": f"Invalid base64 content: {e}"},
            indent=2,
            ensure_ascii=False,
        )
    if len(raw) > UPLOAD_MAX_BYTES:
        return json.dumps(
            {
                "success": False,
                "error": f"Attachment is {len(raw)} bytes; the limit is {UPLOAD_MAX_BYTES} bytes.",
            },
            indent=2,
            ensure_ascii=False,
        )
    jira = await get_jira_fetcher(ctx)
    try:
        result = await run_fetcher_call(
            jira.upload_attachment_from_content, issue_key, filename, raw
        )
    except Exception as e:
        logger.error("Error uploading attachment to %s: %s", issue_key, e)
        return json.dumps({"success": False, "error": str(e)}, indent=2, ensure_ascii=False)
    return json.dumps(result, indent=2, ensure_ascii=False)


async def download_endpoint(request: Request) -> Response:
    """Serve a cached attachment for a short-lived download token."""
    token = request.path_params.get("token")
    if not token:
        return JSONResponse({"error": "Download token is required"}, status_code=400)
    item = get_attachment_cache().get_by_download_token(token)
    if not item:
        return JSONResponse(
            {
                "error": (
                    "Invalid or expired download token. "
                    "Generate a new download URL and try again."
                )
            },
            status_code=403,
        )
    return Response(
        content=item["content"],
        media_type=item["mime_type"],
        headers={
            "Content-Disposition": "attachment; filename*=UTF-8''"
            + quote(item["filename"], safe=""),
            "Cache-Control": "private, max-age=0, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )
