"""Tests for the QNAP drop-in compatibility layer (fork tool contract).

The end-to-end tests run the real server stack in-process (FastMCPTransport)
against a local mock Jira HTTP server: real JiraFetcher, real tool wrappers,
real compat translation. No network access is needed.
"""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport

from mcp_atlassian import compat
from mcp_atlassian.jira.attachment_cache import AttachmentCache


class _MockJira(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def log_message(self, *args):  # silence
        pass

    def _send(self, code: int, payload) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        _MockJira.requests.append(
            {"method": "GET", "path": self.path, "auth": self.headers.get("Authorization")}
        )
        if self.path.startswith("/rest/api/2/myself"):
            self._send(200, {"name": "tester", "displayName": "Tester"})
        else:
            self._send(200, {})

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        _MockJira.requests.append(
            {
                "method": "POST",
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "atlassian_token": self.headers.get("X-Atlassian-Token"),
                "content_type": self.headers.get("Content-Type", ""),
                "body": body,
            }
        )
        if self.path.endswith("/attachments"):
            self._send(
                200,
                [{"id": "10001", "filename": "hello.txt", "size": 11, "mimeType": "text/plain"}],
            )
        else:
            self._send(404, {"errorMessages": ["not mocked"]})


@pytest.fixture
def mock_jira(monkeypatch, tmp_path):
    _MockJira.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockJira)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    for var in ("CONFLUENCE_URL", "ENABLED_TOOLS", "READ_ONLY_MODE", "TOOLSETS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("JIRA_URL", url)
    monkeypatch.setenv("JIRA_PERSONAL_TOKEN", "test-pat-not-secret")
    monkeypatch.setenv("MCP_ATLASSIAN_FILES_DIR", str(tmp_path))
    try:
        yield url
    finally:
        server.shutdown()


# ---------------------------------------------------------------------------
# Pure translation unit tests
# ---------------------------------------------------------------------------


def test_baseline_contract_is_complete():
    names = set(compat.baseline_schemas())
    assert len(names) == 105
    for expected in (
        "jira_upload_attachment",
        "jira_save_attachment_to_disk",
        "jira_list_cached_attachments",
        "jira_construct_download_endpoint",
        "jira_batch_get_changelogs",
        "xray_get_test_plans",
        "bitbucket_list_pull_requests",
    ):
        assert expected in names


def test_upload_attachment_schema_matches_fork():
    schema = compat.baseline_schemas()["jira_upload_attachment"]
    assert schema["required"] == ["issue_key", "filename", "content"]
    assert set(schema["properties"]) == {"issue_key", "filename", "content"}
    assert all(p["type"] == "string" for p in schema["properties"].values())


def test_renamed_arguments_are_translated():
    actual = {"properties": {"issue_key": {"type": "string"}, "body": {"type": "string"}}}
    args, fork = compat.translate_arguments(
        "jira_add_comment", {"issue_key": "A-1", "comment": "hi"}, actual
    )
    assert args == {"issue_key": "A-1", "body": "hi"}
    assert fork == {}


def test_object_argument_becomes_json_string():
    actual = {
        "properties": {
            "issue_key": {"type": "string"},
            "fields": {"type": "string"},
            "additional_fields": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        }
    }
    args, _ = compat.translate_arguments(
        "jira_update_issue",
        {"issue_key": "A-1", "fields": {"summary": "x"}, "additional_fields": {"labels": ["a"]}},
        actual,
    )
    assert json.loads(args["fields"]) == {"summary": "x"}
    assert json.loads(args["additional_fields"]) == {"labels": ["a"]}


def test_old_default_is_kept_when_upstream_changed_it():
    base_default = compat.baseline_schemas()["confluence_get_page_children"]["properties"][
        "expand"
    ]["default"]
    actual = {"properties": {"page_id": {"type": "string"}, "expand": {"type": "string", "default": "version,history"}}}
    args, _ = compat.translate_arguments("confluence_get_page_children", {"page_id": "1"}, actual)
    assert args["expand"] == base_default
    # An explicit value always wins.
    args, _ = compat.translate_arguments(
        "confluence_get_page_children", {"page_id": "1", "expand": "x"}, actual
    )
    assert args["expand"] == "x"


def test_sample_post_processing_truncates_content():
    text = json.dumps({"metadata": {"content": {"value": "a\nb\nc\nd", "format": "markdown"}}})
    out = json.loads(compat._sample_page(text, {"sample": 2}))
    assert out["metadata"]["content"]["value"] == "a\nb"
    assert compat._sample_page(text, {"sample": -1}) == text


def test_attachment_cache_is_scoped_per_owner():
    cache = AttachmentCache()
    key = cache.store("alice", "A-1", "f.txt", b"data", "text/plain")
    assert cache.get("alice", key)["content"] == b"data"
    assert cache.get("bob", key) is None
    assert cache.get_by_issue_and_filename("bob", "A-1", "f.txt") is None
    assert cache.list_for("bob") == []
    with pytest.raises(ValueError):
        cache.create_download_token("bob", "A-1", "f.txt")
    token = cache.create_download_token("alice", "A-1", "f.txt", ttl_minutes=1)
    assert cache.get_by_download_token(token["token"])["content"] == b"data"
    with pytest.raises(ValueError):
        cache.create_download_token("alice", "A-1", "f.txt", ttl_minutes=11)


# ---------------------------------------------------------------------------
# End-to-end through the real server against a mock Jira
# ---------------------------------------------------------------------------


async def _client():
    from mcp_atlassian.servers.main import main_mcp

    return Client(transport=FastMCPTransport(main_mcp))


@pytest.mark.anyio
async def test_tools_list_serves_baseline_schemas(mock_jira):
    async with await _client() as client:
        tools = {t.name: t for t in await client.list_tools()}
    baseline = compat.baseline_schemas()
    missing = set(baseline) - set(tools)
    assert not missing
    for name, schema in baseline.items():
        assert tools[name].inputSchema == schema, name


@pytest.mark.anyio
async def test_upload_attachment_base64_reaches_jira(mock_jira):
    payload = b"hello world"
    async with await _client() as client:
        result = await client.call_tool(
            "jira_upload_attachment",
            {
                "issue_key": "PROJ-1",
                "filename": "hello.txt",
                "content": base64.b64encode(payload).decode(),
            },
        )
    data = json.loads(result.content[0].text)
    assert data.get("success") is True, data
    posts = [r for r in _MockJira.requests if r["method"] == "POST"]
    assert len(posts) == 1
    post = posts[0]
    assert post["path"] == "/rest/api/2/issue/PROJ-1/attachments"
    assert post["auth"] == "Bearer test-pat-not-secret"
    assert post["atlassian_token"] == "no-check"
    assert "multipart/form-data" in post["content_type"]
    assert b'filename="hello.txt"' in post["body"]
    assert payload in post["body"]


@pytest.mark.anyio
async def test_upload_attachment_rejects_invalid_base64(mock_jira):
    async with await _client() as client:
        result = await client.call_tool(
            "jira_upload_attachment",
            {"issue_key": "PROJ-1", "filename": "x.bin", "content": "not base64!!"},
        )
    data = json.loads(result.content[0].text)
    assert data["success"] is False
    assert "base64" in data["error"]
    assert not [r for r in _MockJira.requests if r["method"] == "POST"]


@pytest.mark.anyio
async def test_save_attachment_to_disk_is_confined(mock_jira, tmp_path):
    from mcp_atlassian.jira.attachment_cache import LOCAL_OWNER, get_attachment_cache

    key = get_attachment_cache().store(LOCAL_OWNER, "PROJ-1", "a.txt", b"abc", "text/plain")
    async with await _client() as client:
        ok = await client.call_tool(
            "jira_save_attachment_to_disk", {"cache_key": key, "target_path": "out/a.txt"}
        )
        bad = await client.call_tool(
            "jira_save_attachment_to_disk", {"cache_key": key, "target_path": "/etc/evil.txt"}
        )
    assert json.loads(ok.content[0].text)["success"] is True
    assert (tmp_path / "out" / "a.txt").read_bytes() == b"abc"
    bad_data = json.loads(bad.content[0].text)
    assert bad_data["success"] is False
