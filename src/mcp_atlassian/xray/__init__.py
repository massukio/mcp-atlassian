"""Xray for Jira (Server/DC) support.

Ported from the SharkyND/mcp-atlassian fork. Unlike the fork, the Xray client
does not build its own HTTP session: it reuses the session of the already
validated per-request :class:`~mcp_atlassian.jira.JiraFetcher`, so it inherits
the Jira credentials, SSL settings, SSRF DNS pinning, credential host binding
and redirect checks that upstream applies to that session.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from atlassian.xray import Xray

if TYPE_CHECKING:
    from mcp_atlassian.jira import JiraFetcher


class XrayFetcher:
    """Thin wrapper exposing an ``atlassian.xray.Xray`` client as ``.xray``."""

    def __init__(self, jira_fetcher: JiraFetcher) -> None:
        config = jira_fetcher.config
        if getattr(config, "is_cloud", False):
            raise ValueError("Xray for Jira tools support Jira Server/Data Center only.")
        jira_api = jira_fetcher.jira
        self.config = config
        self.url = jira_api.url
        self.xray = Xray(
            url=jira_api.url,
            session=jira_api._session,
            verify_ssl=jira_api.verify_ssl,
            timeout=jira_api.timeout,
            cloud=False,
        )


__all__ = ["Xray", "XrayFetcher"]
