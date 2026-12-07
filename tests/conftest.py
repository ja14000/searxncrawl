"""Shared pytest fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _disable_browser_auto_install(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests offline: never download Chromium during a test run."""
    monkeypatch.setenv("PLAYWRIGHT_AUTO_INSTALL", "false")


@pytest.fixture(autouse=True)
def _clear_search_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests offline: a local .env must not activate search providers
    or route crawls to a remote browser."""
    for name in (
        "YDC_API_KEY", "SEARXNG_URL", "SEARXNG_USERNAME", "SEARXNG_PASSWORD",
        "SEARXNG_EXTRA_HEADERS", "SEARXNCRAWL_CDP_URL", "SEARXNCRAWL_STEALTH",
        "SEARXNCRAWL_UNDETECTED", "SEARXNCRAWL_PROXY", "SEARXNCRAWL_CRAWL_RETRIES",
        "SEARXNCRAWL_CRAWL_CONCURRENCY", "CRAWL4_AI_BASE_DIRECTORY",
    ):
        monkeypatch.delenv(name, raising=False)
