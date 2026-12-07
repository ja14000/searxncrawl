from __future__ import annotations

from types import SimpleNamespace

import pytest

import crawler
from crawler.auth import ResolvedAuth


@pytest.mark.asyncio
async def test_crawl_page_async_forwards_dedup_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DummyCrawler:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def arun(self, url, config):
            return [SimpleNamespace(url=url)]

    captured: dict = {}

    def fake_builder(result, *, dedup_mode="exact"):
        captured["mode"] = dedup_mode
        return SimpleNamespace(status="success", request_url=result.url)

    monkeypatch.setattr(crawler, "AsyncWebCrawler", DummyCrawler)
    monkeypatch.setattr(crawler, "build_document_from_result", fake_builder)

    await crawler.crawl_page_async("https://example.com", dedup_mode="off")
    assert captured["mode"] == "off"


@pytest.mark.asyncio
async def test_crawl_pages_async_defaults_to_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []

    async def fake_crawl_page_async(
        url,
        *,
        config=None,
        dedup_mode="exact",
        auth=None,
        timeout=None,
    ):
        captured.append(dedup_mode)
        return SimpleNamespace(status="success", request_url=url)

    monkeypatch.setattr(crawler, "crawl_page_async", fake_crawl_page_async)

    docs = await crawler.crawl_pages_async(["https://a", "https://b"])

    assert len(docs) == 2
    assert captured == ["exact", "exact"]


def test_crawl_site_wrapper_forwards_dedup_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    async def fake_site_crawl(url, **kwargs):
        captured["mode"] = kwargs.get("dedup_mode")
        return SimpleNamespace(documents=[], errors=[], stats={})

    monkeypatch.setattr(crawler, "crawl_site_async", fake_site_crawl)

    result = crawler.crawl_site("https://example.com", dedup_mode="off")

    assert captured["mode"] == "off"
    assert result.documents == []


@pytest.mark.asyncio
async def test_crawl_pages_async_forwards_auth_to_crawl_page(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    captured: list[ResolvedAuth | None] = []

    storage_state = tmp_path / "state.json"
    storage_state.write_text("{}", encoding="utf-8")

    async def fake_crawl_page_async(
        url, *, config=None, dedup_mode="exact", auth=None, timeout=None
    ):
        captured.append(auth)
        return SimpleNamespace(status="success", request_url=url)

    monkeypatch.setattr(crawler, "crawl_page_async", fake_crawl_page_async)

    docs = await crawler.crawl_pages_async(
        ["https://a", "https://b"],
        auth={"storage_state": str(storage_state)},
    )

    assert len(docs) == 2
    resolved_items = [item for item in captured if isinstance(item, ResolvedAuth)]
    assert len(resolved_items) == 2
    assert [item.storage_state for item in resolved_items] == [
        str(storage_state),
        str(storage_state),
    ]


@pytest.mark.asyncio
async def test_crawl_page_async_routes_to_remote_cdp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SEARXNCRAWL_CDP_URL reaches the BrowserConfig instead of a local launch."""
    captured: dict = {}

    class DummyCrawler:
        def __init__(self, config=None):
            captured["config"] = config

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def arun(self, url, config):
            return [SimpleNamespace(url=url)]

    monkeypatch.setenv("SEARXNCRAWL_CDP_URL", "http://browser:9222")
    monkeypatch.setattr(crawler, "AsyncWebCrawler", DummyCrawler)
    monkeypatch.setattr(
        crawler,
        "build_document_from_result",
        lambda result, *, dedup_mode="exact": SimpleNamespace(
            status="success", request_url=result.url
        ),
    )

    await crawler.crawl_page_async("https://example.com")

    assert captured["config"].cdp_url == "http://browser:9222"
    assert captured["config"].cdp_cleanup_on_close is True


@pytest.mark.asyncio
async def test_crawl_page_async_uses_undetected_strategy(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """SEARXNCRAWL_UNDETECTED injects the UndetectedAdapter strategy."""
    from crawl4ai import UndetectedAdapter

    captured: dict = {}

    class DummyCrawler:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def arun(self, url, config):
            return [SimpleNamespace(url=url)]

    monkeypatch.setenv("SEARXNCRAWL_UNDETECTED", "true")
    monkeypatch.setenv("CRAWL4_AI_BASE_DIRECTORY", str(tmp_path))
    monkeypatch.setattr(crawler, "AsyncWebCrawler", DummyCrawler)
    monkeypatch.setattr(
        crawler,
        "build_document_from_result",
        lambda result, *, dedup_mode="exact": SimpleNamespace(
            status="success", request_url=result.url
        ),
    )

    await crawler.crawl_page_async("https://example.com")

    assert isinstance(captured["crawler_strategy"].adapter, UndetectedAdapter)
    assert captured["config"] is captured["crawler_strategy"].browser_config


@pytest.mark.asyncio
async def test_crawl_pages_async_concurrency_from_env(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """Batch concurrency follows SEARXNCRAWL_CRAWL_CONCURRENCY when unset."""
    import asyncio

    import crawler as crawler_module
    from crawler.document import CrawledDocument

    monkeypatch.setenv("SEARXNCRAWL_CRAWL_CONCURRENCY", "1")
    state = {"active": 0, "max": 0}

    async def fake_crawl(url: str, **kwargs) -> CrawledDocument:
        state["active"] += 1
        state["max"] = max(state["max"], state["active"])
        await asyncio.sleep(0.05)
        state["active"] -= 1
        return CrawledDocument(
            request_url=url, final_url=url, status="success", markdown="x"
        )

    monkeypatch.setattr(crawler_module, "crawl_page_async", fake_crawl)
    urls = [f"https://example.com/{i}" for i in range(4)]

    docs = await crawler_module.crawl_pages_async(urls, timeout=5)

    assert len(docs) == 4
    assert state["max"] == 1, "concurrency=1 must serialize batch crawls"

    monkeypatch.setenv("SEARXNCRAWL_CRAWL_CONCURRENCY", "4")
    state.update(active=0, max=0)

    docs = await crawler_module.crawl_pages_async(urls, timeout=5)

    assert state["max"] == 4, "concurrency=4 must run batch crawls in parallel"
