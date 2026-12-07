from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

import pytest

import crawler
from crawler import browser_setup


class FakeProcess:
    def __init__(self, returncode: int) -> None:
        self.returncode = returncode

    async def wait(self) -> int:
        await asyncio.sleep(0)
        return self.returncode


@pytest.fixture
def fake_exec(monkeypatch: pytest.MonkeyPatch):
    """Enable auto-install, reset module state and record subprocess calls."""
    monkeypatch.setenv("PLAYWRIGHT_AUTO_INSTALL", "true")
    monkeypatch.setattr(browser_setup, "_ensured", False)
    monkeypatch.setattr(browser_setup, "_lock", None)
    monkeypatch.setattr(browser_setup, "_lock_loop", None)
    calls: list[dict] = []
    state = {"returncode": 0, "error": None}

    async def create_subprocess_exec(*args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        if state["error"] is not None:
            raise state["error"]
        return FakeProcess(state["returncode"])

    monkeypatch.setattr(
        browser_setup.asyncio, "create_subprocess_exec", create_subprocess_exec
    )
    return SimpleNamespace(calls=calls, state=state)


@pytest.mark.parametrize("value", ["false", "0", "no", "off", " FALSE "])
def test_auto_install_disabled_values(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("PLAYWRIGHT_AUTO_INSTALL", value)
    assert browser_setup.auto_install_enabled() is False


@pytest.mark.parametrize("value", [None, "true", "1", "yes", ""])
def test_auto_install_enabled_by_default(
    monkeypatch: pytest.MonkeyPatch, value
) -> None:
    if value is None:
        monkeypatch.delenv("PLAYWRIGHT_AUTO_INSTALL", raising=False)
    else:
        monkeypatch.setenv("PLAYWRIGHT_AUTO_INSTALL", value)
    assert browser_setup.auto_install_enabled() is True


@pytest.mark.asyncio
async def test_runs_playwright_install_with_current_interpreter(fake_exec) -> None:
    await browser_setup.ensure_chromium()

    assert len(fake_exec.calls) == 1
    call = fake_exec.calls[0]
    assert call["args"] == (sys.executable, "-m", "playwright", "install", "chromium")
    # stdout must never be used: it carries the MCP stdio protocol.
    assert call["kwargs"]["stdout"] is sys.stderr
    assert call["kwargs"]["stderr"] is sys.stderr


@pytest.mark.asyncio
async def test_installs_only_once_per_process(fake_exec) -> None:
    await browser_setup.ensure_chromium()
    await browser_setup.ensure_chromium()

    assert len(fake_exec.calls) == 1


@pytest.mark.asyncio
async def test_concurrent_callers_share_one_install(fake_exec) -> None:
    await asyncio.gather(*(browser_setup.ensure_chromium() for _ in range(5)))

    assert len(fake_exec.calls) == 1


@pytest.mark.asyncio
async def test_disabled_does_not_start_subprocess(fake_exec, monkeypatch) -> None:
    monkeypatch.setenv("PLAYWRIGHT_AUTO_INSTALL", "false")

    await browser_setup.ensure_chromium()

    assert fake_exec.calls == []


@pytest.mark.asyncio
async def test_failed_install_raises_with_manual_hint_and_retries(fake_exec) -> None:
    fake_exec.state["returncode"] = 1

    with pytest.raises(browser_setup.BrowserSetupError) as excinfo:
        await browser_setup.ensure_chromium()
    assert "exit code 1" in str(excinfo.value)
    assert "playwright install chromium" in str(excinfo.value)

    # A failed attempt is not cached: the next call tries again.
    fake_exec.state["returncode"] = 0
    await browser_setup.ensure_chromium()
    assert len(fake_exec.calls) == 2


@pytest.mark.asyncio
async def test_missing_interpreter_raises_browser_setup_error(fake_exec) -> None:
    fake_exec.state["error"] = FileNotFoundError("python not found")

    with pytest.raises(browser_setup.BrowserSetupError, match="Could not start"):
        await browser_setup.ensure_chromium()


def test_retry_works_in_a_new_event_loop(fake_exec) -> None:
    """Sync wrappers use asyncio.run() per call; the lock must not leak loops."""
    fake_exec.state["returncode"] = 1
    with pytest.raises(browser_setup.BrowserSetupError):
        asyncio.run(browser_setup.ensure_chromium())

    fake_exec.state["returncode"] = 0
    asyncio.run(browser_setup.ensure_chromium())
    assert len(fake_exec.calls) == 2


@pytest.mark.asyncio
async def test_crawl_page_async_ensures_chromium_before_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    async def fake_ensure() -> None:
        order.append("ensure")

    class DummyCrawler:
        async def __aenter__(self):
            order.append("launch")
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def arun(self, url, config):
            return [SimpleNamespace(url=url)]

    monkeypatch.setattr(crawler, "ensure_chromium", fake_ensure)
    monkeypatch.setattr(crawler, "AsyncWebCrawler", DummyCrawler)
    monkeypatch.setattr(
        crawler,
        "build_document_from_result",
        lambda result, *, dedup_mode="exact": SimpleNamespace(
            status="success", request_url=result.url
        ),
    )

    await crawler.crawl_page_async("https://example.com")

    assert order == ["ensure", "launch"]


def test_cdp_url_from_env_reads_and_strips(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEARXNCRAWL_CDP_URL", raising=False)
    assert browser_setup.cdp_url_from_env() is None

    monkeypatch.setenv("SEARXNCRAWL_CDP_URL", "   ")
    assert browser_setup.cdp_url_from_env() is None

    monkeypatch.setenv("SEARXNCRAWL_CDP_URL", " http://browser:9222 ")
    assert browser_setup.cdp_url_from_env() == "http://browser:9222"


def test_build_browser_config_defaults_to_local_browser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SEARXNCRAWL_CDP_URL", raising=False)
    assert browser_setup.build_browser_config() is None


def test_build_browser_config_uses_remote_cdp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEARXNCRAWL_CDP_URL", "http://browser:9222")

    config = browser_setup.build_browser_config()

    assert config.cdp_url == "http://browser:9222"
    assert config.cdp_cleanup_on_close is True


def test_build_browser_config_keeps_storage_state_and_extras(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SEARXNCRAWL_CDP_URL", raising=False)

    config = browser_setup.build_browser_config(
        "/tmp/state.json", use_persistent_context=False
    )

    assert config.storage_state == "/tmp/state.json"
    assert config.use_persistent_context is False
    assert config.cdp_url is None


@pytest.mark.asyncio
async def test_ensure_chromium_skipped_when_cdp_url_set(fake_exec, monkeypatch) -> None:
    """A remote browser over CDP means there is no local Chromium to install."""
    monkeypatch.setenv("SEARXNCRAWL_CDP_URL", "http://browser:9222")

    await browser_setup.ensure_chromium()

    assert fake_exec.calls == []


def test_stealth_and_undetected_env_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEARXNCRAWL_STEALTH", raising=False)
    monkeypatch.delenv("SEARXNCRAWL_UNDETECTED", raising=False)
    assert browser_setup.stealth_enabled() is False
    assert browser_setup.undetected_enabled() is False

    # Stealth is the fork's switch for Patchright, so it enables undetected too.
    monkeypatch.setenv("SEARXNCRAWL_STEALTH", " true ")
    assert browser_setup.stealth_enabled() is True
    assert browser_setup.undetected_enabled() is True

    monkeypatch.delenv("SEARXNCRAWL_STEALTH")
    monkeypatch.setenv("SEARXNCRAWL_UNDETECTED", "0")
    assert browser_setup.undetected_enabled() is False

    monkeypatch.setenv("SEARXNCRAWL_UNDETECTED", "true")
    assert browser_setup.undetected_enabled() is True
    assert browser_setup.stealth_enabled() is False


def test_build_browser_config_stealth_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEARXNCRAWL_CDP_URL", raising=False)
    monkeypatch.setenv("SEARXNCRAWL_STEALTH", "true")

    config = browser_setup.build_browser_config()

    assert config.enable_stealth is True


def test_build_crawler_kwargs_plain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEARXNCRAWL_UNDETECTED", raising=False)

    assert browser_setup.build_crawler_kwargs(None) == {}

    cfg = browser_setup.build_browser_config(storage_state="/tmp/state.json")
    assert browser_setup.build_crawler_kwargs(cfg) == {"config": cfg}


def test_build_crawler_kwargs_undetected(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from crawl4ai import UndetectedAdapter

    # Stealth alone selects Patchright, the fork's stealth switch.
    monkeypatch.setenv("SEARXNCRAWL_STEALTH", "true")
    monkeypatch.setenv("CRAWL4_AI_BASE_DIRECTORY", str(tmp_path))

    cfg = browser_setup.build_browser_config()
    kwargs = browser_setup.build_crawler_kwargs(cfg)

    strategy = kwargs["crawler_strategy"]
    assert isinstance(strategy.adapter, UndetectedAdapter)
    assert strategy.browser_manager.use_undetected is True
    # The stealth config survives: crawl4ai keeps WebGL launch flags on.
    assert kwargs["config"] is cfg
    assert kwargs["config"].enable_stealth is True
    assert kwargs["logger"] is not None


@pytest.mark.asyncio
async def test_undetected_mode_installs_patchright_browsers(
    fake_exec, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Patchright pins its own Playwright fork and expects matching builds."""
    monkeypatch.setenv("SEARXNCRAWL_STEALTH", "true")

    await browser_setup.ensure_chromium()

    assert fake_exec.calls[0]["args"] == (
        sys.executable,
        "-m",
        "patchright",
        "install",
        "chromium",
    )


@pytest.mark.asyncio
async def test_failed_install_hint_matches_active_driver(
    fake_exec, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEARXNCRAWL_UNDETECTED", "true")
    fake_exec.state["returncode"] = 1

    with pytest.raises(browser_setup.BrowserSetupError) as excinfo:
        await browser_setup.ensure_chromium()

    assert "patchright install chromium" in str(excinfo.value)


def test_proxy_env_parses_into_browser_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEARXNCRAWL_PROXY", "http://1.2.3.4:8080")

    config = browser_setup.build_browser_config()

    assert config.proxy_config.server == "http://1.2.3.4:8080"
    assert config.proxy_config.username is None
    assert config.use_persistent_context is False


def test_proxy_with_credentials_forces_persistent_context(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chromium's --proxy-server flag cannot carry credentials; only the
    persistent-context launch path authenticates, even over an explicit
    caller-supplied use_persistent_context=False."""
    monkeypatch.setenv("SEARXNCRAWL_PROXY", "http://user:pass@1.2.3.4:8080")

    config = browser_setup.build_browser_config(use_persistent_context=False)

    assert config.proxy_config.username == "user"
    assert config.proxy_config.password == "pass"
    assert config.use_persistent_context is True


def test_socks5_proxy_without_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEARXNCRAWL_PROXY", "socks5://1.2.3.4:1080")

    config = browser_setup.build_browser_config()

    assert config.proxy_config.server == "socks5://1.2.3.4:1080"
    assert config.use_persistent_context is False


def test_proxy_ignored_with_warning_under_cdp(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("SEARXNCRAWL_CDP_URL", "http://browser:9222")
    monkeypatch.setenv("SEARXNCRAWL_PROXY", "http://1.2.3.4:8080")

    with caplog.at_level("WARNING", logger="crawler.browser_setup"):
        config = browser_setup.build_browser_config()

    assert config.cdp_url == "http://browser:9222"
    assert config.proxy_config is None
    assert "SEARXNCRAWL_PROXY is ignored" in caplog.text


def test_invalid_proxy_raises_browser_setup_error(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEARXNCRAWL_PROXY", "not-a-proxy")

    with pytest.raises(
        browser_setup.BrowserSetupError, match="Invalid SEARXNCRAWL_PROXY"
    ):
        browser_setup.build_browser_config()


def test_socks5h_normalized_to_socks5(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chromium rejects socks5h:// but its socks5:// already resolves DNS
    remotely, so the schemes are equivalent and must not fail at launch."""
    monkeypatch.setenv("SEARXNCRAWL_PROXY", "socks5h://1.2.3.4:1080")

    config = browser_setup.build_browser_config()

    assert config.proxy_config.server == "socks5://1.2.3.4:1080"


def test_socks_with_credentials_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chromium cannot authenticate SOCKS; fail at config time, not launch."""
    monkeypatch.setenv("SEARXNCRAWL_PROXY", "socks5h://user:pass@1.2.3.4:1080")

    with pytest.raises(
        browser_setup.BrowserSetupError, match="cannot authenticate SOCKS"
    ):
        browser_setup.build_browser_config()


def test_socks5_without_credentials_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEARXNCRAWL_PROXY", "socks5://1.2.3.4:1080")

    config = browser_setup.build_browser_config()

    assert config.proxy_config.server == "socks5://1.2.3.4:1080"
    assert config.use_persistent_context is False
