"""Make sure Playwright's Chromium is available before a browser is launched.

``pip install`` / ``uvx`` only install the Playwright Python package, not the
browser binaries. Without them every crawl fails with Playwright's
"please run playwright install" message. To make zero-setup runs such as
``uvx --from searxncrawl crawl-mcp`` work, :func:`ensure_chromium` runs
``python -m playwright install chromium`` — or Patchright's matching
installer in stealth/undetected mode — once per process before the first
browser launch. The command is idempotent: if the matching Chromium build is
already present (Docker image, earlier run) it returns in about a second.

Set ``PLAYWRIGHT_AUTO_INSTALL=false`` to disable the automatic download, e.g.
on machines without internet access where browsers are provisioned separately.

With ``SEARXNCRAWL_CDP_URL`` set, crawls connect to a remote or existing
Chromium over CDP instead of launching a local browser (see
:func:`build_browser_config`); the automatic install is skipped in that mode.

Set ``SEARXNCRAWL_PROXY`` to route crawl traffic through an HTTP, HTTPS or
SOCKS5 proxy (see :func:`proxy_from_env`).
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Any

from crawl4ai import BrowserConfig, ProxyConfig, UndetectedAdapter
from crawl4ai.async_crawler_strategy import AsyncPlaywrightCrawlerStrategy
from crawl4ai.async_logger import AsyncLogger

LOGGER = logging.getLogger(__name__)

AUTO_INSTALL_ENV = "PLAYWRIGHT_AUTO_INSTALL"
CDP_URL_ENV = "SEARXNCRAWL_CDP_URL"
STEALTH_ENV = "SEARXNCRAWL_STEALTH"
UNDETECTED_ENV = "SEARXNCRAWL_UNDETECTED"
PROXY_ENV = "SEARXNCRAWL_PROXY"
_FALSY = {"0", "false", "no", "off"}

def _install_module() -> str:
    """Return the browser installer matching the driver that will launch.

    Patchright is a Playwright fork that pins its own driver version and
    expects the matching browser builds, so stealth/undetected mode must
    provision with Patchright's installer instead of Playwright's.
    """
    return "patchright" if undetected_enabled() else "playwright"


def manual_install_hint() -> str:
    """Return the manual-install hint for the active browser installer."""
    module = _install_module()
    return (
        f"Install it manually with 'python -m {module} install chromium' in the "
        f"environment that runs searxNcrawl (with uvx: "
        f"'uvx --from searxncrawl {module} install chromium'). "
        "On Linux, add '--with-deps' to also install the required system libraries."
    )

_lock: asyncio.Lock | None = None
_lock_loop: asyncio.AbstractEventLoop | None = None
_ensured = False


class BrowserSetupError(RuntimeError):
    """Raised when browser setup fails (bad configuration or failed install)."""


def auto_install_enabled() -> bool:
    """Return whether the automatic Chromium install is enabled."""
    return os.getenv(AUTO_INSTALL_ENV, "true").strip().lower() not in _FALSY


def cdp_url_from_env() -> str | None:
    """Return the remote CDP endpoint from ``SEARXNCRAWL_CDP_URL``, or None.

    Accepts ``http://host:port`` or ``ws://host:port/devtools/browser/<id>``;
    whitespace-only values count as unset.
    """
    return os.getenv(CDP_URL_ENV, "").strip() or None


def proxy_from_env() -> ProxyConfig | None:
    """Return the crawl proxy from ``SEARXNCRAWL_PROXY``, or None.

    Accepts the formats understood by :meth:`crawl4ai.ProxyConfig.from_string`:
    ``http://ip:port``, ``http://user:pass@ip:port``, ``socks5://ip:port``
    and ``ip:port:user:pass``. Whitespace-only values count as unset.

    ``socks5h://`` is accepted and normalized to ``socks5://``: Chromium
    rejects the ``socks5h`` scheme outright (``ERR_NO_SUPPORTED_PROXIES``),
    but its ``socks5://`` already resolves DNS remotely — the proxy receives
    the hostname, not an IP — so the schemes are equivalent here.

    SOCKS proxies with credentials are rejected: Chromium cannot authenticate
    SOCKS4/SOCKS5 (Playwright fails the launch with
    "Browser does not support socks5 proxy authentication"); use an HTTP
    proxy when credentials are required.

    Raises:
        BrowserSetupError: If the value cannot be parsed, or pairs SOCKS
            credentials Chromium cannot use.
    """
    value = os.getenv(PROXY_ENV, "").strip()
    if not value:
        return None
    try:
        proxy = ProxyConfig.from_string(value)
    except ValueError as exc:
        raise BrowserSetupError(f"Invalid {PROXY_ENV} value {value!r}: {exc}") from exc
    server = proxy.server.lower()
    if server.startswith("socks5h://"):
        proxy.server = "socks5://" + proxy.server[len("socks5h://"):]
        server = "socks5://"
    if server.startswith(("socks4://", "socks5://")) and (
        proxy.username or proxy.password
    ):
        raise BrowserSetupError(
            f"{PROXY_ENV}: Chromium cannot authenticate SOCKS proxies; "
            "use an HTTP proxy with credentials or an unauthenticated SOCKS "
            "proxy (e.g. IP-allowlisted)"
        )
    return proxy


def _env_flag(name: str) -> bool:
    """Return whether an opt-in environment flag is set to a truthy value."""
    value = os.getenv(name, "").strip().lower()
    return bool(value) and value not in _FALSY


def stealth_enabled() -> bool:
    """Whether ``SEARXNCRAWL_STEALTH`` enables playwright-stealth patches."""
    return _env_flag(STEALTH_ENV)


def undetected_enabled() -> bool:
    """Whether crawls use the Patchright driver instead of Playwright.

    ``SEARXNCRAWL_UNDETECTED`` or ``SEARXNCRAWL_STEALTH`` both select it: in
    this fork, stealth means Patchright's driver-level evasion, which
    crawl4ai 0.9.x does not combine with playwright-stealth.
    """
    return _env_flag(UNDETECTED_ENV) or _env_flag(STEALTH_ENV)


def build_browser_config(
    storage_state: str | None = None, **extra: Any
) -> BrowserConfig | None:
    """Build the Crawl4AI ``BrowserConfig`` shared by page and site crawls.

    With ``SEARXNCRAWL_CDP_URL`` set, crawls connect to that remote or
    existing Chromium over CDP instead of launching a local browser.
    ``cdp_cleanup_on_close`` then releases the crawl contexts and the local
    Playwright client after each crawl without terminating the remote
    browser, so long-running servers do not accumulate Playwright
    subprocesses. ``SEARXNCRAWL_STEALTH`` keeps WebGL launch flags enabled
    for local launches (disabled-GPU flags are a headless fingerprint) and,
    with :func:`build_crawler_kwargs`, routes crawls through Patchright.
    ``SEARXNCRAWL_PROXY`` (see :func:`proxy_from_env`) routes crawl traffic
    through a proxy; when it carries credentials the persistent-context
    launch path is forced, the only local path that can authenticate (it is
    applied even over a caller-supplied ``use_persistent_context=False``).
    With ``SEARXNCRAWL_CDP_URL`` set the proxy is ignored — the remote
    browser owns its own egress — and a warning is logged. Returns None when
    there is nothing to configure, which keeps Crawl4AI's defaults (launching
    a local browser).
    """
    kwargs: dict[str, Any] = {}
    cdp_url = cdp_url_from_env()
    if cdp_url:
        kwargs["cdp_url"] = cdp_url
        kwargs["cdp_cleanup_on_close"] = True
    if stealth_enabled():
        kwargs["enable_stealth"] = True
    if storage_state:
        kwargs["storage_state"] = storage_state
    kwargs.update(extra)
    proxy = proxy_from_env()
    if proxy:
        if cdp_url:
            LOGGER.warning(
                "%s is ignored while %s is set: the remote browser owns its "
                "own egress. Configure the proxy on the browser side instead.",
                PROXY_ENV,
                CDP_URL_ENV,
            )
        else:
            kwargs["proxy_config"] = proxy
            if proxy.username or proxy.password:
                # Chromium's --proxy-server flag cannot carry credentials;
                # the persistent-context launch path passes proxy
                # user/password to Playwright natively. Each launch gets a
                # fresh temporary profile, so this adds no cross-crawl state.
                kwargs["use_persistent_context"] = True
    return BrowserConfig(**kwargs) if kwargs else None


def build_crawler_kwargs(browser_cfg: BrowserConfig | None) -> dict[str, Any]:
    """Build the Crawl4AI ``AsyncWebCrawler`` keyword arguments for one crawl.

    Plain mode forwards the browser config untouched. ``SEARXNCRAWL_UNDETECTED``
    or ``SEARXNCRAWL_STEALTH`` inject crawl4ai's ``UndetectedAdapter`` through
    a custom crawler strategy — the pattern documented at
    https://docs.crawl4ai.com/advanced/undetected-browser/ — replacing the
    Playwright client with Patchright; it also works with a remote
    ``SEARXNCRAWL_CDP_URL`` endpoint. Playwright-stealth is not layered on
    top (crawl4ai 0.9.x skips it in undetected mode); a stealth config still
    keeps WebGL launch flags enabled for local launches.
    """
    if not undetected_enabled():
        return {} if browser_cfg is None else {"config": browser_cfg}

    config = browser_cfg or BrowserConfig()

    # Mirror AsyncWebCrawler's own logger setup so browser logs keep going to
    # the same file with the same verbosity as the plain-playwright path.
    base_directory = os.getenv("CRAWL4_AI_BASE_DIRECTORY", str(Path.home()))
    crawl4ai_folder = os.path.join(base_directory, ".crawl4ai")
    os.makedirs(os.path.join(crawl4ai_folder, "cache"), exist_ok=True)
    logger = AsyncLogger(
        log_file=os.path.join(crawl4ai_folder, "crawler.log"),
        verbose=config.verbose,
        tag_width=25,
    )
    strategy = AsyncPlaywrightCrawlerStrategy(
        browser_config=config,
        logger=logger,
        browser_adapter=UndetectedAdapter(),
    )
    return {"crawler_strategy": strategy, "config": config, "logger": logger}


async def _run_install() -> None:
    # stdout is redirected to stderr: in MCP stdio mode, stdout carries the
    # JSON-RPC stream and must not receive download progress output.
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        _install_module(),
        "install",
        "chromium",
        stdout=sys.stderr,
        stderr=sys.stderr,
    )
    returncode = await process.wait()
    if returncode != 0:
        raise BrowserSetupError(
            f"Automatic Chromium install failed (exit code {returncode}). "
            + manual_install_hint()
        )


async def ensure_chromium() -> None:
    """Install the active driver's Chromium once per process if it is missing.

    Uses Patchright's installer in stealth/undetected mode (its driver expects
    its fork's matching browser builds) and Playwright's otherwise. Concurrent
    callers share one install run. Does nothing when disabled via
    ``PLAYWRIGHT_AUTO_INSTALL`` or when ``SEARXNCRAWL_CDP_URL`` selects a
    remote browser.

    Raises:
        BrowserSetupError: If the install command fails or cannot be started.
    """
    global _ensured, _lock, _lock_loop
    if cdp_url_from_env():
        # Crawls connect to a remote/existing browser over CDP; there is no
        # local Chromium to install or check.
        return
    if _ensured or not auto_install_enabled():
        return
    # Sync wrappers call asyncio.run() repeatedly; a lock is bound to the loop
    # it was first used in, so create one per running loop.
    loop = asyncio.get_running_loop()
    if _lock is None or _lock_loop is not loop:
        _lock = asyncio.Lock()
        _lock_loop = loop
    async with _lock:
        if _ensured:
            return
        LOGGER.info("Checking Playwright Chromium (downloads once if missing)")
        try:
            await _run_install()
        except OSError as exc:
            raise BrowserSetupError(
                f"Could not start the Chromium install: {exc}. "
                + manual_install_hint()
            ) from exc
        _ensured = True
