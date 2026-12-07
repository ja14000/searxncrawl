"""Make sure Playwright's Chromium is available before a browser is launched.

``pip install`` / ``uvx`` only install the Playwright Python package, not the
browser binaries. Without them every crawl fails with Playwright's
"please run playwright install" message. To make zero-setup runs such as
``uvx --from searxncrawl crawl-mcp`` work, :func:`ensure_chromium` runs
``python -m playwright install chromium`` once per process before the first
browser launch. The command is idempotent: if the matching Chromium build is
already present (Docker image, earlier run) it returns in about a second.

Set ``PLAYWRIGHT_AUTO_INSTALL=false`` to disable the automatic download, e.g.
on machines without internet access where browsers are provisioned separately.

With ``SEARXNCRAWL_CDP_URL`` set, crawls connect to a remote or existing
Chromium over CDP instead of launching a local browser (see
:func:`build_browser_config`); the automatic install is skipped in that mode.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from typing import Any

from crawl4ai import BrowserConfig

LOGGER = logging.getLogger(__name__)

AUTO_INSTALL_ENV = "PLAYWRIGHT_AUTO_INSTALL"
CDP_URL_ENV = "SEARXNCRAWL_CDP_URL"
_FALSY = {"0", "false", "no", "off"}

MANUAL_INSTALL_HINT = (
    "Install it manually with 'python -m playwright install chromium' in the "
    "environment that runs searxNcrawl (with uvx: "
    "'uvx --from searxncrawl playwright install chromium'). "
    "On Linux, add '--with-deps' to also install the required system libraries."
)

_lock: asyncio.Lock | None = None
_lock_loop: asyncio.AbstractEventLoop | None = None
_ensured = False


class BrowserSetupError(RuntimeError):
    """Raised when Chromium cannot be installed automatically."""


def auto_install_enabled() -> bool:
    """Return whether the automatic Chromium install is enabled."""
    return os.getenv(AUTO_INSTALL_ENV, "true").strip().lower() not in _FALSY


def cdp_url_from_env() -> str | None:
    """Return the remote CDP endpoint from ``SEARXNCRAWL_CDP_URL``, or None.

    Accepts ``http://host:port`` or ``ws://host:port/devtools/browser/<id>``;
    whitespace-only values count as unset.
    """
    return os.getenv(CDP_URL_ENV, "").strip() or None


def build_browser_config(
    storage_state: str | None = None, **extra: Any
) -> BrowserConfig | None:
    """Build the Crawl4AI ``BrowserConfig`` shared by page and site crawls.

    With ``SEARXNCRAWL_CDP_URL`` set, crawls connect to that remote or
    existing Chromium over CDP instead of launching a local browser.
    ``cdp_cleanup_on_close`` then releases the crawl contexts and the local
    Playwright client after each crawl without terminating the remote
    browser, so long-running servers do not accumulate Playwright
    subprocesses. Returns None when there is nothing to configure, which
    keeps Crawl4AI's defaults (launching a local browser).
    """
    kwargs: dict[str, Any] = {}
    cdp_url = cdp_url_from_env()
    if cdp_url:
        kwargs["cdp_url"] = cdp_url
        kwargs["cdp_cleanup_on_close"] = True
    if storage_state:
        kwargs["storage_state"] = storage_state
    kwargs.update(extra)
    return BrowserConfig(**kwargs) if kwargs else None


async def _run_install() -> None:
    # stdout is redirected to stderr: in MCP stdio mode, stdout carries the
    # JSON-RPC stream and must not receive download progress output.
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "playwright",
        "install",
        "chromium",
        stdout=sys.stderr,
        stderr=sys.stderr,
    )
    returncode = await process.wait()
    if returncode != 0:
        raise BrowserSetupError(
            f"Automatic Chromium install failed (exit code {returncode}). "
            + MANUAL_INSTALL_HINT
        )


async def ensure_chromium() -> None:
    """Install Playwright's Chromium once per process if it is missing.

    Concurrent callers share one install run. Does nothing when disabled via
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
                f"Could not start the Chromium install: {exc}. " + MANUAL_INSTALL_HINT
            ) from exc
        _ensured = True
