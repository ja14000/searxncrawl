from __future__ import annotations

import pytest

from crawler import config as config_module
from crawler.config import build_discovery_run_config, build_markdown_run_config


def test_default_run_configs_disable_verbose_logging_for_mcp_stdio() -> None:
    """MCP stdio defaults should keep crawl runtime logs quiet."""
    markdown_config = build_markdown_run_config()
    discovery_config = build_discovery_run_config()

    assert markdown_config.verbose is False
    assert discovery_config.verbose is False


def test_markdown_generator_keeps_highlighted_code_punctuation() -> None:
    """Pruning must not drop Prism/highlight.js token spans inside code blocks."""
    from crawler.config import build_markdown_generator

    tok = '<span class="token punctuation">{}</span>'
    html = (
        "<html><body><main>"
        "<h1>The details element</h1>"
        "<p>The details element creates a disclosure widget in which information"
        " is visible only when the widget is toggled into an open state.</p>"
        "<p>A summary or label must be provided using the summary element.</p>"
        '<pre class="language-html"><code class="language-html">'
        f'{tok.format("&lt;")}<span class="token tag">details</span>{tok.format("&gt;")}\n'
        f'  {tok.format("&lt;")}<span class="token tag">summary</span>{tok.format("&gt;")}'
        "Details"
        f'{tok.format("&lt;/")}<span class="token tag">summary</span>{tok.format("&gt;")}\n'
        f'{tok.format("&lt;/")}<span class="token tag">details</span>{tok.format("&gt;")}'
        "</code></pre>"
        '<p>Inline <code><span class="hljs-tag">&lt;br&gt;</span></code> works too.</p>'
        # CodeMirror 6 editor (MDN "Try it"): lines are divs, not <pre>.
        '<div class="cm-content"><div class="cm-line">'
        '<span class="cm-matchingBracket">&lt;</span><span>hr</span>'
        '<span class="cm-matchingBracket">&gt;</span></div></div>'
        "</main></body></html>"
    )

    result = build_markdown_generator().generate_markdown(input_html=html)

    assert "<details>\n  <summary>Details</summary>\n</details>" in result.raw_markdown
    assert "<details>\n  <summary>Details</summary>\n</details>" in result.fit_markdown
    assert "<br>" in result.fit_markdown
    assert "<hr>" in result.fit_markdown


def test_crawl_retries_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEARXNCRAWL_CRAWL_RETRIES", raising=False)

    assert config_module.crawl_retries_from_env() == config_module.DEFAULT_CRAWL_RETRIES


def test_crawl_retries_env_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEARXNCRAWL_CRAWL_RETRIES", "5")
    assert config_module.crawl_retries_from_env() == 5

    monkeypatch.setenv("SEARXNCRAWL_CRAWL_RETRIES", "0")
    assert config_module.crawl_retries_from_env() == 0

    monkeypatch.setenv("SEARXNCRAWL_CRAWL_RETRIES", "-3")
    assert config_module.crawl_retries_from_env() == 0


def test_crawl_retries_invalid_falls_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("SEARXNCRAWL_CRAWL_RETRIES", "abc")

    with caplog.at_level("WARNING", logger="crawler.config"):
        assert config_module.crawl_retries_from_env() == config_module.DEFAULT_CRAWL_RETRIES

    assert "SEARXNCRAWL_CRAWL_RETRIES" in caplog.text


def test_run_configs_carry_max_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEARXNCRAWL_CRAWL_RETRIES", "4")

    assert config_module.build_markdown_run_config().max_retries == 4
    assert config_module.build_discovery_run_config().max_retries == 4


def test_crawl_concurrency_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEARXNCRAWL_CRAWL_CONCURRENCY", raising=False)

    assert config_module.crawl_concurrency_from_env() == config_module.DEFAULT_CRAWL_CONCURRENCY


def test_crawl_concurrency_env_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEARXNCRAWL_CRAWL_CONCURRENCY", "1")
    assert config_module.crawl_concurrency_from_env() == 1

    monkeypatch.setenv("SEARXNCRAWL_CRAWL_CONCURRENCY", "5")
    assert config_module.crawl_concurrency_from_env() == 5

    # Below 1 would deadlock the batch; clamp instead.
    monkeypatch.setenv("SEARXNCRAWL_CRAWL_CONCURRENCY", "0")
    assert config_module.crawl_concurrency_from_env() == 1


def test_crawl_concurrency_invalid_falls_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("SEARXNCRAWL_CRAWL_CONCURRENCY", "abc")

    with caplog.at_level("WARNING", logger="crawler.config"):
        assert config_module.crawl_concurrency_from_env() == config_module.DEFAULT_CRAWL_CONCURRENCY

    assert "SEARXNCRAWL_CRAWL_CONCURRENCY" in caplog.text
