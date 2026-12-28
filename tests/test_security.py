"""Focused security regression tests for Stock-predictor (SEC-22, SEC-41)."""

from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from security_utils import (
    REQUEST_TIMEOUT,
    build_yahoo_news_url,
    escape_text,
    format_headline_html,
    is_safe_url,
    sanitize_url,
    sentiment_color,
    validate_ticker,
)


class TestEscapeAndHeadlineFormatting:
    def test_escape_text_neutralizes_html_and_quotes(self):
        payload = """<script>alert("x" & 'y')</script>"""
        escaped = escape_text(payload)
        assert "<script>" not in escaped
        assert "&lt;script&gt;" in escaped
        assert "&quot;x&quot;" in escaped
        assert "&#x27;y&#x27;" in escaped
        assert "&amp;" in escaped

    def test_escape_text_handles_none(self):
        assert escape_text(None) == ""

    @pytest.mark.parametrize(
        "payload",
        [
            "<script>alert(1)</script>",
            "<img src=x onerror=alert(1)>",
            "<svg onload='alert(1)'>",
            '"><iframe src="https://evil.example"></iframe>',
            "Line 1\n\n<script>alert(1)</script>",
        ],
    )
    def test_format_headline_html_escapes_xss_and_collapses_newlines(self, payload):
        rendered = format_headline_html(payload, 0.25)
        assert "\n" not in rendered
        assert "\r" not in rendered
        assert "<script" not in rendered.lower()
        assert "<img" not in rendered.lower()
        assert "<svg" not in rendered.lower()
        assert "<iframe" not in rendered.lower()
        assert "&#x27;" in rendered or "&quot;" in rendered or "&lt;" in rendered
        assert rendered.startswith('<div class="headline-item">')
        assert rendered.endswith("</div>")

    def test_format_headline_html_escapes_source_metadata(self):
        rendered = format_headline_html(
            "Quarterly earnings beat",
            0.6,
            source='<b onmouseover="alert(1)">Wire</b>',
        )
        assert "<b " not in rendered
        assert "&lt;b onmouseover=&quot;alert(1)&quot;&gt;Wire&lt;/b&gt;" in rendered

    def test_format_headline_html_allows_safe_link_with_noopener(self):
        rendered = format_headline_html(
            "Market update",
            0.1,
            source_url="https://finance.yahoo.com/news/story?a=1&b=2",
        )
        assert 'href="https://finance.yahoo.com/news/story?a=1&amp;b=2"' in rendered
        assert 'target="_blank"' in rendered
        assert 'rel="noopener noreferrer"' in rendered

    @pytest.mark.parametrize(
        "bad_url",
        [
            "javascript:alert(1)",
            "JAVASCRIPT:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "vbscript:msgbox(1)",
            "file:///etc/passwd",
            'https://example.com/" onmouseover="alert(1)',
        ],
    )
    def test_format_headline_html_blocks_unsafe_or_injected_links(self, bad_url):
        rendered = format_headline_html("Headline", -0.2, source_url=bad_url)
        if bad_url.startswith("https://"):
            assert 'onmouseover="' not in rendered
            assert "&quot;" in rendered
        else:
            assert "<a " not in rendered
            assert "href=" not in rendered

    def test_sentiment_color_allowlist(self):
        assert sentiment_color(0.5) == "#00ADB5"
        assert sentiment_color(-0.5) == "#FF2E63"
        assert sentiment_color(0.0) == "#A0A0A0"


class TestUrlValidation:
    @pytest.mark.parametrize(
        "url",
        [
            "https://in.finance.yahoo.com/quote/AAPL/news?p=AAPL",
            "http://example.com/path",
            "https://example.com:8443/news?a=1&b=2",
            "  https://finance.yahoo.com/  ",
        ],
    )
    def test_safe_urls_accepted(self, url):
        assert is_safe_url(url) is True
        assert sanitize_url(url) == url.strip()

    @pytest.mark.parametrize(
        "url",
        [
            "",
            "   ",
            None,
            123,
            "javascript:alert(1)",
            "JAVASCRIPT:alert(1)",
            "java\tscript:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "vbscript:msgbox(1)",
            "file:///etc/passwd",
            "ftp://example.com/file",
            "//evil.example/path",
            "https:///no-host",
            "https://:80/no-host",
            r"https://evil.example\@good.example",
            "https://example.com/a\r\nHeader: injected",
            "https://example.com/\x00",
        ],
    )
    def test_unsafe_urls_rejected(self, url):
        assert is_safe_url(url) is False
        assert sanitize_url(url) is None


class TestTickerValidation:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("RELIANCE.NS", "RELIANCE.NS"),
            ("aapl", "AAPL"),
            ("  brk-b  ", "BRK-B"),
            ("^GSPC", "^GSPC"),
            ("^NSEI", "^NSEI"),
            ("BTC-USD", "BTC-USD"),
            ("A" * 15, "A" * 15),
        ],
    )
    def test_valid_tickers(self, raw, expected):
        assert validate_ticker(raw) == expected

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "   ",
            None,
            42,
            "A" * 16,
            "AAPL<script>",
            "../etc/passwd",
            "AAPL?foo=bar",
            "AAPL&p=evil",
            "AAPL/news",
            "AAPL;id",
            "AAPL'",
            'AAPL"',
            "AAPL\n",
            "AAPL\r\nEVIL",
            "AAPL\x00",
            "AA PL",
            "GC=F",
        ],
    )
    def test_invalid_tickers_rejected(self, bad):
        assert validate_ticker(bad) is None
        with pytest.raises(ValueError):
            build_yahoo_news_url(bad)

    def test_build_yahoo_news_url_encodes_ticker(self):
        url = build_yahoo_news_url("^gspc")
        assert url == "https://in.finance.yahoo.com/quote/%5EGSPC/news?p=%5EGSPC"
        assert is_safe_url(url) is True


class TestStockPredictWiring:
    def test_request_timeout_and_headline_escaping_wired(self):
        source = (ROOT / "stock_predict.py").read_text(encoding="utf-8")
        assert "timeout=REQUEST_TIMEOUT" in source
        assert REQUEST_TIMEOUT == 10
        assert "format_headline_html(text, score)" in source
        assert "build_yahoo_news_url(self.ticker)" in source
        assert "validate_ticker(ticker)" in source
        assert "f\"<span style='color:{color}" not in source
