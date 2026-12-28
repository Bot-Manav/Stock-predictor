"""Security helpers for input validation, URL sanitization, and HTML escaping."""

from __future__ import annotations

import html
import re
from typing import Optional
from urllib.parse import quote, urlencode, urlsplit

# Strict Yahoo Finance-compatible ticker allowlist (letters, digits, '.', '-', '^'; 1-15 chars).
# Note: '=' (used for some futures/FX symbols such as GC=F) is intentionally excluded here
# to keep the allowlist tight; widen only if futures/FX lookup is required.
TICKER_PATTERN = re.compile(r"\A[A-Za-z0-9.\-^]{1,15}\Z")
ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
REQUEST_TIMEOUT = 10


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def escape_text(value: object) -> str:
    """HTML-escape untrusted text for safe inclusion in HTML elements and attributes."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def is_safe_url(url: object) -> bool:
    """Return True only for http/https URLs with a valid hostname and no control chars."""
    if not isinstance(url, str):
        return False
    if _has_control_chars(url):
        return False
    cleaned = url.strip()
    if not cleaned or "\\" in cleaned:
        return False
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in ALLOWED_URL_SCHEMES:
        return False
    return bool(parsed.hostname)


def sanitize_url(url: object) -> Optional[str]:
    """Return a stripped URL if it passes http/https validation, otherwise None."""
    if not is_safe_url(url):
        return None
    return url.strip()


def validate_ticker(ticker: object) -> Optional[str]:
    """Validate and normalize a stock ticker symbol against TICKER_PATTERN."""
    if not isinstance(ticker, str):
        return None
    if _has_control_chars(ticker):
        return None
    normalized = ticker.strip().upper()
    if not TICKER_PATTERN.fullmatch(normalized):
        return None
    return normalized


def build_yahoo_news_url(ticker: object) -> str:
    """Construct a validated Yahoo Finance news URL from a validated ticker symbol."""
    normalized = validate_ticker(ticker)
    if normalized is None:
        raise ValueError("Invalid ticker symbol.")
    encoded_path = quote(normalized, safe="")
    query = urlencode({"p": normalized})
    url = f"https://in.finance.yahoo.com/quote/{encoded_path}/news?{query}"
    if not is_safe_url(url):
        raise ValueError("Constructed news URL failed validation.")
    return url


def sentiment_color(score: float) -> str:
    """Return an allowlisted hex color string for a compound sentiment score."""
    numeric_score = float(score)
    if numeric_score > 0.05:
        return "#00ADB5"
    if numeric_score < -0.05:
        return "#FF2E63"
    return "#A0A0A0"


def format_headline_html(
    text: object,
    score: float,
    source: Optional[object] = None,
    source_url: Optional[object] = None,
) -> str:
    """Format an external headline and metadata safely for HTML rendering.

    All external text is whitespace-collapsed inside a single <div> and escaped via
    html.escape(..., quote=True) so neither HTML nor markdown can break out. Optional
    links are emitted only when source_url passes http/https scheme validation.
    """
    numeric_score = float(score)
    color = sentiment_color(numeric_score)
    collapsed_text = re.sub(r"\s+", " ", "" if text is None else str(text)).strip()
    safe_text = escape_text(collapsed_text)

    safe_url = sanitize_url(source_url)
    if safe_url is not None:
        escaped_url = escape_text(safe_url)
        headline_html = (
            f'<a href="{escaped_url}" target="_blank" rel="noopener noreferrer">'
            f"{safe_text}</a>"
        )
    else:
        headline_html = safe_text

    source_html = ""
    if source is not None:
        collapsed_source = re.sub(r"\s+", " ", str(source)).strip()
        if collapsed_source:
            source_html = (
                f' <span style="color:#A0A0A0">({escape_text(collapsed_source)})</span>'
            )

    return (
        f'<div class="headline-item">'
        f'<span style="color:{color}; font-weight:bold">[{numeric_score:.2f}]</span> '
        f"{headline_html}{source_html}"
        f"</div>"
    )
