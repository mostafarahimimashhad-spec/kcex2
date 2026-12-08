"""Free public news and social context for the KCEX signal scanner.

This module is deliberately read-only and dependency-free. It consumes RSS/Atom,
public Reddit feeds, optional public Telegram channel pages, and Alternative.me's
public Fear & Greed endpoint. Missing feeds reduce coverage; they never create
synthetic directional votes.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

import config

USER_AGENT = "KCEX-Market-Intelligence/1.0 (+public RSS reader)"
MAX_HEADLINES = 180
MAX_AGE_SECONDS = 72 * 3600

# Source categories are used for confidence weighting, not as claims of accuracy.
DEFAULT_FEEDS: tuple[tuple[str, str, str, float], ...] = (
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/?outputType=xml", "news", 0.78),
    ("Cointelegraph", "https://cointelegraph.com/rss", "news", 0.72),
    ("Decrypt", "https://decrypt.co/feed", "news", 0.70),
    ("Coinbase Blog", "https://www.coinbase.com/blog/rss.xml", "official", 0.95),
    ("Solana News", "https://solana.com/news/rss.xml", "official", 0.95),
    ("Ethereum Blog", "https://blog.ethereum.org/feed.xml", "official", 0.95),
    ("Reddit CryptoCurrency", "https://www.reddit.com/r/CryptoCurrency/new/.rss?limit=40", "social", 0.32),
    ("Reddit Bitcoin", "https://www.reddit.com/r/Bitcoin/new/.rss?limit=30", "social", 0.30),
    ("Reddit Ethereum", "https://www.reddit.com/r/ethereum/new/.rss?limit=30", "social", 0.30),
)

BULLISH_TERMS = (
    "approved", "approval", "etf inflow", "inflows", "partnership", "integrates",
    "integration", "launches", "mainnet", "upgrade", "adoption", "listed", "listing",
    "buyback", "burn", "funding round", "raises", "acquisition", "surges", "record high",
    "institutional demand", "bullish", "accumulation", "突破", "همکاری", "تأیید", "لیست شد",
)
BEARISH_TERMS = (
    "hack", "hacked", "exploit", "exploited", "breach", "drained", "vulnerability",
    "lawsuit", "sued", "sec charges", "investigation", "fraud", "bankruptcy", "insolvency",
    "delisting", "delisted", "suspends", "suspended", "outage", "exploit risk",
    "token unlock", "unlock", "sell-off", "outflows", "liquidation cascade", "bearish",
    "security incident", "downtime", "rug pull", "هک", "حمله", "تعلیق", "حذف از فهرست",
)
CRITICAL_TERMS = (
    "hack", "hacked", "exploit", "breach", "drained", "bankruptcy", "insolvency",
    "delisting", "delisted", "suspends withdrawals", "suspended withdrawals", "rug pull",
    "هک", "سرقت", "ورشکستگی",
)

ALIASES: dict[str, tuple[str, ...]] = {
    "BTC": ("bitcoin", "btc"), "XBT": ("bitcoin", "btc"),
    "ETH": ("ethereum", "ether", "eth"), "SOL": ("solana", "sol"),
    "XRP": ("xrp", "ripple"), "BNB": ("bnb", "binance coin"),
    "DOGE": ("dogecoin", "doge"), "ADA": ("cardano", "ada"),
    "AVAX": ("avalanche", "avax"), "LINK": ("chainlink", "link"),
    "DOT": ("polkadot", "dot"), "LTC": ("litecoin", "ltc"),
    "TRX": ("tron", "trx"), "TON": ("toncoin", "ton"),
    "SUI": ("sui",), "APT": ("aptos", "apt"), "ARB": ("arbitrum", "arb"),
    "OP": ("optimism",), "BCH": ("bitcoin cash", "bch"),
}


def _get(url: str, timeout: int = 7) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/rss+xml, application/atom+xml, application/xml, text/html, application/json;q=0.9, */*;q=0.8"},
        method="GET",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read(2_000_000)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _text_of(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def _parse_date(value: str) -> float | None:
    text = (value or "").strip()
    if not text:
        return None
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except (TypeError, ValueError, OverflowError):
        pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except (TypeError, ValueError, OverflowError):
        return None


def parse_feed(payload: bytes, source: str, category: str, trust: float, now: float | None = None) -> list[dict[str, Any]]:
    """Parse RSS 2.0 or Atom feed rows into normalized headline records."""
    now = time.time() if now is None else now
    try:
        root = ET.fromstring(payload)
    except ET.ParseError:
        return []
    items: list[dict[str, Any]] = []
    for node in root.iter():
        name = _local_name(node.tag)
        if name not in {"item", "entry"}:
            continue
        values: dict[str, str] = {}
        link = ""
        for child in list(node):
            child_name = _local_name(child.tag)
            if child_name == "link":
                link = child.attrib.get("href", "") or _text_of(child) or link
            elif child_name in {"title", "description", "summary", "content", "pubdate", "published", "updated", "date"}:
                values[child_name] = _text_of(child)
        title = html.unescape(values.get("title", "")).strip()
        if not title:
            continue
        desc = html.unescape(values.get("summary") or values.get("description") or values.get("content") or "")
        desc = re.sub(r"<[^>]+>", " ", desc)
        desc = " ".join(desc.split())[:1000]
        published = _parse_date(
            values.get("pubdate") or values.get("published") or values.get("updated") or values.get("date") or ""
        )
        # Unknown publication times are excluded from directional analysis. A
        # future timestamp is also ignored rather than treated as fresh.
        if published is None or published > now + 300 or now - published > MAX_AGE_SECONDS:
            continue
        items.append({
            "source": source, "category": category, "trust": float(trust),
            "title": title[:300], "summary": desc, "url": link[:800],
            "published_at": float(published),
        })
    return items


class _TelegramTextParser(HTMLParser):
    """Extract public Telegram widget posts with their actual timestamp."""

    def __init__(self) -> None:
        super().__init__()
        self.outer_depth = 0
        self.capture_depth: int | None = None
        self.current_text: list[str] = []
        self.current_date: float | None = None
        self.current_post = ""
        self.messages: list[tuple[str, float, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = dict(attrs)
        classes = attr.get("class", "") or ""
        if tag == "div" and "tgme_widget_message_wrap" in classes:
            self.outer_depth = 1
            self.capture_depth = None
            self.current_text = []
            self.current_date = None
            self.current_post = ""
            return
        if self.outer_depth <= 0:
            return
        if tag == "div":
            self.outer_depth += 1
            if "tgme_widget_message" in classes and attr.get("data-post"):
                self.current_post = str(attr.get("data-post"))
            if "tgme_widget_message_text" in classes:
                self.capture_depth = self.outer_depth
        elif tag == "time" and attr.get("datetime"):
            self.current_date = _parse_date(str(attr.get("datetime")))
        elif tag == "br" and self.capture_depth is not None:
            self.current_text.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if self.outer_depth <= 0 or tag != "div":
            return
        if self.capture_depth == self.outer_depth:
            self.capture_depth = None
        self.outer_depth -= 1
        if self.outer_depth == 0:
            text = " ".join("".join(self.current_text).split())
            if text and self.current_date is not None:
                self.messages.append((text, self.current_date, self.current_post))

    def handle_data(self, data: str) -> None:
        if self.capture_depth is not None:
            self.current_text.append(data)


def _parse_telegram_page(channel: str, payload: bytes) -> list[dict[str, Any]]:
    parser = _TelegramTextParser()
    try:
        parser.feed(payload.decode("utf-8", "replace"))
    except Exception:
        return []
    now = time.time()
    result = []
    for text, published_at, post_id in parser.messages[-35:]:
        if len(text) < 24 or published_at > now + 300 or now - published_at > MAX_AGE_SECONDS:
            continue
        link = f"https://t.me/{post_id}" if post_id else f"https://t.me/{channel}"
        result.append({
            "source": f"Telegram @{channel}", "category": "social", "trust": 0.35,
            "title": text[:300], "summary": text[:900],
            "url": link, "published_at": float(published_at),
        })
    return result


def _custom_feeds() -> list[tuple[str, str, str, float]]:
    result = []
    # Format: Name|https://feed-url|official/news/social|0.0-1.0 ; separated by semicolons.
    raw = getattr(config, "ANALYST_RSS_FEEDS", "")
    for entry in raw.split(";"):
        parts = [x.strip() for x in entry.split("|")]
        if len(parts) < 2 or not parts[0] or not parts[1]:
            continue
        category = parts[2].lower() if len(parts) > 2 and parts[2] else "analyst"
        try:
            trust = max(0.1, min(1.0, float(parts[3]))) if len(parts) > 3 else 0.55
        except ValueError:
            trust = 0.55
        result.append((parts[0], parts[1], category, trust))
    return result


def fetch_public_intelligence() -> dict[str, Any]:
    """Fetch the latest free news/social context once per scan cycle."""
    feeds = list(DEFAULT_FEEDS) + _custom_feeds()
    results: list[dict[str, Any]] = []
    errors: list[str] = []

    def fetch_one(feed: tuple[str, str, str, float]) -> tuple[list[dict[str, Any]], str | None]:
        name, url, category, trust = feed
        try:
            return parse_feed(_get(url), name, category, trust), None
        except Exception as exc:
            return [], f"{name}:{type(exc).__name__}"

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(feeds)))) as pool:
        futures = [pool.submit(fetch_one, feed) for feed in feeds]
        for future in as_completed(futures):
            rows, error = future.result()
            results.extend(rows)
            if error:
                errors.append(error)

    channels = [x.strip().lstrip("@") for x in getattr(config, "PUBLIC_TELEGRAM_CHANNELS", "").split(",") if x.strip()]
    if channels:
        def fetch_channel(channel: str) -> list[dict[str, Any]]:
            try:
                url = f"https://t.me/s/{urllib.parse.quote(channel)}"
                return _parse_telegram_page(channel, _get(url, timeout=6))
            except Exception as exc:
                errors.append(f"Telegram@{channel}:{type(exc).__name__}")
                return []
        with ThreadPoolExecutor(max_workers=min(4, len(channels))) as pool:
            for rows in pool.map(fetch_channel, channels[:8]):
                results.extend(rows)

    fear_greed = None
    try:
        payload = json.loads(_get("https://api.alternative.me/fng/?limit=1&format=json", timeout=6).decode("utf-8", "replace"))
        data = payload.get("data", []) if isinstance(payload, dict) else []
        if data and isinstance(data[0], dict):
            fear_greed = {
                "value": int(data[0].get("value")),
                "classification": str(data[0].get("value_classification", "Unknown")),
                "timestamp": int(data[0].get("timestamp", time.time())),
            }
    except Exception as exc:
        errors.append(f"FearGreed:{type(exc).__name__}")

    # Deduplicate on URL/title and retain the freshest records.
    unique: dict[str, dict[str, Any]] = {}
    for item in results:
        key = str(item.get("url") or "") + "|" + str(item.get("title") or "").lower()
        old = unique.get(key)
        if old is None or float(item.get("published_at", 0)) > float(old.get("published_at", 0)):
            unique[key] = item
    ordered = sorted(unique.values(), key=lambda x: float(x.get("published_at", 0)), reverse=True)
    return {
        "fetched_at": time.time(), "items": ordered[:MAX_HEADLINES],
        "fear_greed": fear_greed, "source_errors": errors[:20],
        "feed_count": len(feeds), "headline_count": len(ordered),
    }


def get_market_intelligence(state: dict[str, Any], force_refresh: bool = False) -> dict[str, Any]:
    """Use a persisted cache to avoid repeatedly polling RSS on every scan."""
    cached = state.get("news_intelligence")
    now = time.time()
    ttl = max(300, int(getattr(config, "NEWS_REFRESH_SECONDS", 900)))
    if (
        not force_refresh and isinstance(cached, dict)
        and now - float(cached.get("fetched_at", 0) or 0) < ttl
        and isinstance(cached.get("items"), list)
    ):
        return cached
    fresh = fetch_public_intelligence()
    state["news_intelligence"] = fresh
    return fresh


def _normal_sentiment(text: str) -> tuple[float, bool, list[str]]:
    low = text.lower()
    bull = [term for term in BULLISH_TERMS if term in low]
    bear = [term for term in BEARISH_TERMS if term in low]
    critical = any(term in low for term in CRITICAL_TERMS)
    score = float(len(bull) - 1.35 * len(bear))
    return max(-1.0, min(1.0, score / 2.0)), critical, bull + bear


def _matches_symbol(item: dict[str, Any], symbol: str) -> tuple[bool, bool]:
    base = re.sub(r"[^A-Z0-9]", "", str(symbol).upper())
    if base.endswith("USDT"):
        base = base[:-4]
    text = f"{item.get('title', '')} {item.get('summary', '')}".lower()
    aliases = ALIASES.get(base, (base.lower(),))
    matched = False
    for alias in aliases:
        if not alias:
            continue
        pattern = r"(?<![a-z0-9])" + re.escape(alias.lower()) + r"(?![a-z0-9])"
        if re.search(pattern, text):
            matched = True
            break
    macro_words = ("bitcoin", "crypto market", "cryptocurrency market", "federal reserve", "fed rate", "sec", "etf", "treasury", "dollar", "inflation")
    macro = any(word in text for word in macro_words)
    return matched, macro


def score_symbol_intelligence(symbol: str, intelligence: dict[str, Any]) -> dict[str, Any]:
    """Return a conservative, explainable per-symbol news/social context."""
    rows = intelligence.get("items", []) if isinstance(intelligence, dict) else []
    now = time.time()
    weighted_score = 0.0
    total_weight = 0.0
    matched_items: list[tuple[float, dict[str, Any], float, bool]] = []
    social_weight = official_weight = 0.0
    for item in rows:
        if not isinstance(item, dict):
            continue
        matched, macro = _matches_symbol(item, symbol)
        if not matched and not macro:
            continue
        age = max(0.0, now - float(item.get("published_at", now)))
        if age > MAX_AGE_SECONDS:
            continue
        fresh = max(0.15, 1.0 - age / (MAX_AGE_SECONDS * 1.25))
        category = str(item.get("category", "news"))
        category_factor = 0.35 if category == "social" else 0.65 if category == "analyst" else 1.0
        relevance = 1.0 if matched else 0.25
        sentiment, critical, terms = _normal_sentiment(f"{item.get('title', '')} {item.get('summary', '')}")
        if not terms:
            continue
        trust = max(0.1, min(1.0, float(item.get("trust", 0.5) or 0.5)))
        weight = trust * category_factor * relevance * fresh
        weighted_score += sentiment * weight
        total_weight += weight
        if category == "social":
            social_weight += weight
        if category == "official":
            official_weight += weight
        matched_items.append((weight, item, sentiment, critical))

    score = weighted_score / total_weight if total_weight > 0 else 0.0
    score = max(-1.0, min(1.0, score))
    matched_items.sort(key=lambda x: (x[0], x[1].get("published_at", 0)), reverse=True)
    headlines = []
    critical_bearish = False
    for _weight, item, sentiment, critical in matched_items[:3]:
        if critical and sentiment < 0 and item.get("category") != "social":
            critical_bearish = True
        headlines.append({
            "title": str(item.get("title", ""))[:220],
            "source": str(item.get("source", ""))[:60],
            "url": str(item.get("url", ""))[:500],
            "sentiment": "مثبت" if sentiment > 0.15 else "منفی" if sentiment < -0.15 else "خنثی",
        })
    fng = intelligence.get("fear_greed") if isinstance(intelligence, dict) else None
    social_share = social_weight / total_weight if total_weight > 0 else 0.0
    official_share = official_weight / total_weight if total_weight > 0 else 0.0
    return {
        "score": score, "coverage": min(100.0, total_weight * 100.0),
        "headline_count": len(matched_items), "headlines": headlines,
        "critical_bearish": critical_bearish,
        "social_share": social_share, "official_share": official_share,
        "fear_greed": fng,
        "label": "مثبت" if score >= 0.20 else "منفی" if score <= -0.20 else "خنثی",
    }
