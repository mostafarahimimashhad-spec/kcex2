import time
import unittest
from email.utils import formatdate

from news_intelligence import parse_feed, _parse_telegram_page, _matches_symbol, _normal_sentiment, score_symbol_intelligence


class NewsIntelligenceTests(unittest.TestCase):
    def test_rss_parser_keeps_recent_dated_items(self):
        now = time.time()
        published = formatdate(now - 300, usegmt=True)
        xml = f'''<?xml version="1.0"?><rss><channel><item><title>Solana launches a new upgrade</title><description>Official update</description><pubDate>{published}</pubDate><link>https://example.test/sol</link></item></channel></rss>'''.encode()
        rows = parse_feed(xml, "Example", "official", 0.95, now=now)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source"], "Example")
        self.assertGreater(rows[0]["published_at"], now - 600)

    def test_rss_parser_rejects_missing_or_stale_dates(self):
        old = formatdate(time.time() - 10 * 86400, usegmt=True)
        xml = f'''<?xml version="1.0"?><rss><channel><item><title>Bitcoin hacked</title><pubDate>{old}</pubDate></item><item><title>Fresh ETH listing</title></item></channel></rss>'''.encode()
        self.assertEqual(parse_feed(xml, "Example", "news", 0.8), [])

    def test_telegram_posts_without_valid_timestamp_are_ignored(self):
        old = formatdate(time.time() - 10 * 86400, usegmt=True)
        html = f'''<div class="tgme_widget_message_wrap"><div class="tgme_widget_message" data-post="sample/1"><div class="tgme_widget_message_text">A sufficiently long public channel message about SOL.</div><time datetime="{old}"></time></div></div><div class="tgme_widget_message_wrap"><div class="tgme_widget_message" data-post="sample/2"><div class="tgme_widget_message_text">A sufficiently long public channel message about BTC without date.</div></div></div>'''.encode()
        self.assertEqual(_parse_telegram_page("sample", html), [])

    def test_symbol_matching_uses_token_boundaries_and_aliases(self):
        self.assertEqual(_matches_symbol({"title": "Solana announces an upgrade", "summary": ""}, "SOLUSDT")[0], True)
        self.assertEqual(_matches_symbol({"title": "solution to a problem", "summary": ""}, "SOLUSDT")[0], False)

    def test_sentiment_and_intelligence_are_explainable(self):
        score, critical, terms = _normal_sentiment("Protocol exploit hacked and withdrawals suspended")
        self.assertLess(score, 0)
        self.assertTrue(critical)
        self.assertTrue(terms)
        now = time.time()
        data = {"items": [{"source": "Official", "category": "official", "trust": 0.95,
                           "title": "Solana upgrade launches", "summary": "", "url": "https://example.test",
                           "published_at": now}], "fear_greed": {"value": 55, "classification": "Neutral"}}
        result = score_symbol_intelligence("SOLUSDT", data)
        self.assertGreater(result["score"], 0)
        self.assertEqual(result["headline_count"], 1)
        self.assertIn("fear_greed", result)


if __name__ == "__main__":
    unittest.main()
