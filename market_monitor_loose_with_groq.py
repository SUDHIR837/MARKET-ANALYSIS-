#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Locked market monitor:
RSS -> Keyword Gate -> Dedup -> AI Judge -> Event Engine -> Memory -> Store -> Dashboard
Dashboard file remains backward compatible and is not modified.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime
from html import unescape
from pathlib import Path
from xml.etree import ElementTree as ET

import requests

try:
    from groq_market_analyzer import GroqMarketAnalyzer, LOCKED_SECTORS, strength_label
    GROQ_AVAILABLE = True
except Exception:
    GROQ_AVAILABLE = False
    LOCKED_SECTORS = [
        "banking", "it", "auto", "oil_gas", "pharma", "fmcg", "metals", "realty",
        "power", "infra", "defence", "aviation", "telecom", "consumer_durables",
        "cement", "financials", "insurance", "energy", "chemicals", "media",
        "textiles",
    ]

    def strength_label(strength: int) -> str:
        try:
            s = int(strength)
        except Exception:
            s = 0
        if s <= 3:
            return "noise"
        if s <= 5:
            return "weak"
        if s <= 7:
            return "moderate"
        return "strong"

try:
    from event_engine import EventEngine
except Exception:
    EventEngine = None

try:
    from memory_engine import MemoryEngine
except Exception:
    MemoryEngine = None

import os

TELEGRAM_BOT3_TOKEN = os.getenv("TELEGRAM_BOT3_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

LOG_FILE = "market_monitor_locked.log"
STATE_FILE = "market_monitor_locked_state.json"
DASHBOARD_FILE = "dashboard_alerts.json"
FETCH_INTERVAL = 600  # 10 minutes
MAX_SEEN_ITEMS = 5000
MAX_RSS_ITEMS_PER_SOURCE = 20

RSS_SOURCES = {
    "BBC_WORLD": "http://feeds.bbci.co.uk/news/world/rss.xml",
    "BBC_BUSINESS": "http://feeds.bbci.co.uk/news/business/rss.xml",
    "INVESTING_NEWS": "https://www.investing.com/rss/news.rss",
    "INVESTING_MARKETS": "https://www.investing.com/rss/market_overview.rss",
    "INVESTING_COMMODITIES": "https://www.investing.com/rss/commodities.rss",
    "ALJAZEERA": "https://www.aljazeera.com/xml/rss/all.xml",
}

ALERT_KEYWORDS = {
    "wars": ["war", "attack", "strike", "missile", "conflict", "military", "troops", "bomb", "drone"],
    "oil_energy": ["oil", "crude", "opec", "energy", "gas", "tanker"],
    "monetary_policy": ["rate", "fed", "inflation", "rbi", "ecb", "central bank"],
    "sanctions_trade": ["sanction", "tariff", "ban", "trade war"],
    "economic": ["gdp", "recession", "growth", "unemployment"],
    "market_movements": ["surge", "crash", "rally", "plunge", "spike"],
}

logger = logging.getLogger("locked_market_monitor")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
)


class TelegramNotifier:
    def __init__(self):
        self.token = TELEGRAM_BOT3_TOKEN
        self.chat_id = TELEGRAM_CHAT_ID
        self.enabled = bool(self.token and self.chat_id)

    def send(self, message: str, silent: bool = False) -> bool:
        if not self.enabled:
            return False
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        data = {
            "chat_id": self.chat_id,
            "text": message,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
            "disable_notification": silent,
        }
        try:
            response = requests.post(url, json=data, timeout=15)
            if response.status_code != 200:
                logger.error(f"Telegram send failed: {response.text[:500]}")
                return False
            return True
        except Exception as e:
            logger.error(f"Telegram send failed: {e}")
            return False


class LockedMarketMonitor:
    def __init__(self):
        self.notifier = TelegramNotifier()
        self.ai = None
        self.event_engine = EventEngine() if EventEngine else None
        self.memory_engine = MemoryEngine() if MemoryEngine else None

        self.seen_items = set()
        self.seen_order = []
        self.dashboard = {
            "generated_at": None,
            "alerts": [],
            "ignored": [],
            "events": [],
            "event_overall": {},
            "stats": {},
        }
        self.stats = {"items_checked": 0, "important": 0, "ignored": 0}
        self.state_path = Path(STATE_FILE)
        self.dashboard_path = Path(DASHBOARD_FILE)

        if GROQ_AVAILABLE and GROQ_API_KEY:
            try:
                self.ai = GroqMarketAnalyzer(GROQ_API_KEY)
                logger.info("✅ Groq AI initialized")
            except Exception as e:
                logger.error(f"Groq init failed: {e}")
                self.ai = None

        self._load_state()
        self._save_dashboard()

    @staticmethod
    def normalize_text(text: str) -> str:
        text = unescape(text or "")
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def normalize_key(self, text: str) -> str:
        cleaned = self.normalize_text(text).lower()
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned[:120]

    def keyword_gate(self, text: str):
        text_l = text.lower()
        matched = []
        for _, keywords in ALERT_KEYWORDS.items():
            for kw in keywords:
                if kw in text_l:
                    matched.append(kw)
        return matched

    def fetch_rss(self, url, source_name):
        try:
            response = requests.get(url, timeout=15, verify=False)
            root = ET.fromstring(response.content)
            items = []
            for item in root.findall(".//item")[:MAX_RSS_ITEMS_PER_SOURCE]:
                title_elem = item.find("title")
                link_elem = item.find("link")
                desc_elem = item.find("description")
                pub_elem = item.find("pubDate")
                if title_elem is not None and title_elem.text:
                    items.append({
                        "title": self.normalize_text(title_elem.text),
                        "link": (link_elem.text if link_elem is not None else "") or "",
                        "description": self.normalize_text(desc_elem.text) if desc_elem is not None and desc_elem.text else "",
                        "source": source_name,
                        "pubDate": pub_elem.text if pub_elem is not None and pub_elem.text else "",
                    })
            return items
        except Exception as e:
            logger.error(f"RSS fetch failed ({source_name}): {e}")
            return []

    def _load_state(self):
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                seen_list = data.get("seen_items", []) or []
                self.seen_order = list(seen_list)
                self.seen_items = set(seen_list)
            except Exception:
                self.seen_items = set()
                self.seen_order = []

    def _save_state(self):
        payload = {"seen_items": self.seen_order[-MAX_SEEN_ITEMS:]}
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _save_dashboard(self):
        important = self.dashboard.get("alerts", [])
        ignored = self.dashboard.get("ignored", [])

        def counts(rows):
            out = {"index_counts": {}, "commodity_counts": {"oil": {}, "gold": {}}, "strength_bands": {}}
            idx = {}
            strength = {}
            comm = {"oil": {}, "gold": {}}
            for row in rows:
                ai = row.get("ai", {}) or {}
                i = ai.get("index", "none")
                idx[i] = idx.get(i, 0) + 1
                s = strength_label(ai.get("strength", 0))
                strength[s] = strength.get(s, 0) + 1
                for c in ("oil", "gold"):
                    v = (ai.get("commodities", {}) or {}).get(c, "none")
                    comm[c][v] = comm[c].get(v, 0) + 1
            out["index_counts"] = idx
            out["commodity_counts"] = comm
            out["strength_bands"] = strength
            return out

        stats = counts(important)
        stats["total_count"] = len(important) + len(ignored)
        stats["important_count"] = len(important)
        stats["ignored_count"] = len(ignored)

        payload = {
            "generated_at": datetime.now().isoformat(),
            "alerts": important[:300],
            "ignored": ignored[:500],
            "events": self.dashboard.get("events", []),
            "event_overall": self.dashboard.get("event_overall", {}),
            "stats": stats,
        }

        tmp = self.dashboard_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.dashboard_path)

    def _make_record(self, item, ai, keywords):
        return {
            "timestamp": datetime.now().isoformat(),
            "headline": item["title"],
            "description": item.get("description", ""),
            "link": item.get("link", ""),
            "source": item.get("source", ""),
            "pubDate": item.get("pubDate", ""),
            "keywords": keywords,
            "ai": ai,
        }

    def _telegram_message(self, item, ai, event_meta=None, overall=None):
        headline = item["title"]
        category = ai.get("category", "ignore")
        index = ai.get("index", "none").upper()
        strength = ai.get("strength", 0)
        strength_band = ai.get("strength_label") or strength_label(strength)
        oil = ai.get("commodities", {}).get("oil", "none")
        gold = ai.get("commodities", {}).get("gold", "none")
        sectors = ai.get("sectors", {}) or {}
        bullish = [k for k, v in sectors.items() if v == "bullish"]
        bearish = [k for k, v in sectors.items() if v == "bearish"]

        header = "🚨 <b>MARKET FORECAST</b>" if category == "important" else "⚪ <b>IGNORED NEWS</b>"
        event_line = ""
        if event_meta:
            event_line = (
                f"\n\n<b>Event:</b> {self._escape(event_meta.get('event_title', 'n/a'))}"
                f" | <b>Bias:</b> {self._escape(event_meta.get('event_bias', 'neutral'))}"
                f" | <b>State:</b> {self._escape(event_meta.get('event_state', 'wait'))}"
                f" | <b>Score:</b> {self._escape(event_meta.get('event_score', 0))}"
            )
        overall_line = ""
        if overall:
            overall_line = (
                f"\n<b>Overall Event Bias:</b> {self._escape(overall.get('bias', 'neutral'))}"
                f" | <b>Score:</b> {self._escape(overall.get('score', 0))}"
                f" | <b>State:</b> {self._escape(overall.get('state', 'wait'))}"
            )

        msg = f"""{header}

📰 <b>{self._escape(headline)}</b>

📊 <b>Index:</b> {self._escape(index)}
⚡ <b>Strength:</b> {strength}/10 ({self._escape(strength_band)})

🛢 <b>Oil:</b> {self._escape(oil)}
🥇 <b>Gold:</b> {self._escape(gold)}

<b>Bullish sectors:</b> {self._escape(', '.join(bullish) if bullish else 'none')}
<b>Bearish sectors:</b> {self._escape(', '.join(bearish) if bearish else 'none')}

🧠 <b>Interpretation:</b>
{self._escape(ai.get('interpretation', 'no market impact'))}{event_line}{overall_line}

🔗 <a href="{self._escape(item.get('link', ''))}">Read Full Story</a>

⏰ {datetime.now().strftime('%d %b %Y, %I:%M %p')}
"""
        return msg

    @staticmethod
    def _escape(text: str) -> str:
        if text is None:
            return ""
        return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def _push_seen(self, headline_key: str):
        if headline_key in self.seen_items:
            return
        self.seen_items.add(headline_key)
        self.seen_order.append(headline_key)
        if len(self.seen_order) > MAX_SEEN_ITEMS:
            old = self.seen_order.pop(0)
            self.seen_items.discard(old)

    def process_item(self, item):
        text = f"{item['title']} {item.get('description', '')}"
        keywords = self.keyword_gate(text)
        if not keywords:
            return

        headline_key = self.normalize_key(item["title"])
        if headline_key in self.seen_items:
            return
        self._push_seen(headline_key)

        memory_context = self.memory_engine.get_context() if self.memory_engine else None
        ai_analysis = None
        if self.ai:
            try:
                ai_analysis = self.ai.analyze_alert(
                    headline=item["title"],
                    description=item.get("description", ""),
                    memory_context=memory_context,
                )
            except Exception as e:
                logger.error(f"AI analysis failed: {e}")

        if not ai_analysis:
            ai_analysis = {
                "category": "ignore",
                "index": "none",
                "commodities": {"oil": "none", "gold": "none"},
                "sectors": {s: "none" for s in LOCKED_SECTORS},
                "strength": 0,
                "strength_label": "noise",
                "reason": "no market impact",
                "interpretation": "no market impact",
            }

        event_meta = None
        overall = None
        if self.event_engine:
            event_meta = self.event_engine.update_from_alert(
                headline=item["title"],
                description=item.get("description", ""),
                ai=ai_analysis,
                source=item.get("source", ""),
            )
            overall = self.event_engine.overall_bias()
            self.dashboard["events"] = self.event_engine.snapshot()
            self.dashboard["event_overall"] = overall

        if self.memory_engine and event_meta and overall:
            self.memory_engine.update(event_meta=event_meta, overall_bias=overall)

        record = self._make_record(item, ai_analysis, keywords)
        if event_meta:
            record.update(event_meta)
        if overall:
            record["overall_event_bias"] = overall

        if ai_analysis.get("category") == "important":
            self.dashboard["alerts"].insert(0, record)
            if self.notifier.enabled:
                self.notifier.send(self._telegram_message(item, ai_analysis, event_meta, overall))
            self.stats["important"] += 1
        else:
            self.dashboard["ignored"].insert(0, record)
            self.stats["ignored"] += 1

        self.dashboard["alerts"] = self.dashboard["alerts"][:300]
        self.dashboard["ignored"] = self.dashboard["ignored"][:500]

    def run_cycle(self):
        all_items = []
        for source_name, url in RSS_SOURCES.items():
            items = self.fetch_rss(url, source_name)
            logger.info(f"  {source_name}: {len(items)} items")
            all_items.extend(items)

        logger.info(f"📥 Total fetched: {len(all_items)}")

        for item in all_items:
            self.stats["items_checked"] += 1
            try:
                self.process_item(item)
            except Exception as e:
                logger.error(f"Item processing failed: {e}")

        self._save_dashboard()
        self._save_state()

        logger.info(
            f"📊 Cycle done | important={self.stats['important']} ignored={self.stats['ignored']} checked={self.stats['items_checked']}"
        )

    def run(self):
        logger.info("=" * 70)
        logger.info("🚀 LOCKED MARKET MONITOR")
        logger.info(f"📡 Sources: {len(RSS_SOURCES)}")
        logger.info(f"🤖 AI: {'✅ Enabled' if self.ai else '❌ Disabled'}")
        logger.info(f"⏰ Fetch interval: {FETCH_INTERVAL}s (10 minutes)")
        logger.info("=" * 70)

        while True:
            self.run_cycle()
            time.sleep(FETCH_INTERVAL)


if __name__ == "__main__":
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    monitor = LockedMarketMonitor()
    monitor.run()
