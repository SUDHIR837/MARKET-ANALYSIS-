
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Locked Indian market analyzer.

Primary: Groq
Fallback: OpenRouter
No secret_keys.py dependency.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import requests

logger = logging.getLogger(__name__)

LOCKED_SECTORS = [
    "banking", "it", "auto", "oil_gas", "pharma", "fmcg", "metals", "realty",
    "power", "infra", "defence", "aviation", "telecom", "consumer_durables",
    "cement", "financials", "insurance", "energy", "chemicals", "media", "textiles",
]

VALID_INDEX = {"bullish", "bearish", "neutral", "none"}
VALID_COMM = {"up", "down", "neutral", "none"}
VALID_CATEGORY = {"important", "ignore"}
VALID_CLUSTER_ROLE = {"reinforcing", "conflicting", "neutral", "continuation"}
VALID_IMPACT_TYPE = {"shock", "trend", "sentiment", "liquidity", "continuation"}
VALID_CLUSTERS = {"geopolitics", "recession", "inflation", "oil", "none"}

CLUSTER_KEYWORDS = {
    "geopolitics": ["iran", "israel", "war", "strike", "missile", "attack", "conflict", "gaza", "russia", "ukraine"],
    "recession": ["recession", "blackrock", "fink", "crisis", "crash", "downturn"],
    "inflation": ["inflation", "rate hike", "ecb", "fed", "rbi", "interest", "borrowing cost"],
    "oil": ["oil", "crude", "opec", "energy", "supply", "supercycle"],
}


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


class GroqMarketAnalyzer:
    def __init__(
        self,
        groq_api_key: str | None = None,
        openrouter_api_key: str | None = None,
    ):
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        self.openrouter_api_key = openrouter_api_key or os.getenv("OPENROUTER_API_KEY")

        if not self.groq_api_key and not self.openrouter_api_key:
            raise ValueError("At least one API key required: GROQ_API_KEY or OPENROUTER_API_KEY")

        self.groq_api_url = "https://api.groq.com/openai/v1/chat/completions"
        self.openrouter_api_url = "https://openrouter.ai/api/v1/chat/completions"

        self.groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self.openrouter_model = os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-chat")

        self.last_call_time = 0.0
        self.min_interval = float(os.getenv("ANALYZER_MIN_INTERVAL", "2.5"))

        self.recent_news_cache: list[dict] = []
        self.cache_max_age = 7200
        self.max_cache_items = 200
        self.active_clusters: Dict[str, Dict[str, float]] = {}

        self.provider_stats = {
            "groq": {"avg_latency": 999.0, "fails": 0, "rate_limited_until": 0.0, "success": 0},
            "openrouter": {"avg_latency": 999.0, "fails": 0, "rate_limited_until": 0.0, "success": 0},
        }
        self.latency_alpha = 0.35
        self.rate_limit_backoff = int(os.getenv("PROVIDER_RATE_LIMIT_BACKOFF", "120"))
        self.provider_preference = {"groq": 0, "openrouter": 1}

        logger.info("✅ Locked Market Analyzer initialized")

    def _now(self) -> float:
        return time.time()

    def _rate_limit(self):
        elapsed = self._now() - self.last_call_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self.last_call_time = self._now()

    def _clean_cache(self):
        now = self._now()
        self.recent_news_cache = [e for e in self.recent_news_cache if now - e["timestamp"] < self.cache_max_age]
        for cluster_name in list(self.active_clusters.keys()):
            if now - self.active_clusters[cluster_name]["last_seen"] > 3600:
                del self.active_clusters[cluster_name]

    def _calculate_similarity(self, text1: str, text2: str) -> float:
        words1 = set((text1 or "").lower().split())
        words2 = set((text2 or "").lower().split())
        stop_words = {
            "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or",
            "but", "is", "are", "was", "were", "with", "by", "from", "as", "it",
            "its", "be", "been", "will", "not", "this", "that", "after", "before"
        }
        words1 -= stop_words
        words2 -= stop_words
        if not words1 or not words2:
            return 0.0
        return len(words1 & words2) / len(words1 | words2)

    def is_duplicate_or_similar(self, headline: str, description: str = "") -> Dict:
        self._clean_cache()
        combined = f"{headline} {description}".strip()
        for cached in self.recent_news_cache:
            sim = self._calculate_similarity(combined, cached["text"])
            if sim >= 0.7:
                return {"is_duplicate": True, "reason": "similar_news", "similarity": sim, "similar_to": cached["headline"]}
            if sim >= 0.5:
                update_keywords = ["update", "breaking", "latest", "now", "just in", "developing"]
                if any(kw in headline.lower() for kw in update_keywords):
                    self.recent_news_cache.remove(cached)
                    return {"is_duplicate": False, "reason": "update_allowed", "similarity": sim, "similar_to": cached["headline"]}
                return {"is_duplicate": True, "reason": "likely_duplicate", "similarity": sim, "similar_to": cached["headline"]}

        self.recent_news_cache.append({"headline": headline, "text": combined, "timestamp": self._now()})
        if len(self.recent_news_cache) > self.max_cache_items:
            self.recent_news_cache = self.recent_news_cache[-self.max_cache_items:]
        return {"is_duplicate": False, "reason": "unique", "similarity": 0.0, "similar_to": None}

    def _detect_cluster(self, headline: str, description: str) -> Tuple[str, int, float]:
        text = f"{headline} {description}".lower()
        for cluster_name, keywords in CLUSTER_KEYWORDS.items():
            if any(kw in text for kw in keywords):
                if cluster_name in self.active_clusters:
                    self.active_clusters[cluster_name]["count"] += 1
                    self.active_clusters[cluster_name]["last_seen"] = self._now()
                else:
                    self.active_clusters[cluster_name] = {"count": 1, "first_seen": self._now(), "last_seen": self._now()}
                count = int(self.active_clusters[cluster_name]["count"])
                decay = max(0.35, 1.0 - (count - 1) * 0.25)
                return cluster_name, count, decay
        return "none", 1, 1.0

    @staticmethod
    def _escape(text: Any) -> str:
        if text is None:
            return ""
        return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def _memory_block(self, memory_context: Optional[Dict]) -> str:
        if not memory_context:
            return ""
        recent_events = memory_context.get("recent_events", []) or []
        recent_bias = memory_context.get("recent_bias", []) or []
        overall = memory_context.get("overall_bias", {}) or {}
        lines = []
        if recent_events:
            lines.append("RECENT EVENT MEMORY:")
            for ev in recent_events[:3]:
                lines.append(f"- {ev.get('title', 'event')}: {ev.get('bias', 'neutral')} (score={ev.get('score', 0)}, updates={ev.get('updates', 0)})")
        if overall:
            lines.append(f"\nOVERALL BIAS: {overall.get('bias', 'neutral')} (score={overall.get('score', 0)}, active={overall.get('active_events', 0)} events)")
        if recent_bias:
            lines.append("\nRECENT NEWS BIAS:")
            for b in recent_bias[:5]:
                lines.append(f"- {b.get('headline', '')[:60]}: {b.get('index', 'neutral')}")
        return "\n".join(lines)

    def _create_prompt(self, headline: str, description: str = "", memory_context: Optional[Dict] = None, cluster_context: str = "none", cluster_count: int = 1) -> str:
        memory_block = self._memory_block(memory_context)
        cluster_instruction = ""
        if cluster_context != "none" and cluster_count > 1:
            cluster_instruction = f"""
⚠️ CLUSTER DETECTED: This is part of an ongoing '{cluster_context}' event cluster with {cluster_count} related news.
→ This is continuation context only. Do NOT amplify the score.
→ Use the cluster to interpret conviction, not to inflate strength.
→ Mixed bullish + bearish context should be treated as conflict, not fake neutrality.
"""
        sector_template = ', '.join(f'"{s}": "bullish|bearish|neutral|none"' for s in LOCKED_SECTORS[:5])
        return f"""You are a professional Indian stock market analyst for NSE/BSE.

HEADLINE: {headline}
DESCRIPTION: {description}

{cluster_instruction}
{memory_block}

LOCKED OUTPUT LOGIC:
- Only strong, trade-worthy news should become important.
- Weak/noise news should be ignored.
- Cluster context is for conviction, not for double counting.
- Mixed bullish + bearish context should be treated as a conflict zone.
- Do not inflate repeated or continuing cluster news.
- Interpretation must be specific, short, and trader-useful.

SCORING RULES:
- strength strictly 0 to 10.
- 9-10 only for extreme market-wide shock events.
- 5-7 for meaningful but not extreme impact.
- 1-4 for low / sector-limited / weak impact.

INTERPRETATION RULES:
- Max 15 words.
- No generic phrases like "impact limited" or "may affect".
- Must include direction, top 2 sectors, and one reason keyword.
- Example: "Bearish auto, oil_gas due to crude spike"

OUTPUT FORMAT (JSON only):
{{
  "category": "important" or "ignore",
  "index": "bullish" or "bearish" or "neutral" or "none",
  "cluster_name": "geopolitics" or "recession" or "inflation" or "oil" or "none",
  "cluster_role": "reinforcing" or "conflicting" or "neutral" or "continuation",
  "impact_type": "shock" or "trend" or "sentiment" or "liquidity" or "continuation",
  "decay_factor": 0.35-1.0,
  "commodities": {{"oil": "up" or "down" or "neutral" or "none", "gold": "up" or "down" or "neutral" or "none"}},
  "sectors": {{ {sector_template} }},
  "strength": 0-10,
  "reason": "India-specific justification",
  "interpretation": "Specific trader-useful line"
}}

Respond ONLY with valid JSON."""

    def _provider_order(self) -> list[str]:
        now = self._now()
        providers = []
        if self.groq_api_key and self.provider_stats["groq"]["rate_limited_until"] <= now:
            providers.append("groq")
        if self.openrouter_api_key and self.provider_stats["openrouter"]["rate_limited_until"] <= now:
            providers.append("openrouter")
        return providers

    def _call_groq_api(self, prompt: str) -> Dict:
        response = requests.post(
            self.groq_api_url,
            headers={"Authorization": f"Bearer {self.groq_api_key}", "Content-Type": "application/json"},
            json={"model": self.groq_model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.3, "max_tokens": 1500},
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    def _call_openrouter_api(self, prompt: str) -> Dict:
        response = requests.post(
            self.openrouter_api_url,
            headers={"Authorization": f"Bearer {self.openrouter_api_key}", "Content-Type": "application/json"},
            json={"model": self.openrouter_model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.3, "max_tokens": 1500},
            timeout=35,
        )
        response.raise_for_status()
        return response.json()

    def _update_latency(self, provider: str, latency: float):
        s = self.provider_stats[provider]
        if s["avg_latency"] > 900:
            s["avg_latency"] = latency
        else:
            s["avg_latency"] = self.latency_alpha * latency + (1 - self.latency_alpha) * s["avg_latency"]
        s["success"] += 1

    def _mark_failure(self, provider: str):
        self.provider_stats[provider]["fails"] += 1
        self.provider_stats[provider]["avg_latency"] = min(self.provider_stats[provider]["avg_latency"] * 1.2, 999.0)

    def _mark_rate_limited(self, provider: str):
        self.provider_stats[provider]["rate_limited_until"] = self._now() + self.rate_limit_backoff
        self._mark_failure(provider)

    @staticmethod
    def _extract_json(text: str) -> str:
        if not text:
            return ""
        cleaned = text.strip().replace("```json", "").replace("```", "").strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            return cleaned[start:end+1]
        return cleaned

    @staticmethod
    def _normalize_content_to_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("text"):
                    parts.append(str(item["text"]))
                elif isinstance(item, str):
                    parts.append(item)
            return "".join(parts)
        return str(content)

    def _extract_response_content(self, response: Dict) -> str:
        if not isinstance(response, dict):
            raise ValueError("API response is not a dict")
        if response.get("choices"):
            choice = response["choices"][0] or {}
            message = choice.get("message") or {}
            content = message.get("content")
            if content is None:
                content = choice.get("text")
            return self._normalize_content_to_text(content)
        if response.get("candidates"):
            candidate = response["candidates"][0] or {}
            content = candidate.get("content") or {}
            parts = content.get("parts") or []
            return "".join(str(part.get("text")) for part in parts if isinstance(part, dict) and part.get("text"))
        raise ValueError("Unsupported response format")

    def _normalize_output(self, data: Dict, cluster_amplification: float = 1.0) -> Dict:
        category = str(data.get("category", "ignore")).strip().lower()
        if category not in VALID_CATEGORY:
            category = "ignore"

        index = str(data.get("index", "none")).strip().lower()
        if index not in VALID_INDEX:
            index = "none"

        cluster_name = str(data.get("cluster_name", "none")).strip().lower()
        if cluster_name not in VALID_CLUSTERS:
            cluster_name = "none"

        cluster_role = str(data.get("cluster_role", "neutral")).strip().lower()
        if cluster_role not in VALID_CLUSTER_ROLE:
            cluster_role = "neutral"

        impact_type = str(data.get("impact_type", "sentiment")).strip().lower()
        if impact_type not in VALID_IMPACT_TYPE:
            impact_type = "sentiment"

        try:
            decay_factor = float(data.get("decay_factor", 1.0))
        except Exception:
            decay_factor = 1.0
        decay_factor = max(0.35, min(1.0, decay_factor))

        comm = data.get("commodities", {}) or {}
        commodities = {"oil": str(comm.get("oil", "none")).strip().lower(), "gold": str(comm.get("gold", "none")).strip().lower()}
        for key in list(commodities.keys()):
            if commodities[key] not in VALID_COMM:
                commodities[key] = "none"

        sectors_in = data.get("sectors", {}) or {}
        sectors = {}
        for sector in LOCKED_SECTORS:
            v = str(sectors_in.get(sector, "none")).strip().lower()
            sectors[sector] = v if v in {"bullish", "bearish", "neutral", "none"} else "none"

        try:
            strength = int(data.get("strength", 0))
        except Exception:
            strength = 0
        strength = max(0, min(10, strength))

        reason = str(data.get("reason", "no market impact")).strip()
        interpretation = str(data.get("interpretation", "no market impact")).strip()

        if strength <= 5 or category == "ignore":
            category = "ignore"
            index = "none"
            cluster_name = "none"
            cluster_role = "neutral"
            impact_type = "sentiment"
            decay_factor = 1.0
            commodities = {"oil": "none", "gold": "none"}
            sectors = {k: "none" for k in LOCKED_SECTORS}
            strength = 0
            reason = "no market impact"
            interpretation = "no market impact"

        words = interpretation.split()
        if len(words) > 18:
            interpretation = " ".join(words[:18])

        return {
            "category": category,
            "index": index,
            "cluster_name": cluster_name,
            "cluster_role": cluster_role,
            "impact_type": impact_type,
            "decay_factor": decay_factor,
            "commodities": commodities,
            "sectors": sectors,
            "strength": strength,
            "strength_label": strength_label(strength),
            "reason": reason[:180],
            "interpretation": interpretation[:240],
            "cluster_amplified": cluster_amplification > 1.0,
        }

    def _parse_response(self, response: Dict, source: str = "groq", cluster_amplification: float = 1.0) -> Optional[Dict]:
        try:
            content = self._extract_response_content(response)
            parsed = json.loads(self._extract_json(content))
            return self._normalize_output(parsed, cluster_amplification)
        except Exception as exc:
            logger.error("Parse error (%s): %s", source, exc)
            return None

    def analyze_alert(self, headline: str, description: str = "", memory_context: Optional[Dict] = None) -> Optional[Dict]:
        self._rate_limit()
        cluster_name, cluster_count, cluster_decay = self._detect_cluster(headline, description)
        prompt = self._create_prompt(headline=headline, description=description, memory_context=memory_context, cluster_context=cluster_name, cluster_count=cluster_count)

        providers = self._provider_order()
        for provider in providers:
            start = self._now()
            try:
                if provider == "groq":
                    response = self._call_groq_api(prompt)
                else:
                    response = self._call_openrouter_api(prompt)
                latency = self._now() - start
                analysis = self._parse_response(response, source=provider, cluster_amplification=(1.0 / cluster_decay))
                if analysis:
                    self._update_latency(provider, latency)
                    self.provider_stats[provider]["fails"] = 0
                    logger.info("✅ %s success | latency=%.2fs | strength=%s/10", provider, latency, analysis["strength"])
                    return analysis
                self._mark_failure(provider)
            except Exception as exc:
                msg = str(exc).lower()
                if any(x in msg for x in ["429", "rate limit", "too many requests"]):
                    self._mark_rate_limited(provider)
                else:
                    self._mark_failure(provider)
                logger.error("%s API error: %s", provider, exc)

        logger.error("❌ All AI providers failed")
        return None

    def generate_market_analysis(self, market_data: Dict) -> str:
        self._rate_limit()
        prompt = f"""You are a professional Indian stock market analyst for NSE/BSE.
Use ONLY the data provided below. Do not invent prices, levels, targets, or historical anchors.

CURRENT MARKET DATA (JSON):
{json.dumps(market_data, indent=2)}

STRICT RULES:
- Base every conclusion on the provided JSON only.
- If live Nifty / Bank Nifty prices are not explicitly present, do NOT mention exact support/resistance or target levels.
- Do NOT use old benchmark numbers unless they appear in the input JSON.
- Prefer fresh sentiment, sector rotation, index bias, risk-on / risk-off tone, and dominant clusters.
- If something is not in the data, say it is not available.
- Avoid generic commentary.

OUTPUT STRUCTURE (STRICT):
**Key Trends and Patterns:**
- Trend:
- Volatility:
- FII Activity:
- Sector Rotation:

**Risk Assessment:**
- Top risks:
- Macro / geopolitical pressure:
- Flow / sentiment pressure:

**Trading Opportunities:**
- Directional bias:
- Best segment:
- Strategy type:

**Market Sentiment Analysis:**
- Overall sentiment:
- Why:

**Trading Signal:**
- Signal:
- Confidence:
- Reason:

FINAL RULES:
- Signal must be LONG, SHORT, or WAIT.
- Confidence must be 0 to 100.
- If news and price disagree, prefer WAIT.
"""
        for provider in self._provider_order():
            try:
                if provider == "groq":
                    response = self._call_groq_api(prompt)
                else:
                    response = self._call_openrouter_api(prompt)
                content = self._extract_response_content(response)
                if content:
                    label = "Groq" if provider == "groq" else "OpenRouter"
                    return f"Used: {label}\n{content}"
            except Exception as exc:
                logger.error("%s market analysis failed: %s", provider, exc)
        return "Market analysis generation failed - all providers unavailable"

    def format_telegram_message(self, headline: str, analysis: Dict) -> str:
        if not analysis:
            return f"⚠️ <b>ALERT:</b> {self._escape(headline)}\n\n❌ AI analysis failed"
        if analysis.get("category") == "ignore":
            return (
                f"⚪ <b>IGNORED NEWS</b>\n\n"
                f"📰 <b>{self._escape(headline)}</b>\n\n"
                f"🧠 {self._escape(analysis.get('interpretation', 'no market impact'))}\n"
                f"⏰ {datetime.now().strftime('%d %b %Y, %I:%M %p')}"
            )
        index = analysis.get("index", "none").upper()
        strength = analysis.get("strength", 0)
        strength_band = analysis.get("strength_label", strength_label(strength))
        comm = analysis.get("commodities", {}) or {}
        sec = analysis.get("sectors", {}) or {}
        bullish_secs = [k for k, v in sec.items() if v == "bullish"]
        bearish_secs = [k for k, v in sec.items() if v == "bearish"]
        cluster_badge = " 🔄 CLUSTER" if analysis.get("cluster_amplified") else ""
        cluster_role = analysis.get("cluster_role", "neutral")
        impact_type = analysis.get("impact_type", "sentiment")
        msg = f"""🚨 <b>MARKET FORECAST{cluster_badge}</b>

📰 <b>{self._escape(headline)}</b>

📊 <b>Index:</b> {self._escape(index)}
⚡ <b>Strength:</b> {strength}/10 ({self._escape(strength_band)})
🧩 <b>Cluster Role:</b> {self._escape(cluster_role)}
🎯 <b>Impact Type:</b> {self._escape(impact_type)}

🛢 <b>Oil:</b> {self._escape(comm.get('oil', 'none'))}
🥇 <b>Gold:</b> {self._escape(comm.get('gold', 'none'))}

<b>Bullish sectors:</b> {self._escape(', '.join(bullish_secs) if bullish_secs else 'none')}
<b>Bearish sectors:</b> {self._escape(', '.join(bearish_secs) if bearish_secs else 'none')}

🧠 <b>Interpretation:</b>
{self._escape(analysis.get('interpretation', 'no market impact'))}

⏰ {datetime.now().strftime('%d %b %Y, %I:%M %p')}"""
        return msg


__all__ = ["GroqMarketAnalyzer", "LOCKED_SECTORS", "strength_label", "CLUSTER_KEYWORDS"]
