
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Trading Research Dashboard with locked strong-news cluster logic.

- Groq + OpenRouter analyzer support
- Compact grid usage panel
- API key-based sharing / tracking
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from flask import Flask, Response, jsonify, request
from flask_cors import CORS

try:
    from groq_market_analyzer import GroqMarketAnalyzer
except Exception:
    try:
        from groq_market_analyzer_indian import GroqMarketAnalyzer
    except Exception:
        GroqMarketAnalyzer = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("dashboard_system")

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

BASE_DIR = Path(__file__).resolve().parent
DASHBOARD_FILE = BASE_DIR / "dashboard.html"
DASHBOARD_ALERTS_FILE = BASE_DIR / "dashboard_alerts.json"
USAGE_FILE = BASE_DIR / "usage.json"
ACCESS_KEY = os.getenv("DASHBOARD_ACCESS_KEY", "").strip()
MAX_CALLS_PER_KEY = int(os.getenv("MAX_CALLS_PER_KEY", "200"))

LOCKED_CLUSTER_KEYWORDS = {
    "geopolitics": ["iran", "israel", "war", "strike", "missile", "attack", "conflict", "gaza", "russia", "ukraine"],
    "recession": ["recession", "blackrock", "fink", "crisis", "crash", "downturn"],
    "inflation": ["inflation", "rate hike", "ecb", "fed", "rbi", "interest", "borrowing cost"],
    "oil": ["oil", "crude", "opec", "energy", "supply", "supercycle"],
}

CLUSTER_SECTOR_RELEVANCE = {
    "geopolitics": {"oil_gas": 0.95, "energy": 0.85, "metals": 0.55, "banking": 0.45, "financials": 0.45, "it": 0.25, "pharma": 0.35, "fmcg": 0.30, "auto": 0.25, "realty": 0.20, "infra": 0.35, "defence": 0.60, "aviation": 0.35, "telecom": 0.25, "consumer_durables": 0.20, "cement": 0.30, "insurance": 0.35, "chemicals": 0.30, "media": 0.20, "textiles": 0.20},
    "recession": {"it": 0.80, "fmcg": 0.55, "banking": 0.50, "financials": 0.50, "auto": 0.45, "realty": 0.55, "infra": 0.45, "metals": 0.50, "pharma": 0.35, "oil_gas": 0.35, "energy": 0.35, "insurance": 0.35},
    "inflation": {"banking": 0.70, "financials": 0.65, "auto": 0.55, "fmcg": 0.55, "realty": 0.60, "infra": 0.55, "cement": 0.50, "oil_gas": 0.55, "energy": 0.50, "metals": 0.40, "it": 0.25, "consumer_durables": 0.50, "telecom": 0.35, "pharma": 0.30, "insurance": 0.35},
    "oil": {"oil_gas": 1.00, "energy": 0.90, "aviation": 0.70, "auto": 0.50, "fmcg": 0.35, "banking": 0.35, "financials": 0.35, "infra": 0.30, "metals": 0.45, "defence": 0.25, "pharma": 0.25, "consumer_durables": 0.30},
}

NIFTY50_WEIGHTS = {
    "financials": 35.2, "banking": 30.5, "it": 16.8, "oil_gas": 10.3,
    "fmcg": 7.5, "auto": 6.2, "pharma": 4.8, "metals": 4.1,
    "cement": 2.8, "power": 2.5, "realty": 1.5, "telecom": 1.2,
    "infra": 1.0, "chemicals": 0.8, "media": 0.5, "textiles": 0.3,
    "consumer_durables": 0.5, "aviation": 0.3, "defence": 0.2, "insurance": 10.0, "energy": 5.0,
}
BANKNIFTY_WEIGHTS = {"banking": 85.0, "financials": 15.0}
MIDCAP_WEIGHTS = {
    "it": 12.0, "pharma": 10.0, "auto": 9.0, "chemicals": 8.0,
    "financials": 8.0, "banking": 7.0, "metals": 7.0, "infra": 6.0,
    "realty": 5.0, "cement": 5.0, "power": 5.0, "fmcg": 4.0,
    "consumer_durables": 4.0, "telecom": 3.0, "oil_gas": 3.0, "defence": 2.0,
    "aviation": 1.0, "media": 0.5, "textiles": 0.5, "insurance": 5.0, "energy": 4.0,
}
INDEX_WEIGHTS = {"nifty_50": NIFTY50_WEIGHTS, "bank_nifty": BANKNIFTY_WEIGHTS, "nifty_midcap": MIDCAP_WEIGHTS}

VALID_CLUSTER_ROLE = {"reinforcing", "conflicting", "neutral", "continuation"}
VALID_IMPACT_TYPE = {"shock", "trend", "sentiment", "liquidity", "continuation"}

if GroqMarketAnalyzer is not None:
    try:
        analyzer = GroqMarketAnalyzer()
        logger.info("✅ Market analyzer initialized successfully")
    except Exception as exc:
        logger.warning("Could not initialize analyzer: %s", exc)
        analyzer = None
else:
    analyzer = None
    logger.warning("GroqMarketAnalyzer not available")


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _get_ai(alert: dict) -> dict:
    ai = alert.get("ai")
    if isinstance(ai, dict):
        return ai
    return alert if isinstance(alert, dict) else {}


def _load_dashboard_data() -> Dict[str, Any]:
    for candidate in [DASHBOARD_ALERTS_FILE, Path.cwd() / "dashboard_alerts.json", BASE_DIR.parent / "dashboard_alerts.json"]:
        if candidate.exists():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to read %s: %s", candidate.name, exc)
    return {"alerts": [], "ignored": [], "stats": {}}


def _load_usage_data() -> Dict[str, Any]:
    if not USAGE_FILE.exists():
        return {}
    try:
        return json.loads(USAGE_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to read usage file: %s", exc)
        return {}


def _save_usage_data(data: Dict[str, Any]) -> None:
    try:
        USAGE_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        logger.warning("Failed to save usage file: %s", exc)


def _current_key() -> str:
    return str(request.args.get("key", "")).strip()


def _allow_api_access() -> bool:
    user_key = _current_key()
    if ACCESS_KEY:
        return user_key == ACCESS_KEY
    return bool(user_key)


def _track_usage(endpoint: str, status: str = "ok") -> None:
    user_key = _current_key() or "public"
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    data = _load_usage_data()
    entry = data.get(user_key) or {
        "total_calls": 0,
        "today_calls": 0,
        "last_date": today,
        "first_seen": now.strftime("%d %b %Y, %I:%M %p"),
        "last_used": "",
        "last_ip": "",
        "last_status": "",
        "endpoints": {},
    }
    if entry.get("last_date") != today:
        entry["today_calls"] = 0
        entry["last_date"] = today
    entry["total_calls"] = int(entry.get("total_calls", 0)) + 1
    entry["today_calls"] = int(entry.get("today_calls", 0)) + 1
    entry["last_used"] = now.strftime("%d %b %Y, %I:%M %p")
    entry["last_ip"] = request.headers.get("X-Forwarded-For", request.remote_addr or "")
    entry["last_status"] = status
    entry.setdefault("endpoints", {})
    entry["endpoints"][endpoint] = int(entry["endpoints"].get(endpoint, 0)) + 1
    data[user_key] = entry
    _save_usage_data(data)


def _usage_summary() -> Dict[str, Any]:
    data = _load_usage_data()
    users = []
    total_calls = 0
    today_calls = 0
    for key, entry in data.items():
        total = int(entry.get("total_calls", 0))
        today = int(entry.get("today_calls", 0))
        total_calls += total
        today_calls += today
        users.append({
            "key": key,
            "total_calls": total,
            "today_calls": today,
            "last_used": entry.get("last_used", ""),
            "last_ip": entry.get("last_ip", ""),
            "last_status": entry.get("last_status", ""),
            "endpoints": entry.get("endpoints", {}),
        })
    users.sort(key=lambda x: (x["total_calls"], x["today_calls"]), reverse=True)
    return {
        "generated_at": datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "access_key": _current_key() or (ACCESS_KEY or "public"),
        "max_calls_per_key": MAX_CALLS_PER_KEY,
        "total_keys": len(users),
        "active_keys": sum(1 for u in users if u["today_calls"] > 0),
        "total_calls": total_calls,
        "today_calls": today_calls,
        "top_keys": users[:5],
        "all_keys": users[:20],
    }


@app.before_request
def _protect_api() -> Optional[Any]:
    if not request.path.startswith("/api/"):
        return None
    if not _allow_api_access():
        return jsonify({"error": "Unauthorized", "message": "Missing or invalid access key"}), 403
    return None


def _is_strong_alert(alert: dict) -> bool:
    ai = _get_ai(alert)
    if str(ai.get("category", "")).lower() == "ignore":
        return False
    return _safe_float(ai.get("strength", alert.get("strength", 0)), 0.0) >= 6


def _cluster_name_from_text(text: str) -> str:
    text = (text or "").lower()
    for name, keywords in LOCKED_CLUSTER_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            return name
    return "none"


def _cluster_decay(count: int) -> float:
    count = max(1, int(count or 1))
    return max(0.35, 1.0 - (count - 1) * 0.25)


def _sector_direction(bias: str) -> float:
    if bias == "bullish":
        return 1.0
    if bias == "bearish":
        return -1.0
    return 0.0


def _sector_relevance(cluster_name: str, sector: str) -> float:
    return CLUSTER_SECTOR_RELEVANCE.get(cluster_name, {}).get(sector, 0.2 if cluster_name != "none" else 0.1)


def _cluster_stats_from_alerts(alerts: List[dict]) -> Dict[str, Dict[str, float]]:
    stats: Dict[str, Dict[str, float]] = {}
    seen: Dict[str, int] = {}
    for alert in alerts:
        if not isinstance(alert, dict) or not _is_strong_alert(alert):
            continue
        ai = _get_ai(alert)
        text = f"{alert.get('headline', '')} {alert.get('description', '')} {ai.get('reason', '')} {ai.get('interpretation', '')}"
        cluster = str(ai.get("cluster_name", _cluster_name_from_text(text))).lower()
        if cluster == "none":
            continue
        seen[cluster] = seen.get(cluster, 0) + 1
        eff = _safe_float(ai.get("strength", 0), 0.0) * _cluster_decay(seen[cluster])
        stats.setdefault(cluster, {"count": 0.0, "bullish_strength": 0.0, "bearish_strength": 0.0, "dominance": 0.0, "conflict": 0.0})
        stats[cluster]["count"] += 1
        direction = str(ai.get("index", "none")).lower()
        if direction == "bullish":
            stats[cluster]["bullish_strength"] += eff
        elif direction == "bearish":
            stats[cluster]["bearish_strength"] += eff
    for cluster, s in stats.items():
        total = s["bullish_strength"] + s["bearish_strength"]
        if total > 0:
            diff = s["bullish_strength"] - s["bearish_strength"]
            s["dominance"] = abs(diff) / total
            s["conflict"] = min(s["bullish_strength"], s["bearish_strength"]) / total
    return stats


def calculate_sector_scores(alerts: List[dict]) -> Dict[str, Dict[str, float]]:
    sectors: Dict[str, Dict[str, float]] = {}
    seen: Dict[str, int] = {}
    for alert in alerts:
        if not isinstance(alert, dict) or not _is_strong_alert(alert):
            continue
        ai = _get_ai(alert)
        text = f"{alert.get('headline', '')} {alert.get('description', '')} {ai.get('reason', '')} {ai.get('interpretation', '')}"
        cluster = str(ai.get("cluster_name", _cluster_name_from_text(text))).lower()
        if cluster == "none":
            continue
        seen[cluster] = seen.get(cluster, 0) + 1
        decay = _cluster_decay(seen[cluster])
        cluster_stats = _cluster_stats_from_alerts([alert]).get(cluster, {"dominance": 0.0, "conflict": 0.0})
        cluster_factor = max(0.45, min(1.25, 0.85 + (cluster_stats["dominance"] * 0.35) - (cluster_stats["conflict"] * 0.45)))
        if str(ai.get("cluster_role", "neutral")).lower() == "conflicting":
            cluster_factor *= 0.85
        base = _safe_float(ai.get("strength", 0), 0.0) * decay * cluster_factor
        for sector, bias in (ai.get("sectors", {}) or {}).items():
            sectors.setdefault(sector, {"bullish": 0.0, "bearish": 0.0, "neutral": 0.0, "score": 0.0})
            rel = _sector_relevance(cluster, sector)
            direction = _sector_direction(bias)
            if direction == 0:
                sectors[sector]["neutral"] += base * rel * 0.25
                continue
            contribution = direction * base * rel
            sectors[sector]["score"] += contribution
            if contribution > 0:
                sectors[sector]["bullish"] += contribution
            else:
                sectors[sector]["bearish"] += abs(contribution)
    out: Dict[str, Dict[str, float]] = {}
    for sector, c in sectors.items():
        out[sector] = {
            "net_score": round(c["bullish"] - c["bearish"], 2),
            "weighted_score": round(c["score"], 2),
            "trend": "bullish" if c["score"] > 0 else "bearish" if c["score"] < 0 else "neutral",
            "total_mentions": round(c["bullish"] + c["bearish"] + c["neutral"], 2),
        }
    return out


def calculate_index_bias_scores(alerts: List[dict]) -> Dict[str, Any]:
    sector_scores = calculate_sector_scores(alerts)
    cluster_context = _cluster_stats_from_alerts(alerts)
    cluster_vals = list(cluster_context.values())
    if cluster_vals:
        avg_conflict = sum(v["conflict"] for v in cluster_vals) / len(cluster_vals)
        avg_dominance = sum(v["dominance"] for v in cluster_vals) / len(cluster_vals)
        penalty = max(0.55, min(1.0, 1.0 - (avg_conflict * 0.35) + (avg_dominance * 0.10)))
    else:
        penalty = 1.0

    results: Dict[str, Any] = {}
    for index_name, weights in INDEX_WEIGHTS.items():
        total_score = 0.0
        total_weight = 0.0
        for sector, weight in weights.items():
            sec = sector_scores.get(sector)
            if not sec or sec.get("weighted_score", 0.0) == 0:
                continue
            total_score += sec["weighted_score"] * weight
            total_weight += weight
        score = (total_score / total_weight) if total_weight else 0.0
        score *= penalty
        abs_score = round(abs(score) * 10)
        bias = "neutral" if abs_score < 8 else ("bullish" if score > 0 else "bearish")
        results[index_name] = {"score": round(score, 2), "bias": bias, "confidence": abs_score}
    results["cluster_context"] = cluster_context
    return results


def gather_market_data() -> Dict[str, Any]:
    dashboard_data = _load_dashboard_data()
    alerts = dashboard_data.get("alerts", []) or []
    recent_alerts = []
    strong_count = 0
    current_time = time.time()
    for alert in alerts:
        if not isinstance(alert, dict):
            continue
        ai = _get_ai(alert)
        alert_time = _safe_float(alert.get("timestamp", 0), 0.0)
        if current_time - alert_time < 86400:
            recent_alerts.append({
                "headline": alert.get("headline", ""),
                "index": ai.get("index", "none"),
                "strength": ai.get("strength", 0),
                "cluster_name": ai.get("cluster_name", "none"),
                "cluster_role": ai.get("cluster_role", "neutral"),
                "impact_type": ai.get("impact_type", "sentiment"),
                "decay_factor": ai.get("decay_factor", 1.0),
                "sectors": ai.get("sectors", {}),
                "interpretation": ai.get("interpretation", ""),
            })
        if _is_strong_alert(alert):
            strong_count += 1
    return {
        "timestamp": datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "total_alerts": len(alerts),
        "strong_alerts": strong_count,
        "recent_important_news": recent_alerts[:10],
        "sector_performance": calculate_sector_scores(alerts),
        "index_bias": calculate_index_bias_scores(alerts),
        "cluster_context": _cluster_stats_from_alerts(alerts),
        "overall_sentiment": dashboard_data.get("stats", {}).get("overall_bias", "neutral"),
        "volatility": "Moderate" if strong_count else "Unknown",
        "fii_activity": "Unknown",
    }


@app.route("/", methods=["GET"])
@app.route("/dashboard.html", methods=["GET"])
def serve_dashboard():
    return Response(DASHBOARD_HTML, mimetype="text/html")


@app.route("/dashboard_alerts.json", methods=["GET"])
def serve_dashboard_alerts():
    if DASHBOARD_ALERTS_FILE.exists():
        return Response(DASHBOARD_ALERTS_FILE.read_text(encoding="utf-8"), mimetype="application/json")
    return jsonify({"alerts": [], "ignored": [], "stats": {}, "generated_at": None})


@app.route("/api/market-analysis", methods=["GET"])
def get_market_analysis():
    try:
        market_data = gather_market_data()
        analysis = analyzer.generate_market_analysis(market_data) if analyzer is not None else "Analyzer module not available. Configure GROQ_API_KEY / OPENROUTER_API_KEY."
        _track_usage("/api/market-analysis", "ok")
        return jsonify({"analysis": analysis, "timestamp": time.time(), "status": "success"})
    except Exception as exc:
        _track_usage("/api/market-analysis", "error")
        logger.exception("market analysis failed")
        return jsonify({"analysis": f"Error generating analysis: {exc}", "timestamp": time.time(), "status": "error"}), 500


@app.route("/api/usage-stats", methods=["GET"])
def usage_stats():
    _track_usage("/api/usage-stats", "ok")
    return jsonify(_usage_summary())


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "time": time.time(), "dashboard": DASHBOARD_FILE.exists(), "alerts_file": DASHBOARD_ALERTS_FILE.exists(), "usage_file": USAGE_FILE.exists()})


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Trading Research Dashboard</title>
  <style>
    :root{--bg:#0a0f1e;--panel:#10172b;--panel2:#151f36;--border:#24314d;--text:#e8eefc;--muted:#93a4c3;--green:#22c55e;--red:#ff5c7a;--yellow:#f2c94c;--blue:#4cc9f0;--grey:#64748b}
    *{box-sizing:border-box}
    html,body{margin:0;padding:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif}
    body{overflow-y:scroll}
    .wrap{max-width:1680px;margin:0 auto;padding:14px}
    .header,.section{background:linear-gradient(180deg,var(--panel2),var(--panel));border:1px solid var(--border);border-radius:18px;padding:14px;margin-bottom:14px}
    h1{margin:0;font-size:1.6rem;line-height:1.1}
    h2{margin:0;font-size:1.05rem}
    .sub{margin-top:6px;color:var(--muted)}
    .tabs{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
    .tab,.btn{border:1px solid var(--border);background:var(--panel);color:var(--text);padding:10px 12px;border-radius:12px;cursor:pointer;font-weight:700}
    .tab.active{border-color:var(--blue)}
    .topbar{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin-bottom:14px}
    .stat{background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:12px;min-height:86px}
    .label{color:var(--muted);font-size:.82rem}
    .value{font-size:1.45rem;font-weight:900;margin-top:4px;word-break:break-word}
    .hint{color:var(--muted);font-size:.78rem;margin-top:4px}
    .grid3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
    .grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
    .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}
    .usage-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
    .usage-list{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin-top:10px}
    .u-card,.u-row{background:rgba(255,255,255,.03);border:1px solid var(--border);border-radius:12px}
    .u-card{padding:10px 10px 9px;min-height:74px}
    .u-row{padding:10px}
    .u-label{font-size:.7rem;font-weight:800;color:var(--muted);letter-spacing:.2px}
    .u-value{font-size:1.18rem;font-weight:900;line-height:1.1;margin-top:4px;word-break:break-word}
    .u-sub{font-size:.68rem;color:var(--muted);margin-top:4px}
    .u-row .k{font-size:.88rem;font-weight:800;word-break:break-word}
    .u-row .m{font-size:.72rem;color:var(--muted);margin-top:3px}
    .usage-share{margin-top:10px;padding:10px 12px;border:1px solid var(--border);border-radius:12px;background:rgba(255,255,255,.02);color:var(--muted)}
    .usage-share b{color:var(--text);word-break:break-all}
    .card{background:var(--panel);border:1px solid var(--border);border-radius:16px;padding:14px}
    .headline{font-weight:900;font-size:1rem;line-height:1.35}
    .time{color:var(--muted);font-size:.8rem;white-space:nowrap}
    .pill{display:inline-flex;align-items:center;gap:5px;padding:5px 10px;border-radius:999px;border:1px solid var(--border);font-size:.78rem;font-weight:800}
    .green{color:var(--green)} .red{color:var(--red)} .yellow{color:var(--yellow)} .blue{color:var(--blue)} .grey{color:var(--grey)}
    .meta{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}
    .body{background:rgba(255,255,255,.02);border:1px solid rgba(255,255,255,.05);border-radius:12px;padding:12px}
    .line{margin:6px 0;color:#dbe6ff}
    .line small{color:var(--muted)}
    .interp{margin-top:8px;line-height:1.5}
    .section-head{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px}
    .search{min-width:240px;padding:10px 12px;border-radius:12px;border:1px solid var(--border);background:var(--bg);color:var(--text)}
    .sector-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px}
    .sector-box{border:1px solid var(--border);border-radius:12px;padding:10px;background:rgba(255,255,255,.02);cursor:pointer}
    .sector-box .name{font-weight:900;font-size:.9rem}
    .bar{height:6px;background:#0f172a;border:1px solid var(--border);border-radius:999px;overflow:hidden;margin-top:6px}
    .bar>div{height:100%;display:inline-block}
    .b{background:var(--green)} .s{background:var(--red)} .n{background:var(--yellow)} .x{background:var(--grey)}
    .index-card{border:2px solid var(--border);border-radius:14px;padding:12px;cursor:pointer}
    .index-card.bullish{border-color:var(--green)} .index-card.bearish{border-color:var(--red)} .index-card.neutral{border-color:var(--yellow)}
    .empty{color:var(--muted);text-align:center;padding:24px;border:1px dashed var(--border);border-radius:14px}
    .collapsed{display:none}
    .filter-badge{display:inline-block;background:var(--blue);color:#fff;padding:4px 10px;border-radius:999px;font-size:.8rem;margin-left:8px}
    @media (max-width:980px){.topbar{grid-template-columns:repeat(2,minmax(0,1fr))}.grid3,.grid2{grid-template-columns:1fr}.cards{grid-template-columns:1fr}.usage-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.usage-list{grid-template-columns:1fr}}
  </style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>📊 Trading Research Dashboard</h1>
    <div class="sub">Locked intelligence: strong news only · cluster conflict · sector relevance · index weighting</div>
    <div class="tabs">
      <button class="tab active" data-tab="important">Important</button>
      <button class="tab" data-tab="ignore">Ignore</button>
      <button class="tab" data-tab="research">🔍 Research View</button>
    </div>
  </div>

  <div class="topbar">
    <div class="stat"><div class="label">Total Alerts</div><div id="totalAlerts" class="value">0</div><div class="hint">Important + ignored</div></div>
    <div class="stat"><div class="label">Important</div><div id="importantCount" class="value">0</div><div class="hint">Trade-worthy news</div></div>
    <div class="stat"><div class="label">Ignored</div><div id="ignoredCount" class="value">0</div><div class="hint">No market impact</div></div>
    <div class="stat"><div class="label">State</div><div id="marketState" class="value">WAIT</div><div class="hint">Sector weighted state</div></div>
    <div class="stat"><div class="label">Last Update</div><div id="lastUpdate" class="value" style="font-size:1rem;line-height:1.3">—</div><div class="hint">dashboard_alerts.json</div></div>
  </div>

  <div class="section">
    <div class="section-head">
      <h2>📊 Usage Panel</h2>
      <button class="btn" onclick="loadUsagePanel()">🔄 Refresh</button>
    </div>
    <div id="usageStatsGrid" class="usage-grid"></div>
    <div id="usageTopKeys" class="usage-list"></div>
    <div class="usage-share">Share link: <b id="shareLinkText">—</b></div>
  </div>

  <div class="section">
    <div class="section-head"><h2>📈 Index Sector Weighted Bias</h2><button class="btn" onclick="loadDashboard()">🔄 Refresh</button></div>
    <div id="indexBiasCards" class="grid3"></div>
  </div>

  <div class="section">
    <div class="section-head"><h2>🤖 AI Market Analysis</h2><button class="btn" onclick="generateAIAnalysis()" id="aiAnalysisBtn">Generate Analysis</button></div>
    <div id="aiAnalysisContainer" class="card collapsed"><div id="aiAnalysisContent" style="white-space:pre-wrap;line-height:1.6"></div></div>
  </div>

  <div class="section">
    <div class="section-head"><h2>Sector Bias Summary</h2></div>
    <div id="sectorSummary" class="sector-grid"></div>
  </div>

  <div class="section">
    <div class="section-head"><h2>Index / Commodity Summary</h2><input id="search" class="search" placeholder="Search headline..." oninput="render()" /></div>
    <div id="summaryPanel" class="grid2"></div>
  </div>

  <div class="section" id="importantSection">
    <div class="section-head"><h2>Important Alerts<span id="filterBadge"></span></h2><button class="btn" onclick="toggleSection('importantCards')">Show / Hide</button></div>
    <div id="importantCards" class="cards"></div>
  </div>

  <div class="section">
    <div class="section-head"><h2>Ignore Alerts</h2><button class="btn" onclick="toggleSection('ignoreCards')">Show / Hide</button></div>
    <div id="ignoreCards" class="cards collapsed"></div>
  </div>

  <div class="section">
    <div class="section-head"><h2>Research View</h2><button class="btn" onclick="toggleSection('researchCards')">Show / Hide</button></div>
    <div id="researchCards" class="cards collapsed"></div>
  </div>
</div>

<script>
const DASHBOARD_URL = 'dashboard_alerts.json';
let dashboard = {alerts: [], ignored: [], stats: {}};
let currentFilter = null;
const ACCESS_KEY = new URLSearchParams(window.location.search).get('key') || '';

function apiUrl(path){ const joiner = path.includes('?') ? '&' : '?'; return path + joiner + 'key=' + encodeURIComponent(ACCESS_KEY); }
function shareUrl(){ try { const u = new URL(window.location.href); if (ACCESS_KEY) u.searchParams.set('key', ACCESS_KEY); return u.toString(); } catch (e) { return window.location.href; } }

const sectors = ['banking','it','auto','oil_gas','pharma','fmcg','metals','realty','power','infra','defence','aviation','telecom','consumer_durables','cement','financials','insurance','energy','chemicals','media','textiles'];
const LOCKED_CLUSTER_KEYWORDS = {geopolitics:['iran','israel','war','strike','missile','attack','conflict','gaza','russia','ukraine'], recession:['recession','blackrock','fink','crisis','crash','downturn'], inflation:['inflation','rate hike','ecb','fed','rbi','interest','borrowing cost'], oil:['oil','crude','opec','energy','supply','supercycle']};
const CLUSTER_SECTOR_RELEVANCE = {geopolitics:{oil_gas:0.95,energy:0.85,metals:0.55,banking:0.45,financials:0.45,it:0.25,pharma:0.35,fmcg:0.30,auto:0.25,realty:0.20,infra:0.35,defence:0.60,aviation:0.35,telecom:0.25,consumer_durables:0.20,cement:0.30,insurance:0.35,chemicals:0.30,media:0.20,textiles:0.20}, recession:{it:0.80,fmcg:0.55,banking:0.50,financials:0.50,auto:0.45,realty:0.55,infra:0.45,metals:0.50,pharma:0.35,oil_gas:0.35,energy:0.35,insurance:0.35}, inflation:{banking:0.70,financials:0.65,auto:0.55,fmcg:0.55,realty:0.60,infra:0.55,cement:0.50,oil_gas:0.55,energy:0.50,metals:0.40,it:0.25,consumer_durables:0.50,telecom:0.35,pharma:0.30,insurance:0.35}, oil:{oil_gas:1.00,energy:0.90,aviation:0.70,auto:0.50,fmcg:0.35,banking:0.35,financials:0.35,infra:0.30,metals:0.45,defence:0.25,pharma:0.25,consumer_durables:0.30}};
const NIFTY50_WEIGHTS = {financials:35.2, banking:30.5, it:16.8, oil_gas:10.3, fmcg:7.5, auto:6.2, pharma:4.8, metals:4.1, cement:2.8, power:2.5, realty:1.5, telecom:1.2, infra:1.0, chemicals:0.8, media:0.5, textiles:0.3, consumer_durables:0.5, aviation:0.3, defence:0.2, insurance:10.0, energy:5.0};
const BANKNIFTY_WEIGHTS = {banking:85.0, financials:15.0};
const MIDCAP_WEIGHTS = {it:12.0, pharma:10.0, auto:9.0, chemicals:8.0, financials:8.0, banking:7.0, metals:7.0, infra:6.0, realty:5.0, cement:5.0, power:5.0, fmcg:4.0, consumer_durables:4.0, telecom:3.0, oil_gas:3.0, defence:2.0, aviation:1.0, media:0.5, textiles:0.5, insurance:5.0, energy:4.0};

function toTitle(s){ return String(s).split('_').map(w => w ? w[0].toUpperCase() + w.slice(1) : '').join(' '); }
function esc(s){ return String(s ?? '').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;').replaceAll("'",'&#39;'); }
function biasClass(val){ if (val === 'bullish' || val === 'up') return 'green'; if (val === 'bearish' || val === 'down') return 'red'; if (val === 'neutral') return 'yellow'; return 'grey'; }
function strengthLabel(val){ const n = Number(val || 0); if (n <= 3) return 'noise'; if (n <= 5) return 'weak'; if (n <= 7) return 'moderate'; return 'strong'; }
function safeNum(v, d=0){ const n = Number(v); return Number.isFinite(n) ? n : d; }
function getAlertText(alert){ const ai = alert?.ai || {}; return `${alert?.headline || ''} ${alert?.description || ''} ${ai?.reason || ''} ${ai?.interpretation || ''}`.toLowerCase(); }
function getAlertStrength(alert){ return safeNum(alert?.ai?.strength ?? alert?.strength, 0); }
function isStrongAlert(alert){ const ai = alert?.ai || {}; if (String(ai.category || '').toLowerCase() === 'ignore') return false; return getAlertStrength(alert) >= 6; }
function detectClusterName(alert){ const text = getAlertText(alert); for (const [name, keywords] of Object.entries(LOCKED_CLUSTER_KEYWORDS)) { if (keywords.some(kw => text.includes(kw))) return name; } return String(alert?.ai?.cluster_name || 'none').toLowerCase(); }
function clusterDecay(count){ const n = Math.max(1, Number(count || 1)); return Math.max(0.35, 1 - (n - 1) * 0.25); }
function sectorDirection(bias){ if (bias === 'bullish') return 1; if (bias === 'bearish') return -1; return 0; }
function getSectorRelevance(clusterName, sector){ const map = CLUSTER_SECTOR_RELEVANCE[clusterName] || {}; return map[sector] ?? (clusterName !== 'none' ? 0.2 : 0.1); }
function toggleSection(id){ const el = document.getElementById(id); if (el){ el.classList.toggle('collapsed'); } }
function switchTab(tab){ document.querySelectorAll('.tab').forEach(el => el.classList.toggle('active', el.dataset.tab === tab)); if (tab === 'important') document.getElementById('importantSection').scrollIntoView({behavior:'smooth', block:'start'}); else if (tab === 'ignore') document.getElementById('ignoreCards').scrollIntoView({behavior:'smooth', block:'start'}); else document.getElementById('researchCards').scrollIntoView({behavior:'smooth', block:'start'}); }
document.querySelectorAll('.tab').forEach(el => el.addEventListener('click', () => switchTab(el.dataset.tab)));

function buildSectorStats(alerts){ const stats = {}; sectors.forEach(s => stats[s] = {bullish:0,bearish:0,neutral:0,none:0}); (alerts || []).forEach(alert => { const ai = alert.ai || {}; const sec = ai.sectors || {}; sectors.forEach(s => { const v = sec[s] || 'none'; if (stats[s][v] !== undefined) stats[s][v] += 1; }); }); return stats; }
function buildClusterStats(alerts){ const stats = {}; const order = {}; (alerts || []).forEach(alert => { if (!isStrongAlert(alert)) return; const ai = alert.ai || {}; const cluster = detectClusterName(alert); if (cluster === 'none') return; const strength = getAlertStrength(alert); const dir = String(ai.index || 'none').toLowerCase(); if (!stats[cluster]) { stats[cluster] = {count:0, bullish_strength:0, bearish_strength:0, dominance:0, conflict:0, role:'neutral'}; order[cluster] = 0; } order[cluster] += 1; const eff = strength * clusterDecay(order[cluster]); stats[cluster].count += 1; if (dir === 'bullish') stats[cluster].bullish_strength += eff; else if (dir === 'bearish') stats[cluster].bearish_strength += eff; }); Object.values(stats).forEach(s => { const total = s.bullish_strength + s.bearish_strength; if (total <= 0) return; const direction = s.bullish_strength - s.bearish_strength; s.dominance = Math.abs(direction) / total; s.conflict = Math.min(s.bullish_strength, s.bearish_strength) / total; if (s.conflict >= 0.35 && s.dominance < 0.4) s.role = 'conflicting'; else if (s.dominance >= 0.6 && s.conflict < 0.25) s.role = 'reinforcing'; else s.role = 'continuation'; }); return stats; }
function calculateSectorImpact(alerts){ const impact = {}; const clusterStats = buildClusterStats(alerts); const order = {}; (alerts || []).forEach(alert => { if (!isStrongAlert(alert)) return; const ai = alert.ai || {}; const cluster = detectClusterName(alert); if (cluster === 'none') return; order[cluster] = (order[cluster] || 0) + 1; const decay = clusterDecay(order[cluster]); const clusterMeta = clusterStats[cluster] || {dominance:0, conflict:0, role:'neutral'}; let clusterFactor = Math.max(0.45, Math.min(1.25, 0.85 + (clusterMeta.dominance * 0.35) - (clusterMeta.conflict * 0.45))); if (clusterMeta.role === 'conflicting') clusterFactor *= 0.85; const base = getAlertStrength(alert) * decay * clusterFactor; for (const [sector, bias] of Object.entries(ai.sectors || {})) { if (!impact[sector]) impact[sector] = {score:0, bullish:0, bearish:0, neutral:0, count:0}; const dir = sectorDirection(bias); const relevance = getSectorRelevance(cluster, sector); impact[sector].count += 1; if (dir === 0) { impact[sector].neutral += base * relevance * 0.25; continue; } const contribution = dir * base * relevance; impact[sector].score += contribution; if (contribution > 0) impact[sector].bullish += contribution; else impact[sector].bearish += Math.abs(contribution); } }); return impact; }
function calculateIndexBias(alerts, weights){ const sectorImpact = calculateSectorImpact(alerts); const clusterStats = buildClusterStats(alerts); let totalScore = 0; let totalWeight = 0; for (const [sector, weight] of Object.entries(weights)) { const s = sectorImpact[sector]; if (!s || s.score === 0) continue; totalScore += s.score * weight; totalWeight += weight; } if (totalWeight === 0) return {bias:'none', score:0}; const normalizedScore = totalScore / totalWeight; const clusterValues = Object.values(clusterStats); let penalty = 1; if (clusterValues.length) { const avgConflict = clusterValues.reduce((a, c) => a + c.conflict, 0) / clusterValues.length; const avgDominance = clusterValues.reduce((a, c) => a + c.dominance, 0) / clusterValues.length; penalty = Math.max(0.55, Math.min(1.0, 1 - (avgConflict * 0.35) + (avgDominance * 0.10))); } const adjusted = normalizedScore * penalty; const absScore = Math.min(100, Math.round(Math.abs(adjusted) * 10)); if (absScore < 8) return {bias:'none', score:absScore}; return adjusted > 0 ? {bias:'bullish', score:absScore} : {bias:'bearish', score:absScore}; }
function renderIndexBiasCards(alerts){ const root = document.getElementById('indexBiasCards'); const indices = [{name:'NIFTY 50', weights:NIFTY50_WEIGHTS, emoji:'📊'},{name:'BANK NIFTY', weights:BANKNIFTY_WEIGHTS, emoji:'🏦'},{name:'NIFTY MIDCAP', weights:MIDCAP_WEIGHTS, emoji:'📈'}]; root.innerHTML = indices.map(idx => { const {bias, score} = calculateIndexBias(alerts, idx.weights); const biasText = bias === 'none' ? 'NEUTRAL' : bias.toUpperCase(); const biasEmoji = bias === 'bullish' ? '🟢' : bias === 'bearish' ? '🔴' : '🟡'; let state = 'WAIT'; let stateClass = 'grey'; if (bias === 'bullish' && score >= 70) { state = 'LONG'; stateClass = 'green'; } else if (bias === 'bearish' && score >= 70) { state = 'SHORT'; stateClass = 'red'; } else if (bias !== 'none' && score >= 50) { state = 'TREND'; stateClass = 'blue'; } else if (bias !== 'none' && score >= 30) { state = 'SETUP'; stateClass = 'yellow'; } return `<div class="index-card ${bias}" onclick="filterByIndex('${bias}')"><div class="headline">${idx.emoji} ${idx.name}</div><div class="meta"><span class="pill">${biasEmoji} ${biasText}</span><span class="pill ${stateClass}">${state}</span></div><div class="line"><small>Sector Weighted Score:</small> <b>${score}</b>/100</div><div class="line"><small>Confidence:</small> ${score}%</div></div>`; }).join(''); const overall = calculateIndexBias(alerts, NIFTY50_WEIGHTS); document.getElementById('marketState').textContent = overall.bias === 'bullish' && overall.score >= 70 ? 'LONG' : overall.bias === 'bearish' && overall.score >= 70 ? 'SHORT' : overall.bias !== 'none' && overall.score >= 50 ? 'TREND' : overall.bias !== 'none' && overall.score >= 30 ? 'SETUP' : 'WAIT'; }
function getDominantBias(counts){ const max = Math.max(counts.bullish || 0, counts.bearish || 0, counts.neutral || 0); if (max === 0) return 'none'; if ((counts.bullish || 0) === max) return 'bullish'; if ((counts.bearish || 0) === max) return 'bearish'; if ((counts.neutral || 0) === max) return 'neutral'; return 'none'; }
function filterBySector(sector, bias){ currentFilter = {type:'sector', value:{sector, bias}, label:`${toTitle(sector)} ${toTitle(bias)}`}; render(); }
function filterByIndex(value){ currentFilter = {type:'index', value:value, label:`${toTitle(value)} Index`}; render(); }
function filterByCommodity(commodity, direction){ currentFilter = {type:'commodity', value:{commodity, direction}, label:`${toTitle(commodity)} ${toTitle(direction)}`}; render(); }
function filterByStrength(band){ currentFilter = {type:'strength', value:band, label:`${toTitle(band)} Signals`}; render(); }
function clearFilter(){ currentFilter = null; render(); }
function renderSectorSummary(alerts){ const stats = buildSectorStats(alerts); const root = document.getElementById('sectorSummary'); root.innerHTML = sectors.map(s => { const c = stats[s]; const total = c.bullish + c.bearish + c.neutral + c.none; const max = Math.max(total, 1); const b = Math.round((c.bullish/max) * 100); const r = Math.round((c.bearish/max) * 100); const y = Math.round((c.neutral/max) * 100); const x = Math.max(0, 100 - b - r - y); const dominant = getDominantBias(c); return `<div class="sector-box" onclick="filterBySector('${s}', '${dominant}')"><div class="name">${toTitle(s)}</div><div class="meta"><span class="pill green">🟢 ${c.bullish}</span><span class="pill red">🔴 ${c.bearish}</span><span class="pill yellow">🟡 ${c.neutral}</span></div><div class="bar"><div class="b" style="width:${b}%"></div><div class="s" style="width:${r}%"></div><div class="n" style="width:${y}%"></div><div class="x" style="width:${x}%"></div></div></div>`; }).join(''); }
function renderSummary(){ const stats = dashboard.stats || {}; const indexCounts = stats.index_counts || {}; const comm = stats.commodity_counts || {}; const oil = comm.oil || {}; const gold = comm.gold || {}; const strengthBands = stats.strength_bands || {}; const cards = [
  {label:'Bullish Index', value:indexCounts.bullish || 0, action:() => filterByIndex('bullish')},
  {label:'Bearish Index', value:indexCounts.bearish || 0, action:() => filterByIndex('bearish')},
  {label:'Neutral Index', value:indexCounts.neutral || 0, action:() => filterByIndex('neutral')},
  {label:'Oil Up', value:oil.up || 0, action:() => filterByCommodity('oil', 'up')},
  {label:'Oil Down', value:oil.down || 0, action:() => filterByCommodity('oil', 'down')},
  {label:'Gold Up', value:gold.up || 0, action:() => filterByCommodity('gold', 'up')},
  {label:'Gold Down', value:gold.down || 0, action:() => filterByCommodity('gold', 'down')},
  {label:'Strong Signals', value:strengthBands.strong || 0, action:() => filterByStrength('strong')},
]; document.getElementById('summaryPanel').innerHTML = cards.map(card => `<div class="card" onclick="(${card.action.toString()})()" style="cursor:pointer"><div class="headline">${card.label}</div><div class="value" style="font-size:1.5rem">${card.value}</div></div>`).join(''); }
function formatTime(ts){ try { return new Date(ts).toLocaleString(); } catch(e){ return ts || ''; } }
function makeCard(entry, isIgnored=false){ const ai = entry.ai || {}; const headline = esc(entry.headline || ''); const interpretation = esc(ai.interpretation || 'no market impact'); const reason = esc(ai.reason || 'no market impact'); const index = esc(ai.index || 'none'); const strength = Number(ai.strength || 0); const band = esc(ai.strength_label || strengthLabel(strength)); const commodities = ai.commodities || {}; const sectorsObj = ai.sectors || {}; const bullish = Object.entries(sectorsObj).filter(([_,v]) => v === 'bullish').map(([k]) => toTitle(k)); const bearish = Object.entries(sectorsObj).filter(([_,v]) => v === 'bearish').map(([k]) => toTitle(k)); const category = esc(ai.category || (isIgnored ? 'ignore' : 'important')); const time = esc(formatTime(entry.timestamp)); return `<div class="card"><div class="headline">${headline}</div><div class="time">${time}</div><div class="meta"><span class="pill ${isIgnored ? 'grey' : biasClass(index.toLowerCase())}">${isIgnored ? '⚪ IGNORE' : `📊 ${index.toUpperCase()}`}</span><span class="pill blue">⚡ ${strength}/10 (${band})</span><span class="pill grey">${category.toUpperCase()}</span></div><div class="body"><div class="line"><small>Oil:</small> ${esc(commodities.oil || 'none')} &nbsp; | &nbsp; <small>Gold:</small> ${esc(commodities.gold || 'none')}</div><div class="line"><small>Bullish sectors:</small> ${esc(bullish.length ? bullish.join(', ') : 'none')}</div><div class="line"><small>Bearish sectors:</small> ${esc(bearish.length ? bearish.join(', ') : 'none')}</div><div class="interp"><small>Interpretation:</small> ${interpretation}</div><div class="line" style="margin-top:10px"><small>Reason:</small> ${reason}</div>${entry.link ? `<div class="line"><a class="blue" href="${esc(entry.link)}" target="_blank" rel="noopener">Read full story →</a></div>` : ''}</div></div>`; }
function filterAlerts(alerts){ if (!currentFilter) return alerts; return alerts.filter(alert => { const ai = alert.ai || {}; if (currentFilter.type === 'index') return String(ai.index || '').toLowerCase() === String(currentFilter.value || '').toLowerCase(); if (currentFilter.type === 'commodity') { const {commodity, direction} = currentFilter.value; return (ai.commodities || {})[commodity] === direction; } if (currentFilter.type === 'sector') { const {sector, bias} = currentFilter.value; return (ai.sectors || {})[sector] === bias; } if (currentFilter.type === 'strength') { return (ai.strength_label || strengthLabel(ai.strength || 0)) === currentFilter.value; } return true; }); }
function render(){ const query = document.getElementById('search').value.trim().toLowerCase(); const allAlerts = (dashboard.alerts || []).filter(x => !query || String(x.headline || '').toLowerCase().includes(query)); const ignored = (dashboard.ignored || []).filter(x => !query || String(x.headline || '').toLowerCase().includes(query)); const visible = filterAlerts(allAlerts); const filterBadge = document.getElementById('filterBadge'); filterBadge.innerHTML = currentFilter ? `<span class="filter-badge" onclick="clearFilter()" style="cursor:pointer">🔍 ${currentFilter.label} ✕</span>` : ''; document.getElementById('importantCards').innerHTML = visible.length ? visible.map(x => makeCard(x, false)).join('') : `<div class="empty">${currentFilter ? 'No alerts match this filter' : 'No important alerts yet'}</div>`; document.getElementById('ignoreCards').innerHTML = ignored.length ? ignored.map(x => makeCard(x, true)).join('') : '<div class="empty">No ignored alerts yet</div>'; document.getElementById('researchCards').innerHTML = [...visible.slice(0, 20), ...ignored.slice(0, 20)].map(x => makeCard(x, (x.ai || {}).category === 'ignore')).join('') || '<div class="empty">No research data yet</div>'; document.getElementById('totalAlerts').textContent = String(dashboard.stats?.total_count ?? (allAlerts.length + ignored.length)); document.getElementById('importantCount').textContent = String(dashboard.stats?.important_count ?? allAlerts.length); document.getElementById('ignoredCount').textContent = String(dashboard.stats?.ignored_count ?? ignored.length); document.getElementById('lastUpdate').textContent = dashboard.generated_at ? formatTime(dashboard.generated_at) : '—'; renderSummary(); renderSectorSummary(allAlerts); renderIndexBiasCards(allAlerts); }
async function loadDashboard(){ try { const res = await fetch(DASHBOARD_URL + '?t=' + Date.now()); if (!res.ok) throw new Error('dashboard file not found'); dashboard = await res.json(); dashboard.alerts = dashboard.alerts || []; dashboard.ignored = dashboard.ignored || []; dashboard.stats = dashboard.stats || {}; render(); } catch (err) { console.error(err); document.getElementById('importantCards').innerHTML = '<div class="empty">Could not load dashboard_alerts.json</div>'; } }
async function loadUsagePanel(){ const grid = document.getElementById('usageStatsGrid'); const top = document.getElementById('usageTopKeys'); const share = document.getElementById('shareLinkText'); if (share) share.textContent = shareUrl(); if (!ACCESS_KEY && !location.search.includes('key=')) { if (grid) grid.innerHTML = '<div class="empty">Add ?key=YOUR_KEY to the URL to enable shared API access and tracking.</div>'; if (top) top.innerHTML = ''; return; } try { if (grid) grid.innerHTML = '<div class="empty">Loading usage data...</div>'; const res = await fetch(apiUrl('/api/usage-stats')); if (!res.ok) throw new Error('usage API failed'); const data = await res.json(); if (grid) { const cards = [['Total Keys', data.total_keys || 0, 'Shared users'], ['Active Keys', data.active_keys || 0, 'Used today'], ['Total Calls', data.total_calls || 0, 'All endpoints'], ['Today Calls', data.today_calls || 0, 'Reset daily'], ['Max / Key', data.max_calls_per_key || 0, 'Per shared key'], ['Access Key', data.access_key || '—', 'Current share key']]; grid.innerHTML = cards.map(c => `<div class="u-card"><div class="u-label">${c[0]}</div><div class="u-value">${c[1]}</div><div class="u-sub">${c[2]}</div></div>`).join(''); } if (top) { const rows = (data.top_keys || []).slice(0, 5); top.innerHTML = rows.length ? rows.map(item => `<div class="u-row"><div class="k">${esc(item.key)}</div><div class="m">Calls: ${item.total_calls || 0} · Today: ${item.today_calls || 0}<br/>Last: ${esc(item.last_used || '—')}<br/>IP: ${esc(item.last_ip || '—')}</div></div>`).join('') : '<div class="empty">No usage data yet</div>'; } } catch (err) { console.error(err); if (grid) grid.innerHTML = '<div class="empty">Usage stats not available: usage API failed</div>'; if (top) top.innerHTML = ''; } }
async function generateAIAnalysis(){ const btn = document.getElementById('aiAnalysisBtn'); const container = document.getElementById('aiAnalysisContainer'); const content = document.getElementById('aiAnalysisContent'); btn.disabled = true; btn.textContent = '⏳ Generating...'; container.classList.remove('collapsed'); content.textContent = 'Analyzing market data...'; try { const response = await fetch(apiUrl('/api/market-analysis')); const data = await response.json(); content.textContent = data.analysis || 'No analysis returned'; btn.textContent = '🔄 Refresh Analysis'; } catch (error) { content.textContent = `Error: ${error.message}

Make sure the backend endpoint is running.`; btn.textContent = '🤖 Try Again'; } finally { btn.disabled = false; } }
window.addEventListener('load', () => { loadDashboard(); loadUsagePanel(); setInterval(loadDashboard, 30000); setInterval(loadUsagePanel, 60000); });
</script>
</body>
</html>
"""

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8001"))
    app.run(host="0.0.0.0", port=port, debug=True)
