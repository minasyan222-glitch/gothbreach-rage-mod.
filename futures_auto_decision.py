#!/usr/bin/env python3
import json
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from pybit.unified_trading import HTTP

CATEGORY = "linear"
TESTNET = False

SYMBOLS = [
    "ETHUSDT", "SOLUSDT", "BNBUSDT", "SUIUSDT", "ADAUSDT",
    "XRPUSDT", "DOGEUSDT", "LINKUSDT", "AVAXUSDT",
]

KLINE_INTERVAL = "5"
KLINE_LIMIT = 240
BTC_INTERVAL = "15"
BTC_LIMIT = 240

MAX_LOSS_PER_TRADE_USDT = 0.03
MIN_ORDER_VALUE_USDT = 5.10
MAX_POSITIONS = 1
TAKER_FEE_RATE = 0.00055
SL_ATR_MULT = 0.80
TP_ATR_MULT = 1.60
SYMBOL_COOLDOWN_SEC = 1800

STATE_PATH = Path("/root/auto_decision_state.json")
JOURNAL_PATH = Path("/root/trade_journal.jsonl")


@dataclass
class Candidate:
    symbol: str
    direction: str
    score: int
    score_gap: int
    entry: float
    sl: float
    tp: float
    atr_pct: float
    btc_regime: str
    reasons: List[str]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(msg: str) -> None:
    print(f"[{now_iso()}] {msg}", flush=True)


def load_state() -> Dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text())
        except Exception:
            pass
    return {"sl_streak": 0, "open_positions": {}, "last_symbol_trade_ts": {}}


def save_state(state: Dict) -> None:
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def append_journal(event: Dict) -> None:
    if "timestamp" not in event:
        event["timestamp"] = time.time()
    if "datetime" not in event:
        event["datetime"] = datetime.fromtimestamp(event["timestamp"], timezone.utc).isoformat()
    JOURNAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with JOURNAL_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def send_tg(text: str) -> None:
    token = os.getenv("TELEGRAM_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage", json={"chat_id": chat_id, "text": text}, timeout=10)
    except Exception:
        pass


def decimal_down(value: float, step: float) -> float:
    if step <= 0:
        return float(value)
    return math.floor(value / step) * step


def fmt_num(value: float) -> str:
    s = f"{value:.12f}".rstrip("0").rstrip(".")
    return s if s else "0"


def ema(values: List[float], period: int) -> float:
    if len(values) < period:
        return values[-1]
    k = 2 / (period + 1)
    e = sum(values[:period]) / period
    for v in values[period:]:
        e = v * k + e * (1 - k)
    return e


def sma(values: List[float], period: int) -> float:
    p = values[-period:] if len(values) >= period else values
    return sum(p) / max(1, len(p))


def rsi(values: List[float], period: int = 14) -> float:
    if len(values) < period + 1:
        return 50.0
    gains, losses = [], []
    for i in range(-period, 0):
        d = values[i] - values[i - 1]
        gains.append(max(d, 0))
        losses.append(max(-d, 0))
    ag, al = sum(gains) / period, sum(losses) / period
    if al == 0:
        return 100.0
    rs = ag / al
    return 100 - (100 / (1 + rs))


def atr(high: List[float], low: List[float], close: List[float], period: int = 14) -> float:
    trs = []
    for i in range(1, len(close)):
        tr = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
        trs.append(tr)
    return sma(trs, period) if trs else 0.0


def adx(high: List[float], low: List[float], close: List[float], period: int = 14) -> float:
    if len(close) < period + 2:
        return 0.0
    pdm, mdm, trs = [], [], []
    for i in range(1, len(close)):
        up = high[i] - high[i - 1]
        down = low[i - 1] - low[i]
        pdm.append(up if up > down and up > 0 else 0)
        mdm.append(down if down > up and down > 0 else 0)
        trs.append(max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1])))
    tr14 = sma(trs, period)
    pdi = 100 * (sma(pdm, period) / tr14) if tr14 else 0
    mdi = 100 * (sma(mdm, period) / tr14) if tr14 else 0
    denom = pdi + mdi
    return 100 * abs(pdi - mdi) / denom if denom else 0


def bybit_client() -> HTTP:
    return HTTP(testnet=TESTNET, api_key=os.getenv("BYBIT_API_KEY"), api_secret=os.getenv("BYBIT_API_SECRET"))


def fetch_klines(client: HTTP, symbol: str, interval: str, limit: int) -> Optional[List[List[float]]]:
    try:
        r = client.get_kline(category=CATEGORY, symbol=symbol, interval=interval, limit=limit)
        rows = r.get("result", {}).get("list", [])
        rows.reverse()
        return [[float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])] for x in rows]
    except Exception:
        return None


def get_symbol_info(client: HTTP, symbol: str) -> Dict[str, float]:
    r = client.get_instruments_info(category=CATEGORY, symbol=symbol)
    item = r.get("result", {}).get("list", [])[0]
    lot = item.get("lotSizeFilter", {})
    price = item.get("priceFilter", {})
    return {
        "qtyStep": float(lot.get("qtyStep", "0.001")),
        "minOrderQty": float(lot.get("minOrderQty", "0.001")),
        "tickSize": float(price.get("tickSize", "0.01")),
    }


def get_btc_regime(client: HTTP) -> str:
    kl = fetch_klines(client, "BTCUSDT", BTC_INTERVAL, BTC_LIMIT)
    if not kl:
        return "unknown"
    c = [x[3] for x in kl]
    e50, e200, rv = ema(c, 50), ema(c, 200), rsi(c, 14)
    last = c[-1]
    if last > e200 and e50 > e200 and rv >= 50:
        return "bull"
    if last < e200 and e50 < e200 and rv <= 50:
        return "bear"
    return "neutral"


def indicators(kl: List[List[float]]) -> Dict[str, float]:
    o = [x[0] for x in kl]
    h = [x[1] for x in kl]
    l = [x[2] for x in kl]
    c = [x[3] for x in kl]
    v = [x[4] for x in kl]
    atrv = atr(h, l, c, 14)
    rng = max(h[-1] - l[-1], 1e-12)
    body = abs(c[-1] - o[-1])
    return {
        "close": c[-1], "ema50": ema(c, 50), "ema200": ema(c, 200), "rsi": rsi(c, 14), "atr": atrv,
        "atr_pct": (atrv / c[-1]) * 100 if c[-1] else 0, "adx": adx(h, l, c, 14),
        "volume_ratio": v[-1] / max(1e-12, sma(v, 20)), "body_ratio": body / rng,
        "upper_wick_ratio": (h[-1] - max(o[-1], c[-1])) / rng, "lower_wick_ratio": (min(o[-1], c[-1]) - l[-1]) / rng,
        "close_position": (c[-1] - l[-1]) / rng, "highest10_prev": max(c[-11:-1]), "lowest10_prev": min(c[-11:-1]),
        "price_change": (c[-1] - c[-2]) / max(1e-12, c[-2]),
    }


def score_long(i: Dict[str, float], regime: str) -> Tuple[int, List[str]]:
    s, r = 0, []
    if i["close"] > i["ema200"] and i["ema50"] > i["ema200"]: s += 20; r.append("trend_up")
    if i["close"] > i["ema50"]: s += 10
    if i["close"] > i["highest10_prev"]: s += 15
    if i["volume_ratio"] >= 1.30: s += 15
    if 55 <= i["rsi"] <= 68: s += 10
    if i["adx"] >= 20: s += 10
    if 0.20 <= i["atr_pct"] <= 2.80: s += 10
    if i["body_ratio"] >= 0.35: s += 10
    if i["upper_wick_ratio"] <= 0.35: s += 10
    if i["close_position"] >= 0.65: s += 10
    if i["upper_wick_ratio"] > 0.50: s -= 20
    if i["close"] > i["ema50"] + 1.5 * i["atr"]: s -= 20
    if i["price_change"] < 0.001: s -= 20
    if regime == "bear": s -= 40
    return s, r


def score_short(i: Dict[str, float], regime: str) -> Tuple[int, List[str]]:
    s, r = 0, []
    if i["close"] < i["ema200"] or i["close"] < i["ema50"]: s += 20; r.append("trend_down")
    if i["close"] < i["lowest10_prev"]: s += 15
    if i["volume_ratio"] >= 1.20: s += 15
    if i["rsi"] <= 45: s += 10
    if i["adx"] >= 18: s += 10
    if 0.20 <= i["atr_pct"] <= 2.80: s += 10
    if i["body_ratio"] >= 0.30: s += 10
    if i["lower_wick_ratio"] <= 0.40: s += 10
    if i["close_position"] <= 0.35: s += 10
    if i["lower_wick_ratio"] > 0.50: s -= 20
    if i["price_change"] > -0.001: s -= 20
    if regime == "bull": s -= 40
    return s, r


def build_order_plan(client: HTTP, candidate: Candidate) -> Dict:
    info = get_symbol_info(client, candidate.symbol)
    entry, direction = candidate.entry, candidate.direction
    tick, qty_step, min_qty = info["tickSize"], info["qtyStep"], info["minOrderQty"]
    sl = decimal_down(candidate.sl, tick)
    tp = decimal_down(candidate.tp, tick)
    sl_dist = abs(entry - sl)
    if sl_dist <= 0:
        return {"ok": False, "reason": "sl_invalid"}
    qty = decimal_down(MAX_LOSS_PER_TRADE_USDT / sl_dist, qty_step)
    if qty < min_qty:
        qty = min_qty
    if entry * qty < MIN_ORDER_VALUE_USDT:
        qty = decimal_down((MIN_ORDER_VALUE_USDT / entry) + qty_step, qty_step)
    notional = entry * qty
    risk_usdt = qty * sl_dist
    fees_est = notional * TAKER_FEE_RATE * 2
    tp_usdt = qty * abs(tp - entry)
    tp_fee_ratio = tp_usdt / max(1e-12, fees_est)
    rr = abs(tp - entry) / sl_dist
    if notional < MIN_ORDER_VALUE_USDT:
        return {"ok": False, "reason": "notional_low"}
    if risk_usdt > MAX_LOSS_PER_TRADE_USDT:
        return {"ok": False, "reason": "min_order_risk_too_high"}
    if rr < 1.5:
        return {"ok": False, "reason": "rr_low"}
    if tp_fee_ratio < 4.0:
        return {"ok": False, "reason": "fee_bad"}
    return {"ok": True, "symbol": candidate.symbol, "direction": direction, "side": "Buy" if direction == "long" else "Sell",
            "entry": entry, "qty": qty, "sl": sl, "tp": tp, "notional": notional, "risk_usdt": risk_usdt, "rr": rr,
            "fees_est": fees_est, "tp_usdt": tp_usdt, "tp_fee_ratio": tp_fee_ratio, "score": candidate.score,
            "score_gap": candidate.score_gap, "atr_pct": candidate.atr_pct, "btc_regime": candidate.btc_regime, "reasons": candidate.reasons}


def place_trade(client: HTTP, plan: Dict, state: Dict) -> None:
    resp = client.place_order(category=CATEGORY, symbol=plan["symbol"], side=plan["side"], orderType="Market",
                              qty=fmt_num(plan["qty"]), takeProfit=fmt_num(plan["tp"]), stopLoss=fmt_num(plan["sl"]),
                              tpTriggerBy="LastPrice", slTriggerBy="LastPrice")
    if resp.get("retCode") != 0:
        raise RuntimeError(f"place_order failed: {resp.get('retCode')} {resp.get('retMsg')}")
    trade_id = str(resp.get("result", {}).get("orderId", f"{plan['symbol']}-{int(time.time())}"))
    state["open_positions"][plan["symbol"]] = {
        "trade_id": trade_id, "source": "auto_decision", "direction": plan["direction"], "side": plan["side"],
        "entry": plan["entry"], "entry_price": plan["entry"], "qty": plan["qty"], "sl": plan["sl"], "tp": plan["tp"], "opened_at": now_iso(),
        "score": plan["score"], "rr": plan["rr"],
    }
    state["last_symbol_trade_ts"][f"{plan['symbol']}:{plan['direction']}"] = int(time.time())
    append_journal({"event": "open", "trade_id": trade_id, "source": "auto_decision", "symbol": plan["symbol"],
                    "direction": plan["direction"], "side": plan["side"], "entry": plan["entry"], "entry_price": plan["entry"], "qty": plan["qty"],
                    "sl": plan["sl"], "tp": plan["tp"], "notional": plan["notional"], "risk_usdt": plan["risk_usdt"],
                    "rr": plan["rr"], "fees_est": plan["fees_est"], "tp_usdt": plan["tp_usdt"], "tp_fee_ratio": plan["tp_fee_ratio"],
                    "score": plan["score"], "score_gap": plan["score_gap"], "atr_pct": plan["atr_pct"], "btc_regime": plan["btc_regime"],
                    "reasons": plan["reasons"], "order_retCode": resp.get("retCode"), "order_retMsg": resp.get("retMsg"), "ts": now_iso()})
    send_tg(f"OPEN {plan['symbol']} {plan['direction']} qty={fmt_num(plan['qty'])} entry={fmt_num(plan['entry'])}")
    log(f"OPEN {plan['symbol']} {plan['direction']} score={plan['score']}")


def recent_losses(symbol: str, direction: str) -> int:
    if not JOURNAL_PATH.exists():
        return 0
    streak = 0
    with JOURNAL_PATH.open("r", encoding="utf-8") as f:
        rows = [line.strip() for line in f if line.strip()]
    for row in reversed(rows):
        try:
            item = json.loads(row)
        except Exception:
            continue
        if item.get("event") != "close" or item.get("symbol") != symbol or item.get("direction") != direction:
            continue
        if item.get("result") == "loss":
            streak += 1
        else:
            break
    return streak


def sync_closed_positions(client: HTTP, state: Dict) -> None:
    live = client.get_positions(category=CATEGORY, settleCoin="USDT").get("result", {}).get("list", [])
    live_symbols = {p.get("symbol") for p in live if float(p.get("size", 0)) > 0}
    for symbol, opened in list(state.get("open_positions", {}).items()):
        if symbol in live_symbols:
            continue
        pnlr = client.get_closed_pnl(category=CATEGORY, symbol=symbol, limit=1).get("result", {}).get("list", [])
        pnl_item = pnlr[0] if pnlr else {}
        pnl = float(pnl_item.get("closedPnl", 0) or 0)
        open_fee = float(pnl_item.get("openFee", 0) or 0)
        close_fee = float(pnl_item.get("closeFee", 0) or 0)
        result = "win" if pnl > 0 else "loss"
        if result == "loss":
            state["sl_streak"] = state.get("sl_streak", 0) + 1
        else:
            state["sl_streak"] = 0
        append_journal({"event": "close", "trade_id": opened.get("trade_id"), "source": "auto_decision", "symbol": symbol,
                        "direction": opened.get("direction"), "side": opened.get("side"),
                        "entry": opened.get("entry", opened.get("entry_price")), "entry_price": opened.get("entry", opened.get("entry_price")),
                        "qty": opened.get("qty"), "sl": opened.get("sl"), "tp": opened.get("tp"),
                        "pnl": pnl, "fees": abs(open_fee) + abs(close_fee), "result": result,
                        "close_reason": "Bybit closed position", "closed_pnl": pnl, "open_fee": open_fee, "close_fee": close_fee, "closed_at": now_iso()})
        del state["open_positions"][symbol]
        send_tg(f"CLOSE {symbol} {opened.get('direction')} result={result} pnl={pnl}")
        log(f"CLOSE {symbol} result={result} pnl={pnl}")
    save_state(state)


def main() -> None:
    client = bybit_client()
    send_tg("Auto Decision bot started")
    while True:
        try:
            state = load_state()
            sync_closed_positions(client, state)
            regime = get_btc_regime(client)
            log(f"BTC regime: {regime}")
            if state.get("sl_streak", 0) >= 3:
                log("BLOCK sl_streak")
                time.sleep(15)
                continue
            if len(state.get("open_positions", {})) >= MAX_POSITIONS:
                log("BLOCK position_limit")
                time.sleep(15)
                continue

            candidates: List[Candidate] = []
            for sym in SYMBOLS:
                kl = fetch_klines(client, sym, KLINE_INTERVAL, KLINE_LIMIT)
                if not kl:
                    continue
                ind = indicators(kl)
                long_score, long_reasons = score_long(ind, regime)
                short_score, short_reasons = score_short(ind, regime)
                direction = "long" if long_score >= short_score else "short"
                score = max(long_score, short_score)
                gap = abs(long_score - short_score)
                if not (0.20 <= ind["atr_pct"] <= 2.80):
                    log(f"{sym} BLOCK atr_bad")
                    continue
                if score < 80:
                    log(f"{sym} BLOCK score_low")
                    continue
                if gap < 10:
                    log(f"{sym} BLOCK score_gap_low")
                    continue
                losses = recent_losses(sym, direction)
                if losses >= 2:
                    log(f"{sym} BLOCK recent_losses")
                    continue
                key = f"{sym}:{direction}"
                if time.time() - state.get("last_symbol_trade_ts", {}).get(key, 0) < SYMBOL_COOLDOWN_SEC:
                    log(f"{sym} BLOCK cooldown")
                    continue
                entry = ind["close"]
                if direction == "long":
                    sl, tp = entry - SL_ATR_MULT * ind["atr"], entry + TP_ATR_MULT * ind["atr"]
                    reasons = long_reasons
                else:
                    sl, tp = entry + SL_ATR_MULT * ind["atr"], entry - TP_ATR_MULT * ind["atr"]
                    reasons = short_reasons
                cand = Candidate(sym, direction, score, gap, entry, sl, tp, ind["atr_pct"], regime, reasons)
                candidates.append(cand)

            candidates.sort(key=lambda c: (c.score, c.score_gap), reverse=True)
            opened = False
            for cand in candidates:
                log(f"BEST candidate {cand.symbol} {cand.direction} score={cand.score} gap={cand.score_gap}")
                plan = build_order_plan(client, cand)
                if plan.get("ok"):
                    place_trade(client, plan, state)
                    save_state(state)
                    opened = True
                    break
                log(f"{cand.symbol} BLOCK {plan.get('reason')}")
            if candidates and not opened:
                log("NO VALID PLAN")
            time.sleep(15)
        except Exception as e:
            log(f"MAIN LOOP ERROR {e}")
            time.sleep(15)


if __name__ == "__main__":
    main()
