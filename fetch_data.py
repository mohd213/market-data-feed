import io
import time
import json
import urllib.request
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

# ==========================================
# 1. إعدادات الأصول وسلة العملات المترابطة وعمق التحليل
# ==========================================
ALL_SYMBOLS = {
    # أزواج الفوركس الرئيسية والتقاطعية (مناسبة لحسابات $400+ ومرتبطة بسلة العملات)
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "USDCAD=X",
    "USDCHF": "USDCHF=X",
    "EURGBP": "EURGBP=X",
    "EURJPY": "EURJPY=X",
    "GBPJPY": "GBPJPY=X",
    "EURAUD": "EURAUD=X",
    "AUDJPY": "AUDJPY=X",
    # المؤشرات والسيولة والسلع المرجعية
    "USDX": "DX-Y.NYB",
    "VIX": "^VIX",
    "GOLD": "GC=F",
    "SILVER": "SI=F",
    "US500": "^GSPC",
    "US10Y": "^TNX",
    "IEF": "IEF",
}

ASSET_DECIMALS = {
    "EURUSD": 5, "GBPUSD": 5, "AUDUSD": 5, "USDCAD": 5, "USDCHF": 5,
    "EURGBP": 5, "EURAUD": 5,
    "USDJPY": 3, "EURJPY": 3, "GBPJPY": 3, "AUDJPY": 3,
    "USDX": 3, "SILVER": 3, "US10Y": 3, "IEF": 3,
    "GOLD": 2, "US500": 2, "VIX": 2,
}

PIP_MULTIPLIERS = {
    "EURUSD": (10000, "pips"), "GBPUSD": (10000, "pips"), "AUDUSD": (10000, "pips"),
    "USDCAD": (10000, "pips"), "USDCHF": (10000, "pips"), "EURGBP": (10000, "pips"),
    "EURAUD": (10000, "pips"),
    "USDJPY": (100, "pips"), "EURJPY": (100, "pips"), "GBPJPY": (100, "pips"),
    "AUDJPY": (100, "pips"),
    "GOLD": (10, "pips"), "SILVER": (100, "pips"), "USDX": (100, "pts"),
    "US500": (1, "pts"), "US10Y": (100, "bps"), "VIX": (1, "pts"), "IEF": (100, "pts"),
}

COT_CODES = {
    "EURUSD": "099741", "GBPUSD": "096742", "USDJPY": "097741",
    "AUDUSD": "232741", "USDCAD": "090741", "USDCHF": "092741",
    "GOLD": "088691", "SILVER": "084691", "USDX": "098662",
    "US500": "13874A", "VIX": "1170E1", "US10Y": "043602",
}

ICT_TRACKED_ASSETS = (
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF",
    "EURGBP", "EURJPY", "GBPJPY", "EURAUD", "AUDJPY",
    "USDX", "GOLD", "SILVER",
)

# تعريف أزواج السلة لحساب مؤشرات العملات (Base, Quote)
PAIR_CURRENCY_MAP = {
    "EURUSD": ("EUR", "USD"),
    "GBPUSD": ("GBP", "USD"),
    "USDJPY": ("USD", "JPY"),
    "AUDUSD": ("AUD", "USD"),
    "USDCAD": ("USD", "CAD"),
    "USDCHF": ("USD", "CHF"),
    "EURGBP": ("EUR", "GBP"),
    "EURJPY": ("EUR", "JPY"),
    "GBPJPY": ("GBP", "JPY"),
    "EURAUD": ("EUR", "AUD"),
    "AUDJPY": ("AUD", "JPY"),
}

# عمق الحسابات الداخلية في بايثون (الكامل المطلوب)
ANALYSIS_BARS = {
    "MN1": 250,
    "W1": 800,
    "D1": 3500,
    "H4": 3500,
    "H1": 3500,
    "M15": 3500,
    "M5": 3500,
}

# عدد الشموع المطبوعة في مرفق latest.md للحفاظ على سرعة Gmail مع 18 أصلاً
EXPORT_BARS = {
    "MN1": 40,
    "W1": 80,
    "D1": 150,
    "H4": 120,
    "H1": 150,
    "M15": 120,
    "M5": 120,
}


def fmt_num(val, dec: int) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val):.{dec}f}".rstrip("0").rstrip(".")


def normalize_utc(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    return df


def format_df(df: pd.DataFrame, asset: str) -> pd.DataFrame:
    df = normalize_utc(df).reset_index()
    df = df.rename(columns={
        df.columns[0]: "time", "Open": "open", "High": "high",
        "Low": "low", "Close": "close", "Volume": "tick_volume",
    })
    cols = [c for c in ["time", "open", "high", "low", "close", "tick_volume"] if c in df.columns]
    df = df[cols].dropna(subset=["open", "high", "low", "close"])
    df = df[(df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0)].copy()
    dec = ASSET_DECIMALS.get(asset, 4)
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float).round(dec)
    if "tick_volume" in df.columns:
        df["tick_volume"] = df["tick_volume"].fillna(0).round(0).astype("int64")
    return df


def resample_ohlcv(raw_df: pd.DataFrame, rule: str) -> pd.DataFrame:
    df = normalize_utc(raw_df)
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in df.columns:
        agg["Volume"] = "sum"
    return df.resample(rule).agg(agg).dropna(subset=["Open", "High", "Low", "Close"])


def fetch_yf(symbol: str, period: str, interval: str) -> pd.DataFrame | None:
    for attempt in range(2):
        try:
            hist = yf.Ticker(symbol).history(period=period, interval=interval, timeout=15)
            if hist is not None and not hist.empty:
                return hist
        except Exception:
            pass
        time.sleep(0.5 * (attempt + 1))
    return None


def fetch_news() -> list:
    headers = {"User-Agent": "Mozilla/5.0"}
    urls = [
        "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
        "https://nfs.faireconomy.media/ff_calendar_nextweek.json",
    ]
    target_ccys = {"USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF"}
    events, seen = [], set()
    for url in urls:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            for ev in data:
                imp = ev.get("impact", "")
                ccy = (ev.get("country") or "").strip().upper()
                dstr, title = ev.get("date", ""), (ev.get("title") or "").strip()
                if imp not in {"High", "Medium"} or ccy not in target_ccys or not dstr or not title:
                    continue
                ev_dt = datetime.fromisoformat(dstr).astimezone(timezone.utc)
                key = (ev_dt.isoformat(), ccy, title)
                if key not in seen:
                    seen.add(key)
                    events.append({
                        "dt_utc": ev_dt, "currency": ccy, "impact": imp, "title": title,
                        "forecast": ev.get("forecast") or "-", "previous": ev.get("previous") or "-",
                    })
        except Exception:
            continue
    events.sort(key=lambda x: x["dt_utc"])
    return events


# ==========================================
# 2. جلب تقارير COT عبر واجهة CFTC الرسمية (JSON API)
# ==========================================
def fetch_cot() -> dict:
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
    codes_in = ",".join(f"'{c}'" for c in COT_CODES.values())
    params = urllib.parse.urlencode({
        "$where": f"cftc_contract_market_code in ({codes_in})",
        "$order": "report_date_as_yyyy_mm_dd DESC",
        "$limit": 100,
    })
    url = f"https://publicreporting.cftc.gov/resource/6dca-aqww.json?{params}"
    out = {}
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=12.0) as resp:
            rows = json.loads(resp.read().decode("utf-8", errors="ignore"))
        by_code = {}
        for r in rows:
            code = str(r.get("cftc_contract_market_code", "")).strip().zfill(6)
            by_code.setdefault(code, []).append(r)

        for sym, code in COT_CODES.items():
            items = by_code.get(code.zfill(6), [])
            if not items:
                continue
            items.sort(key=lambda x: x.get("report_date_as_yyyy_mm_dd", ""))
            last = items[-1]
            prev = items[-2] if len(items) >= 2 else last
            nc_net = float(last.get("noncomm_positions_long_all", 0) or 0) - float(last.get("noncomm_positions_short_all", 0) or 0)
            nc_prev = float(prev.get("noncomm_positions_long_all", 0) or 0) - float(prev.get("noncomm_positions_short_all", 0) or 0)
            c_net = float(last.get("comm_positions_long_all", 0) or 0) - float(last.get("comm_positions_short_all", 0) or 0)
            oi = float(last.get("open_interest_all", 0) or 0)
            out[sym] = {
                "date": str(last.get("report_date_as_yyyy_mm_dd", ""))[:10],
                "nc_net": nc_net, "nc_delta": nc_net - nc_prev, "c_net": c_net, "oi": oi,
            }
    except Exception:
        pass
    return out


# ==========================================
# 3. الحسابات الكمية والهيكل المؤسسي (ADX / ER / FVG / OTE / SMT / MSS)
# ==========================================
def compute_adx(df: pd.DataFrame, period: int = 14) -> tuple[str, str, str]:
    if df is None or len(df) < period * 2 + 2:
        return "N/A", "N/A", "N/A"
    h, l, c = df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    up, dn = h[1:] - h[:-1], l[:-1] - l[1:]
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    atr, p, m = float(np.mean(tr[:period])), float(np.mean(pdm[:period])), float(np.mean(mdm[:period]))
    dx_list = []
    for i in range(period, len(tr)):
        atr = (atr * (period - 1) + float(tr[i])) / period
        p = (p * (period - 1) + float(pdm[i])) / period
        m = (m * (period - 1) + float(mdm[i])) / period
        pdi = 100.0 * p / atr if atr else 0.0
        mdi = 100.0 * m / atr if atr else 0.0
        dx = 100.0 * abs(pdi - mdi) / (pdi + mdi) if (pdi + mdi) else 0.0
        dx_list.append((dx, pdi, mdi))
    adx = float(np.mean([x[0] for x in dx_list[:period]]))
    for x in dx_list[period:]:
        adx = (adx * (period - 1) + x[0]) / period
    return f"{adx:.1f}", f"{dx_list[-1][1]:.1f}", f"{dx_list[-1][2]:.1f}"


def compute_er(df: pd.DataFrame, n: int = 20) -> str:
    if df is None or len(df) <= n:
        return "N/A"
    c = df["close"].to_numpy(float)
    tot = float(np.sum(np.abs(np.diff(c[-1 - n:]))))
    return f"{abs(c[-1] - c[-1 - n]) / tot:.3f}" if tot > 0 else "0.000"


def eval_trend(df: pd.DataFrame) -> str:
    if df is None or len(df) < 25:
        return "N/A"
    c = df["close"].astype(float)
    e20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
    e50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1]) if len(df) >= 50 else e20
    last_c = float(c.iloc[-1])
    if last_c > e20 and last_c > e50:
        return "BULL"
    if last_c < e20 and last_c < e50:
        return "BEAR"
    return "NEUTRAL"


def find_unmitigated_fvgs(df: pd.DataFrame, dec: int, last_n: int = 60) -> list[str]:
    if df is None or len(df) < 5:
        return []
    sub = df.tail(last_n).reset_index(drop=True)
    fvgs = []
    for i in range(2, len(sub)):
        h0, l0 = float(sub["high"].iloc[i - 2]), float(sub["low"].iloc[i - 2])
        h2, l2 = float(sub["high"].iloc[i]), float(sub["low"].iloc[i])
        t1 = str(sub["time"].iloc[i - 1])[2:16]
        if l2 > h0 and float(sub["low"].iloc[i:].min()) > h0:
            fvgs.append(f"BULL [{fmt_num(h0, dec)}-{fmt_num(l2, dec)}] CE={fmt_num((h0+l2)/2, dec)} ({t1})")
        elif h2 < l0 and float(sub["high"].iloc[i:].max()) < l0:
            fvgs.append(f"BEAR [{fmt_num(h2, dec)}-{fmt_num(l0, dec)}] CE={fmt_num((h2+l0)/2, dec)} ({t1})")
    return fvgs[-2:]


def detect_mss_cisd(df: pd.DataFrame, dec: int) -> str:
    """كشف تلقائي لإغلاق MSS/CISD على آخر 12 شمعة مغلقة (M15/M5)."""
    if df is None or len(df) < 15:
        return "N/A"
    closed = df.iloc[:-1].tail(12).reset_index(drop=True)
    last = closed.iloc[-1]
    prev_window = closed.iloc[:-1]
    swing_hi = float(prev_window["high"].max())
    swing_lo = float(prev_window["low"].min())
    last_c, last_o = float(last["close"]), float(last["open"])
    body = abs(last_c - last_o)
    avg_body = float((prev_window["close"] - prev_window["open"]).abs().mean())

    up_bars = prev_window[prev_window["close"] > prev_window["open"]]
    dn_bars = prev_window[prev_window["close"] < prev_window["open"]]
    last_up_open = float(up_bars["open"].iloc[-1]) if not up_bars.empty else None
    last_dn_open = float(dn_bars["open"].iloc[-1]) if not dn_bars.empty else None

    if last_c < swing_lo and body >= avg_body * 0.8:
        return f"🔴 BEAR MSS (< {fmt_num(swing_lo, dec)})"
    if last_c > swing_hi and body >= avg_body * 0.8:
        return f"🟢 BULL MSS (> {fmt_num(swing_hi, dec)})"
    if last_up_open is not None and last_c < last_up_open and last_c < last_o:
        return f"🟠 BEAR CISD (< {fmt_num(last_up_open, dec)})"
    if last_dn_open is not None and last_c > last_dn_open and last_c > last_o:
        return f"🟡🟢 BULL CISD (> {fmt_num(last_dn_open, dec)})"
    return f"⚪ No Shift (Range {fmt_num(swing_lo, dec)}–{fmt_num(swing_hi, dec)})"


def compute_metrics(df: pd.DataFrame, asset: str) -> dict:
    dec = ASSET_DECIMALS.get(asset, 4)
    c = df["close"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    n = len(c)
    last_c = float(c[-1])
    chg = ((last_c - float(c[-2])) / float(c[-2]) * 100.0) if n >= 2 and c[-2] else 0.0

    rsi_s = "N/A"
    if n >= 15:
        d = np.diff(c)
        g, ls = np.where(d > 0, d, 0.0), np.where(d < 0, -d, 0.0)
        ag, al = float(np.mean(g[:14])), float(np.mean(ls[:14]))
        for i in range(14, len(d)):
            ag, al = (ag * 13 + float(g[i])) / 14, (al * 13 + float(ls[i])) / 14
        rsi_s = "100.0" if al == 0 else f"{100 - 100 / (1 + ag / al):.1f}"

    atr_s = "N/A"
    if n >= 15:
        tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
        av = float(np.mean(tr[:14]))
        for i in range(14, len(tr)):
            av = (av * 13 + float(tr[i])) / 14
        atr_s = fmt_num(av, dec)

    def ema(span):
        if n < span:
            return "N/A"
        a, v = 2.0 / (span + 1), float(np.mean(c[:span]))
        for x in c[span:]:
            v = a * float(x) + (1 - a) * v
        return fmt_num(v, dec)

    sl = slice(max(0, n - 50), n)
    h50, l50 = float(np.max(h[sl])), float(np.min(l[sl]))
    pos50 = ((last_c - l50) / (h50 - l50) * 100.0) if h50 > l50 else 50.0
    return {
        "time": str(df["time"].iloc[-1])[:16], "close": fmt_num(last_c, dec), "chg": f"{chg:+.2f}%",
        "rsi": rsi_s, "atr": atr_s, "ema20": ema(20), "ema50": ema(50), "ema200": ema(200),
        "h50": fmt_num(h50, dec), "mid50": fmt_num((h50 + l50) / 2, dec), "l50": fmt_num(l50, dec), "pos50": f"{pos50:.1f}%",
    }


def compute_ict_sessions(df_m15: pd.DataFrame, dec: int) -> dict | None:
    if df_m15 is None or df_m15.empty:
        return None
    sub = df_m15.tail(300).copy()
    sub["dt"] = pd.to_datetime(sub["time"])
    last_day = sub["dt"].dt.date.iloc[-1]
    day_df = sub[sub["dt"].dt.date == last_day]
    if len(day_df) < 4:
        uniq_days = sorted(sub["dt"].dt.date.unique())
        if len(uniq_days) >= 2:
            last_day = uniq_days[-2]
            day_df = sub[sub["dt"].dt.date == last_day]

    asian = day_df[(day_df["dt"].dt.hour >= 0) & (day_df["dt"].dt.hour < 5)]
    post_asian = day_df[day_df["dt"].dt.hour >= 5]
    ny_open_bars = day_df[day_df["dt"].dt.hour == 5]

    a_hi = float(asian["high"].max()) if not asian.empty else None
    a_lo = float(asian["low"].min()) if not asian.empty else None
    ny_open = float(ny_open_bars["open"].iloc[0]) if not ny_open_bars.empty else (float(post_asian["open"].iloc[0]) if not post_asian.empty else None)
    last_c = float(day_df["close"].iloc[-1])

    pos_ny = "N/A"
    if ny_open is not None:
        pos_ny = "Above NY Open (Premium)" if last_c > ny_open else ("Below NY Open (Discount)" if last_c < ny_open else "At NY Open")

    sweep = "Inside Asian Range"
    if a_hi is not None and a_lo is not None and not post_asian.empty:
        sw_hi = float(post_asian["high"].max()) > a_hi
        sw_lo = float(post_asian["low"].min()) < a_lo
        if sw_hi and sw_lo:
            sweep = "Swept Both (BSL + SSL)"
        elif sw_hi:
            sweep = "Swept Asian High (BSL)"
        elif sw_lo:
            sweep = "Swept Asian Low (SSL)"

    return {
        "day": str(last_day),
        "a_hi": fmt_num(a_hi, dec),
        "a_lo": fmt_num(a_lo, dec),
        "ny_open": fmt_num(ny_open, dec),
        "pos_ny": pos_ny,
        "sweep": sweep,
    }


def detect_smt(collected: dict) -> list[str]:
    notes = []
    pairs = [
        ("EURUSD", "GBPUSD", "24H H1"),
        ("EURUSD", "AUDUSD", "24H H1"),
    ]
    for p1, p2, label in pairs:
        df1 = collected.get(p1, {}).get("H1")
        df2 = collected.get(p2, {}).get("H1")
        if df1 is not None and df2 is not None and len(df1) >= 24 and len(df2) >= 24:
            a24, b24 = df1.tail(24), df2.tail(24)
            a_hi_t = str(a24.loc[a24["high"].idxmax(), "time"])[5:16]
            b_hi_t = str(b24.loc[b24["high"].idxmax(), "time"])[5:16]
            a_lo_t = str(a24.loc[a24["low"].idxmin(), "time"])[5:16]
            b_lo_t = str(b24.loc[b24["low"].idxmin(), "time"])[5:16]
            hi_flag = "⚠️ SMT High Timing Split" if a_hi_t != b_hi_t else "Synced Highs"
            lo_flag = "⚠️ SMT Low Timing Split" if a_lo_t != b_lo_t else "Synced Lows"
            notes.append(f"- **{p1} vs {p2} ({label}):** Highs `{a_hi_t}` vs `{b_hi_t}` ({hi_flag}) | Lows `{a_lo_t}` vs `{b_lo_t}` ({lo_flag})")

    eur = collected.get("EURUSD", {}).get("H1")
    dxy = collected.get("USDX", {}).get("H1")
    usdjpy = collected.get("USDJPY", {}).get("H1")
    us10y = collected.get("US10Y", {}).get("H1")
    if eur is not None and dxy is not None and len(eur) >= 24 and len(dxy) >= 24:
        e24, d24 = eur.tail(24), dxy.tail(24)
        notes.append(f"- **EURUSD High vs USDX Low (24H H1):** EUR High `{str(e24.loc[e24['high'].idxmax(), 'time'])[5:16]}` vs DXY Low `{str(d24.loc[d24['low'].idxmin(), 'time'])[5:16]}`")
    if usdjpy is not None and dxy is not None and len(usdjpy) >= 24 and len(dxy) >= 24:
        j24, d24 = usdjpy.tail(24), dxy.tail(24)
        j_hi_t = str(j24.loc[j24["high"].idxmax(), "time"])[5:16]
        d_hi_t = str(d24.loc[d24["high"].idxmax(), "time"])[5:16]
        j_lo_t = str(j24.loc[j24["low"].idxmin(), "time"])[5:16]
        d_lo_t = str(d24.loc[d24["low"].idxmin(), "time"])[5:16]
        notes.append(f"- **USDJPY vs USDX (24H H1):** Highs `{j_hi_t}` vs `{d_hi_t}` | Lows `{j_lo_t}` vs `{d_lo_t}`")
    if usdjpy is not None and us10y is not None and len(usdjpy) >= 24 and len(us10y) >= 24:
        j24, y24 = usdjpy.tail(24), us10y.tail(24)
        notes.append(f"- **USDJPY vs US10Y Yields (24H H1):** JPY High `{str(j24.loc[j24['high'].idxmax(), 'time'])[5:16]}` vs US10Y High `{str(y24.loc[y24['high'].idxmax(), 'time'])[5:16]}`")
    return notes


# ==========================================
# 4. محرك مؤشرات العملات المترابطة (Currency Strength Basket: USD, EUR, GBP, JPY, AUD, CAD, CHF)
# ==========================================
def compute_currency_basket(collected: dict) -> tuple[list[str], list[str]]:
    """
    يحسب مؤشر القوة النسبية (%) لكل عملة منفردة من سلة الأزواج المتوفرة
    على فريمات M15 (4H)، H1 (24H)، H4 (5D)، D1 (20D) — تماماً كـ DXY لكل عملة!
    """
    ccys = ["USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF"]
    windows = [
        ("M15_4H", "M15", 16),
        ("H1_24H", "H1", 24),
        ("H4_5D", "H4", 30),
        ("D1_20D", "D1", 20),
    ]
    scores = {w[0]: {c: [] for c in ccys} for w in windows}

    for pair, (base, quote) in PAIR_CURRENCY_MAP.items():
        frames = collected.get(pair, {})
        for key, tf, lookback in windows:
            df = frames.get(tf)
            if df is None or len(df) <= lookback:
                continue
            c_now = float(df["close"].iloc[-1])
            c_prev = float(df["close"].iloc[-1 - lookback])
            if c_prev > 0:
                ret = (c_now - c_prev) / c_prev * 100.0
                scores[key][base].append(ret)
                scores[key][quote].append(-ret)

    basket_avg = {}
    for c in ccys:
        row = {}
        for key, _, _ in windows:
            vals = scores[key][c]
            row[key] = float(np.mean(vals)) if vals else 0.0
        # درجة مركبة تعطي وزناً متوازناً للاتجاه اليومي واللحظي والأسبوعي
        row["COMPOSITE"] = 0.20 * row["M15_4H"] + 0.35 * row["H1_24H"] + 0.25 * row["H4_5D"] + 0.20 * row["D1_20D"]
        basket_avg[c] = row

    ranked = sorted(ccys, key=lambda c: basket_avg[c]["H1_24H"], reverse=True)

    table_lines = [
        "| Currency Index | M15 (4H) | H1 (24H) | H4 (5D) | D1 (20D) | Basket Bias |",
        "|---|---|---|---|---|---|",
    ]
    for c in ranked:
        r = basket_avg[c]
        h1_v, h4_v, d1_v = r["H1_24H"], r["H4_5D"], r["D1_20D"]
        if h1_v > 0.10 and h4_v > 0 and d1_v > 0:
            bias = "🟢 Strong BULL"
        elif h1_v < -0.10 and h4_v < 0 and d1_v < 0:
            bias = "🔴 Strong BEAR"
        elif h1_v > 0.05:
            bias = "🟡🟢 Bullish"
        elif h1_v < -0.05:
            bias = "🟠 Bearish"
        else:
            bias = "⚪ Neutral"
        table_lines.append(
            f"| **{c} Index** | {r['M15_4H']:+.2f}% | {h1_v:+.2f}% | {h4_v:+.2f}% | {d1_v:+.2f}% | {bias} |"
        )

    # استخراج أفضل أزواج التباين المباشرة القابلة للتداول (أقوى عملة ضد أضعف عملة)
    pair_opps = []
    for pair, (base, quote) in PAIR_CURRENCY_MAP.items():
        diff_h1 = basket_avg[base]["H1_24H"] - basket_avg[quote]["H1_24H"]
        diff_comp = basket_avg[base]["COMPOSITE"] - basket_avg[quote]["COMPOSITE"]
        direction = "BUY" if diff_h1 > 0 else "SELL"
        pair_opps.append((abs(diff_h1) + abs(diff_comp), pair, direction, diff_h1, diff_comp, base, quote))
    pair_opps.sort(reverse=True)

    opp_lines = ["", "**Top Intermarket Divergence Pairs (Strongest vs Weakest Currency):**"]
    for _, pair, direction, dh1, dcomp, base, quote in pair_opps[:5]:
        opp_lines.append(
            f"- **{direction} {pair}** (`{base}` {basket_avg[base]['H1_24H']:+.2f}% vs `{quote}` {basket_avg[quote]['H1_24H']:+.2f}% | 24H Spread `{dh1:+.2f}%` | Composite `{dcomp:+.2f}%`)"
        )

    return table_lines, opp_lines


def main():
    now_utc = datetime.now(timezone.utc)
    now_local = now_utc + timedelta(hours=2)

    specs = []
    for asset, sym in ALL_SYMBOLS.items():
        specs.extend([
            (asset, sym, "MN1", "1mo", "max", ANALYSIS_BARS["MN1"]),
            (asset, sym, "W1", "1wk", "max", ANALYSIS_BARS["W1"]),
            (asset, sym, "D1", "1d", "max", ANALYSIS_BARS["D1"]),
            (asset, sym, "H1", "1h", "730d", ANALYSIS_BARS["H1"]),
            (asset, sym, "M15", "15m", "60d", ANALYSIS_BARS["M15"]),
            (asset, sym, "M5", "5m", "60d", ANALYSIS_BARS["M5"]),
        ])

    raw_store = {a: {} for a in ALL_SYMBOLS}
    with ThreadPoolExecutor(max_workers=16) as ex:
        news_fut = ex.submit(fetch_news)
        cot_fut = ex.submit(fetch_cot)
        futs = {ex.submit(fetch_yf, s, p, iv): (a, tf, cnt) for a, s, tf, iv, p, cnt in specs}
        for f in as_completed(futs):
            a, tf, cnt = futs[f]
            try:
                hist = f.result()
                if hist is not None and not hist.empty:
                    raw_store[a][tf] = (hist, cnt)
            except Exception:
                pass
        events = news_fut.result()
        cot_data = cot_fut.result()

    collected = {}
    for a in ALL_SYMBOLS:
        frames = {}
        for tf, (hist, cnt) in raw_store[a].items():
            frames[tf] = format_df(hist, a).tail(cnt)
        if "H1" in raw_store[a]:
            frames["H4"] = format_df(resample_ohlcv(raw_store[a]["H1"][0], "4h"), a).tail(ANALYSIS_BARS["H4"])
        collected[a] = frames

    eur_tfs = collected.get("EURUSD", {})
    depth_str = ", ".join(
        f"`{tf} ({len(eur_tfs[tf]) if tf in eur_tfs else 0}/{ANALYSIS_BARS[tf]})`"
        for tf in ["MN1", "W1", "D1", "H4", "H1", "M15", "M5"]
    )

    lines = [
        "# MASAD AI-READY MARKET FEED (UTC)",
        f"- **Updated:** `{now_utc.strftime('%Y-%m-%d %H:%M UTC')}` | `{now_local.strftime('%Y-%m-%d %H:%M GMT+2')}`",
        f"- **Tracked Assets:** `{len(ALL_SYMBOLS)}` (11 Correlated FX Pairs + USDX + VIX + GOLD + SILVER + US500 + US10Y + IEF)",
        f"- **Deep Analysis Depth (EURUSD Ref):** {depth_str}",
        f"- **Raw Export per Asset (`latest.md`):** `MN1({EXPORT_BARS['MN1']})`, `W1({EXPORT_BARS['W1']})`, `D1({EXPORT_BARS['D1']})`, `H4({EXPORT_BARS['H4']})`, `H1({EXPORT_BARS['H1']})`, `M15({EXPORT_BARS['M15']})`, `M5({EXPORT_BARS['M5']})`",
        "", "## 1. Upcoming Economic Calendar (High & Medium)",
    ]
    upcoming = [e for e in events if e["dt_utc"] >= now_utc - timedelta(hours=2)][:25]
    if upcoming:
        lines += ["| Time UTC | CCY | Impact | Event | Forecast | Prev |", "|---|---|---|---|---|---|"]
        for e in upcoming:
            lines.append(f"| {e['dt_utc'].strftime('%m-%d %H:%M')} | **{e['currency']}** | {e['impact']} | {e['title']} | {e['forecast']} | {e['previous']} |")
    else:
        lines.append("- No upcoming High/Medium events.")

    # القسم الجديد: مصفوفة قوة العملات الفردية (مثل DXY لليورو والين والأسترالي والباوند والكندي والفرنك)
    basket_table, opp_lines = compute_currency_basket(collected)
    lines += [
        "", "## 2. Currency Strength Basket & Intermarket Alignment (Individual Currency Indices)",
        *basket_table,
        *opp_lines,
    ]

    lines += [
        "", "## 3. Quant Snapshot (H1 Ref — Deep History EMA200)",
        "| Asset | Last UTC | Close | Chg | RSI14 | ATR14 | EMA20 | EMA50 | EMA200 | 50-Bar Pos% |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    lvl_rows, adr_rows, mtf_rows, fvg_lines, sess_rows, mss_rows, h1_series = [], [], [], [], [], [], {}
    for a in ALL_SYMBOLS:
        tfs = collected.get(a, {})
        dec = ASSET_DECIMALS.get(a, 4)
        ref = tfs.get("H1") if "H1" in tfs and not tfs["H1"].empty else tfs.get("D1")
        if ref is None or ref.empty:
            continue
        m = compute_metrics(ref, a)
        lines.append(f"| **{a}** | `{m['time']}` | {m['close']} | {m['chg']} | {m['rsi']} | {m['atr']} | {m['ema20']} | {m['ema50']} | {m['ema200']} | {m['pos50']} |")
        h1_series[a] = pd.Series(ref["close"].to_numpy(dtype=np.float64), index=pd.to_datetime(ref["time"]).dt.floor("1h")).groupby(level=0).last()

        adx_d, pdi_d, mdi_d = compute_adx(tfs.get("D1"))
        er_h4 = compute_er(tfs.get("H4"))
        mtf_rows.append(
            f"| **{a}** | {eval_trend(tfs.get('MN1'))} | {eval_trend(tfs.get('W1'))} | {eval_trend(tfs.get('D1'))} | {eval_trend(tfs.get('H4'))} | {eval_trend(tfs.get('H1'))} | {adx_d} (+{pdi_d}/-{mdi_d}) | {er_h4} |"
        )

        if a in ICT_TRACKED_ASSETS:
            ict_s = compute_ict_sessions(tfs.get("M15"), dec)
            if ict_s:
                sess_rows.append(f"| **{a}** | `{ict_s['day']}` | {ict_s['a_hi']} | {ict_s['a_lo']} | {ict_s['ny_open']} | {ict_s['pos_ny']} | {ict_s['sweep']} |")
            mss_rows.append(
                f"| **{a}** | {detect_mss_cisd(tfs.get('M15'), dec)} | {detect_mss_cisd(tfs.get('M5'), dec)} |"
            )
            parts = []
            for tf in ("MN1", "W1", "D1", "H4", "H1", "M15"):
                fvs = find_unmitigated_fvgs(tfs.get(tf), dec)
                if fvs:
                    parts.append(f"{tf}: " + " ; ".join(fvs))
            if "H1" in tfs and len(tfs["H1"]) >= 24:
                t24 = tfs["H1"].tail(24)
                hi, lo = float(t24["high"].max()), float(t24["low"].min())
                rng = hi - lo
                if rng > 0:
                    parts.append(f"24H OTE Bear=[{fmt_num(lo+0.62*rng, dec)}/{fmt_num(lo+0.705*rng, dec)}/{fmt_num(lo+0.79*rng, dec)}] | Bull=[{fmt_num(hi-0.62*rng, dec)}/{fmt_num(hi-0.705*rng, dec)}/{fmt_num(hi-0.79*rng, dec)}]")
            if parts:
                fvg_lines.append(f"- **{a}:** " + " | ".join(parts))

        mn1, w1, d1 = tfs.get("MN1"), tfs.get("W1"), tfs.get("D1")
        pmh = fmt_num(mn1.iloc[-2]["high"], dec) if (mn1 is not None and len(mn1) >= 2) else "N/A"
        pml = fmt_num(mn1.iloc[-2]["low"], dec) if (mn1 is not None and len(mn1) >= 2) else "N/A"
        pwh = fmt_num(w1.iloc[-2]["high"], dec) if (w1 is not None and len(w1) >= 2) else "N/A"
        pwl = fmt_num(w1.iloc[-2]["low"], dec) if (w1 is not None and len(w1) >= 2) else "N/A"
        if d1 is not None and len(d1) >= 5:
            prev_d, curr_d = d1.iloc[-2], d1.iloc[-1]
            lvl_rows.append(
                f"| **{a}** | {pmh} | {pml} | {pwh} | {pwl} | {fmt_num(prev_d['high'], dec)} | {fmt_num(prev_d['low'], dec)} | {fmt_num(curr_d['high'], dec)} | {fmt_num(curr_d['low'], dec)} |"
            )
            mult, unit = PIP_MULTIPLIERS.get(a, (1, "pts"))
            rngs = (d1["high"] - d1["low"]) * mult
            adr10 = float(rngs.iloc[:-1].tail(10).mean())
            today_r = float(rngs.iloc[-1])
            cons = (today_r / adr10 * 100.0) if adr10 > 0 else 0.0
            adr_rows.append(f"| **{a}** | {today_r:.1f} {unit} | {adr10:.1f} {unit} | {cons:.0f}% |")

    if mtf_rows:
        lines += ["", "## 4. MTF Alignment (MN1 to H1), Wilder ADX(14) & Kaufman ER(20)", "| Asset | MN1 | W1 | D1 | H4 | H1 | D1 ADX (+DI/-DI) | H4 ER |", "|---|---|---|---|---|---|---|---|", *mtf_rows]
    if sess_rows:
        lines += ["", "## 5. ICT Session Liquidity (Asian Range 00-05 UTC & NY Midnight Open 05:00 UTC)", "| Asset | Session Day | Asian High | Asian Low | NY Open (05:00) | vs NY Open | Asian Liquidity Sweep |", "|---|---|---|---|---|---|---|", *sess_rows]
    if fvg_lines:
        lines += ["", "## 6. Unmitigated FVGs (MN1 to M15), OTE Zones & SMT Check", *fvg_lines, *detect_smt(collected)]
    if lvl_rows:
        lines += ["", "## 7. Monthly, Weekly & Daily Levels (PMH/PML, PWH/PWL & PDH/PDL)", "| Asset | PMH | PML | PWH | PWL | PDH | PDL | Curr H | Curr L |", "|---|---|---|---|---|---|---|---|---|", *lvl_rows]
    if adr_rows:
        lines += ["", "## 8. Daily Range (ADR 10)", "| Asset | Today Range | ADR10 | Consumed% |", "|---|---|---|---|", *adr_rows]

    if "GOLD" in h1_series and "SILVER" in h1_series:
        g, s = float(h1_series["GOLD"].iloc[-1]), float(h1_series["SILVER"].iloc[-1])
        if s > 0:
            lines.append(f"\n- **XAU/XAG Ratio:** `{g / s:.4f}`")

    if len(h1_series) >= 2:
        corr = pd.DataFrame(h1_series).sort_index().pct_change(fill_method=None).tail(60).corr(min_periods=8).round(2)
        cols = list(corr.columns)
        lines += ["", "## 9. H1 Correlation (60 Bars)", "| Asset | " + " | ".join(cols) + " |", "|---|" + "|".join(["---"] * len(cols)) + "|"]
        for r in corr.index:
            lines.append(f"| **{r}** | " + " | ".join(f"{corr.loc[r, c]:.2f}" if pd.notna(corr.loc[r, c]) else "N/A" for c in cols) + " |")

    if cot_data:
        lines += ["", "## 10. CFTC COT Positioning (Official API)", "| Asset | Date | Non-Comm Net | Weekly Δ | Comm Net | Open Interest |", "|---|---|---|---|---|---|"]
        for sym, d in cot_data.items():
            lines.append(f"| **{sym}** | `{d['date']}` | {d['nc_net']:+,.0f} | {d['nc_delta']:+,.0f} | {d['c_net']:+,.0f} | {d['oi']:,.0f} |")

    if mss_rows:
        lines += ["", "## 11. Live M15 & M5 Entry Trigger Detector (Closed-Bar MSS / CISD)", "| Asset | M15 Closed Trigger | M5 Closed Trigger |", "|---|---|---|", *mss_rows]

    summary_md = "\n".join(lines)
    raw_parts = [summary_md, "", "## 12. Raw OHLCV Candles (UTC — Clean Export Window)"]
    for a in ALL_SYMBOLS:
        dec = ASSET_DECIMALS.get(a, 4)
        for tf in ["MN1", "W1", "D1", "H4", "H1", "M15", "M5"]:
            df = collected.get(a, {}).get(tf)
            if df is None or df.empty:
                continue
            out_df = df.tail(EXPORT_BARS[tf]).copy()
            for col in ["open", "high", "low", "close"]:
                out_df[col] = out_df[col].map(lambda x: f"{x:.{dec}f}".rstrip("0").rstrip("."))
            raw_parts.append(f"\n### {a}_{tf} (exported {len(out_df)} of {len(df)} analyzed bars)\n```csv\n{out_df.to_csv(index=False).strip()}\n```")

    with open("summary.md", "w", encoding="utf-8") as f:
        f.write(summary_md)
    with open("latest.md", "w", encoding="utf-8") as f:
        f.write("\n".join(raw_parts))
    print(f"Updated summary.md and latest.md at {now_utc.strftime('%Y-%m-%d %H:%M UTC')} (COT assets: {len(cot_data)})")


if __name__ == "__main__":
    main()
