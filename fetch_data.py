import io
import time
import json
import urllib.request
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
try:
    from zoneinfo import ZoneInfo
    NY_TZ = ZoneInfo("America/New_York")
except Exception:
    NY_TZ = timezone(timedelta(hours=-5))

import numpy as np
import pandas as pd
import yfinance as yf

# ==========================================
# 1. إعدادات الأصول: التداول حصراً على الأزواج الرئيسية الـ 6 + المعادن (2)
#    مصفوفة التقاطعات الكاملة (15 تقاطعاً = 21 زوجاً لسلة الـ 7 عملات) للتحليل والترابط فقط
# ==========================================
ALL_SYMBOLS = {
    # 1) الأزواج الرئيسية القابلة للتداول (سيولة عالية وحركة سريعة)
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "USDCAD=X",
    "USDCHF": "USDCHF=X",
    # 2) المعادن القابلة للتداول (عندما يتناسب اللوت مع سقف المخاطرة)
    "GOLD": "GC=F",
    "SILVER": "SI=F",
    # 3) جميع التقاطعات الـ 15 لسلة الـ 7 عملات (تحليل قوة العملات وSMT والترابط فقط — لا يُتداول عليها)
    "EURGBP": "EURGBP=X",
    "EURJPY": "EURJPY=X",
    "GBPJPY": "GBPJPY=X",
    "EURAUD": "EURAUD=X",
    "AUDJPY": "AUDJPY=X",
    "EURCAD": "EURCAD=X",
    "EURCHF": "EURCHF=X",
    "GBPAUD": "GBPAUD=X",
    "GBPCAD": "GBPCAD=X",
    "GBPCHF": "GBPCHF=X",
    "AUDCAD": "AUDCAD=X",
    "AUDCHF": "AUDCHF=X",
    "CADJPY": "CADJPY=X",
    "CHFJPY": "CHFJPY=X",
    "CADCHF": "CADCHF=X",
    # 4) المؤشرات المرجعية والأسواق المرتبطة (Intermarket)
    "USDX": "DX-Y.NYB",
    "VIX": "^VIX",
    "US500": "^GSPC",
    "US10Y": "^TNX",
    "IEF": "IEF",
}

TRADEABLE_MAJORS = ("EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF")
TRADEABLE_METALS = ("GOLD", "SILVER")
TRADEABLE_ASSETS = TRADEABLE_MAJORS + TRADEABLE_METALS

ANALYTICAL_CROSSES = (
    "EURGBP", "EURJPY", "GBPJPY", "EURAUD", "AUDJPY",
    "EURCAD", "EURCHF", "GBPAUD", "GBPCAD", "GBPCHF",
    "AUDCAD", "AUDCHF", "CADJPY", "CHFJPY", "CADCHF",
)

INTERMARKET_ASSETS = ("USDX", "VIX", "US500", "US10Y", "IEF")

# أصول الماكرو الإضافية لمدارس المجلس التقاطعي (جلب يومي خفيف 5d)
EXTRA_MACRO_TICKERS = {
    "US10Y": "^TNX",
    "US02Y": "2YY=F",
    "US30Y": "^TYX",
    "US100": "NQ=F",
    "BTC": "BTC-USD",
    "OIL": "CL=F",
    "COPPER": "HG=F",
}

# الأصول المعروضة في مصفوفة الارتباط H1 (لتبقى مقروءة ومركّزة على التنفيذ والمؤشرات)

# عقود فيوتشرز CME FX لجلب أحجام التداول الحقيقية (للفوليوم بروفايل وVWAP وبروكسي الفوت برنت/الهيت ماب)
# القيمة الثانية (True) تعني أن العقد معكوس مقابل السبوت (نأخذ منه الحجم فقط بالتوقيت ونبقي الأسعار بالسبوت)
CME_FUTURES_VOL_MAP = {
    "EURUSD": ("6E=F", False),
    "GBPUSD": ("6B=F", False),
    "USDJPY": ("6J=F", True),
    "AUDUSD": ("6A=F", False),
    "USDCAD": ("6C=F", True),
    "USDCHF": ("6S=F", True),
}

CORR_MATRIX_ASSETS = TRADEABLE_ASSETS + ("EURGBP", "EURJPY", "GBPJPY") + INTERMARKET_ASSETS

ASSET_DECIMALS = {
    "EURUSD": 5, "GBPUSD": 5, "AUDUSD": 5, "USDCAD": 5, "USDCHF": 5,
    "EURGBP": 5, "EURAUD": 5, "EURCAD": 5, "EURCHF": 5,
    "GBPAUD": 5, "GBPCAD": 5, "GBPCHF": 5, "AUDCAD": 5, "AUDCHF": 5, "CADCHF": 5,
    "USDJPY": 3, "EURJPY": 3, "GBPJPY": 3, "AUDJPY": 3, "CADJPY": 3, "CHFJPY": 3,
    "USDX": 3, "SILVER": 3, "US10Y": 3, "IEF": 3,
    "GOLD": 2, "US500": 2, "VIX": 2,
}

PIP_MULTIPLIERS = {
    "EURUSD": (10000, "pips"), "GBPUSD": (10000, "pips"), "AUDUSD": (10000, "pips"),
    "USDCAD": (10000, "pips"), "USDCHF": (10000, "pips"),
    "EURGBP": (10000, "pips"), "EURAUD": (10000, "pips"), "EURCAD": (10000, "pips"),
    "EURCHF": (10000, "pips"), "GBPAUD": (10000, "pips"), "GBPCAD": (10000, "pips"),
    "GBPCHF": (10000, "pips"), "AUDCAD": (10000, "pips"), "AUDCHF": (10000, "pips"),
    "CADCHF": (10000, "pips"),
    "USDJPY": (100, "pips"), "EURJPY": (100, "pips"), "GBPJPY": (100, "pips"),
    "AUDJPY": (100, "pips"), "CADJPY": (100, "pips"), "CHFJPY": (100, "pips"),
    "GOLD": (10, "pips"), "SILVER": (100, "pips"), "USDX": (100, "pts"),
    "US500": (1, "pts"), "US10Y": (100, "bps"), "VIX": (1, "pts"), "IEF": (100, "pts"),
}

# أكواد عقود CFTC الرسمية (Legacy Futures Only)
# ملاحظة: عقود JPY وCAD وCHF مسعّرة مقابل USD (أي عكس اتجاه USDJPY/USDCAD/USDCHF في الفوركس الفوري)
COT_CODES = {
    "EURUSD": ("099741", False),
    "GBPUSD": ("096742", False),
    "USDJPY": ("097741", True),   # CME JPY Futures (inverse of USDJPY)
    "AUDUSD": ("232741", False),
    "USDCAD": ("090741", True),   # CME CAD Futures (inverse of USDCAD)
    "USDCHF": ("092741", True),   # CME CHF Futures (inverse of USDCHF)
    "GOLD":   ("088691", False),
    "SILVER": ("084691", False),
    "USDX":   ("098662", False),
    "US500":  ("13874A", False),
    "VIX":    ("1170E1", False),
    "US10Y":  ("043602", False),
}

# الأصول التي يُحسب لها ICT Sessions + FVGs + MSS/CISD (الرئيسية + المعادن + USDX + EURGBP)
ICT_TRACKED_ASSETS = TRADEABLE_ASSETS + ("USDX", "EURGBP")

# سلة الـ 21 زوجاً الكاملة لحساب مؤشرات العملات الـ 7 الفردية بتماثل 100% (6 أزواج لكل عملة)
PAIR_CURRENCY_MAP = {
    # 6 Majors
    "EURUSD": ("EUR", "USD"),
    "GBPUSD": ("GBP", "USD"),
    "USDJPY": ("USD", "JPY"),
    "AUDUSD": ("AUD", "USD"),
    "USDCAD": ("USD", "CAD"),
    "USDCHF": ("USD", "CHF"),
    # 15 Crosses
    "EURGBP": ("EUR", "GBP"),
    "EURJPY": ("EUR", "JPY"),
    "GBPJPY": ("GBP", "JPY"),
    "EURAUD": ("EUR", "AUD"),
    "AUDJPY": ("AUD", "JPY"),
    "EURCAD": ("EUR", "CAD"),
    "EURCHF": ("EUR", "CHF"),
    "GBPAUD": ("GBP", "AUD"),
    "GBPCAD": ("GBP", "CAD"),
    "GBPCHF": ("GBP", "CHF"),
    "AUDCAD": ("AUD", "CAD"),
    "AUDCHF": ("AUD", "CHF"),
    "CADJPY": ("CAD", "JPY"),
    "CHFJPY": ("CHF", "JPY"),
    "CADCHF": ("CAD", "CHF"),
}

ANALYSIS_BARS = {
    "MN1": 250,
    "W1": 800,
    "D1": 3500,
    "H4": 3500,
    "H1": 3500,
    "M15": 3500,
    "M5": 3500,
}

EXPORT_BARS = {
    "MN1": 60,
    "W1": 120,
    "D1": 250,
    "H4": 250,
    "H1": 250,
    "M15": 250,
    "M5": 250,
}


def fmt_num(val, dec: int) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val):.{dec}f}".rstrip("0").rstrip(".")


def fmt_k(val: float) -> str:
    if abs(val) >= 1000:
        return f"{val / 1000.0:+.1f}k"
    return f"{val:+.0f}"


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
                    actual_val = (ev.get("actual") or "").strip() or "-"
                    forecast_val = (ev.get("forecast") or "").strip() or "-"
                    prev_val = (ev.get("previous") or "").strip() or "-"
                    events.append({
                        "dt_utc": ev_dt, "currency": ccy, "impact": imp, "title": title,
                        "actual": actual_val, "forecast": forecast_val, "previous": prev_val,
                    })
        except Exception:
            continue
    events.sort(key=lambda x: x["dt_utc"])
    return events


# ==========================================
# 2. جلب تقارير COT التفصيلية عبر واجهة CFTC الرسمية (52 أسبوعاً + مؤشر COT + تدفق الصناديق والتجاريين)
# ==========================================
def _cot_percentile(series: list[float], current: float) -> float | None:
    if len(series) < 4:
        return None
    lo, hi = min(series), max(series)
    if hi <= lo:
        return 50.0
    return (current - lo) / (hi - lo) * 100.0


def fetch_cot() -> dict:
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
    codes_in = ",".join(f"'{code}'" for code, _ in COT_CODES.values())
    params = urllib.parse.urlencode({
        "$where": f"cftc_contract_market_code in ({codes_in})",
        "$order": "report_date_as_yyyy_mm_dd DESC",
        "$limit": 1000,  # ~83 أسبوعاً لكل عقد (يكفي لحساب مؤشر COT على 52 أسبوعاً بدقة)
    })
    url = f"https://publicreporting.cftc.gov/resource/6dca-aqww.json?{params}"
    out = {}
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            rows = json.loads(resp.read().decode("utf-8", errors="ignore"))

        by_code = {}
        for r in rows:
            code = str(r.get("cftc_contract_market_code", "")).strip().zfill(6)
            by_code.setdefault(code, []).append(r)

        for sym, (code, is_inverse) in COT_CODES.items():
            items = by_code.get(code.zfill(6), [])
            if not items:
                continue
            items.sort(key=lambda x: x.get("report_date_as_yyyy_mm_dd", ""))
            # أخذ آخر 52 أسبوعاً لحساب النسبة المئوية التاريخية (COT Index)
            hist52 = items[-52:]
            last = hist52[-1]
            prev = hist52[-2] if len(hist52) >= 2 else last

            nc_l = float(last.get("noncomm_positions_long_all", 0) or 0)
            nc_s = float(last.get("noncomm_positions_short_all", 0) or 0)
            nc_l_prev = float(prev.get("noncomm_positions_long_all", 0) or 0)
            nc_s_prev = float(prev.get("noncomm_positions_short_all", 0) or 0)
            nc_net = nc_l - nc_s
            nc_prev = nc_l_prev - nc_s_prev
            nc_delta = nc_net - nc_prev
            nc_dl = nc_l - nc_l_prev
            nc_ds = nc_s - nc_s_prev
            nc_long_pct = (nc_l / (nc_l + nc_s) * 100.0) if (nc_l + nc_s) > 0 else 50.0

            c_l = float(last.get("comm_positions_long_all", 0) or 0)
            c_s = float(last.get("comm_positions_short_all", 0) or 0)
            c_l_prev = float(prev.get("comm_positions_long_all", 0) or 0)
            c_s_prev = float(prev.get("comm_positions_short_all", 0) or 0)
            c_net = c_l - c_s
            c_delta = c_net - (c_l_prev - c_s_prev)

            oi = float(last.get("open_interest_all", 0) or 0)
            oi_prev = float(prev.get("open_interest_all", 0) or 0)
            oi_delta = oi - oi_prev

            nc_hist = [
                float(x.get("noncomm_positions_long_all", 0) or 0) - float(x.get("noncomm_positions_short_all", 0) or 0)
                for x in hist52
            ]
            c_hist = [
                float(x.get("comm_positions_long_all", 0) or 0) - float(x.get("comm_positions_short_all", 0) or 0)
                for x in hist52
            ]
            nc_idx52 = _cot_percentile(nc_hist, nc_net)
            nc_idx26 = _cot_percentile(nc_hist[-26:], nc_net)
            c_idx52 = _cot_percentile(c_hist, c_net)

            # تصنيف نوع التدفق الأسبوعي للصناديق (تراكم حقيقي مقابل تغطية مراكز)
            if nc_delta > 0:
                flow_type = "Fresh Longs" if nc_dl >= abs(nc_ds) else "Short Cover"
            elif nc_delta < 0:
                flow_type = "Fresh Shorts" if nc_ds >= abs(nc_dl) else "Long Liq"
            else:
                flow_type = "Flat"

            # عكس الاتجاه فقط في إشارة السبوت لأزواج USDJPY / USDCAD / USDCHF (لأن عقود CME مسعّرة للعملة الأجنبية مقابل USD)
            spot_delta = -nc_delta if is_inverse else nc_delta
            spot_idx = (100.0 - nc_idx52) if (is_inverse and nc_idx52 is not None) else nc_idx52

            if spot_idx is not None and spot_idx >= 80:
                ext_tag = "🔥Crowded-BULL"
            elif spot_idx is not None and spot_idx <= 20:
                ext_tag = "❄️Crowded-BEAR"
            else:
                ext_tag = "Mid"

            if spot_delta > 0:
                spot_bias = f"🟢 Spot BULL ({flow_type})"
            elif spot_delta < 0:
                spot_bias = f"🔴 Spot BEAR ({flow_type})"
            else:
                spot_bias = "⚪ Flat"

            out[sym] = {
                "date": str(last.get("report_date_as_yyyy_mm_dd", ""))[:10],
                "is_inverse": is_inverse,
                "nc_l": nc_l,
                "nc_s": nc_s,
                "nc_long_pct": nc_long_pct,
                "nc_net": nc_net,
                "nc_delta": nc_delta,
                "nc_dl": nc_dl,
                "nc_ds": nc_ds,
                "c_net": c_net,
                "c_delta": c_delta,
                "oi": oi,
                "oi_delta": oi_delta,
                "nc_idx26": nc_idx26,
                "nc_idx52": nc_idx52,
                "c_idx52": c_idx52,
                "ext_tag": ext_tag,
                "spot_bias": spot_bias,
                "tff_split": "N/A",
            }

        # جلب تفصيل TFF (Asset Managers vs Leveraged Funds) للعقود المالية + Disaggregated (Managed Money) للمعادن
        fin_codes = [code for sym, (code, _) in COT_CODES.items() if sym not in ("GOLD", "SILVER")]
        com_codes = [code for sym, (code, _) in COT_CODES.items() if sym in ("GOLD", "SILVER")]

        def _fetch_cftc_json(dataset_id: str, codes_list: list[str], limit: int = 120) -> dict:
            if not codes_list:
                return {}
            c_in = ",".join(f"'{c}'" for c in codes_list)
            p = urllib.parse.urlencode({
                "$where": f"cftc_contract_market_code in ({c_in})",
                "$order": "report_date_as_yyyy_mm_dd DESC",
                "$limit": limit,
            })
            u = f"https://publicreporting.cftc.gov/resource/{dataset_id}.json?{p}"
            rq = urllib.request.Request(u, headers=headers)
            with urllib.request.urlopen(rq, timeout=12.0) as rp:
                rws = json.loads(rp.read().decode("utf-8", errors="ignore"))
            grouped = {}
            for rw in rws:
                cd = str(rw.get("cftc_contract_market_code", "")).strip().zfill(6)
                grouped.setdefault(cd, []).append(rw)
            return grouped

        try:
            tff_map = _fetch_cftc_json("gpe5-46if", fin_codes, limit=120)
            for sym, (code, is_inverse) in COT_CODES.items():
                if sym not in out or sym in ("GOLD", "SILVER"):
                    continue
                t_items = tff_map.get(code.zfill(6), [])
                if not t_items:
                    continue
                t_items.sort(key=lambda x: x.get("report_date_as_yyyy_mm_dd", ""))
                t_last = t_items[-1]
                t_prev = t_items[-2] if len(t_items) >= 2 else t_last
                sgn = -1.0 if is_inverse else 1.0
                am_now = sgn * (float(t_last.get("asset_mgr_positions_long", 0) or 0) - float(t_last.get("asset_mgr_positions_short", 0) or 0))
                am_prv = sgn * (float(t_prev.get("asset_mgr_positions_long", 0) or 0) - float(t_prev.get("asset_mgr_positions_short", 0) or 0))
                lv_now = sgn * (float(t_last.get("lev_money_positions_long", 0) or 0) - float(t_last.get("lev_money_positions_short", 0) or 0))
                lv_prv = sgn * (float(t_prev.get("lev_money_positions_long", 0) or 0) - float(t_prev.get("lev_money_positions_short", 0) or 0))
                out[sym]["tff_split"] = f"AM:{fmt_k(am_now)}({fmt_k(am_now - am_prv)}) / Lev:{fmt_k(lv_now)}({fmt_k(lv_now - lv_prv)})"
        except Exception:
            pass

        try:
            dis_map = _fetch_cftc_json("72hh-3qpy", com_codes, limit=40)
            for sym in ("GOLD", "SILVER"):
                if sym not in out:
                    continue
                code, is_inverse = COT_CODES[sym]
                d_items = dis_map.get(code.zfill(6), [])
                if not d_items:
                    continue
                d_items.sort(key=lambda x: x.get("report_date_as_yyyy_mm_dd", ""))
                d_last = d_items[-1]
                d_prev = d_items[-2] if len(d_items) >= 2 else d_last
                mm_now = float(d_last.get("m_money_positions_long_all", 0) or 0) - float(d_last.get("m_money_positions_short_all", 0) or 0)
                mm_prv = float(d_prev.get("m_money_positions_long_all", 0) or 0) - float(d_prev.get("m_money_positions_short_all", 0) or 0)
                out[sym]["tff_split"] = f"MM:{fmt_k(mm_now)}({fmt_k(mm_now - mm_prv)})"
        except Exception:
            pass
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


def compute_ttm_squeeze(df: pd.DataFrame, length: int = 20) -> str:
    if df is None or len(df) < length + 5:
        return "N/A"
    sub = df.tail(length + 15).reset_index(drop=True)
    h, l, c = sub["high"].astype(float), sub["low"].astype(float), sub["close"].astype(float)
    sma = c.rolling(length).mean()
    std = c.rolling(length).std(ddof=0)
    bb_up, bb_lo = sma + 2.0 * std, sma - 2.0 * std

    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr20 = tr.rolling(length).mean()
    kc_up, kc_lo = sma + 1.5 * atr20, sma - 1.5 * atr20

    sqz = (bb_up < kc_up) & (bb_lo > kc_lo)
    if len(sqz) < 5 or pd.isna(sqz.iloc[-1]):
        return "N/A"

    mid = (h.rolling(length).max() + l.rolling(length).min()) / 2.0
    mom = c - (mid + sma) / 2.0
    mom_dir = "BULL" if float(mom.iloc[-1]) >= 0 else "BEAR"

    if bool(sqz.iloc[-1]):
        cnt = 0
        for v in reversed(sqz.tolist()):
            if bool(v):
                cnt += 1
            else:
                break
        return f"🟡 SQZ ON ({cnt}b)"
    if any(bool(sqz.iloc[-k]) for k in (2, 3, 4) if len(sqz) >= k):
        return f"🔥 FIRED {mom_dir}"
    return "⚪ Normal"


def compute_atr_ratio_val(df: pd.DataFrame) -> float | None:
    if df is None or len(df) < 25:
        return None
    h, l, c = df["high"].astype(float), df["low"].astype(float), df["close"].astype(float)
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1).dropna()
    if len(tr) < 20:
        return None
    atr5 = float(tr.tail(5).mean())
    atr20 = float(tr.tail(20).mean())
    if atr20 <= 0:
        return None
    return atr5 / atr20


def compute_atr_ratio(df: pd.DataFrame) -> str:
    ratio = compute_atr_ratio_val(df)
    if ratio is None:
        return "N/A"
    if ratio >= 1.15:
        return f"{ratio:.2f} ⚡Fast"
    if ratio <= 0.75:
        return f"{ratio:.2f} 🐢Slow"
    return f"{ratio:.2f} ⚖️Norm"


def compute_er_val(df: pd.DataFrame, n: int = 20) -> float | None:
    if df is None or len(df) <= n:
        return None
    c = df["close"].to_numpy(float)
    tot = float(np.sum(np.abs(np.diff(c[-1 - n:]))))
    return (abs(c[-1] - c[-1 - n]) / tot) if tot > 0 else 0.0


def compute_er(df: pd.DataFrame, n: int = 20) -> str:
    val = compute_er_val(df, n)
    return f"{val:.3f}" if val is not None else "N/A"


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


def find_unmitigated_fvgs_raw(df: pd.DataFrame, last_n: int = 60) -> list[dict]:
    if df is None or len(df) < 5:
        return []
    sub = df.tail(last_n).reset_index(drop=True)
    fvgs = []
    for i in range(2, len(sub)):
        h0, l0 = float(sub["high"].iloc[i - 2]), float(sub["low"].iloc[i - 2])
        h2, l2 = float(sub["high"].iloc[i]), float(sub["low"].iloc[i])
        t1 = str(sub["time"].iloc[i - 1])[2:16]
        if l2 > h0 and float(sub["low"].iloc[i:].min()) > h0:
            fvgs.append({"dir": "BULL", "lo": h0, "hi": l2, "ce": (h0 + l2) / 2.0, "time": t1})
        elif h2 < l0 and float(sub["high"].iloc[i:].max()) < l0:
            fvgs.append({"dir": "BEAR", "lo": h2, "hi": l0, "ce": (h2 + l0) / 2.0, "time": t1})
    return fvgs[-2:]


def find_unmitigated_fvgs(df: pd.DataFrame, dec: int, last_n: int = 60) -> list[str]:
    fvgs = find_unmitigated_fvgs_raw(df, last_n)
    return [
        f"{f['dir']} [{fmt_num(f['lo'], dec)}-{fmt_num(f['hi'], dec)}] CE={fmt_num(f['ce'], dec)} ({f['time']})"
        for f in fvgs
    ]


def nearest_htf_fvg_dist_atr(frames: dict, last_c: float, atr_h1: float) -> tuple[float | None, str]:
    """يحسب المسافة بين السعر الحالي وأقرب فجوة H4 أو W1 غير مغلقة بوحدة H1 ATR."""
    if atr_h1 <= 0:
        return None, "No HTF FVG"
    best_dist = None
    best_label = "No HTF FVG"
    for tf in ("H4", "W1"):
        for f in find_unmitigated_fvgs_raw(frames.get(tf)):
            if f["lo"] <= last_c <= f["hi"]:
                dist = 0.0
            else:
                dist = min(abs(last_c - f["lo"]), abs(last_c - f["hi"])) / atr_h1
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_label = f"{tf} {f['dir']} ({dist:.1f}x ATR)" if dist > 0 else f"INSIDE {tf} {f['dir']}"
    return best_dist, best_label


def detect_mss_cisd(df: pd.DataFrame, dec: int, asset: str | None = None, check_sl_guard: bool = False) -> str:
    if df is None or len(df) < 20:
        return "N/A"
    sub_atr = df.iloc[:-1].tail(25).reset_index(drop=True)
    h_s, l_s, c_s = sub_atr["high"].astype(float), sub_atr["low"].astype(float), sub_atr["close"].astype(float)
    prev_c = c_s.shift(1)
    tr_s = pd.concat([h_s - l_s, (h_s - prev_c).abs(), (l_s - prev_c).abs()], axis=1).max(axis=1).dropna()
    atr14 = float(tr_s.tail(14).mean()) if not tr_s.empty else 0.0

    closed = sub_atr.tail(12).reset_index(drop=True)
    last = closed.iloc[-1]
    prev_window = closed.iloc[:-1]
    swing_hi = float(prev_window["high"].max())
    swing_lo = float(prev_window["low"].min())
    last_c, last_o = float(last["close"]), float(last["open"])
    last_h, last_l = float(last["high"]), float(last["low"])
    body = abs(last_c - last_o)
    bar_rng = max(last_h - last_l, 1e-12)
    body_ratio = body / bar_rng
    avg_body = float((prev_window["close"] - prev_window["open"]).abs().mean())

    disp_tag = ""
    if atr14 > 0 and body_ratio >= 0.60 and body >= 1.2 * atr14:
        disp_tag = " ⚡Disp"
    elif body_ratio < 0.45:
        disp_tag = " (Weak)"

    def _sl_guard(direction: str) -> str:
        if not check_sl_guard or not asset:
            return ""
        mult, _ = PIP_MULTIPLIERS.get(asset, (10000, "pips"))
        dist_p = abs(swing_hi - last_c) * mult if direction == "BEAR" else abs(last_c - swing_lo) * mult
        flag = "✅SL_OK" if dist_p >= 10.0 else "⚠️SL<10p"
        return f" [{dist_p:.1f}p {flag}]"

    up_bars = prev_window[prev_window["close"] > prev_window["open"]]
    dn_bars = prev_window[prev_window["close"] < prev_window["open"]]
    last_up_open = float(up_bars["open"].iloc[-1]) if not up_bars.empty else None
    last_dn_open = float(dn_bars["open"].iloc[-1]) if not dn_bars.empty else None

    if last_c < swing_lo and body >= avg_body * 0.8:
        return f"🔴 BEAR MSS{disp_tag} (< {fmt_num(swing_lo, dec)}){_sl_guard('BEAR')}"
    if last_c > swing_hi and body >= avg_body * 0.8:
        return f"🟢 BULL MSS{disp_tag} (> {fmt_num(swing_hi, dec)}){_sl_guard('BULL')}"
    if last_up_open is not None and last_c < last_up_open and last_c < last_o:
        return f"🟠 BEAR CISD{disp_tag} (< {fmt_num(last_up_open, dec)}){_sl_guard('BEAR')}"
    if last_dn_open is not None and last_c > last_dn_open and last_c > last_o:
        return f"🟡🟢 BULL CISD{disp_tag} (> {fmt_num(last_dn_open, dec)}){_sl_guard('BULL')}"
    return f"⚪ No Shift (Range {fmt_num(swing_lo, dec)}–{fmt_num(swing_hi, dec)})"


def detect_ifvg_ob(df: pd.DataFrame, asset: str, dec: int) -> str:
    """Detect Inversion FVG (IFVG) and unmitigated Institutional Order Block (OB) with SL >= 10p guard."""
    if df is None or len(df) < 25:
        return "None"
    sub = df.iloc[:-1].tail(32).reset_index(drop=True)
    o = sub["open"].to_numpy(float)
    h = sub["high"].to_numpy(float)
    l = sub["low"].to_numpy(float)
    c = sub["close"].to_numpy(float)
    n = len(sub)
    if n < 20:
        return "None"

    tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    atr14 = pd.Series(np.concatenate([[np.nan], tr])).rolling(14).mean().to_numpy()
    last_c = float(c[-1])
    mult, _ = PIP_MULTIPLIERS.get(asset, (10000, "pips"))

    tags = []

    # 1. Inversion FVG (IFVG): recent close through an opposing 3-bar FVG within last 6 closed bars
    ifvg_found = None
    for i in range(n - 3, 2, -1):
        # Prior Bearish FVG (h[i] < l[i-2]) inverted to BULL IFVG when a later bar closes above l[i-2]
        if h[i] < l[i - 2]:
            zone_lo, zone_hi = float(h[i]), float(l[i - 2])
            for k in range(max(i + 1, n - 6), n):
                if c[k] > zone_hi:
                    sl_p = abs(last_c - zone_lo) * mult
                    sl_flag = "✅SL_OK" if sl_p >= 10.0 else "⚠️SL<10p"
                    ifvg_found = f"🟢 BULL IFVG [{fmt_num(zone_lo, dec)}–{fmt_num(zone_hi, dec)}] ({sl_p:.1f}p {sl_flag})"
                    break
        # Prior Bullish FVG (l[i] > h[i-2]) inverted to BEAR IFVG when a later bar closes below h[i-2]
        elif l[i] > h[i - 2]:
            zone_lo, zone_hi = float(h[i - 2]), float(l[i])
            for k in range(max(i + 1, n - 6), n):
                if c[k] < zone_lo:
                    sl_p = abs(zone_hi - last_c) * mult
                    sl_flag = "✅SL_OK" if sl_p >= 10.0 else "⚠️SL<10p"
                    ifvg_found = f"🔴 BEAR IFVG [{fmt_num(zone_lo, dec)}–{fmt_num(zone_hi, dec)}] ({sl_p:.1f}p {sl_flag})"
                    break
        if ifvg_found:
            break
    if ifvg_found:
        tags.append(ifvg_found)

    # 2. Unmitigated Institutional Order Block (last opposing candle before displacement impulse)
    ob_found = None
    for idx in range(n - 1, max(n - 18, 14), -1):
        a_val = atr14[idx]
        if np.isnan(a_val) or a_val <= 0:
            continue
        body = abs(c[idx] - o[idx])
        rng = h[idx] - l[idx]
        if rng <= 0 or body < 1.1 * a_val or (body / rng) < 0.55:
            continue
        if c[idx] > o[idx]:
            # Bullish displacement -> find last bearish candle within 1-2 bars prior
            for j in (idx - 1, idx - 2):
                if j >= 0 and c[j] < o[j]:
                    ob_lo, ob_hi = float(l[j]), float(o[j])
                    # Unmitigated: no subsequent close below ob_lo
                    if np.all(c[idx:] >= ob_lo):
                        sl_p = abs(last_c - ob_lo) * mult
                        sl_flag = "✅SL_OK" if sl_p >= 10.0 else "⚠️SL<10p"
                        ob_found = f"🟢 BULL OB [{fmt_num(ob_lo, dec)}–{fmt_num(ob_hi, dec)}] ({sl_p:.1f}p {sl_flag})"
                    break
        else:
            # Bearish displacement -> find last bullish candle within 1-2 bars prior
            for j in (idx - 1, idx - 2):
                if j >= 0 and c[j] > o[j]:
                    ob_lo, ob_hi = float(o[j]), float(h[j])
                    # Unmitigated: no subsequent close above ob_hi
                    if np.all(c[idx:] <= ob_hi):
                        sl_p = abs(ob_hi - last_c) * mult
                        sl_flag = "✅SL_OK" if sl_p >= 10.0 else "⚠️SL<10p"
                        ob_found = f"🔴 BEAR OB [{fmt_num(ob_lo, dec)}–{fmt_num(ob_hi, dec)}] ({sl_p:.1f}p {sl_flag})"
                    break
        if ob_found:
            break
    if ob_found:
        tags.append(ob_found)

    return " / ".join(tags) if tags else "None"


def _fmt_news_actual(actual: str, forecast: str) -> str:
    if not actual or actual == "-":
        return "-"
    if not forecast or forecast == "-":
        return f"**{actual}**"
    try:
        def _to_f(s):
            c = s.replace(",", "").replace("%", "").replace("K", "").replace("M", "").replace("B", "").strip()
            return float(c)
        a_f, f_f = _to_f(actual), _to_f(forecast)
        if a_f > f_f:
            return f"**{actual}** 🔥BEAT"
        if a_f < f_f:
            return f"**{actual}** ❄️MISS"
        return f"**{actual}** ⚖️INLINE"
    except Exception:
        return f"**{actual}**"


def detect_h1_fvg_limit(tfs: dict, dec: int) -> str:
    """Detect H1 ICT 2022 setup: Asian/PDH-PDL Sweep + H1 Displacement MSS + 3-Bar FVG (Edge & 50% CE Limit)."""
    h1 = tfs.get("H1")
    d1 = tfs.get("D1")
    if h1 is None or len(h1) < 25:
        return "None"
    df = h1.copy()
    tcol = "time" if "time" in df.columns else df.columns[0]
    dt = pd.to_datetime(df[tcol], utc=True)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    o = df["open"].to_numpy(float)
    c = df["close"].to_numpy(float)

    tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    atr14 = pd.Series(np.concatenate([[np.nan], tr])).rolling(14).mean().to_numpy()

    pdh = float(d1["high"].iloc[-2]) if (d1 is not None and len(d1) >= 2) else np.nan
    pdl = float(d1["low"].iloc[-2]) if (d1 is not None and len(d1) >= 2) else np.nan

    # Asian session H/L (00:00 - 06:00 UTC) for latest trading date
    last_day = dt.iloc[-1].date()
    asia_mask = (dt.dt.date == last_day) & (dt.dt.hour >= 0) & (dt.dt.hour < 6)
    asia_hi = float(df.loc[asia_mask, "high"].max()) if asia_mask.any() else np.nan
    asia_lo = float(df.loc[asia_mask, "low"].min()) if asia_mask.any() else np.nan

    # Scan last 5 closed H1 bars (newest first)
    n = len(df)
    for idx in range(n - 1, max(n - 6, 5), -1):
        a_val = atr14[idx]
        if np.isnan(a_val) or a_val <= 0:
            continue
        body = abs(c[idx] - o[idx])
        rng = h[idx] - l[idx]
        if rng <= 0 or body < 1.10 * a_val or (body / rng) < 0.55:
            continue
        sw_hi5 = float(np.max(h[idx - 5:idx]))
        sw_lo5 = float(np.min(l[idx - 5:idx]))
        win_lo = float(np.min(l[max(0, idx - 4):idx + 1]))
        win_hi = float(np.max(h[max(0, idx - 4):idx + 1]))
        swept_lo = (not np.isnan(asia_lo) and win_lo < asia_lo) or (not np.isnan(pdl) and win_lo < pdl)
        swept_hi = (not np.isnan(asia_hi) and win_hi > asia_hi) or (not np.isnan(pdh) and win_hi > pdh)

        # Bullish H1 Displacement + MSS + 3-Bar FVG (gap: h[idx-2] to l[idx])
        if c[idx] > o[idx] and c[idx] > sw_hi5 and l[idx] > h[idx - 2]:
            fvg_edge = float(l[idx])
            fvg_ce = 0.5 * (float(h[idx - 2]) + float(l[idx]))
            sl = min(l[idx], sw_lo5)
            sl_dist = max(fvg_ce - sl, 0.8 * a_val)
            sl_px = fvg_ce - sl_dist
            tp_px = fvg_ce + 2.0 * sl_dist
            tag = "🟢 **H1 BUY SWEEP+FVG**" if swept_lo else "🟡 H1 BUY FVG (NoSweep)"
            ts_str = dt.iloc[idx].strftime("%H:%M")
            return f"{tag} `{ts_str}Z` | Edge `{fvg_edge:.{dec}f}` / CE `{fvg_ce:.{dec}f}` SL `{sl_px:.{dec}f}` TP `{tp_px:.{dec}f}`"

        # Bearish H1 Displacement + MSS + 3-Bar FVG (gap: h[idx] to l[idx-2])
        if c[idx] < o[idx] and c[idx] < sw_lo5 and h[idx] < l[idx - 2]:
            fvg_edge = float(h[idx])
            fvg_ce = 0.5 * (float(h[idx]) + float(l[idx - 2]))
            sl = max(h[idx], sw_hi5)
            sl_dist = max(sl - fvg_ce, 0.8 * a_val)
            sl_px = fvg_ce + sl_dist
            tp_px = fvg_ce - 2.0 * sl_dist
            tag = "🔴 **H1 SELL SWEEP+FVG**" if swept_hi else "🟡 H1 SELL FVG (NoSweep)"
            ts_str = dt.iloc[idx].strftime("%H:%M")
            return f"{tag} `{ts_str}Z` | Edge `{fvg_edge:.{dec}f}` / CE `{fvg_ce:.{dec}f}` SL `{sl_px:.{dec}f}` TP `{tp_px:.{dec}f}`"

    return "None"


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
    atr_val = 0.0
    if n >= 15:
        tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
        av = float(np.mean(tr[:14]))
        for i in range(14, len(tr)):
            av = (av * 13 + float(tr[i])) / 14
        atr_val = av
        atr_s = fmt_num(av, dec)

    def ema(span):
        if n < span:
            return "N/A"
        a, v = 2.0 / (span + 1), float(np.mean(c[:span]))
        for x in c[span:]:
            v = a * float(x) + (1 - a) * v
        return fmt_num(v, dec)

    ema20_s = ema(20)
    ext_s = "N/A"
    ext_val = 0.0
    if atr_s != "N/A" and ema20_s != "N/A":
        av_val = float(atr_s)
        e20_val = float(ema20_s)
        if av_val > 0:
            ext_val = (last_c - e20_val) / av_val
            if ext_val >= 1.8:
                ext_s = f"{ext_val:+.2f}x ⚠️OB"
            elif ext_val <= -1.8:
                ext_s = f"{ext_val:+.2f}x ⚠️OS"
            else:
                ext_s = f"{ext_val:+.2f}x"

    sl = slice(max(0, n - 50), n)
    h50, l50 = float(np.max(h[sl])), float(np.min(l[sl]))
    pos50 = ((last_c - l50) / (h50 - l50) * 100.0) if h50 > l50 else 50.0
    return {
        "time": str(df["time"].iloc[-1])[:16], "close": fmt_num(last_c, dec), "close_val": last_c,
        "chg": f"{chg:+.2f}%", "rsi": rsi_s, "atr": atr_s, "atr_val": atr_val,
        "ema20": ema20_s, "ema50": ema(50), "ema200": ema(200),
        "h50": fmt_num(h50, dec), "mid50": fmt_num((h50 + l50) / 2, dec), "l50": fmt_num(l50, dec),
        "pos50": f"{pos50:.1f}%", "ext": ext_s, "ext_val": ext_val,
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
    for p1, p2, label in [("EURUSD", "GBPUSD", "24H H1"), ("EURUSD", "AUDUSD", "24H H1"), ("GOLD", "SILVER", "24H H1")]:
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
        notes.append(f"- **USDJPY vs USDX (24H H1):** Highs `{str(j24.loc[j24['high'].idxmax(), 'time'])[5:16]}` vs `{str(d24.loc[d24['high'].idxmax(), 'time'])[5:16]}` | Lows `{str(j24.loc[j24['low'].idxmin(), 'time'])[5:16]}` vs `{str(d24.loc[d24['low'].idxmin(), 'time'])[5:16]}`")
    if usdjpy is not None and us10y is not None and len(usdjpy) >= 24 and len(us10y) >= 24:
        j24, y24 = usdjpy.tail(24), us10y.tail(24)
        notes.append(f"- **USDJPY vs US10Y Yields (24H H1):** JPY High `{str(j24.loc[j24['high'].idxmax(), 'time'])[5:16]}` vs US10Y High `{str(y24.loc[y24['high'].idxmax(), 'time'])[5:16]}`")
    return notes


# ==========================================
# 4. محرك مؤشرات العملات المترابطة الكامل (21 زوجاً)
#    + الخوارزمية الهجينة المدمجة (3 في 1):
#      [A1] كفاءة الاتجاه H4 ER + القرب من H4/W1 FVG
#      [A2] الزخم النسبي متعدد الأطر (M15/H1/H4) + انفجار السيولة (ATR/TTM/ADR)
#      [A3] مغناطيس السيولة الميكانيكي (ICT / ZAIN ZAKI: D1 Body Bias + Asian Sweep + M15 MSS/CISD + SMT)
# ==========================================
def _detect_smt_flags(collected: dict) -> dict[str, set[str]]:
    """يرصد تباعد SMT على آخر 24 شمعة H1 ويعيد وسوماً لكل زوج (SMT_HI / SMT_LO)."""
    flags: dict[str, set[str]] = {p: set() for p in TRADEABLE_MAJORS}
    pairs_to_check = [("EURUSD", "GBPUSD"), ("EURUSD", "AUDUSD")]
    for p1, p2 in pairs_to_check:
        df1 = collected.get(p1, {}).get("H1")
        df2 = collected.get(p2, {}).get("H1")
        if df1 is not None and df2 is not None and len(df1) >= 24 and len(df2) >= 24:
            a24, b24 = df1.tail(24), df2.tail(24)
            if str(a24.loc[a24["high"].idxmax(), "time"]) != str(b24.loc[b24["high"].idxmax(), "time"]):
                flags[p1].add("SMT_HI")
                flags[p2].add("SMT_HI")
            if str(a24.loc[a24["low"].idxmin(), "time"]) != str(b24.loc[b24["low"].idxmin(), "time"]):
                flags[p1].add("SMT_LO")
                flags[p2].add("SMT_LO")

    dxy = collected.get("USDX", {}).get("H1")
    if dxy is not None and len(dxy) >= 24:
        d24 = dxy.tail(24)
        d_hi_t = str(d24.loc[d24["high"].idxmax(), "time"])
        d_lo_t = str(d24.loc[d24["low"].idxmin(), "time"])
        for p in ("USDJPY", "USDCAD", "USDCHF"):
            dfp = collected.get(p, {}).get("H1")
            if dfp is not None and len(dfp) >= 24:
                p24 = dfp.tail(24)
                if str(p24.loc[p24["high"].idxmax(), "time"]) != d_hi_t:
                    flags[p].add("SMT_HI")
                if str(p24.loc[p24["low"].idxmin(), "time"]) != d_lo_t:
                    flags[p].add("SMT_LO")
    return flags


def compute_currency_basket(collected: dict, events: list, now_utc: datetime) -> tuple[list[str], list[str]]:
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
        row["COMPOSITE"] = 0.20 * row["M15_4H"] + 0.35 * row["H1_24H"] + 0.25 * row["H4_5D"] + 0.20 * row["D1_20D"]
        row["N_PAIRS"] = len(scores["H1_24H"][c])
        basket_avg[c] = row

    ranked = sorted(ccys, key=lambda c: basket_avg[c]["H1_24H"], reverse=True)

    table_lines = [
        "| Currency Index | Pairs | M15 (4H) | H1 (24H) | H4 (5D) | D1 (20D) | Basket Bias |",
        "|---|---|---|---|---|---|---|",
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
            f"| **{c} Index** | {r['N_PAIRS']}/6 | {r['M15_4H']:+.2f}% | {h1_v:+.2f}% | {h4_v:+.2f}% | {d1_v:+.2f}% | {bias} |"
        )

    # تحديد العملات التي عليها أخبار حمراء عالية التأثير خلال الـ 24 ساعة القادمة
    red_24h_ccys = {
        e["currency"]
        for e in events
        if e["impact"] == "High" and timedelta(0) <= (e["dt_utc"] - now_utc) <= timedelta(hours=24)
    }

    smt_flags = _detect_smt_flags(collected)

    # الخوارزمية الهجينة المدمجة (3 في 1 — حد أقصى 100 نقطة):
    # A1 (35 نقطة): كفاءة الاتجاه H4 ER + القرب من H4/W1 FVG
    # A2 (30 نقطة): تطابق سلة العملات M15/H1/H4 + انفجار السيولة (M15 ATR / TTM / ADR)
    # A3 (35 نقطة): منهجية ICT / ZAIN ZAKI (تحيز جسم D1 + سحب سيولة آسيا + M15 MSS/CISD + SMT)
    pair_opps = []
    for pair in TRADEABLE_MAJORS:
        base, quote = PAIR_CURRENCY_MAP[pair]
        frames = collected.get(pair, {})
        dec = ASSET_DECIMALS.get(pair, 5)

        diff_m15 = basket_avg[base]["M15_4H"] - basket_avg[quote]["M15_4H"]
        diff_h1 = basket_avg[base]["H1_24H"] - basket_avg[quote]["H1_24H"]
        diff_h4 = basket_avg[base]["H4_5D"] - basket_avg[quote]["H4_5D"]
        diff_comp = basket_avg[base]["COMPOSITE"] - basket_avg[quote]["COMPOSITE"]
        direction = "BUY" if (0.55 * diff_h1 + 0.45 * diff_comp) >= 0 else "SELL"

        er_h4 = compute_er_val(frames.get("H4")) or 0.0
        atr_rat = compute_atr_ratio_val(frames.get("M15")) or 1.0
        sqz_m15 = compute_ttm_squeeze(frames.get("M15"))

        ref_h1 = frames.get("H1")
        m_h1 = compute_metrics(ref_h1, pair) if (ref_h1 is not None and not ref_h1.empty) else None
        last_c = m_h1["close_val"] if m_h1 else 0.0
        atr_h1 = m_h1["atr_val"] if m_h1 else 0.0
        ext_val = abs(m_h1["ext_val"]) if m_h1 else 0.0

        fvg_dist, fvg_label = nearest_htf_fvg_dist_atr(frames, last_c, atr_h1)

        d1 = frames.get("D1")
        adr_cons = 50.0
        d1_bias = "⚪ Inside/Wick"
        if d1 is not None and len(d1) >= 12:
            mult, _ = PIP_MULTIPLIERS.get(pair, (1, "pts"))
            rngs = (d1["high"] - d1["low"]) * mult
            adr10 = float(rngs.iloc[:-1].tail(10).mean())
            adr_cons = (float(rngs.iloc[-1]) / adr10 * 100.0) if adr10 > 0 else 50.0
        if d1 is not None and len(d1) >= 3:
            prev_d, prior_d = d1.iloc[-2], d1.iloc[-3]
            if float(prev_d["close"]) > float(prior_d["high"]):
                d1_bias = "🟢 Body>PrevH"
            elif float(prev_d["close"]) < float(prior_d["low"]):
                d1_bias = "🔴 Body<PrevL"

        ict_s = compute_ict_sessions(frames.get("M15"), dec)
        sweep_str = ict_s["sweep"] if ict_s else "N/A"
        mss_m15 = detect_mss_cisd(frames.get("M15"), dec)

        # ---- [A1] كفاءة الاتجاه والهيكل المؤسسي (حتى 35 نقطة) ----
        a1 = 0.0
        if er_h4 >= 0.25:
            a1 += 20.0
        elif er_h4 >= 0.20:
            a1 += 14.0
        elif er_h4 < 0.12:
            a1 -= 18.0
        else:
            a1 += 4.0

        if fvg_dist is not None:
            if fvg_dist <= 0.5:
                a1 += 15.0
            elif fvg_dist <= 1.5:
                a1 += 10.0
            elif fvg_dist <= 3.0:
                a1 += 4.0

        # ---- [A2] الزخم النسبي متعدد الأطر وانفجار السيولة (حتى 30 نقطة) ----
        a2 = 0.0
        mtf_aligned = (
            (direction == "BUY" and diff_m15 > 0 and diff_h1 > 0 and diff_h4 > 0)
            or (direction == "SELL" and diff_m15 < 0 and diff_h1 < 0 and diff_h4 < 0)
        )
        if mtf_aligned:
            a2 += 8.0
        a2 += min(7.0, abs(diff_h1) * 10.0 + abs(diff_comp) * 4.0)

        if atr_rat >= 1.15 or "🔥 FIRED" in sqz_m15:
            a2 += 10.0
        elif atr_rat <= 0.75:
            a2 -= 15.0

        if adr_cons <= 50.0:
            a2 += 5.0
        elif adr_cons <= 70.0:
            a2 += 2.0
        else:
            a2 -= 15.0

        if ext_val >= 1.8:
            a2 -= 15.0

        # ---- [A3] مغناطيس السيولة الميكانيكي وSMT — ICT / ZAIN ZAKI (حتى 35 نقطة) ----
        a3 = 0.0
        if (direction == "BUY" and "Body>PrevH" in d1_bias) or (direction == "SELL" and "Body<PrevL" in d1_bias):
            a3 += 10.0
        elif (direction == "BUY" and "Body<PrevL" in d1_bias) or (direction == "SELL" and "Body>PrevH" in d1_bias):
            a3 -= 8.0

        if (direction == "BUY" and "Asian Low" in sweep_str) or (direction == "SELL" and "Asian High" in sweep_str):
            a3 += 12.0
        elif "Swept Both" in sweep_str:
            a3 += 4.0

        dir_word = "BULL" if direction == "BUY" else "BEAR"
        if f"{dir_word} MSS ⚡Disp" in mss_m15:
            a3 += 8.0
        elif f"{dir_word} MSS" in mss_m15 or f"{dir_word} CISD ⚡Disp" in mss_m15:
            a3 += 5.0

        p_smt = smt_flags.get(pair, set())
        smt_hit = (direction == "BUY" and "SMT_LO" in p_smt) or (direction == "SELL" and "SMT_HI" in p_smt)
        if smt_hit:
            a3 += 5.0

        # ---- عقوبة مخاطر الأخبار الحمراء خلال 24 ساعة ----
        news_pen = 0.0
        news_flags = []
        if base in red_24h_ccys and base != "USD":
            news_pen -= 12.0
            news_flags.append(f"⚠️{base} RedNews<24h")
        if quote in red_24h_ccys and quote != "USD":
            news_pen -= 12.0
            news_flags.append(f"⚠️{quote} RedNews<24h")
        if "USD" in red_24h_ccys:
            news_flags.append("⚠️USD RedNews<24h")

        total_score = a1 + a2 + a3 + news_pen

        tags = [
            f"Total `{total_score:.0f}/100` (`A1:{a1:+.0f}` `A2:{a2:+.0f}` `A3:{a3:+.0f}`)",
            f"H4 ER `{er_h4:.3f}`",
            f"FVG `{fvg_label}`",
            f"Sweep `{sweep_str}`",
            f"D1 `{d1_bias}`",
            f"ADR `{adr_cons:.0f}%`",
        ]
        if smt_hit:
            tags.append("SMT✓")
        if mtf_aligned:
            tags.append("MTF-3TF✓")
        if news_flags:
            tags.append(" ".join(news_flags))

        pair_opps.append((total_score, pair, direction, tags))

    pair_opps.sort(reverse=True)

    opp_lines = [
        "",
        "**Top Tradeable Majors Ranked by 3-in-1 Hybrid Engine (A1: H4 ER + HTF FVG | A2: MTF Strength + Breakout | A3: ICT/ZAIN ZAKI Sweep + D1 Bias + SMT):**",
    ]
    for _, pair, direction, tags in pair_opps[:4]:
        opp_lines.append(f"- **{direction} {pair}** — " + " | ".join(tags))

    return table_lines, opp_lines


# ==========================================
# 5. إضافات المجلس التقاطعي (Extra Macro, CPR/VWAP, Quarters, PA, Stage, Seasonality & ATRx Risk)
# ==========================================
def _http_get_text(url: str, timeout: int = 10) -> str | None:
    """Lightweight stdlib HTTP GET returning decoded UTF-8 text (zero external deps)."""
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return None


def _fetch_fred_yield_pair(series_id: str, lookback_days: int = 45) -> tuple[float, float] | None:
    """Fetch latest two valid observations from FRED public CSV (no API key required)."""
    since = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    text = _http_get_text(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={since}")
    if not text:
        return None
    vals = []
    for line in reversed(text.splitlines()):
        parts = line.strip().split(",")
        if len(parts) == 2 and parts[1] not in ("", "."):
            try:
                vals.append(float(parts[1]))
            except ValueError:
                continue
            if len(vals) == 2:
                return vals[0], vals[1]
    return None


def _fetch_de10y_bundesbank() -> tuple[float, float] | None:
    """Fetch official daily 10Y German Bund yield from Deutsche Bundesbank CSV."""
    text = _http_get_text(
        "https://api.statistiken.bundesbank.de/rest/data/BBSSY/D.REN.EUR.A630.000000WT1010.A?format=csv&lastNObservations=10"
    )
    if not text:
        return None
    vals = []
    for line in reversed(text.splitlines()):
        parts = line.strip().split(";")
        if len(parts) >= 2 and len(parts[0]) == 10 and parts[0][4] == "-":
            raw = parts[1].replace(",", ".").strip()
            try:
                vals.append(float(raw))
            except ValueError:
                continue
            if len(vals) == 2:
                return vals[0], vals[1]
    return None


def _fetch_jp10y_mof() -> tuple[float, float] | None:
    """Fetch official daily 10Y Japanese JGB yield from Japan Ministry of Finance CSV."""
    text = _http_get_text("https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/jgbcme.csv")
    if not text:
        return None
    vals = []
    idx_10y = 10
    lines = text.splitlines()
    for line in lines[:5]:
        cols = [c.strip() for c in line.split(",")]
        if "10Y" in cols:
            idx_10y = cols.index("10Y")
            break
    for line in reversed(lines):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) > idx_10y and "/" in parts[0]:
            try:
                vals.append(float(parts[idx_10y]))
            except ValueError:
                continue
            if len(vals) == 2:
                return vals[0], vals[1]
    return None


def fetch_extra_macro() -> dict:
    out, raw_vals = {}, {}
    for name, ticker in EXTRA_MACRO_TICKERS.items():
        try:
            hist = yf.Ticker(ticker).history(period="10d", interval="1d", timeout=10)
            if hist is not None and len(hist) >= 2:
                c1 = float(hist["Close"].iloc[-1])
                c0 = float(hist["Close"].iloc[-2])
                pct = ((c1 - c0) / c0) * 100.0 if c0 else 0.0
                raw_vals[name] = c1
                if name in {"US10Y", "US02Y", "US30Y"}:
                    out[name] = f"{c1:.3f}% ({c1 - c0:+.3f})"
                else:
                    out[name] = f"{c1:.2f} ({pct:+.2f}%)"
            else:
                out[name] = "N/A"
        except Exception:
            out[name] = "N/A"

    # Reliable FRED fallback if Yahoo Finance returns N/A for US02Y or US10Y (e.g. weekends)
    for y_name, fred_id in (("US02Y", "DGS2"), ("US10Y", "DGS10")):
        if y_name not in raw_vals:
            pair = _fetch_fred_yield_pair(fred_id)
            if pair:
                c1, c0 = pair
                raw_vals[y_name] = c1
                out[y_name] = f"{c1:.3f}% ({c1 - c0:+.3f}) [FRED]"

    # International 10Y Sovereign Yields (Hermes Yield Spread Engine)
    de_pair = _fetch_de10y_bundesbank() or _fetch_fred_yield_pair("IRLTLT01DEM156N", lookback_days=240)
    if de_pair:
        c1, c0 = de_pair
        raw_vals["DE10Y"] = c1
        out["DE10Y"] = f"{c1:.3f}% ({c1 - c0:+.3f})"
    else:
        out["DE10Y"] = "N/A"

    jp_pair = _fetch_jp10y_mof() or _fetch_fred_yield_pair("IRLTLT01JPM156N", lookback_days=240)
    if jp_pair:
        c1, c0 = jp_pair
        raw_vals["JP10Y"] = c1
        out["JP10Y"] = f"{c1:.3f}% ({c1 - c0:+.3f})"
    else:
        out["JP10Y"] = "N/A"

    if "US10Y" in raw_vals and "US02Y" in raw_vals:
        out["2s10s_Spread"] = f"{raw_vals['US10Y'] - raw_vals['US02Y']:+.3f}%"
    if "US10Y" in raw_vals and "DE10Y" in raw_vals:
        out["US10Y-DE10Y"] = f"{raw_vals['US10Y'] - raw_vals['DE10Y']:+.3f}%"
    if "US10Y" in raw_vals and "JP10Y" in raw_vals:
        out["US10Y-JP10Y"] = f"{raw_vals['US10Y'] - raw_vals['JP10Y']:+.3f}%"

    return out


def calc_cpr_vwap(d1: pd.DataFrame, h1: pd.DataFrame, dec: int) -> tuple[str, str]:
    cpr_str, vwap_str = "N/A", "N/A"
    if d1 is not None and len(d1) >= 2:
        prev = d1.iloc[-2]
        h, l, c = float(prev["high"]), float(prev["low"]), float(prev["close"])
        p = (h + l + c) / 3.0
        bc = (h + l) / 2.0
        tc = (p - bc) + p
        lo, hi = min(bc, tc), max(bc, tc)
        price = float(d1["close"].iloc[-1])
        pos = "Above" if price > hi else ("Below" if price < lo else "Inside")
        cpr_str = f"{pos} [{lo:.{dec}f}–{hi:.{dec}f}]"

    if h1 is not None and len(h1) >= 2:
        sub = h1.tail(48).copy()
        dt = pd.to_datetime(sub["time"])
        today_df = sub[dt.dt.date == dt.dt.date.iloc[-1]]
        if today_df.empty:
            today_df = sub.tail(24)
        tp = (today_df["high"] + today_df["low"] + today_df["close"]) / 3.0
        vol = today_df["tick_volume"] if "tick_volume" in today_df.columns else pd.Series(0, index=today_df.index)
        price = float(today_df["close"].iloc[-1])
        if float(vol.sum()) > 0:
            val = float((tp * vol).sum() / vol.sum())
            lbl = "VWAP"
        else:
            val = float(tp.mean())
            lbl = "TWAP"
        pos = "Above" if price >= val else "Below"
        vwap_str = f"{pos} {lbl} ({val:.{dec}f})"
    return cpr_str, vwap_str


def calc_quarters(asset: str, price: float) -> str:
    if asset == "GOLD" or price > 1000:
        step, hes, d = 25.0, 5.0, 2
    elif "JPY" in asset or asset == "SILVER" or price > 10:
        step, hes, d = 0.25, 0.05, 3 if "JPY" in asset else 2
    else:
        step, hes, d = 0.0025, 0.0005, 4
    q = round(price / step) * step
    diff = price - q
    zone = "Hesitation" if abs(diff) <= hes else ("Overshoot" if diff > 0 else "Undershoot")
    return f"Q={q:.{d}f} ({zone} {diff:+.{d}f})"


def detect_pa(df: pd.DataFrame) -> str:
    if df is None or len(df) < 3:
        return "Normal"
    c2, c1 = df.iloc[-3], df.iloc[-2]  # آخر شمعتين مغلقتين
    o1, h1, l1, cl1 = float(c1["open"]), float(c1["high"]), float(c1["low"]), float(c1["close"])
    o2, h2, l2, cl2 = float(c2["open"]), float(c2["high"]), float(c2["low"]), float(c2["close"])
    rng = max(h1 - l1, 1e-9)
    body = abs(cl1 - o1)
    up_w, dn_w = h1 - max(o1, cl1), min(o1, cl1) - l1

    tags = []
    if h1 <= h2 and l1 >= l2:
        tags.append("InsideBar")
    if body / rng <= 0.15:
        tags.append("Doji")
    if dn_w >= 2 * body and (dn_w / rng) >= 0.55:
        tags.append("BullPin")
    elif up_w >= 2 * body and (up_w / rng) >= 0.55:
        tags.append("BearPin")
    if cl1 > o1 and cl2 < o2 and cl1 >= o2 and o1 <= cl2:
        tags.append("BullEngulf")
    elif cl1 < o1 and cl2 > o2 and cl1 <= o2 and o1 >= cl2:
        tags.append("BearEngulf")
    return "+".join(tags) if tags else "Normal"


def detect_stage(d1: pd.DataFrame) -> str:
    if d1 is None or len(d1) < 40:
        return "N/A"
    sma30 = d1["close"].astype(float).rolling(30).mean()
    price = float(d1["close"].iloc[-1])
    ma_now, ma_prev = float(sma30.iloc[-1]), float(sma30.iloc[-6])
    slope = ((ma_now - ma_prev) / ma_prev * 100.0) if ma_prev else 0.0
    if price > ma_now and slope > 0.15:
        return "Stage 2 (Up)"
    if price < ma_now and slope < -0.15:
        return "Stage 4 (Down)"
    return "Stage 1 (Base)" if slope >= 0 else "Stage 3 (Top)"


def calc_seasonality(mn1: pd.DataFrame, now_utc: datetime) -> str:
    if mn1 is None or len(mn1) < 12:
        return "N/A"
    dt = pd.to_datetime(mn1["time"])
    mdf = mn1[dt.dt.month == now_utc.month]
    if len(mdf) > 1:
        mdf = mdf.iloc[:-1].tail(10)  # آخر 10 سنوات مكتملة لنفس الشهر
    if mdf.empty:
        return "N/A"
    bull_pct = (mdf["close"] > mdf["open"]).mean() * 100.0
    bias = "Bullish" if bull_pct >= 60 else ("Bearish" if bull_pct <= 40 else "Neutral")
    return f"{bias} ({bull_pct:.1f}%)"


def build_council_section(collected: dict, assets: tuple, decimals_map: dict, now_utc: datetime, extra_macro: dict) -> list[str]:
    if (now_utc.month == 12 and now_utc.day >= 21) or (now_utc.month == 1 and now_utc.day <= 2):
        liq_regime = "⚠️ THIN HOLIDAY LIQUIDITY (Dec 21–Jan 2: Avoid M15 / Cut Risk 50%)"
    elif now_utc.month == 12 and now_utc.day >= 18:
        liq_regime = "🟡 PRE-HOLIDAY TAPERING (Watch Spreads & Slippage)"
    else:
        liq_regime = "🟢 NORMAL"

    lines = [
        "",
        "## 12. Council Extended Metrics (Extra Macro, CPR/VWAP, Quarters, PA, Stage, Seasonality & ATRx Risk)",
        f"- **Liquidity Regime:** `{liq_regime}`",
        "- **Extra Macro:** " + " | ".join(f"{k}: `{v}`" for k, v in extra_macro.items()),
        "| Asset | Seasonality | ATRx (Risk Cap) | Daily CPR | VWAP/TWAP | Quarters Theory | PA (D1 / H4) | Weinstein Stage |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for a in assets:
        tfs = collected.get(a, {})
        d1, h4, h1, mn1 = tfs.get("D1"), tfs.get("H4"), tfs.get("H1"), tfs.get("MN1")
        if d1 is None or d1.empty:
            continue
        dec = decimals_map.get(a, 4)
        price = float(d1["close"].iloc[-1])

        cpr_s, vwap_s = calc_cpr_vwap(d1, h1, dec)
        q_s = calc_quarters(a, price)
        pa_s = f"{detect_pa(d1)} / {detect_pa(h4)}"
        stg_s = detect_stage(d1)
        seas_s = calc_seasonality(mn1, now_utc)

        tr = pd.concat([
            d1["high"] - d1["low"],
            (d1["high"] - d1["close"].shift(1)).abs(),
            (d1["low"] - d1["close"].shift(1)).abs(),
        ], axis=1).max(axis=1)
        atr14 = tr.rolling(14).mean()
        atrx = float(tr.iloc[-1] / atr14.iloc[-1]) if (len(atr14) >= 15 and float(atr14.iloc[-1]) > 0) else 1.0
        cap = "⚠️50%" if atrx >= 1.25 else "🟢100%"

        lines.append(
            f"| **{a}** | {seas_s} | {atrx:.2f} ({cap}) | {cpr_s} | {vwap_s} | {q_s} | {pa_s} | {stg_s} |"
        )
    return lines


# ==========================================
# 6. المرحلة الثانية (استشاري للأهداف والتأمين — Zero Entry VETO):
#    Fresh S&D Zones + ZigZag/Harmonic PRZ + RSI BAMM + CBDR-SD + Equity PCR
# ==========================================
def compute_cbdr_sd(df_m15: pd.DataFrame, asset: str, dec: int) -> str:
    """
    يحسب نطاق CBDR (14:00–20:00 بتوقيت نيويورك) وإسقاطات الانحراف المعياري SD1/SD2/SD3.
    استشاري فقط (Zero Entry VETO): يُستخدم لضبط أهداف TP1/TP2 ورصد مناطق إعادة الدخول والارتداد.
    """
    if df_m15 is None or len(df_m15) < 30:
        return "N/A"
    sub = df_m15.tail(350).copy()
    dt_utc = pd.to_datetime(sub["time"]).dt.tz_localize("UTC")
    dt_ny = dt_utc.dt.tz_convert(NY_TZ)
    sub["ny_date"] = dt_ny.dt.date
    sub["ny_hour"] = dt_ny.dt.hour

    last_ny_dt = dt_ny.iloc[-1]
    last_price = float(sub["close"].iloc[-1])

    # اختيار آخر جلسة CBDR مكتملة (14:00–20:00 NY) قبل التوقيت الحالي
    cbdr_all = sub[(sub["ny_hour"] >= 14) & (sub["ny_hour"] < 20)]
    if cbdr_all.empty:
        return "N/A"

    uniq_dates = sorted(cbdr_all["ny_date"].unique())
    target_date = uniq_dates[-1]
    if target_date == last_ny_dt.date() and last_ny_dt.hour < 20 and len(uniq_dates) >= 2:
        target_date = uniq_dates[-2]

    sess = cbdr_all[cbdr_all["ny_date"] == target_date]
    if len(sess) < 4:
        return "N/A"

    # المعتمد في ICT: نطاق الأجسام (Bodies) مع الرجوع للذيول إن كان نطاق الأجسام صفراً
    body_hi = float(np.maximum(sess["open"], sess["close"]).max())
    body_lo = float(np.minimum(sess["open"], sess["close"]).min())
    rng = body_hi - body_lo
    if rng <= 0:
        body_hi = float(sess["high"].max())
        body_lo = float(sess["low"].min())
        rng = body_hi - body_lo
    if rng <= 0:
        return "N/A"

    mult, unit = PIP_MULTIPLIERS.get(asset, (10000, "pips"))
    rng_pips = rng * mult

    # تصنيف جودة النطاق لأزواج الفوركس الرئيسية
    if asset in TRADEABLE_MAJORS:
        if 20.0 <= rng_pips <= 40.0:
            q_tag = "Ideal"
        elif rng_pips < 20.0:
            q_tag = "Tight"
        else:
            q_tag = "Wide"
        size_s = f"{rng_pips:.0f}p({q_tag})"
    else:
        size_s = f"{rng_pips:.0f}{unit}"

    if last_price > body_hi:
        sd_val = (last_price - body_hi) / rng
        sd_s = f"+{sd_val:.1f}SD"
        sd2_lvl = body_hi + 2.0 * rng
        sd3_lvl = body_hi + 3.0 * rng
        lvl_s = f"SD2={fmt_num(sd2_lvl, dec)}/SD3={fmt_num(sd3_lvl, dec)}"
    elif last_price < body_lo:
        sd_val = -(body_lo - last_price) / rng
        sd_s = f"{sd_val:.1f}SD"
        sd2_lvl = body_lo - 2.0 * rng
        sd3_lvl = body_lo - 3.0 * rng
        lvl_s = f"SD2={fmt_num(sd2_lvl, dec)}/SD3={fmt_num(sd3_lvl, dec)}"
    else:
        sd_val = 0.0
        sd_s = "Inside"
        lvl_s = f"+SD2={fmt_num(body_hi + 2.0 * rng, dec)}/-SD2={fmt_num(body_lo - 2.0 * rng, dec)}"

    abs_sd = abs(sd_val)
    if abs_sd >= 3.0:
        zone_tag = "🔴Ext>=3SD"
    elif abs_sd >= 2.0:
        zone_tag = "🎯TP/Rev"
    elif abs_sd >= 0.8:
        zone_tag = "🔄SD1-React"
    elif abs_sd == 0.0:
        zone_tag = "⚪Inside"
    else:
        zone_tag = "🟢Room"

    return f"{size_s} | {sd_s} {zone_tag} | {lvl_s}"


def fetch_pcr() -> str:
    """يجلب نسبة Put/Call لأقرب سلسلة خيارات SPY كمؤشر خوف/طمع مكمل لـ VIX."""
    try:
        tk = yf.Ticker("SPY")
        exps = tk.options
        if not exps:
            return "N/A"
        chain = tk.option_chain(exps[0])
        put_vol = float(chain.puts["volume"].fillna(0).sum()) if chain.puts is not None and not chain.puts.empty else 0.0
        call_vol = float(chain.calls["volume"].fillna(0).sum()) if chain.calls is not None and not chain.calls.empty else 0.0
        if call_vol <= 0:
            return "N/A"
        pcr = put_vol / call_vol
        mood = "Fear/Hedge" if pcr >= 1.15 else ("Greed/LowHedge" if pcr <= 0.75 else "Neutral")
        return f"{pcr:.2f} ({mood}, exp {exps[0]})"
    except Exception:
        return "N/A"


def _find_fresh_sd_zones(df: pd.DataFrame, price: float, dec: int, tf_label: str) -> tuple[str, str]:
    """يكتشف أقرب منطقة طلب بكر (أسفل السعر) وأقرب منطقة عرض بكر (أعلى السعر) لم تُلمس بعد."""
    if df is None or len(df) < 30 or price <= 0:
        return "None", "None"
    sub = df.tail(180).reset_index(drop=True)
    tr = pd.concat([
        sub["high"] - sub["low"],
        (sub["high"] - sub["close"].shift(1)).abs(),
        (sub["low"] - sub["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr_s = tr.rolling(14).mean()

    fresh_demands = []
    fresh_supplies = []

    n = len(sub)
    for i in range(15, n - 2):
        atr = float(atr_s.iloc[i])
        if pd.isna(atr) or atr <= 0:
            continue
        base_o, base_h, base_l, base_c = float(sub.loc[i, "open"]), float(sub.loc[i, "high"]), float(sub.loc[i, "low"]), float(sub.loc[i, "close"])
        leg_o, leg_h, leg_l, leg_c = float(sub.loc[i + 1, "open"]), float(sub.loc[i + 1, "high"]), float(sub.loc[i + 1, "low"]), float(sub.loc[i + 1, "close"])

        base_body = abs(base_c - base_o)
        leg_body = abs(leg_c - leg_o)
        leg_rng = leg_h - leg_l
        if leg_rng <= 0:
            continue

        # شمعة قاعدة هادئة يتبعها انطلاق مؤسسي قوي
        if base_body <= 0.65 * atr and leg_body >= 1.15 * atr and (leg_body / leg_rng) >= 0.55:
            future = sub.iloc[i + 2:]
            if future.empty:
                continue
            if leg_c > leg_o:  # Demand Zone
                z_lo, z_hi = base_l, max(base_o, base_c)
                if z_hi <= z_lo:
                    z_hi = base_h
                # بكر = لم يلمسها السعر لاحقاً
                if float(future["low"].min()) > z_hi and price >= z_lo:
                    fresh_demands.append((z_lo, z_hi))
            elif leg_c < leg_o:  # Supply Zone
                z_lo, z_hi = min(base_o, base_c), base_h
                if z_lo >= z_hi:
                    z_lo = base_l
                if float(future["high"].max()) < z_lo and price <= z_hi:
                    fresh_supplies.append((z_lo, z_hi))

    dem_str = "None"
    if fresh_demands:
        below = [z for z in fresh_demands if z[1] <= price]
        z_lo, z_hi = max(below, key=lambda x: x[1]) if below else max(fresh_demands, key=lambda x: x[1])
        atr_now = float(atr_s.iloc[-1]) if not pd.isna(atr_s.iloc[-1]) and float(atr_s.iloc[-1]) > 0 else 1e-6
        dist_atr = max(0.0, (price - z_hi) / atr_now)
        near_tag = " ⚠️Inside/Near" if dist_atr <= 0.35 else ""
        dem_str = f"{tf_label}[{fmt_num(z_lo, dec)}–{fmt_num(z_hi, dec)}] ({dist_atr:.1f}ATR){near_tag}"

    sup_str = "None"
    if fresh_supplies:
        above = [z for z in fresh_supplies if z[0] >= price]
        z_lo, z_hi = min(above, key=lambda x: x[0]) if above else min(fresh_supplies, key=lambda x: x[0])
        atr_now = float(atr_s.iloc[-1]) if not pd.isna(atr_s.iloc[-1]) and float(atr_s.iloc[-1]) > 0 else 1e-6
        dist_atr = max(0.0, (z_lo - price) / atr_now)
        near_tag = " ⚠️Inside/Near" if dist_atr <= 0.35 else ""
        sup_str = f"{tf_label}[{fmt_num(z_lo, dec)}–{fmt_num(z_hi, dec)}] ({dist_atr:.1f}ATR){near_tag}"

    return dem_str, sup_str


def _zigzag_harmonic_bamm(df: pd.DataFrame, dec: int) -> tuple[str, str]:
    """يحسب محاور ZigZag التكيفية + نسبة الموجة/PRZ الهارمونيك + تباعد RSI BAMM."""
    if df is None or len(df) < 40:
        return "N/A", "Normal"
    sub = df.tail(140).reset_index(drop=True)
    close = sub["close"].astype(float)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)

    tr = pd.concat([
        sub["high"] - sub["low"],
        (sub["high"] - close.shift(1)).abs(),
        (sub["low"] - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr_now = float(tr.rolling(14).mean().iloc[-1])
    if pd.isna(atr_now) or atr_now <= 0:
        return "N/A", "Normal"
    thresh = 1.6 * atr_now

    # استخراج قمم وقيعان ZigZag
    pivots = []  # (idx, price, kind 'H'/'L')
    last_kind = None
    ext_idx, ext_px = 0, float(close.iloc[0])

    for i in range(1, len(sub)):
        hi = float(sub.loc[i, "high"])
        lo = float(sub.loc[i, "low"])
        if last_kind is None:
            if hi - ext_px >= thresh:
                pivots.append((ext_idx, float(sub.loc[ext_idx, "low"]), "L"))
                last_kind, ext_idx, ext_px = "H", i, hi
            elif ext_px - lo >= thresh:
                pivots.append((ext_idx, float(sub.loc[ext_idx, "high"]), "H"))
                last_kind, ext_idx, ext_px = "L", i, lo
        elif last_kind == "H":
            if hi > ext_px:
                ext_idx, ext_px = i, hi
            elif ext_px - lo >= thresh:
                pivots.append((ext_idx, ext_px, "H"))
                last_kind, ext_idx, ext_px = "L", i, lo
        elif last_kind == "L":
            if lo < ext_px:
                ext_idx, ext_px = i, lo
            elif hi - ext_px >= thresh:
                pivots.append((ext_idx, ext_px, "L"))
                last_kind, ext_idx, ext_px = "H", i, hi

    if last_kind is not None:
        pivots.append((ext_idx, ext_px, last_kind))

    if len(pivots) < 4:
        return "Forming (<4 pivots)", "Normal"

    # آخر 4 محاور X, A, B, C + السعر الحالي D_curr
    x_i, x_p, x_k = pivots[-4]
    a_i, a_p, a_k = pivots[-3]
    b_i, b_p, b_k = pivots[-2]
    c_i, c_p, c_k = pivots[-1]
    d_curr = float(close.iloc[-1])

    xa = abs(a_p - x_p)
    ab = abs(b_p - a_p)
    bc = abs(c_p - b_p)
    cd = abs(d_curr - c_p)

    wave_dir = "Up" if d_curr >= c_p else "Down"
    b_xa = (ab / xa) if xa > 0 else 0.0
    d_xa = (abs(d_curr - a_p) / xa) if xa > 0 else 0.0
    d_bc = (cd / bc) if bc > 0 else 0.0

    pattern = f"Leg {wave_dir}"
    if 0.57 <= b_xa <= 0.67 and 0.74 <= d_xa <= 0.83:
        pattern = f"Gartley PRZ ({wave_dir})"
    elif 0.35 <= b_xa <= 0.54 and 0.84 <= d_xa <= 0.93:
        pattern = f"Bat PRZ ({wave_dir})"
    elif 0.74 <= b_xa <= 0.84 and 1.22 <= d_xa <= 1.66:
        pattern = f"Butterfly PRZ ({wave_dir})"
    elif 0.35 <= b_xa <= 0.65 and 1.55 <= d_xa <= 1.68:
        pattern = f"Crab PRZ ({wave_dir})"
    elif 1.23 <= d_bc <= 1.65:
        pattern = f"Ext {d_bc:.2f} PRZ ({wave_dir})"
    elif 0.59 <= d_bc <= 0.81:
        pattern = f"Retr {d_bc:.3f} ({wave_dir})"

    # كشف تباعد RSI BAMM على آخر قمتين أو قاعين
    bamm = "Normal"
    highs = [p for p in pivots if p[2] == "H"]
    lows = [p for p in pivots if p[2] == "L"]
    if len(highs) >= 2:
        h1_i, h1_p, _ = highs[-2]
        h2_i, h2_p, _ = highs[-1]
        if h2_p > h1_p and float(rsi.iloc[h2_i]) < float(rsi.iloc[h1_i]) - 2.0:
            bamm = "🐻 Bear RSI Div (TP/Trail Warn)"
    if len(lows) >= 2:
        l1_i, l1_p, _ = lows[-2]
        l2_i, l2_p, _ = lows[-1]
        if l2_p < l1_p and float(rsi.iloc[l2_i]) > float(rsi.iloc[l1_i]) + 2.0:
            bamm = "🟢 Bull RSI Div (TP/Trail Warn)" if bamm == "Normal" else "⚠️2-Way RSI Div"

    return f"{pattern} (C={fmt_num(c_p, dec)})", bamm


def build_phase2_section(collected: dict, assets: tuple, decimals_map: dict, pcr_str: str) -> list[str]:
    lines = [
        "",
        "## 13. Phase 2 Advisory (Fresh S&D Zones, Harmonic/Elliott PRZ, RSI BAMM, CBDR-SD & Equity PCR — Zero Entry VETO)",
        f"- **SPY Put/Call Ratio (PCR):** `{pcr_str}` *(Advisory Context Only — Does NOT block entries)*",
        "| Asset | Nearest Fresh Demand | Nearest Fresh Supply | H4 ZigZag / Harmonic PRZ | H4 RSI BAMM (TP/Trail) | CBDR-SD (Advisory TP/Rev) |",
        "|---|---|---|---|---|---|",
    ]
    for a in assets:
        tfs = collected.get(a, {})
        h4, h1, m15 = tfs.get("H4"), tfs.get("H1"), tfs.get("M15")
        ref = h4 if (h4 is not None and not h4.empty) else h1
        if ref is None or ref.empty:
            continue
        dec = decimals_map.get(a, 4)
        price = float(ref["close"].iloc[-1])

        dem_h4, sup_h4 = _find_fresh_sd_zones(h4, price, dec, "H4")
        dem_h1, sup_h1 = _find_fresh_sd_zones(h1, price, dec, "H1")
        dem_final = dem_h4 if dem_h4 != "None" else dem_h1
        sup_final = sup_h4 if sup_h4 != "None" else sup_h1

        zz_str, bamm_str = _zigzag_harmonic_bamm(h4, dec)
        cbdr_str = compute_cbdr_sd(m15, a, dec)
        lines.append(f"| **{a}** | {dem_final} | {sup_final} | {zz_str} | {bamm_str} | {cbdr_str} |")
    return lines



# ==========================================
# 14. الفوليوم بروفايل، VWAP (±1σ/±2σ)، بروكسي الفوت برنت والهيت ماب، والمؤشرات الكلاسيكية (EMA/BB/MACD)
# ==========================================
def _attach_effective_volume(df_m5: pd.DataFrame, cme_m5: pd.DataFrame | None) -> tuple[pd.DataFrame, str]:
    """يرفق حجم CME الحقيقي على شموع M5 للسبوت (أو حجم GC=F/SI=F المباشر) مع بديل TPO/Range Proxy تلقائي."""
    work = df_m5.copy()
    work["_ts"] = pd.to_datetime(work["time"], errors="coerce")
    work = work.dropna(subset=["_ts"]).copy()
    if work.empty:
        work["_vol"] = 0.0
        return work, "N/A"

    # 1) إذا كانت الشموع نفسها تحتوي على حجم حقيقي (مثل GOLD=GC=F و SILVER=SI=F)
    if "volume" in work.columns:
        v_self = pd.to_numeric(work["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        nz_ratio = float(np.mean(v_self > 0)) if len(v_self) else 0.0
        if nz_ratio >= 0.25 and int(np.sum(v_self > 0)) >= 10:
            work["_vol"] = np.where(v_self > 0, v_self, np.nan)
            med = float(np.nanmedian(work["_vol"])) if np.any(v_self > 0) else 1.0
            work["_vol"] = work["_vol"].fillna(max(med * 0.1, 1.0))
            return work, "Real Vol"

    # 2) مطابقة حجم عقود CME FX Futures حسب التوقيت (مع الحفاظ الكامل على أسعار السبوت)
    if cme_m5 is not None and not cme_m5.empty and "volume" in cme_m5.columns:
        cm = cme_m5.copy()
        cm["_ts"] = pd.to_datetime(cm["time"], errors="coerce")
        cm["_cme_vol"] = pd.to_numeric(cm["volume"], errors="coerce").fillna(0.0)
        cm = cm.dropna(subset=["_ts"]).groupby("_ts", as_index=False)["_cme_vol"].sum()
        merged = work.merge(cm, on="_ts", how="left")
        v_cme = merged["_cme_vol"].fillna(0.0).to_numpy(dtype=np.float64)
        nz_ratio = float(np.mean(v_cme > 0)) if len(v_cme) else 0.0
        if nz_ratio >= 0.20 and int(np.sum(v_cme > 0)) >= 10:
            med = float(np.median(v_cme[v_cme > 0]))
            merged["_vol"] = np.where(v_cme > 0, v_cme, max(med * 0.1, 1.0))
            return merged.drop(columns=["_cme_vol"]), "CME Vol"

    # 3) بديل TPO / Range-Weighted Activity Proxy عند غياب حجم العقود (عطلات أو انقطاع)
    hi = work["high"].to_numpy(dtype=np.float64)
    lo = work["low"].to_numpy(dtype=np.float64)
    op = work["open"].to_numpy(dtype=np.float64)
    cl = work["close"].to_numpy(dtype=np.float64)
    rng = np.maximum(hi - lo, 1e-9)
    body = np.abs(cl - op)
    med_rng = float(np.median(rng)) if len(rng) else 1e-5
    scale = max(med_rng, 1e-6)
    proxy_v = (rng / scale) * (1.0 + 0.5 * (body / rng)) * 100.0
    work["_vol"] = np.maximum(proxy_v, 1.0)
    return work, "TPO/Range Proxy"


def compute_volume_profile(work: pd.DataFrame, dec: int, n_bins: int = 36) -> dict:
    """يحسب Volume Profile (POC, VAH, VAL, HVN, LVN) على آخر 288 شمعة M5 (~24 ساعة)."""
    seg = work.tail(288)
    if seg is None or len(seg) < 15:
        return {}
    hi_all = float(seg["high"].max())
    lo_all = float(seg["low"].min())
    if hi_all <= lo_all:
        return {}

    edges = np.linspace(lo_all, hi_all, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    profile = np.zeros(n_bins, dtype=np.float64)

    highs = seg["high"].to_numpy(dtype=np.float64)
    lows = seg["low"].to_numpy(dtype=np.float64)
    vols = seg["_vol"].to_numpy(dtype=np.float64)

    for h, l, v in zip(highs, lows, vols):
        if v <= 0:
            continue
        i0 = int(np.searchsorted(edges, l, side="right") - 1)
        i1 = int(np.searchsorted(edges, h, side="left"))
        i0 = max(0, min(n_bins - 1, i0))
        i1 = max(i0, min(n_bins - 1, i1))
        span = i1 - i0 + 1
        profile[i0:i1 + 1] += v / span

    tot = float(profile.sum())
    if tot <= 0:
        return {}

    poc_idx = int(np.argmax(profile))
    poc = float(centers[poc_idx])

    # توسيع منطقة القيمة 70% (Value Area) حول POC
    va_vol = float(profile[poc_idx])
    lo_idx, hi_idx = poc_idx, poc_idx
    target = 0.70 * tot
    while va_vol < target and (lo_idx > 0 or hi_idx < n_bins - 1):
        up_v = float(profile[hi_idx + 1]) if hi_idx < n_bins - 1 else -1.0
        dn_v = float(profile[lo_idx - 1]) if lo_idx > 0 else -1.0
        if up_v >= dn_v and hi_idx < n_bins - 1:
            hi_idx += 1
            va_vol += float(profile[hi_idx])
        elif lo_idx > 0:
            lo_idx -= 1
            va_vol += float(profile[lo_idx])
        else:
            break

    val = float(edges[lo_idx])
    vah = float(edges[hi_idx + 1])
    last_c = float(seg["close"].iloc[-1])
    if last_c > vah:
        va_pos = "Above VAH"
    elif last_c < val:
        va_pos = "Below VAL"
    else:
        va_pos = "Inside VA"

    # HVN (جدران السيولة) و LVN (فجوات السيولة)
    above_idxs = [i for i in range(n_bins) if centers[i] > last_c and abs(i - poc_idx) >= 2]
    below_idxs = [i for i in range(n_bins) if centers[i] < last_c and abs(i - poc_idx) >= 2]
    hvn_up = float(centers[max(above_idxs, key=lambda i: profile[i])]) if above_idxs else vah
    hvn_dn = float(centers[max(below_idxs, key=lambda i: profile[i])]) if below_idxs else val

    # LVN: أقل عقدة داخل النطاق الفعّال [2..n_bins-3]
    inner = [i for i in range(2, n_bins - 2) if profile[i] > 0]
    lvn = float(centers[min(inner, key=lambda i: profile[i])]) if inner else poc

    return {
        "poc": fmt_num(poc, dec),
        "vah": fmt_num(vah, dec),
        "val": fmt_num(val, dec),
        "va_pos": va_pos,
        "hvn_up": fmt_num(hvn_up, dec),
        "hvn_dn": fmt_num(hvn_dn, dec),
        "lvn": fmt_num(lvn, dec),
    }


def compute_vwap_bands(work: pd.DataFrame, dec: int) -> dict:
    """يحسب Daily VWAP مع نطاقات الانحراف المعياري ±1σ و ±2σ على شموع M5 لليوم الحالي."""
    if work is None or len(work) < 12:
        return {}
    last_day = work["_ts"].iloc[-1].date()
    day_df = work[work["_ts"].dt.date == last_day]
    if len(day_df) < 12:
        day_df = work.tail(72)

    tp = (day_df["high"].to_numpy(dtype=np.float64) +
          day_df["low"].to_numpy(dtype=np.float64) +
          day_df["close"].to_numpy(dtype=np.float64)) / 3.0
    vol = day_df["_vol"].to_numpy(dtype=np.float64)
    vsum = float(vol.sum())
    if vsum <= 0:
        return {}

    vwap = float(np.sum(tp * vol) / vsum)
    var = float(np.sum(vol * (tp - vwap) ** 2) / vsum)
    sd = float(np.sqrt(max(var, 0.0)))
    last_c = float(day_df["close"].iloc[-1])

    p1, m1 = vwap + sd, vwap - sd
    p2, m2 = vwap + 2.0 * sd, vwap - 2.0 * sd

    if sd <= 1e-12:
        pos = "At VWAP"
    elif last_c >= p2:
        pos = "Above +2σ"
    elif last_c >= p1:
        pos = "+1σ..+2σ"
    elif last_c >= vwap:
        pos = "VWAP..+1σ"
    elif last_c >= m1:
        pos = "-1σ..VWAP"
    elif last_c >= m2:
        pos = "-2σ..-1σ"
    else:
        pos = "Below -2σ"

    return {
        "vwap": fmt_num(vwap, dec),
        "p1": fmt_num(p1, dec),
        "m1": fmt_num(m1, dec),
        "p2": fmt_num(p2, dec),
        "m2": fmt_num(m2, dec),
        "pos": pos,
    }


def compute_footprint_proxy(work: pd.DataFrame, vol_src: str) -> dict:
    """يحسب بروكسي الفوت برنت (Session Delta, 4H Delta, Imbalance, Absorption) من M5."""
    if work is None or len(work) < 20:
        return {}
    last_day = work["_ts"].iloc[-1].date()
    day_df = work[work["_ts"].dt.date == last_day]
    if len(day_df) < 12:
        day_df = work.tail(48)

    def _calc_deltas(seg: pd.DataFrame) -> tuple[float, float, float, np.ndarray, np.ndarray]:
        hi = seg["high"].to_numpy(dtype=np.float64)
        lo = seg["low"].to_numpy(dtype=np.float64)
        cl = seg["close"].to_numpy(dtype=np.float64)
        vol = seg["_vol"].to_numpy(dtype=np.float64)
        rng = hi - lo
        bf = np.where(rng > 1e-12, (cl - lo) / np.where(rng > 1e-12, rng, 1.0), 0.5)
        bf = np.clip(bf, 0.0, 1.0)
        b_vol = vol * bf
        s_vol = vol * (1.0 - bf)
        delta = b_vol - s_vol
        tot = float(vol.sum())
        buy_pct = (float(b_vol.sum()) / tot * 100.0) if tot > 0 else 50.0
        return float(delta.sum()), buy_pct, tot, bf, delta

    day_delta, day_buy_pct, day_tot, _, _ = _calc_deltas(day_df)
    seg4h = work.tail(48)
    d4_delta, d4_buy_pct, _, bf4, delta4 = _calc_deltas(seg4h)

    # كشف اختلال التوازن (Imbalance) والامتصاص (Absorption) في آخر 6 شموع M5
    rec = seg4h.tail(6)
    rec_vol = rec["_vol"].to_numpy(dtype=np.float64)
    avg_vol = float(seg4h["_vol"].tail(20).mean()) if len(seg4h) >= 20 else float(seg4h["_vol"].mean())
    rec_bf = bf4[-len(rec):]
    hi_r = rec["high"].to_numpy(dtype=np.float64)
    lo_r = rec["low"].to_numpy(dtype=np.float64)
    op_r = rec["open"].to_numpy(dtype=np.float64)
    cl_r = rec["close"].to_numpy(dtype=np.float64)
    rng_r = np.maximum(hi_r - lo_r, 1e-12)
    body_ratio = np.abs(cl_r - op_r) / rng_r

    buy_imb = int(np.sum((rec_bf >= 0.72) & (rec_vol >= 1.15 * avg_vol)))
    sell_imb = int(np.sum((rec_bf <= 0.28) & (rec_vol >= 1.15 * avg_vol)))
    abs_bars = int(np.sum((rec_vol >= 1.50 * avg_vol) & (body_ratio <= 0.30)))

    flags = []
    if buy_imb >= 2:
        flags.append(f"🟢 BuyImb({buy_imb})")
    elif sell_imb >= 2:
        flags.append(f"🔴 SellImb({sell_imb})")
    if abs_bars >= 1:
        flags.append(f"🛡 Absorb({abs_bars})")

    # دايفرجنس الدلتا مقابل حركة السعر في آخر 12 شمعة M5
    seg12 = seg4h.tail(12)
    if len(seg12) >= 12:
        p_chg = float(seg12["close"].iloc[-1]) - float(seg12["open"].iloc[0])
        d12 = float(delta4[-12:].sum())
        if p_chg > 0 and d12 < 0:
            flags.append("⚠️ BearDeltaDiv")
        elif p_chg < 0 and d12 > 0:
            flags.append("⚠️ BullDeltaDiv")

    if not flags:
        flags.append("Balanced")

    if vol_src == "TPO/Range Proxy":
        day_net_pct = (day_delta / day_tot * 100.0) if day_tot > 0 else 0.0
        delta_str = f"Day {day_buy_pct:.0f}%B ({day_net_pct:+.0f}%) ; 4H {d4_buy_pct:.0f}%B"
    else:
        delta_str = f"Day {day_buy_pct:.0f}%B (Δ{fmt_k(day_delta)}) ; 4H {d4_buy_pct:.0f}%B (Δ{fmt_k(d4_delta)})"

    return {
        "delta": delta_str,
        "signal": " ".join(flags),
    }


def compute_heatmap_proxy(df_m15: pd.DataFrame | None, vp: dict, dec: int) -> str:
    """يبني بروكسي خريطة السيولة (Heatmap Proxy): جدران HVN + تجمعات الستوبات EQH/EQL + فجوة LVN."""
    parts = []
    if vp:
        parts.append(f"Walls ↑{vp['hvn_up']} / ↓{vp['hvn_dn']} ; LVN {vp['lvn']}")

    if df_m15 is not None and len(df_m15) >= 30:
        seg = df_m15.tail(96)
        hi = seg["high"].to_numpy(dtype=np.float64)
        lo = seg["low"].to_numpy(dtype=np.float64)
        cl = seg["close"].to_numpy(dtype=np.float64)
        last_c = float(cl[-1])
        tr = np.maximum(hi[1:] - lo[1:], np.maximum(np.abs(hi[1:] - cl[:-1]), np.abs(lo[1:] - cl[:-1])))
        atr = float(np.mean(tr[-14:])) if len(tr) >= 14 else float(np.mean(tr))
        tol = max(atr * 0.15, 1e-6)

        # استخراج قمم وقيعان محلية متساوية (Equal Highs / Equal Lows)
        sw_hi = [float(hi[i]) for i in range(2, len(hi) - 2) if hi[i] >= hi[i - 1] and hi[i] >= hi[i + 1] and hi[i] > last_c]
        sw_lo = [float(lo[i]) for i in range(2, len(lo) - 2) if lo[i] <= lo[i - 1] and lo[i] <= lo[i + 1] and lo[i] < last_c]

        eqh = None
        for i in range(len(sw_hi)):
            cluster = [x for x in sw_hi if abs(x - sw_hi[i]) <= tol]
            if len(cluster) >= 2:
                cand = float(np.mean(cluster))
                if eqh is None or cand < eqh:
                    eqh = cand

        eql = None
        for i in range(len(sw_lo)):
            cluster = [x for x in sw_lo if abs(x - sw_lo[i]) <= tol]
            if len(cluster) >= 2:
                cand = float(np.mean(cluster))
                if eql is None or cand > eql:
                    eql = cand

        eq_parts = []
        if eqh is not None:
            eq_parts.append(f"EQH {fmt_num(eqh, dec)}")
        if eql is not None:
            eq_parts.append(f"EQL {fmt_num(eql, dec)}")
        if eq_parts:
            parts.append("Stops: " + " / ".join(eq_parts))

    return " ; ".join(parts) if parts else "N/A"


def compute_classical_suite(df_h1: pd.DataFrame | None, dec: int) -> dict:
    """يحسب EMA 9/20/50/200، بولينجر باند (20, 2σ)، وماكد (12, 26, 9) على H1."""
    if df_h1 is None or len(df_h1) < 35:
        return {"ema": "N/A", "bb": "N/A", "macd": "N/A"}

    c = df_h1["close"].astype(float)
    last_c = float(c.iloc[-1])

    # 1) EMA Ribbon (9 / 20 / 50 / 200)
    e9 = float(c.ewm(span=9, adjust=False).mean().iloc[-1])
    e20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
    e50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
    e200 = float(c.ewm(span=200, adjust=False).mean().iloc[-1])
    if e9 > e20 > e50 > e200:
        ema_tag = "🟢 BullStack"
    elif e9 < e20 < e50 < e200:
        ema_tag = "🔴 BearStack"
    elif last_c > e200 and e9 > e20:
        ema_tag = "🟢 Above200"
    elif last_c < e200 and e9 < e20:
        ema_tag = "🔴 Below200"
    else:
        ema_tag = "🟡 Mixed"
    ema_str = f"{ema_tag} (9:{fmt_num(e9, dec)}, 20:{fmt_num(e20, dec)}, 50:{fmt_num(e50, dec)}, 200:{fmt_num(e200, dec)})"

    # 2) Bollinger Bands (20, 2σ)
    mid = c.rolling(20).mean()
    std = c.rolling(20).std(ddof=0)
    bb_m = float(mid.iloc[-1])
    bb_s = float(std.iloc[-1])
    bb_u = bb_m + 2.0 * bb_s
    bb_l = bb_m - 2.0 * bb_s
    bw = ((bb_u - bb_l) / bb_m * 100.0) if bb_m > 0 else 0.0
    pct_b = ((last_c - bb_l) / (bb_u - bb_l) * 100.0) if (bb_u - bb_l) > 1e-12 else 50.0
    bb_str = f"U:{fmt_num(bb_u, dec)} / M:{fmt_num(bb_m, dec)} / L:{fmt_num(bb_l, dec)} (%B:{pct_b:.0f}%, BW:{bw:.2f}%)"

    # 3) MACD (12, 26, 9)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    sig_line = macd_line.ewm(span=9, adjust=False).mean()
    hist = macd_line - sig_line

    ml, sl, hl = float(macd_line.iloc[-1]), float(sig_line.iloc[-1]), float(hist.iloc[-1])
    hl_prev = float(hist.iloc[-2]) if len(hist) >= 2 else hl
    if hl > 0 and hl_prev <= 0:
        m_tag = "🟢 BullCross"
    elif hl < 0 and hl_prev >= 0:
        m_tag = "🔴 BearCross"
    elif hl > 0:
        m_tag = "🟢 BullRising" if hl > hl_prev else "🟡 BullFading"
    else:
        m_tag = "🔴 BearFalling" if hl < hl_prev else "🟡 BearFading"
    macd_dec = min(dec, 5)
    macd_str = f"{m_tag} ({ml:+.{macd_dec}f} / S:{sl:+.{macd_dec}f} / H:{hl:+.{macd_dec}f})"

    return {"ema": ema_str, "bb": bb_str, "macd": macd_str}


def build_orderflow_vp_section(collected: dict, cme_m5_map: dict, assets: tuple, decimals_map: dict) -> list[str]:
    """يبني القسم 14: الفوليوم بروفايل، VWAP Bands، بروكسي الفوت برنت والهيت ماب، وEMA/BB/MACD."""
    out = [
        "",
        "## 14. Orderflow (Footprint Proxy), Volume Profile, VWAP Bands, Heatmap Proxy & Classical Indicators (EMA/BB/MACD)",
        "> Note: Footprint & Heatmap metrics are calculated from M5 OHLCV + CME FX Futures Volume (`6E=F`..`6S=F`, `GC=F`, `SI=F`) with automatic `TPO/Range Proxy` fallback when futures volume is absent — not raw Level 2 DOM tick orderbook.",
        "| Asset | Vol Src | Volume Profile (24H: VAL / POC / VAH) | Daily VWAP (±1σ / ±2σ & Pos) | Footprint Proxy (Session & 4H Delta / Imb) | Heatmap Proxy (HVN Walls / LVN / EQH-EQL) |",
        "|---|---|---|---|---|---|",
    ]
    cls_rows = []
    for a in assets:
        tfs = collected.get(a, {})
        dec = decimals_map.get(a, 4)
        m5 = tfs.get("M5")
        m15 = tfs.get("M15")
        h1 = tfs.get("H1")

        if m5 is not None and not m5.empty:
            work, vol_src = _attach_effective_volume(m5, cme_m5_map.get(a))
            vp = compute_volume_profile(work, dec)
            vw = compute_vwap_bands(work, dec)
            fp = compute_footprint_proxy(work, vol_src)
            hm = compute_heatmap_proxy(m15, vp, dec)

            vp_s = f"{vp['val']} / **{vp['poc']}** / {vp['vah']} ({vp['va_pos']})" if vp else "N/A"
            vw_s = f"**{vw['vwap']}** (±1σ: {vw['m1']}..{vw['p1']} ; ±2σ: {vw['m2']}..{vw['p2']} ; {vw['pos']})" if vw else "N/A"
            fp_s = f"{fp['delta']} ; {fp['signal']}" if fp else "N/A"
        else:
            vol_src, vp_s, vw_s, fp_s, hm = "N/A", "N/A", "N/A", "N/A", "N/A"

        out.append(f"| **{a}** | `{vol_src}` | {vp_s} | {vw_s} | {fp_s} | {hm} |")

        cl = compute_classical_suite(h1, dec)
        cls_rows.append(f"| **{a}** | {cl['ema']} | {cl['bb']} | {cl['macd']} |")

    out += [
        "",
        "### Classical Technical Suite (H1 — EMA 9/20/50/200, Bollinger Bands 20/2σ, MACD 12/26/9)",
        "| Asset | EMA Alignment (9/20/50/200) | Bollinger Bands (20, 2σ) | MACD (12, 26, 9) |",
        "|---|---|---|---|",
        *cls_rows,
    ]
    return out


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
    with ThreadPoolExecutor(max_workers=24) as ex:
        news_fut = ex.submit(fetch_news)
        cot_fut = ex.submit(fetch_cot)
        extra_macro_fut = ex.submit(fetch_extra_macro)
        pcr_fut = ex.submit(fetch_pcr)
        futs = {ex.submit(fetch_yf, s, p, iv): (a, tf, cnt) for a, s, tf, iv, p, cnt in specs}
        cme_vol_futs = {ex.submit(fetch_yf, sym_f, "5d", "5m"): a for a, (sym_f, _) in CME_FUTURES_VOL_MAP.items()}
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
        extra_macro = extra_macro_fut.result()
        pcr_str = pcr_fut.result()
        cme_m5_map = {}
        for cf, ca in cme_vol_futs.items():
            try:
                ch = cf.result()
                if ch is not None and not ch.empty:
                    cme_m5_map[ca] = format_df(ch, ca)
            except Exception:
                pass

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
        "- **Tradeable Universe (Execution):** `EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, USDCHF, GOLD, SILVER` (Top 2 Strongest Setups)",
        "- **Full 15 Analytical Crosses (21-Pair 7-CCY Basket):** `" + ", ".join(ANALYTICAL_CROSSES) + "`",
        "- **Intermarket Reference:** `" + ", ".join(INTERMARKET_ASSETS) + "`",
        f"- **Deep Analysis Depth (EURUSD Ref):** {depth_str}",
        "", "## 1. Upcoming Economic Calendar (High & Medium)",
    ]
    upcoming = [e for e in events if e["dt_utc"] >= now_utc - timedelta(hours=6)][:30]
    if upcoming:
        lines += ["| Time UTC | CCY | Impact | Event | Actual (Surprise) | Forecast | Prev |", "|---|---|---|---|---|---|---|"]
        for e in upcoming:
            act_s = _fmt_news_actual(e.get("actual", "-"), e.get("forecast", "-"))
            lines.append(f"| {e['dt_utc'].strftime('%m-%d %H:%M')} | **{e['currency']}** | {e['impact']} | {e['title']} | {act_s} | {e['forecast']} | {e['previous']} |")
    else:
        lines.append("- No upcoming High/Medium events.")

    basket_table, opp_lines = compute_currency_basket(collected, events, now_utc)
    lines += [
        "", "## 2. Full 7-Currency Strength Basket (21 Pairs) & Upgraded Top Majors",
        *basket_table,
        *opp_lines,
    ]

    lines += [
        "", "## 3. Quant Snapshot (H1 Ref — Deep History EMA200 & Extension)",
        "| Asset | Last UTC | Close | Chg | RSI14 | ATR14 | EMA20 | EMA50 | EMA200 | 50-Bar Pos% | Ext(ATR) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lvl_rows, adr_rows, mtf_rows, fvg_lines, sess_rows, mss_rows, h1_series = [], [], [], [], [], [], {}
    for a in ALL_SYMBOLS:
        tfs = collected.get(a, {})
        dec = ASSET_DECIMALS.get(a, 4)
        ref = tfs.get("H1") if "H1" in tfs and not tfs["H1"].empty else tfs.get("D1")
        if ref is None or ref.empty:
            continue
        m = compute_metrics(ref, a)
        lines.append(f"| **{a}** | `{m['time']}` | {m['close']} | {m['chg']} | {m['rsi']} | {m['atr']} | {m['ema20']} | {m['ema50']} | {m['ema200']} | {m['pos50']} | {m['ext']} |")
        if a in CORR_MATRIX_ASSETS:
            h1_series[a] = pd.Series(ref["close"].to_numpy(dtype=np.float64), index=pd.to_datetime(ref["time"]).dt.floor("1h")).groupby(level=0).last()

        adx_d, pdi_d, mdi_d = compute_adx(tfs.get("D1"))
        er_h4 = compute_er(tfs.get("H4"))
        sqz_h1 = compute_ttm_squeeze(tfs.get("H1"))
        sqz_m15 = compute_ttm_squeeze(tfs.get("M15"))
        atr_rat_m15 = compute_atr_ratio(tfs.get("M15"))
        mtf_rows.append(
            f"| **{a}** | {eval_trend(tfs.get('MN1'))} | {eval_trend(tfs.get('W1'))} | {eval_trend(tfs.get('D1'))} | {eval_trend(tfs.get('H4'))} | {eval_trend(tfs.get('H1'))} | {adx_d} (+{pdi_d}/-{mdi_d}) | {er_h4} | {sqz_h1} / {sqz_m15} | {atr_rat_m15} |"
        )

        if a in ICT_TRACKED_ASSETS:
            ict_s = compute_ict_sessions(tfs.get("M15"), dec)
            if ict_s:
                sess_rows.append(f"| **{a}** | `{ict_s['day']}` | {ict_s['a_hi']} | {ict_s['a_lo']} | {ict_s['ny_open']} | {ict_s['pos_ny']} | {ict_s['sweep']} |")
            mss_rows.append(
                f"| **{a}** | {detect_h1_fvg_limit(tfs, dec)} | {detect_mss_cisd(tfs.get('M15'), dec, asset=a, check_sl_guard=True)} | {detect_ifvg_ob(tfs.get('M15'), a, dec)} | {detect_mss_cisd(tfs.get('M5'), dec)} |"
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
            prev_d, curr_d, prior_d = d1.iloc[-2], d1.iloc[-1], d1.iloc[-3]
            if float(prev_d["close"]) > float(prior_d["high"]):
                d1_bias = "🟢 Body>PrevH"
            elif float(prev_d["close"]) < float(prior_d["low"]):
                d1_bias = "🔴 Body<PrevL"
            else:
                d1_bias = "⚪ Inside/Wick"
            lvl_rows.append(
                f"| **{a}** | {pmh} | {pml} | {pwh} | {pwl} | {fmt_num(prev_d['high'], dec)} | {fmt_num(prev_d['low'], dec)} | {fmt_num(curr_d['high'], dec)} | {fmt_num(curr_d['low'], dec)} | {d1_bias} |"
            )
            mult, unit = PIP_MULTIPLIERS.get(a, (1, "pts"))
            rngs = (d1["high"] - d1["low"]) * mult
            adr10 = float(rngs.iloc[:-1].tail(10).mean())
            today_r = float(rngs.iloc[-1])
            cons = (today_r / adr10 * 100.0) if adr10 > 0 else 0.0
            adr_rows.append(f"| **{a}** | {today_r:.1f} {unit} | {adr10:.1f} {unit} | {cons:.0f}% |")

    if mtf_rows:
        lines += ["", "## 4. MTF Alignment, ADX(14), ER(20), TTM Squeeze & ATR Ratio", "| Asset | MN1 | W1 | D1 | H4 | H1 | D1 ADX (+DI/-DI) | H4 ER | H1 / M15 Squeeze | M15 ATR Ratio |", "|---|---|---|---|---|---|---|---|---|---|", *mtf_rows]
    if sess_rows:
        lines += ["", "## 5. ICT Session Liquidity (Majors + Metals + USDX + EURGBP)", "| Asset | Session Day | Asian High | Asian Low | NY Open (05:00) | vs NY Open | Asian Liquidity Sweep |", "|---|---|---|---|---|---|---|", *sess_rows]
    if fvg_lines:
        lines += ["", "## 6. Unmitigated FVGs (MN1 to M15), OTE Zones & SMT Check", *fvg_lines, *detect_smt(collected)]
    if lvl_rows:
        lines += ["", "## 7. Monthly, Weekly & Daily Levels (PMH/PML, PWH/PWL, PDH/PDL & ZAIN ZAKI D1 Bias)", "| Asset | PMH | PML | PWH | PWL | PDH | PDL | Curr H | Curr L | Prev D1 Bias |", "|---|---|---|---|---|---|---|---|---|---|", *lvl_rows]
    if adr_rows:
        lines += ["", "## 8. Daily Range (ADR 10)", "| Asset | Today Range | ADR10 | Consumed% |", "|---|---|---|---|", *adr_rows]

    if "GOLD" in h1_series and "SILVER" in h1_series:
        g, s = float(h1_series["GOLD"].iloc[-1]), float(h1_series["SILVER"].iloc[-1])
        if s > 0:
            lines.append(f"\n- **XAU/XAG Ratio:** `{g / s:.4f}`")

    if len(h1_series) >= 2:
        corr = pd.DataFrame(h1_series).sort_index().pct_change(fill_method=None).tail(60).corr(min_periods=8).round(2)
        cols = list(corr.columns)
        lines += ["", "## 9. H1 Correlation (60 Bars — Tradeable + Core Crosses & Intermarket)", "| Asset | " + " | ".join(cols) + " |", "|---|" + "|".join(["---"] * len(cols)) + "|"]
        for r in corr.index:
            lines.append(f"| **{r}** | " + " | ".join(f"{corr.loc[r, c]:.2f}" if pd.notna(corr.loc[r, c]) else "N/A" for c in cols) + " |")

    if cot_data:
        lines += [
            "",
            "## 10. Detailed CFTC COT Institutional Positioning (26W/52W Index, TFF/Disagg Split & Spot Bias)",
            "> Note: CME `USDJPY`/`USDCAD`/`USDCHF` futures are quoted as `FX/USD` (inverse of FX spot); `Spot Bias`, `52W Extreme`, and `TFF Split (AM/Lev)` below are already spot-adjusted.",
            "| Asset | Date | Non-Comm L/S (%L) | Non-Comm Net (Δ / ΔL, ΔS) | 26W/52W NC Idx | TFF/Disagg (Spot-Adj) | Comm Net (Δ) | 52W Comm Idx | OI (Δ) | Spot Bias & Extreme |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for sym, d in cot_data.items():
            ls_str = f"{d['nc_l']/1000:.1f}k / {d['nc_s']/1000:.1f}k ({d['nc_long_pct']:.0f}%L)"
            net_str = f"{d['nc_net']:+,.0f} ({d['nc_delta']:+,.0f} | {fmt_k(d['nc_dl'])}L,{fmt_k(d['nc_ds'])}S)"
            idx26_s = f"{d['nc_idx26']:.0f}%" if d.get("nc_idx26") is not None else "N/A"
            idx52_s = f"{d['nc_idx52']:.0f}%" if d["nc_idx52"] is not None else "N/A"
            nc_idx_s = f"{idx26_s} / {idx52_s}"
            tff_s = d.get("tff_split", "N/A")
            c_str = f"{d['c_net']:+,.0f} ({d['c_delta']:+,.0f})"
            c_idx_s = f"{d['c_idx52']:.0f}%" if d["c_idx52"] is not None else "N/A"
            oi_str = f"{d['oi']:,.0f} ({d['oi_delta']:+,.0f})"
            lines.append(
                f"| **{sym}** | `{d['date']}` | {ls_str} | {net_str} | {nc_idx_s} | {tff_s} | {c_str} | {c_idx_s} | {oi_str} | {d['spot_bias']} / {d['ext_tag']} |"
            )

    if mss_rows:
        lines += ["", "## 11. Live H1 (Sweep+FVG Edge/CE Limit), M15 IFVG/OB & M15/M5 Entry Trigger Detector (Majors & Metals)", "| Asset | H1 Sweep + FVG (Edge / 50% CE) | M15 Closed Trigger (SL>=10p Guard) | M15 IFVG / Unmitigated OB | M5 Closed Trigger |", "|---|---|---|---|---|", *mss_rows]

    lines += build_council_section(collected, TRADEABLE_ASSETS, ASSET_DECIMALS, now_utc, extra_macro)
    lines += build_phase2_section(collected, TRADEABLE_ASSETS, ASSET_DECIMALS, pcr_str)
    lines += build_orderflow_vp_section(collected, cme_m5_map, TRADEABLE_ASSETS, ASSET_DECIMALS)

    summary_md = "\n".join(lines)
    raw_parts = [summary_md, "", "## 15. Raw OHLCV Candles (UTC — Tradeable Majors & Metals + USDX)"]
    for a in TRADEABLE_ASSETS + ("USDX",):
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
    print(f"Updated summary.md and latest.md at {now_utc.strftime('%Y-%m-%d %H:%M UTC')} (Assets: {len(ALL_SYMBOLS)}, COT: {len(cot_data)})")


if __name__ == "__main__":
    main()
