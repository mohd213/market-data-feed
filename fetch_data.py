import io
import time
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

# ==========================================
# 1. إعدادات الأصول والدقة
# ==========================================
ALL_SYMBOLS = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "EURGBP": "EURGBP=X",
    "USDX": "DX-Y.NYB",
    "VIX": "^VIX",
    "GOLD": "GC=F",
    "SILVER": "SI=F",
    "US500": "^GSPC",
    "US10Y": "^TNX",
    "IEF": "IEF",
}

ASSET_DECIMALS = {
    "EURUSD": 5, "GBPUSD": 5, "EURGBP": 5,
    "USDX": 3, "SILVER": 3, "US10Y": 3, "IEF": 3,
    "GOLD": 2, "US500": 2, "VIX": 2,
}

PIP_MULTIPLIERS = {
    "EURUSD": (10000, "pips"), "GBPUSD": (10000, "pips"), "EURGBP": (10000, "pips"),
    "GOLD": (10, "pips"), "SILVER": (100, "pips"), "USDX": (100, "pts"),
    "US500": (1, "pts"), "US10Y": (100, "bps"), "VIX": (1, "pts"), "IEF": (100, "pts"),
}

COT_CODES = {
    "EURUSD": "099741", "GBPUSD": "096742", "GOLD": "088691",
    "SILVER": "084691", "USDX": "098662", "US500": "13874A",
    "VIX": "1170E1", "US10Y": "043602",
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
            hist = yf.Ticker(symbol).history(period=period, interval=interval, timeout=10)
            if hist is not None and not hist.empty:
                return hist
        except Exception:
            pass
        time.sleep(0.4 * (attempt + 1))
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
            with urllib.request.urlopen(req, timeout=5.0) as resp:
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


def fetch_cot() -> dict:
    headers = {"User-Agent": "Mozilla/5.0"}
    urls = [
        "https://www.cftc.gov/dea/newcot/deafut.txt",
        "https://www.cftc.gov/dea/newcot/f_year.txt",
    ]
    dfs = []
    for u in urls:
        try:
            req = urllib.request.Request(u, headers=headers)
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
            sep = "," if raw.count(",") >= raw.count("\t") else "\t"
            dfs.append(pd.read_csv(io.StringIO(raw), sep=sep, low_memory=False))
        except Exception:
            continue

    if not dfs:
        return {}

    df_all = pd.concat(dfs, ignore_index=True)
    code_col = next((c for c in df_all.columns if "code" in c.lower() and "market" in c.lower()), None)
    date_col = next((c for c in df_all.columns if "date" in c.lower() and ("yyyy" in c.lower() or "as_of" in c.lower())), None)
    if not code_col or not date_col:
        return {}

    def find_col(cands):
        for cand in cands:
            for col in df_all.columns:
                cl = col.strip().lower()
                if cand.lower() in cl and (cand.lower().startswith("non") or "noncomm" not in cl):
                    return col
        return None

    oi_c = find_col(["Open_Interest_All", "Open Interest (All)"])
    ncl_c = find_col(["NonComm_Positions_Long_All", "Noncommercial Positions-Long (All)"])
    ncs_c = find_col(["NonComm_Positions_Short_All", "Noncommercial Positions-Short (All)"])
    cl_c = find_col(["Comm_Positions_Long_All", "Commercial Positions-Long (All)"])
    cs_c = find_col(["Comm_Positions_Short_All", "Commercial Positions-Short (All)"])
    if not all([oi_c, ncl_c, ncs_c, cl_c, cs_c]):
        return {}

    out = {}
    for sym, code in COT_CODES.items():
        sub = df_all[df_all[code_col].astype(str).str.strip().str.zfill(6) == code.zfill(6)].copy()
        if sub.empty:
            continue
        sub["dt"] = pd.to_datetime(sub[date_col], errors="coerce")
        sub = sub.dropna(subset=["dt"]).sort_values("dt").drop_duplicates("dt")
        if sub.empty:
            continue
        last, prev = sub.iloc[-1], (sub.iloc[-2] if len(sub) >= 2 else sub.iloc[-1])
        nc_net = float(pd.to_numeric(last[ncl_c], errors="coerce") or 0) - float(pd.to_numeric(last[ncs_c], errors="coerce") or 0)
        nc_prev = float(pd.to_numeric(prev[ncl_c], errors="coerce") or 0) - float(pd.to_numeric(prev[ncs_c], errors="coerce") or 0)
        c_net = float(pd.to_numeric(last[cl_c], errors="coerce") or 0) - float(pd.to_numeric(last[cs_c], errors="coerce") or 0)
        oi = float(pd.to_numeric(last[oi_c], errors="coerce") or 0)
        out[sym] = {"date": str(last["dt"])[:10], "nc_net": nc_net, "nc_delta": nc_net - nc_prev, "c_net": c_net, "oi": oi}
    return out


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


def main():
    now_utc = datetime.now(timezone.utc)
    now_local = now_utc + timedelta(hours=2)

    # زيادة كمية البيانات وتضمين كافة الفريمات: W1 + D1 + H4 + H1 + M15 + M5
    specs = []
    for asset, sym in ALL_SYMBOLS.items():
        specs.extend([
            (asset, sym, "W1", "1wk", "10y", 300),
            (asset, sym, "D1", "1d", "3y", 400),
            (asset, sym, "H1", "1h", "365d", 350),
            (asset, sym, "M15", "15m", "60d", 300),
            (asset, sym, "M5", "5m", "30d", 300),
        ])

    raw_store = {a: {} for a in ALL_SYMBOLS}
    with ThreadPoolExecutor(max_workers=12) as ex:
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
            frames["H4"] = format_df(resample_ohlcv(raw_store[a]["H1"][0], "4h"), a).tail(300)
        collected[a] = frames

    lines = [
        "# MASAD AI-READY MARKET FEED (UTC)",
        f"- **Updated:** `{now_utc.strftime('%Y-%m-%d %H:%M UTC')}` | `{now_local.strftime('%Y-%m-%d %H:%M GMT+2')}`",
        "- **Timeframes Included:** `W1 (300)`, `D1 (400)`, `H4 (300)`, `H1 (350)`, `M15 (300)`, `M5 (300)`",
        "", "## 1. Upcoming Economic Calendar (High & Medium)",
    ]
    upcoming = [e for e in events if e["dt_utc"] >= now_utc - timedelta(hours=2)][:22]
    if upcoming:
        lines += ["| Time UTC | CCY | Impact | Event | Forecast | Prev |", "|---|---|---|---|---|---|"]
        for e in upcoming:
            lines.append(f"| {e['dt_utc'].strftime('%m-%d %H:%M')} | **{e['currency']}** | {e['impact']} | {e['title']} | {e['forecast']} | {e['previous']} |")
    else:
        lines.append("- No upcoming High/Medium events.")

    lines += [
        "", "## 2. Quant Snapshot (H1 Ref)",
        "| Asset | Last UTC | Close | Chg | RSI14 | ATR14 | EMA20 | EMA50 | EMA200 | 50-Bar Pos% |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    lvl_rows, adr_rows, h1_series = [], [], {}
    for a in ALL_SYMBOLS:
        tfs = collected.get(a, {})
        dec = ASSET_DECIMALS.get(a, 4)
        ref = tfs.get("H1") if "H1" in tfs and not tfs["H1"].empty else tfs.get("D1")
        if ref is None or ref.empty:
            continue
        m = compute_metrics(ref, a)
        lines.append(f"| **{a}** | `{m['time']}` | {m['close']} | {m['chg']} | {m['rsi']} | {m['atr']} | {m['ema20']} | {m['ema50']} | {m['ema200']} | {m['pos50']} |")
        h1_series[a] = pd.Series(ref["close"].to_numpy(dtype=np.float64), index=pd.to_datetime(ref["time"]).dt.floor("1h")).groupby(level=0).last()

        d1 = tfs.get("D1")
        w1 = tfs.get("W1")
        pwh = fmt_num(w1.iloc[-2]["high"], dec) if (w1 is not None and len(w1) >= 2) else "N/A"
        pwl = fmt_num(w1.iloc[-2]["low"], dec) if (w1 is not None and len(w1) >= 2) else "N/A"
        if d1 is not None and len(d1) >= 5:
            prev_d, curr_d = d1.iloc[-2], d1.iloc[-1]
            lvl_rows.append(f"| **{a}** | {pwh} | {pwl} | {fmt_num(prev_d['high'], dec)} | {fmt_num(prev_d['low'], dec)} | {fmt_num(prev_d['close'], dec)} | {fmt_num(curr_d['high'], dec)} | {fmt_num(curr_d['low'], dec)} |")
            mult, unit = PIP_MULTIPLIERS.get(a, (1, "pts"))
            rngs = (d1["high"] - d1["low"]) * mult
            adr10 = float(rngs.iloc[:-1].tail(10).mean())
            today_r = float(rngs.iloc[-1])
            cons = (today_r / adr10 * 100.0) if adr10 > 0 else 0.0
            adr_rows.append(f"| **{a}** | {today_r:.1f} {unit} | {adr10:.1f} {unit} | {cons:.0f}% |")

    if lvl_rows:
        lines += ["", "## 3. Weekly & Daily Levels (PWH/PWL & PDH/PDL)", "| Asset | PWH | PWL | PDH | PDL | PDC | Curr H | Curr L |", "|---|---|---|---|---|---|---|---|", *lvl_rows]
    if adr_rows:
        lines += ["", "## 4. Daily Range (ADR 10)", "| Asset | Today Range | ADR10 | Consumed% |", "|---|---|---|---|", *adr_rows]

    if "GOLD" in h1_series and "SILVER" in h1_series:
        g, s = float(h1_series["GOLD"].iloc[-1]), float(h1_series["SILVER"].iloc[-1])
        if s > 0:
            lines.append(f"\n- **XAU/XAG Ratio:** `{g / s:.4f}`")

    if len(h1_series) >= 2:
        corr = pd.DataFrame(h1_series).sort_index().pct_change(fill_method=None).tail(60).corr(min_periods=8).round(2)
        cols = list(corr.columns)
        lines += ["", "## 5. H1 Correlation (60 Bars)", "| Asset | " + " | ".join(cols) + " |", "|---|" + "|".join(["---"] * len(cols)) + "|"]
        for r in corr.index:
            lines.append(f"| **{r}** | " + " | ".join(f"{corr.loc[r, c]:.2f}" if pd.notna(corr.loc[r, c]) else "N/A" for c in cols) + " |")

    if cot_data:
        lines += ["", "## 6. CFTC COT Positioning", "| Asset | Date | Non-Comm Net | Weekly Δ | Comm Net | Open Interest |", "|---|---|---|---|---|---|"]
        for sym, d in cot_data.items():
            lines.append(f"| **{sym}** | `{d['date']}` | {d['nc_net']:+,.0f} | {d['nc_delta']:+,.0f} | {d['c_net']:+,.0f} | {d['oi']:,.0f} |")

    summary_md = "\n".join(lines)
    raw_parts = [summary_md, "", "## 7. Raw OHLCV Candles (UTC)"]
    for a in ALL_SYMBOLS:
        dec = ASSET_DECIMALS.get(a, 4)
        for tf in ["W1", "D1", "H4", "H1", "M15", "M5"]:
            df = collected.get(a, {}).get(tf)
            if df is None or df.empty:
                continue
            out_df = df.copy()
            for col in ["open", "high", "low", "close"]:
                out_df[col] = out_df[col].map(lambda x: f"{x:.{dec}f}".rstrip("0").rstrip("."))
            raw_parts.append(f"\n### {a}_{tf} ({len(out_df)} bars)\n```csv\n{out_df.to_csv(index=False).strip()}\n```")

    with open("summary.md", "w", encoding="utf-8") as f:
        f.write(summary_md)
    with open("latest.md", "w", encoding="utf-8") as f:
        f.write("\n".join(raw_parts))
    print(f"Updated summary.md and latest.md at {now_utc.strftime('%Y-%m-%d %H:%M UTC')}")


if __name__ == "__main__":
    main()