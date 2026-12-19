"""
cot_engine.py — COT FX Long/Short signal engine (production core of the Pulse Terminal "COT Signals" tab).

Weekly LONG/SHORT calls for 8 USD-based currency markets from CFTC Commitments of Traders positioning
(Legacy + Traders in Financial Futures) and spot prices. Pure computation: no network and no file I/O,
so the same module runs in the cloud nightly refresh, in the desktop updater and in the test suite.

Model, per market m at the close of week t (Friday 17:00 New York). Every statistic uses only data that
was public at that moment.

    net_g(r)  = long_g − short_g of trader group g in CFTC report r
    flow_g(r) = (net_g(r) − net_g(r − 4)) / open_interest(r)            4-report positioning change, size-free
    z(x)      = clip((x − mean_156(x)) / sd_156(x), −3, +3)              window includes the current value
    p1        = (C − C_52w_ago) / ATR14                                  52-week move measured in weekly ATRs
    p2        = (C − min L_52) / (max H_52 − min L_52)                   position inside the 52-week range
    score     = mean( z(flow_comm), −z(flow_specs), −z(flow_levfunds), −z(flow_assetmgr), −z(p1), −z(p2) )

Financial logic: commercial hedgers buy into weakness and sell into strength. When they add net longs while
speculators, hedge funds and asset managers sell, after a stretched fall, a bottom is more likely (LONG).
The mirror image gives a SHORT. A call fires when a market's score reaches its own historical extreme:
at or above the (1 − zone) quantile of all its earlier scores (LONG), or at or below the zone quantile (SHORT).
Nothing is forced: a week with no extreme has no call.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final, Literal, Mapping, Sequence, TypedDict

import numpy as np
import numpy.typing as npt
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

F64 = npt.NDArray[np.float64]

NY: Final[str] = "America/New_York"
MARKETS: Final[tuple[str, ...]] = ("USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD")
#: CFTC contract market codes (USD = ICE US Dollar Index futures; others = CME currency futures vs USD).
CFTC_CODES: Final[dict[str, str]] = {
    "USD": "098662", "EUR": "099741", "GBP": "096742", "JPY": "097741",
    "CHF": "092741", "CAD": "090741", "AUD": "232741", "NZD": "112741",
}
#: Spot price source (Yahoo symbol, invert?). Inverting USD-based quotes gives the currency's value in USD,
#: so a rising price always means the currency is strengthening (the same direction as its futures contract).
SPOT: Final[dict[str, tuple[str, bool]]] = {
    "USD": ("DX-Y.NYB", False), "EUR": ("EURUSD=X", False), "GBP": ("GBPUSD=X", False),
    "JPY": ("USDJPY=X", True), "CHF": ("USDCHF=X", True), "CAD": ("USDCAD=X", True),
    "AUD": ("AUDUSD=X", False), "NZD": ("NZDUSD=X", False),
}
#: Pair a trader uses to act on a call for each currency (market convention), and whether a LONG call on the
#: currency means buying (+1) or selling (−1) that pair.
TRADE_PAIR: Final[dict[str, tuple[str, int]]] = {
    "USD": ("DXY", 1), "EUR": ("EURUSD", 1), "GBP": ("GBPUSD", 1), "JPY": ("USDJPY", -1),
    "CHF": ("USDCHF", -1), "CAD": ("USDCAD", -1), "AUD": ("AUDUSD", 1), "NZD": ("NZDUSD", 1),
}
GROUPS: Final[tuple[tuple[str, float], ...]] = (("comm", 1.0), ("nc", -1.0), ("lev", -1.0), ("am", -1.0))
PART_NAMES: Final[tuple[str, ...]] = ("comm", "nc", "lev", "am", "p1", "p2")


@dataclass(frozen=True)
class Params:
    """All model and data-handling settings. Defaults are the production settings."""

    z_len: int = 156           # z-score window (weeks / reports), 3 years
    z_min: int = 52            # minimum observations before a z-score exists
    chg: int = 4               # positioning change over the last 4 reports
    atr_len: int = 14          # Wilder ATR length (weekly bars)
    stretch_len: int = 52      # 52-week price stretch and range
    zone: float = 0.10         # call when a score is in its own top / bottom `zone` of history (calibrated 2008-18)
    min_hist: int = 52         # minimum earlier valid scores before zones exist
    hold_weeks: int = 4        # grading horizon (evaluation only)
    atr_mult: float = 1.0      # grading target / stop distance in ATR(t) (evaluation only)
    wick_k: float = 10.0       # bad-tick filter: cap wicks beyond `wick_k` x median daily range ...
    wick_win: int = 20         # ... of the previous `wick_win` trading days (causal)
    flow_basis: Literal["report", "week"] = "report"              # "week" = legacy script behaviour
    availability: Literal["calendar", "report_plus_3"] = "calendar"  # "report_plus_3" = legacy script
    grade_on: Literal["daily", "weekly"] = "daily"


LEGACY: Final[Params] = Params(flow_basis="week", availability="report_plus_3", grade_on="weekly", wick_k=math.inf)

# ─────────────────────────────────────────────── CFTC publication calendar ────────────────────────────────────
# Reports describe positions on a Tuesday ("as-of") and are normally published that Friday at 15:30 New York.
# A federal holiday between the as-of date and that Friday pushes the release to the next business day.
# During funding lapses the CFTC stopped publishing and later released the backlog in chronological order;
# backlogged reports only count from the date they were actually published.
_PUBLISH_TIME_NY: Final[tuple[int, int]] = (15, 30)
_SHUTDOWN_SCHEDULE: Final[dict[str, str]] = {
    # 2013 lapse (1-16 Oct 2013): first backlogged report out Fri 25 Oct, normal schedule again with the 8 Nov release.
    "2013-10-01": "2013-10-25", "2013-10-08": "2013-11-01", "2013-10-15": "2013-11-01",
    "2013-10-22": "2013-11-08", "2013-10-29": "2013-11-08",
    # 2025 lapse (1 Oct - 12 Nov 2025): CFTC catch-up publication schedule.
    "2025-09-30": "2025-11-19", "2025-10-07": "2025-11-21", "2025-10-14": "2025-11-25", "2025-10-21": "2025-12-02",
    "2025-10-28": "2025-12-05", "2025-11-04": "2025-12-09", "2025-11-10": "2025-12-10", "2025-11-18": "2025-12-12",
    "2025-11-25": "2025-12-15", "2025-12-02": "2025-12-17", "2025-12-09": "2025-12-19", "2025-12-16": "2025-12-23",
    "2025-12-23": "2025-12-31",
}
#: Fallback for as-of dates inside a lapse that are missing from the exact schedule: the date the backlog was cleared
#: (conservative: never earlier than the true publication).
_SHUTDOWN_RANGES: Final[tuple[tuple[str, str, str], ...]] = (
    ("2013-09-30", "2013-11-04", "2013-11-08"),
    ("2018-12-22", "2019-03-04", "2019-03-08"),   # 2018-19 lapse: backlog not cleared until 8 Mar 2019
    ("2025-09-29", "2025-12-29", "2025-12-31"),
)


def us_holidays(first_year: int, last_year: int) -> frozenset[date]:
    """US federal holidays plus Christmas Eve (federal offices have repeatedly closed then by executive order)."""
    cal = USFederalHolidayCalendar().holidays(f"{first_year}-01-01", f"{last_year}-12-31")
    days = {ts.date() for ts in cal}
    for y in range(first_year, last_year + 1):
        eve = date(y, 12, 24)
        if eve.weekday() < 5:
            days.add(eve)
    return frozenset(days)


def publication_date(as_of: date, holidays: frozenset[date]) -> date:
    """Conservative publication date of the COT report with the given as-of date."""
    key = as_of.isoformat()
    if key in _SHUTDOWN_SCHEDULE:
        return date.fromisoformat(_SHUTDOWN_SCHEDULE[key])
    for first, last, published in _SHUTDOWN_RANGES:
        if first <= key <= last:
            return date.fromisoformat(published)
    friday = as_of + timedelta(days=(4 - as_of.weekday()) % 7)
    if friday == as_of:            # an as-of date on a Friday has never occurred; publish the following Friday
        friday += timedelta(days=7)
    pub = friday
    if any((as_of + timedelta(days=k)) in holidays for k in range(1, (friday - as_of).days + 1)):
        pub = friday + timedelta(days=3)
        while pub.weekday() >= 5 or pub in holidays:
            pub += timedelta(days=1)
    return pub


def publication_ts(as_of: pd.Series, holidays: frozenset[date]) -> pd.Series:
    """Publication moments (UTC) for a Series of as-of dates."""
    dates = [publication_date(d.date(), holidays) for d in pd.to_datetime(as_of)]
    local = pd.to_datetime(dates) + pd.Timedelta(hours=_PUBLISH_TIME_NY[0], minutes=_PUBLISH_TIME_NY[1])
    return pd.Series(local.tz_localize(NY).tz_convert("UTC"), index=as_of.index)


# ─────────────────────────────────────────────── prices ───────────────────────────────────────────────────────
def clean_daily(df: pd.DataFrame, p: Params = Params()) -> tuple[pd.DataFrame, int]:
    """Repair daily OHLC bars (index = trading day). Returns the bars and the number of wicks capped.

    1. Rows without a valid close are dropped; a missing open is replaced by the previous close.
    2. High and low are widened to contain open and close (vendors occasionally violate this).
    3. Bad ticks: a wick reaching more than `wick_k` x the median daily range of the previous `wick_win` days
       beyond the bar's body is capped there. Uses only past bars, so live and historical cleaning agree.
       Real shocks still show as very large bars; only isolated vendor spikes are trimmed.
    """
    d = df[["o", "h", "l", "c"]].astype(float).copy()
    d = d[np.isfinite(d["c"]) & (d["c"] > 0)]
    prev_close = d["c"].shift(1)
    d["o"] = d["o"].where(np.isfinite(d["o"]) & (d["o"] > 0), prev_close).fillna(d["c"])
    d["h"] = d[["h", "o", "c"]].max(axis=1)
    d["l"] = d[["l", "o", "c"]].min(axis=1)
    capped = 0
    if math.isfinite(p.wick_k):
        body_hi = d[["o", "c"]].max(axis=1)
        body_lo = d[["o", "c"]].min(axis=1)
        scale = (d["h"] - d["l"]).rolling(p.wick_win, min_periods=5).median().shift(1)
        cap_hi = body_hi + p.wick_k * scale
        cap_lo = np.maximum(body_lo - p.wick_k * scale, 0.5 * body_lo)
        over = (d["h"] > cap_hi).fillna(False)
        under = (d["l"] < cap_lo).fillna(False)
        d.loc[over, "h"] = cap_hi[over]
        d.loc[under, "l"] = cap_lo[under]
        capped = int(over.sum() + under.sum())
    return d, capped


def invert_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """1/price for USD-based quotes: the high of the inverse is 1/low, the low is 1/high."""
    return pd.DataFrame({"o": 1.0 / df["o"], "h": 1.0 / df["l"], "l": 1.0 / df["h"], "c": 1.0 / df["c"]}, index=df.index)


def weekly_bars(daily: pd.DataFrame) -> pd.DataFrame:
    """Weekly bars from daily bars. Weeks end on Friday; Sunday-evening sessions belong to the following week.

    Columns: o, h, l, c, last_day (date of the week's last daily bar), close_ts (UTC moment the week's price is final:
    17:00 New York on its last trading day).
    """
    g = daily.resample("W-FRI")
    w = pd.DataFrame({"o": g["o"].first(), "h": g["h"].max(), "l": g["l"].min(), "c": g["c"].last()})
    last_day = pd.Series(daily.index, index=daily.index).resample("W-FRI").max()
    w["last_day"] = last_day
    w = w.dropna(subset=["c", "last_day"])
    w["close_ts"] = (pd.to_datetime(w["last_day"]) + pd.Timedelta(hours=17)).dt.tz_localize(NY).dt.tz_convert("UTC")
    return w


# ─────────────────────────────────────────────── statistics ───────────────────────────────────────────────────
def rolling_z(x: pd.Series, length: int, min_obs: int, clip: float = 3.0) -> pd.Series:
    """Rolling z-score (window includes the current value), clipped to ±clip.

    Zero variance (e.g. a trader group whose position never changed over the window) returns 0 = "no information",
    instead of the 0/0 = NaN that would silently remove the whole market from that week's ranking.
    """
    m = x.rolling(length, min_periods=min_obs).mean()
    s = x.rolling(length, min_periods=min_obs).std()
    z = (x - m) / s
    flat = s.notna() & (s <= 1e-12 * np.maximum(1.0, m.abs()))
    z = z.mask(flat & x.notna(), 0.0)
    return z.clip(-clip, clip)


def wilder_atr(h: pd.Series, l: pd.Series, c: pd.Series, length: int) -> pd.Series:
    """Average true range with Wilder's smoothing (RMA), seeded with the first bar's high-low range."""
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / length, adjust=False).mean()


def price_parts(w: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Price-stretch inputs on weekly bars: ATR, the raw stretch measures and their signed z-scores."""
    h, l, c = w["h"], w["l"], w["c"]
    atr = wilder_atr(h, l, c, p.atr_len)
    p1 = (c - c.shift(p.stretch_len)) / atr.where(atr > 0)
    lo = l.rolling(p.stretch_len).min()
    span = h.rolling(p.stretch_len).max() - lo
    p2 = ((c - lo) / span.where(span > 0)).where(~(span <= 0), 0.5)   # flat year: mid-range by definition
    return pd.DataFrame({
        "atr": atr, "p1_raw": p1, "p2_raw": p2,
        "p1": -rolling_z(p1, p.z_len, p.z_min), "p2": -rolling_z(p2, p.z_len, p.z_min),
    }, index=w.index)


def cot_parts_by_report(rep: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Signed z-scores of the 4-report positioning changes, one row per report (index aligned with `rep`)."""
    oi = rep["oi"].where(rep["oi"] > 0)
    out = {}
    for g, sign in GROUPS:
        flow = (rep[g] - rep[g].shift(p.chg)) / oi
        out[g] = sign * rolling_z(flow, p.z_len, p.z_min)
    return pd.DataFrame(out, index=rep.index)


def _align_reports(w: pd.DataFrame, rep: pd.DataFrame, p: Params) -> pd.Series:
    """For every week, the position (row number) of the latest report that was public when the week closed."""
    if p.availability == "calendar":
        key_w = w["close_ts"]
        key_r = rep["pub_ts"]
    else:   # legacy script: report date + 3 days compared with the week's Friday label
        key_w = pd.Series(w.index, index=w.index)
        key_r = rep["as_of"] + pd.Timedelta(days=3)
    left = pd.DataFrame({"k": key_w.to_numpy(), "week": w.index})
    right = pd.DataFrame({"k": key_r.to_numpy(), "pos": np.arange(len(rep), dtype=np.int64)})
    # Several reports can share one publication moment (shutdown backlogs): sort ties by report order with a stable
    # sort, so the newest report is the one merge_asof picks, deterministically.
    m = pd.merge_asof(left.sort_values("k", kind="mergesort"), right.sort_values(["k", "pos"], kind="mergesort"),
                      on="k", direction="backward")
    return pd.Series(m["pos"].to_numpy(), index=m["week"]).reindex(w.index)


def market_frame(w: pd.DataFrame, rep: pd.DataFrame, p: Params, holidays: frozenset[date] | None = None) -> pd.DataFrame:
    """Score and its six parts for one market on its weekly bars.

    `rep`: one row per CFTC report with columns as_of, comm, nc, lev, am, oi (ascending, unique as-of dates).
    """
    rep = rep.sort_values("as_of").reset_index(drop=True).copy()
    if p.availability == "calendar":
        hol = holidays if holidays is not None else us_holidays(int(rep["as_of"].dt.year.min()), int(rep["as_of"].dt.year.max()) + 1)
        rep["pub_ts"] = publication_ts(rep["as_of"], hol)
    pos = _align_reports(w, rep, p)
    df = pd.DataFrame(index=w.index)
    df["report_as_of"] = rep["as_of"].reindex(pos.to_numpy()).to_numpy()
    if p.flow_basis == "report":
        cz = cot_parts_by_report(rep, p)
        for g, _ in GROUPS:
            df[g] = cz[g].reindex(pos.to_numpy()).to_numpy()
    else:   # legacy: forward-fill positions onto weeks, then 4-WEEK changes and z-scores over weekly rows
        raw = rep[[g for g, _ in GROUPS] + ["oi"]].reindex(pos.to_numpy())
        raw.index = w.index
        oi = raw["oi"].where(raw["oi"] > 0)
        for g, sign in GROUPS:
            df[g] = sign * rolling_z(raw[g].diff(p.chg) / oi, p.z_len, p.z_min)
    pp = price_parts(w, p)
    for k in ("atr", "p1_raw", "p2_raw", "p1", "p2"):
        df[k] = pp[k]
    df["score"] = df[list(PART_NAMES)].mean(axis=1, skipna=False)
    for k in ("o", "h", "l", "c", "last_day", "close_ts"):
        df[k] = w[k]
    return df


def quantile_sorted(vals: Sequence[float], q: float) -> float:
    """Quantile of an already sorted sequence with linear interpolation (same as numpy/pandas 'linear')."""
    n = len(vals)
    pos = (n - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, n - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def expanding_zones(score: pd.Series, qs: Sequence[float], min_hist: int) -> tuple[pd.DataFrame, pd.Series]:
    """Quantiles of all EARLIER valid scores (the current week is excluded) and the current score's percentile rank.

    Warm-up weeks (NaN scores) are ignored, not counted as low or high, which is the flaw in the legacy fallback.
    O(n log n) search plus O(n) list insertion per week; n is about 1,000 weeks, so this is instant.
    """
    vals = score.to_numpy(dtype=float)
    qv = np.full((len(vals), len(qs)), np.nan)
    rank = np.full(len(vals), np.nan)
    past: list[float] = []
    for i, v in enumerate(vals):
        n = len(past)
        if n >= min_hist:
            for j, q in enumerate(qs):
                qv[i, j] = quantile_sorted(past, q)
            if math.isfinite(v):
                rank[i] = bisect.bisect_left(past, v) / n
        if math.isfinite(v):
            bisect.insort(past, v)
    return pd.DataFrame(qv, index=score.index, columns=[f"q{q:g}" for q in qs]), pd.Series(rank, index=score.index)


# ─────────────────────────────────────────────── the whole universe ───────────────────────────────────────────
class Call(TypedDict):
    week: str          # week label (Friday, YYYY-MM-DD)
    market: str
    side: int          # +1 LONG, -1 SHORT (currency vs USD)
    score: float
    rank: float        # percentile of the score among the market's earlier scores (0..1)
    entry: float       # weekly close (currency value in USD; DXY for USD)
    atr: float
    report_as_of: str  # CFTC report the call was based on


def build_universe(prices: Mapping[str, pd.DataFrame], reports: Mapping[str, pd.DataFrame], p: Params = Params(),
                   holidays: frozenset[date] | None = None) -> dict[str, pd.DataFrame]:
    """Weekly frames for every market: parts, score, zone thresholds, percentile rank and signal (+1/-1/0)."""
    years = [int(r["as_of"].dt.year.min()) for r in reports.values()] + [int(r["as_of"].dt.year.max()) for r in reports.values()]
    hol = holidays if holidays is not None else us_holidays(min(years), max(years) + 1)
    out: dict[str, pd.DataFrame] = {}
    qs = (p.zone, 1.0 - p.zone)
    for m in MARKETS:
        if m not in prices or m not in reports:
            continue
        f = market_frame(prices[m], reports[m], p, hol)
        q, rank = expanding_zones(f["score"], qs, p.min_hist)
        f["q_lo"], f["q_hi"] = q.iloc[:, 0], q.iloc[:, 1]
        f["rank"] = rank
        s = f["score"]
        f["signal"] = np.where(s >= f["q_hi"], 1, np.where(s <= f["q_lo"], -1, 0))
        out[m] = f
    return out


def trade_frames(weekly: Mapping[str, pd.DataFrame], p: Params = Params()) -> dict[str, pd.DataFrame]:
    """Weekly bars of the instruments a trader actually uses (spot), with their own Wilder ATR.

    Signals come from the futures market the COT report describes; entries, targets and stops are set on spot.
    """
    out: dict[str, pd.DataFrame] = {}
    for m, w in weekly.items():
        t = w.copy()
        t["atr"] = wilder_atr(t["h"], t["l"], t["c"], p.atr_len)
        out[m] = t
    return out


def calls_from_universe(u: Mapping[str, pd.DataFrame], trade: Mapping[str, pd.DataFrame] | None = None) -> list[Call]:
    """All calls, oldest first (several markets can fire in the same week).

    `entry` and `atr` come from the trade frames (spot) when given, else from the signal frames themselves.
    A week whose trading instrument has no bar is skipped (nothing could be traded).
    """
    calls: list[Call] = []
    for m, f in u.items():
        tf = trade[m] if trade is not None else f
        t_c = tf["c"].reindex(f.index).to_numpy(dtype=float)
        t_atr = tf["atr"].reindex(f.index).to_numpy(dtype=float)
        sig = f["signal"].to_numpy(dtype=np.int64)
        score = f["score"].to_numpy(dtype=float)
        rank = f["rank"].to_numpy(dtype=float)
        rep_as_of = pd.DatetimeIndex(f["report_as_of"])
        weeks = pd.DatetimeIndex(f.index)
        for ii in np.flatnonzero(sig != 0):
            i = int(ii)
            entry, atr = float(t_c[i]), float(t_atr[i])
            if not (math.isfinite(entry) and math.isfinite(atr) and atr > 0):
                continue      # the trading instrument has no bar that week: nothing could be traded
            ra = rep_as_of[i]
            calls.append(Call(
                week=weeks[i].date().isoformat(), market=m, side=int(sig[i]),
                score=float(score[i]), rank=float(rank[i]), entry=entry, atr=atr,
                report_as_of=ra.date().isoformat() if not pd.isna(ra) else "",
            ))
    calls.sort(key=lambda c: (c["week"], MARKETS.index(c["market"])))
    return calls


# ─────────────────────────────────────────────── grading (evaluation only) ────────────────────────────────────
class Outcome(TypedDict):
    R: float           # result in units of ATR(t): +1 target, -1 stop, otherwise the move at the horizon
    exit: str          # "target" | "stop" | "time" | "open"
    exit_day: str
    complete: bool


def grade(call: Call, f: pd.DataFrame, daily: pd.DataFrame | None, p: Params) -> Outcome:
    """`f` must be the weekly frame of the instrument the call's entry and ATR come from (trade frame or signal frame)."""
    """Grade one call: entry at the week's close, target/stop ±atr_mult·ATR(t), over the next hold_weeks weeks.

    Daily bars resolve which barrier came first; a day touching both counts as a loss (conservative).
    Future data is used here only to score a call after the fact, never to make one.
    """
    wk = pd.Timestamp(call["week"])
    i = int(pd.DatetimeIndex(f.index).get_indexer(pd.DatetimeIndex([wk]))[0])
    if i < 0:
        raise KeyError(f"week {call['week']} not in frame")
    entry, risk, side = call["entry"], p.atr_mult * call["atr"], call["side"]
    up, dn = entry + risk, entry - risk
    j_end = i + p.hold_weeks
    complete = j_end < len(f)
    if p.grade_on == "daily" and daily is not None:
        last_days = pd.DatetimeIndex(f["last_day"])
        a, b = last_days[i], last_days[min(j_end, len(f) - 1)]
        k0 = int(daily.index.searchsorted(a, side="right"))
        k1 = int(daily.index.searchsorted(b, side="right"))
        hs, ls, days = daily["h"].to_numpy()[k0:k1], daily["l"].to_numpy()[k0:k1], daily.index[k0:k1]
    else:
        seg = f.iloc[i + 1: j_end + 1]
        hs, ls, days = seg["h"].to_numpy(), seg["l"].to_numpy(), seg.index
    for k in range(len(hs)):
        hu, hd = hs[k] >= up, ls[k] <= dn
        if hu and hd:
            return Outcome(R=-1.0, exit="stop", exit_day=days[k].date().isoformat(), complete=True)
        if hu or hd:
            win = (hu and side > 0) or (hd and side < 0)
            return Outcome(R=1.0 if win else -1.0, exit="target" if win else "stop", exit_day=days[k].date().isoformat(), complete=True)
    k_last = min(j_end, len(f) - 1)
    last = float(f["c"].to_numpy(dtype=float)[k_last])
    r = side * (last - entry) / risk
    return Outcome(R=r, exit="time" if complete else "open", exit_day=pd.DatetimeIndex(f.index)[k_last].date().isoformat(), complete=complete)


# ─────────────────────────────────────────────── summary statistics ───────────────────────────────────────────
class Stats(TypedDict):
    n: int
    win: float
    avg_r: float
    ci_lo: float
    ci_hi: float
    per_week: float
    weeks_with_call: float


def summarize(weeks: Sequence[str], results: Sequence[float], all_weeks: Sequence[str], block: int = 8,
              n_boot: int = 2000, seed: int = 7) -> Stats:
    """Win rate, average R and a moving-block bootstrap 95 % interval of the win rate.

    Calls in neighbouring weeks share price paths (4-week horizon), so they are resampled in blocks of `block` weeks;
    a naive binomial interval would overstate the certainty.
    """
    r = np.asarray(results, dtype=float)
    wk = np.asarray(weeks)
    uniq = np.asarray(sorted(set(all_weeks)))
    if len(r) == 0:
        return Stats(n=0, win=math.nan, avg_r=math.nan, ci_lo=math.nan, ci_hi=math.nan, per_week=0.0, weeks_with_call=0.0)
    win = r > 0
    pos = {w: np.flatnonzero(wk == w) for w in uniq}
    rng = np.random.default_rng(seed)
    boots = []
    nb = max(1, len(uniq) // block)
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, len(uniq) - block + 1), size=nb)
        idx = np.concatenate([pos[uniq[s + k]] for s in starts for k in range(block) if s + k < len(uniq)])
        if len(idx):
            boots.append(win[idx].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (math.nan, math.nan)
    return Stats(n=int(len(r)), win=float(win.mean()), avg_r=float(r.mean()), ci_lo=float(lo), ci_hi=float(hi),
                 per_week=float(len(r) / len(uniq)), weeks_with_call=float(len(set(wk)) / len(uniq)))


# ─────────────────────────────────────────────── issued-call ledger (no repainting) ───────────────────────────
class LedgerWeek(TypedDict):
    issued: str        # UTC timestamp when the week's calls were frozen ("backfill" for history)
    calls: list[Call]


def quantize_call(c: Call) -> Call:
    """The exact values a call is frozen with: the precision stored in the page (so every later run grades the same
    numbers as the first one)."""
    def sig7(x: float) -> float:
        return float(f"{x:.7g}") if math.isfinite(x) else x
    return Call(week=c["week"], market=c["market"], side=int(c["side"]),
                score=round(c["score"], 3) if math.isfinite(c["score"]) else c["score"],
                rank=round(c["rank"], 3) if math.isfinite(c["rank"]) else c["rank"],
                entry=sig7(c["entry"]), atr=sig7(c["atr"]), report_as_of=c["report_as_of"])


def merge_ledger(previous: Mapping[str, LedgerWeek], fresh: Sequence[Call], final_weeks: Sequence[str],
                 issued: str) -> dict[str, LedgerWeek]:
    """Append-only ledger. Weeks already in `previous` are returned unchanged, whatever today's data says.

    Every week in `final_weeks` (its weekly close has passed) that is not in the ledger yet is frozen with today's
    calls for that week. A week without calls is stored as an empty list, so "no signal" is also part of the record.
    """
    out: dict[str, LedgerWeek] = {k: LedgerWeek(issued=v["issued"], calls=list(v["calls"])) for k, v in previous.items()}
    by_week: dict[str, list[Call]] = {}
    for c in fresh:
        by_week.setdefault(c["week"], []).append(quantize_call(c))
    for w in final_weeks:
        if w not in out:
            out[w] = LedgerWeek(issued=issued, calls=by_week.get(w, []))
    return dict(sorted(out.items()))


# ─────────────────────────────────────────────── freezing rule ────────────────────────────────────────────────
def final_weeks(u: Mapping[str, pd.DataFrame], now_utc: pd.Timestamp, grace_min: int = 15) -> list[str]:
    """Weeks whose calls may be frozen: the weekly close has passed for every market.

    A week normally ends on Friday 17:00 New York. If a market's data for a week ends before Friday (vendor delay or an
    exchange holiday), the week is only treated as final 26 hours after the Friday close, so a late-arriving Friday bar
    can never be missing from a frozen call.
    """
    weeks: set[pd.Timestamp] | None = None
    for f in u.values():
        wk = pd.DatetimeIndex(f.index)
        friday_close = (wk + pd.Timedelta(hours=17)).tz_localize(NY).tz_convert("UTC")
        full = pd.DatetimeIndex(f["last_day"]).normalize() >= wk.normalize()
        # pandas datetime arithmetic (not raw integers): storage units differ between pandas 2 (ns) and 3 (us)
        wait = pd.TimedeltaIndex([pd.Timedelta(minutes=grace_min) if x else pd.Timedelta(hours=26) for x in full])
        ready = np.asarray((friday_close + wait) <= now_utc)
        ok = set(wk[ready])
        weeks = ok if weeks is None else weeks & ok
    return sorted(w.date().isoformat() for w in (weeks or set()))


# ─────────────────────────────────────────────── page payload ─────────────────────────────────────────────────
PIP: Final[dict[str, float]] = {"USD": 0.01, "EUR": 1e-4, "GBP": 1e-4, "JPY": 0.01, "CHF": 1e-4, "CAD": 1e-4, "AUD": 1e-4, "NZD": 1e-4}


def _r(x: object, nd: int = 4) -> float | None:
    """Round for JSON; NaN / inf / None become null."""
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _sig(x: object, digits: int = 7) -> float | None:
    """Round to significant digits for JSON (prices span 0.006 for JPY futures to 100 for DXY)."""
    v = _r(x, 12)
    return None if v is None else float(f"{v:.{digits}g}")


def _num(f: pd.DataFrame, col: str, i: int) -> float:
    """Scalar from column `col` at integer position `i` as a float (NaN if missing)."""
    v = f[col].to_numpy()[i]
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


class CallRow(TypedDict):
    week: str
    market: str
    side: int
    score: float | None
    rank: float | None
    entry: float | None
    atr: float | None
    report_as_of: str
    issued: str
    R: float | None
    exit: str
    exit_day: str
    complete: bool


def pair_price(market: str, value_in_usd: float) -> float:
    """Price of the trade pair from the currency's value in USD (USDJPY = 1 / JPY value, EURUSD = EUR value)."""
    _, d = TRADE_PAIR[market]
    return value_in_usd if d > 0 else 1.0 / value_in_usd


def build_payload(u: Mapping[str, pd.DataFrame], daily: Mapping[str, pd.DataFrame], reports: Mapping[str, pd.DataFrame],
                  ledger: Mapping[str, LedgerWeek], now_utc: pd.Timestamp, p: Params = Params(),
                  history_weeks: int = 520) -> dict[str, object]:
    """Everything the terminal tab shows, as plain JSON-able data (the page only renders it)."""
    hol = us_holidays(2000, now_utc.year + 1)
    final = set(ledger.keys())
    last_final = max(final) if final else ""
    mk: dict[str, object] = {}
    axis = sorted(set().union(*[set(pd.DatetimeIndex(f.dropna(subset=["score"]).index)) for f in u.values()]))[-history_weeks:]
    axis_idx = pd.DatetimeIndex(axis)
    hist: dict[str, object] = {"w": [d.date().isoformat() for d in axis_idx]}
    for m, f in u.items():
        h = f.reindex(axis_idx)
        hist[m] = {"s": [_r(x, 3) for x in h["score"]], "hi": [_r(x, 3) for x in h["q_hi"]], "lo": [_r(x, 3) for x in h["q_lo"]]}
        idx = pd.DatetimeIndex(f.index)
        k = int(idx.get_indexer(pd.DatetimeIndex([pd.Timestamp(last_final)]))[0]) if last_final else -1
        k = k if k >= 0 else len(f) - 1
        price = _num(f, "c", k)
        atr_pct = _num(f, "atr", k) / price if price > 0 else math.nan
        pp = pair_price(m, price) if m != "USD" else price
        score_k = _num(f, "score", k)
        rep_as_of = pd.DatetimeIndex(reports[m]["as_of"]).sort_values()
        mk[m] = {
            "pair": TRADE_PAIR[m][0], "dir": TRADE_PAIR[m][1],
            "now": {"week": idx[k].date().isoformat(), "score": _r(score_k, 3), "rank": _r(_num(f, "rank", k), 3),
                    "hi": _r(_num(f, "q_hi", k), 3), "lo": _r(_num(f, "q_lo", k), 3),
                    "signal": int(_num(f, "signal", k)) if math.isfinite(score_k) else 0,
                    "parts": {pn: _r(_num(f, pn, k), 3) for pn in PART_NAMES},
                    "atr_pct": _r(atr_pct * 100, 3), "atr_pips": _r(atr_pct * pp / PIP[m], 0), "pair_px": _r(pp, 5)},
            "last_report": rep_as_of[-1].date().isoformat(),
        }
    # issued calls with their outcomes so far (outcomes are evaluation only and may update while a call is open)
    rows: list[CallRow] = []
    for wk, lw in ledger.items():
        for c in lw["calls"]:
            fm = u.get(c["market"])
            o = grade(c, fm, daily.get(c["market"]), p) if fm is not None and pd.Timestamp(wk) in pd.DatetimeIndex(fm.index) else None
            rows.append(CallRow(week=wk, market=c["market"], side=c["side"], score=_r(c["score"], 3), rank=_r(c["rank"], 3),
                                entry=_sig(c["entry"]), atr=_sig(c["atr"]), report_as_of=c["report_as_of"], issued=lw["issued"],
                                R=_r(o["R"], 3) if o else None, exit=o["exit"] if o else "", exit_day=o["exit_day"] if o else "",
                                complete=bool(o["complete"]) if o else False))

    # summary statistics: backtest periods and the live record (calls frozen when issued, never backfilled)
    def stats(sel: list[CallRow], weeks: list[str]) -> dict[str, object]:
        done = [r for r in sel if r["complete"] and r["R"] is not None]
        out: dict[str, object] = {"n": len(done), "open": len(sel) - len(done)}
        if done:
            s = summarize([r["week"] for r in done], [float(r["R"] or 0.0) for r in done], weeks)
            out.update({"win": _r(s["win"]), "avg_r": _r(s["avg_r"]), "ci_lo": _r(s["ci_lo"]), "ci_hi": _r(s["ci_hi"]),
                        "per_week": _r(s["per_week"]), "weeks_with_call": _r(s["weeks_with_call"])})
        return out
    wk_all = sorted(ledger.keys())
    periods = {"2008-2018": ("2008-06-01", "2019-01-01"), "2019-now": ("2019-01-01", "9999")}
    st: dict[str, object] = {}
    for name, (a, b) in periods.items():
        weeks = [w for w in wk_all if a <= w < b and ledger[w]["issued"] == "backfill"]
        st[name] = stats([r for r in rows if a <= r["week"] < b and r["issued"] == "backfill"], weeks)
    live_weeks = [w for w in wk_all if ledger[w]["issued"] != "backfill"]
    st["live"] = stats([r for r in rows if r["issued"] != "backfill"], live_weeks)
    st["since"] = live_weeks[0] if live_weeks else ""
    by_m: dict[str, dict[str, object]] = {}
    for m in MARKETS:
        rr = [float(r["R"]) for r in rows if r["market"] == m and r["complete"] and r["R"] is not None]
        by_m[m] = {"n": len(rr), "win": _r(float(np.mean(np.array(rr) > 0)), 4) if rr else None,
                   "avg_r": _r(float(np.mean(rr)), 4) if rr else None}
    st["by_market"] = by_m
    latest_week = max(final) if final else ""
    expected_tue = (pd.Timestamp(latest_week) - pd.Timedelta(days=3)).date() if latest_week else None
    newest = max(pd.DatetimeIndex(r["as_of"]).max().date() for r in reports.values())
    return {
        "v": 1, "built": now_utc.strftime("%Y-%m-%dT%H:%MZ"), "week": latest_week,
        "params": {"zone": p.zone, "hold_weeks": p.hold_weeks, "atr_mult": p.atr_mult, "z_len": p.z_len, "chg": p.chg},
        "report": {"newest_as_of": newest.isoformat(),
                   "newest_published": publication_date(newest, hol).isoformat(),
                   "expected_as_of": expected_tue.isoformat() if expected_tue else "",
                   # as-of dates can be a Monday in holiday weeks, so only a report older than that counts as delayed
                   "delayed": bool(expected_tue and newest < expected_tue - timedelta(days=1))},
        "markets": mk, "hist": hist, "stats": st,
        "calls": {"cols": list(CallRow.__annotations__.keys()), "rows": [[r[k] for k in CallRow.__annotations__] for r in rows]},  # type: ignore[literal-required]
        "weeks": [[w, ledger[w]["issued"]] for w in wk_all],
    }


def ledger_from_payload(payload: Mapping[str, object]) -> dict[str, LedgerWeek]:
    """Rebuild the frozen ledger from the payload embedded in the previously published page.

    The values are exactly what was published (rounded as shown), so a frozen call can never change afterwards.
    Returns {} for a page without a valid payload (then the next run starts a fresh, fully backfilled ledger).
    """
    try:
        weeks = payload["weeks"]
        calls = payload["calls"]
        if not isinstance(weeks, list) or not isinstance(calls, dict):
            return {}
        cols = list(calls["cols"])
        out: dict[str, LedgerWeek] = {str(w): LedgerWeek(issued=str(iss), calls=[]) for w, iss in weeks}
        for row in calls["rows"]:
            r = dict(zip(cols, row))
            wk = str(r["week"])
            if wk not in out:
                continue
            out[wk]["calls"].append(Call(
                week=wk, market=str(r["market"]), side=int(r["side"]), score=float(r["score"]),
                rank=float(r["rank"]) if r["rank"] is not None else math.nan, entry=float(r["entry"]), atr=float(r["atr"]),
                report_as_of=str(r["report_as_of"])))
        return out
    except (KeyError, TypeError, ValueError):
        return {}
