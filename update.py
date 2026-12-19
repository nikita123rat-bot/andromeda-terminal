"""Daily rebuild of the Andromeda Terminal (seasonality + COT positioning).
Usage: python3 update.py <workdir>
<workdir> must contain template.html and bocleg.json (from the artifact's kit/ files).
Downloads: Fed H.10 (FRED), ECB reference rates, CFTC COT (legacy + TFF futures-only), and for the COT Signals tab
CME currency futures + the ICE dollar index (Yahoo Finance). Needs cot_engine.py next to this file.
Writes <workdir>/seasonality.html. The COT Signals ledger is carried over from <workdir>/previous.html (cloud) or the
existing <workdir>/seasonality.html (desktop), so issued calls are never recomputed.
"""
import sys, os, io, json, zipfile, urllib.request, datetime as dt
import numpy as np, pandas as pd
W = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else '.')
def get(url, tries=3, ua=None):
    """Download with curl (follows the environment's proxy settings)."""
    import subprocess, time
    last = ''
    for i in range(tries):
        kw = {'creationflags': 0x08000000} if os.name == 'nt' else {}     # no console window on Windows
        p = subprocess.run(['curl', '-sSfL', '--max-time', '180'] + (['-A', ua] if ua else []) + [url], capture_output=True, **kw)
        if p.returncode == 0 and p.stdout: return p.stdout
        last = p.stderr.decode()[:200]; time.sleep(5 * (i + 1))
    raise RuntimeError(f'download failed: {url}: {last}')

# ---- FX: Fed H.10 noon rates (primary), Bank of Canada legacy noon (gap fill 2007-2017), ECB (remaining gaps)
# Source: the Federal Reserve's own H.10 data download (same noon rates FRED republishes as DEX*). FRED's CDN refuses
# cloud/datacenter requests, so it is kept only as a fallback.
_FED_IDS = {'DEXUSEU': 'RXI$US_N.B.EU', 'DEXUSUK': 'RXI$US_N.B.UK', 'DEXUSAL': 'RXI$US_N.B.AL', 'DEXUSNZ': 'RXI$US_N.B.NZ',
            'DEXCAUS': 'RXI_N.B.CA', 'DEXSZUS': 'RXI_N.B.SZ', 'DEXJPUS': 'RXI_N.B.JA'}
_fed_h10 = None
def _load_fed_h10():
    global _fed_h10
    if _fed_h10 is None:
        to = (dt.date.today() + dt.timedelta(days=7)).strftime('%m/%d/%Y')
        url = ('https://www.federalreserve.gov/datadownload/Output.aspx?rel=H10&series=60f32914ab61dfab590e0e470153e3ae'
               f'&lastobs=&from=01/01/1999&to={to}&filetype=csv&label=include&layout=seriescolumn')
        df = pd.read_csv(io.BytesIO(get(url)), skiprows=5, na_values=['ND', 'NC', ''])
        df = df.rename(columns={df.columns[0]: 'date'})
        df = df.set_index(pd.to_datetime(df['date'])).drop(columns='date').apply(pd.to_numeric, errors='coerce')
        missing = [v for v in _FED_IDS.values() if v not in df.columns]
        if missing or len(df) < 6000: raise RuntimeError(f'Fed H.10 download incomplete: {missing or len(df)}')
        _fed_h10 = df
    return _fed_h10
def fred(s):
    try:
        return _load_fed_h10()[_FED_IDS[s]].rename('v')
    except Exception as ex:
        print('Fed H.10 download failed, trying FRED:', str(ex)[:150])
    df = pd.read_csv(io.BytesIO(get(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}&cosd=1999-01-01')))
    df.columns = ['date', 'v']; df['v'] = pd.to_numeric(df['v'], errors='coerce')
    return df.set_index(pd.to_datetime(df['date']))['v']
f = pd.DataFrame({'EUR': fred('DEXUSEU'), 'GBP': fred('DEXUSUK'), 'AUD': fred('DEXUSAL'), 'NZD': fred('DEXUSNZ'),
                  'CAD': 1 / fred('DEXCAUS'), 'CHF': 1 / fred('DEXSZUS'), 'JPY': 1 / fred('DEXJPUS')})
z = zipfile.ZipFile(io.BytesIO(get('https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip')))
e = pd.read_csv(z.open([n for n in z.namelist() if n.endswith('.csv')][0]), na_values=['N/A'])
e = e.set_index(pd.to_datetime(e['Date'])).sort_index()
ecb = pd.DataFrame({'EUR': e['USD']})
for c in ['GBP', 'AUD', 'NZD', 'CAD', 'CHF', 'JPY']: ecb[c] = e['USD'] / e[c]
ecb = ecb[ecb.index >= '2000-01-01']
o = json.load(open(os.path.join(W, 'bocleg.json'), encoding='utf-8'))['observations']
codes = {'USD': 'IEXE0101', 'AUD': 'IEXE1601', 'EUR': 'EUROCAE01', 'JPY': 'IEXE0701', 'NZD': 'IEXE1901', 'CHF': 'IEXE1101', 'GBP': 'IEXE1201'}
rows = {}
for r in o:
    try: rows[r['d']] = {c: float(r[k]['v']) for c, k in codes.items()}
    except (KeyError, ValueError): pass
bl = pd.DataFrame.from_dict(rows, orient='index'); bl.index = pd.to_datetime(bl.index); bl = bl.sort_index()
boc = pd.DataFrame({c: bl[c] / bl['USD'] for c in ['EUR', 'GBP', 'AUD', 'NZD', 'CHF', 'JPY']}); boc['CAD'] = 1 / bl['USD']
cols = list(f.columns)
# One consistent fixing time where possible: Fed H.10 noon NY. Missing currencies on a Fed day and US holidays use the
# Bank of Canada noon rate (same moment, 2007-2017) when available, otherwise the previous fix is carried forward
# (no mixing with other fixing times inside the Fed history). ECB 14:15 CET rates are used only for days after the
# latest Fed release, so the terminal stays current until the Fed publishes those days.
fr = f.dropna(how='all'); fred_last = fr.index[-1]
idx = fr.index.union(boc.dropna().index[boc.dropna().index <= fred_last])
out = fr.reindex(idx); src = pd.Series('F', index=idx)
bf = boc[cols].reindex(idx)
miss = out.isna()
useb_row = miss.any(axis=1) & bf.notna().all(axis=1)
out[miss & bf.notna()] = bf[miss & bf.notna()]; src[useb_row & fr.reindex(idx).isna().all(axis=1)] = 'B'
src[(miss.any(axis=1)) & ~useb_row & fr.reindex(idx).notna().any(axis=1)] = 'P'
out = out.ffill()
tail = ecb.dropna(); tail = tail[tail.index > fred_last]
if len(tail):
    # Join the ECB tail to the Fed history with the typical Fed/ECB ratio of the last 60 common days (median), not the
    # ratio of one single day: one day's gap between the two fixing times (noon NY vs 14:15 CET) is market noise and would
    # otherwise shift every ECB day after it. The median is ~1, so the tail stays at the ECB's published reference rates.
    eb = ecb.dropna(); common = out.index.intersection(eb.index); common = common[common <= fred_last][-60:]
    ratio = (out.loc[common, cols] / eb.loc[common, cols]).median()
    print('fed/ecb join ratio', ' '.join(f'{c} {ratio[c]:.5f}' for c in cols))
    out = pd.concat([out, tail[cols] * ratio]); src = pd.concat([src, pd.Series('E', index=tail.index)])
out = out[out.index >= '2000-01-01'].dropna(); src = src.reindex(out.index)
fred_full = fr
assert len(out) > 6500, 'too few FX rows'
fx = {'dates': [d.strftime('%Y-%m-%d') for d in out.index], 'src': ''.join(src.tolist()),
      'ccy': {c: [float(f'{v:.7g}') for v in out[c]] for c in cols}, 'built': dt.date.today().isoformat(),
      'fredLast': fred_full.index[-1].strftime('%Y-%m-%d'), 'ecbLast': ecb.dropna().index[-1].strftime('%Y-%m-%d'),
      'nF': int((src == 'F').sum()), 'nB': int((src == 'B').sum()), 'nE': int((src == 'E').sum())}

# ---- COT: CFTC legacy futures-only report
CODES = {'EUR': '099741', 'GBP': '096742', 'JPY': '097741', 'CHF': '092741', 'CAD': '090741', 'AUD': '232741', 'NZD': '112741', 'USD': '098662'}
q = ("https://publicreporting.cftc.gov/resource/6dca-aqww.json?$limit=50000&$order=report_date_as_yyyy_mm_dd"
     "&$select=report_date_as_yyyy_mm_dd,cftc_contract_market_code,open_interest_all,comm_positions_long_all,comm_positions_short_all,nonrept_positions_long_all,nonrept_positions_short_all,noncomm_positions_long_all,noncomm_positions_short_all"
     "&$where=report_date_as_yyyy_mm_dd%3E%3D%272005-01-01%27%20AND%20cftc_contract_market_code%20in(" + ','.join(f'%27{v}%27' for v in CODES.values()) + ")")
raw = json.loads(get(q))
cot = {}
for c, code in CODES.items():
    r = sorted([x for x in raw if x['cftc_contract_market_code'] == code], key=lambda x: x['report_date_as_yyyy_mm_dd'])
    seen = {}
    for x in r: seen[x['report_date_as_yyyy_mm_dd'][:10]] = x
    r = [seen[k] for k in sorted(seen)]
    assert len(r) > 1000, f'too few COT rows for {c}'
    cot[c] = {'d': [x['report_date_as_yyyy_mm_dd'][:10] for x in r],
              'c': [int(x['comm_positions_long_all']) - int(x['comm_positions_short_all']) for x in r],
              'r': [int(x['nonrept_positions_long_all']) - int(x['nonrept_positions_short_all']) for x in r],
              'oi': [int(x['open_interest_all']) for x in r]}

# ---- TFF: CFTC Traders in Financial Futures (futures only): dealer, asset manager, leveraged funds net positions
q2 = ("https://publicreporting.cftc.gov/resource/gpe5-46if.json?$limit=50000&$order=report_date_as_yyyy_mm_dd"
      "&$select=report_date_as_yyyy_mm_dd,cftc_contract_market_code,dealer_positions_long_all,dealer_positions_short_all,asset_mgr_positions_long,asset_mgr_positions_short,lev_money_positions_long,lev_money_positions_short"
      "&$where=cftc_contract_market_code%20in(" + ','.join(f'%27{v}%27' for v in CODES.values()) + ")")
raw2 = json.loads(get(q2))
tff = {}
num = lambda v: int(float(v or 0))
for c, code in CODES.items():
    seen = {}
    for x in raw2:
        if x['cftc_contract_market_code'] == code: seen[x['report_date_as_yyyy_mm_dd'][:10]] = x
    r = [seen[k] for k in sorted(seen)]
    assert len(r) > 900, f'too few TFF rows for {c}'
    tff[c] = {'d': [x['report_date_as_yyyy_mm_dd'][:10] for x in r],
              'dl': [num(x['dealer_positions_long_all']) - num(x['dealer_positions_short_all']) for x in r],
              'am': [num(x['asset_mgr_positions_long']) - num(x['asset_mgr_positions_short']) for x in r],
              'lf': [num(x['lev_money_positions_long']) - num(x['lev_money_positions_short']) for x in r]}

# ---- COT Signals tab: weekly LONG/SHORT calls (cot_engine.py). A failure here never blocks the rest of the page.
import traceback
UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36'
SIGNAL_SYMBOLS = {'USD': 'DX-Y.NYB', 'EUR': '6E=F', 'GBP': '6B=F', 'JPY': '6J=F', 'CHF': '6S=F', 'CAD': '6C=F', 'AUD': '6A=F', 'NZD': '6N=F'}
LEDGER_START = '2008-06-06'          # first week with zones for most markets (backtest window starts here)

def yahoo_daily(sym):
    """Daily OHLC from the Yahoo chart API, indexed by the exchange's trading date."""
    import time as _t
    url = (f'https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1=946684800&period2={int(_t.time()) + 86400}'
           '&interval=1d&events=history')
    j = json.loads(get(url, ua=UA))['chart']['result'][0]
    q = j['indicators']['quote'][0]
    idx = pd.to_datetime(j['timestamp'], unit='s', utc=True).tz_convert(j['meta']['exchangeTimezoneName']).tz_localize(None).normalize()
    df = pd.DataFrame({k: pd.to_numeric(pd.Series(q[k]), errors='coerce').to_numpy() for k in ('open', 'high', 'low', 'close')}, index=idx)
    df.columns = ['o', 'h', 'l', 'c']
    df = df[~df.index.duplicated(keep='last')].sort_index()
    df = df[df['c'].notna()]
    # The newest daily bar can lag or contradict Yahoo's own live quote for a while after the close (seen: a Friday
    # close below that day's reported low). When the quote belongs to the same trading day as the newest bar, use the
    # quote's last price and day range for it, so a call frozen right after the Friday close uses the real close.
    m = j['meta']
    rt, px, dh, dl = m.get('regularMarketTime'), m.get('regularMarketPrice'), m.get('regularMarketDayHigh'), m.get('regularMarketDayLow')
    if rt and px and len(df):
        qday = pd.Timestamp(rt, unit='s', tz='UTC').tz_convert(m['exchangeTimezoneName']).tz_localize(None).normalize()
        if qday == df.index[-1]:
            k = df.index[-1]
            df.loc[k, 'c'] = float(px)
            if dh and dl and float(dl) <= float(px) <= float(dh):
                df.loc[k, 'h'] = float(dh); df.loc[k, 'l'] = float(dl)
    assert len(df) > 4000, f'too few price rows for {sym}'
    return df

def previous_signals():
    """COTSIG payload of the previously published page (previous.html from the cloud job, or the last local build)."""
    for name in ('previous.html', 'seasonality.html'):
        fp = os.path.join(W, name)
        if not os.path.exists(fp):
            continue
        h = open(fp, encoding='utf-8').read()
        i = h.find('const COTSIG='); k = h.find(';/*COTSIG_END*/', i)
        if i >= 0 and k > i:
            try:
                return json.loads(h[i + len('const COTSIG='):k])
            except ValueError:
                pass
    return None

prev_sig = previous_signals()
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cot_engine as CE
    now = pd.Timestamp.now(tz='UTC')
    sdaily, sweekly = {}, {}
    for m, sym in SIGNAL_SYMBOLS.items():
        d, _ = CE.clean_daily(yahoo_daily(sym))
        sdaily[m] = d; sweekly[m] = CE.weekly_bars(d)
    reports = {}
    for c, code in CODES.items():
        lg = {}
        for x in raw:
            if x['cftc_contract_market_code'] == code: lg[x['report_date_as_yyyy_mm_dd'][:10]] = x
        tf = {}
        for x in raw2:
            if x['cftc_contract_market_code'] == code: tf[x['report_date_as_yyyy_mm_dd'][:10]] = x
        rows = []
        for d in sorted(lg):
            x = lg[d]; y = tf.get(d)
            rows.append({'as_of': d, 'comm': num(x['comm_positions_long_all']) - num(x['comm_positions_short_all']),
                         'nc': num(x['noncomm_positions_long_all']) - num(x['noncomm_positions_short_all']),
                         'lev': (num(y['lev_money_positions_long']) - num(y['lev_money_positions_short'])) if y else float('nan'),
                         'am': (num(y['asset_mgr_positions_long']) - num(y['asset_mgr_positions_short'])) if y else float('nan'),
                         'oi': num(x['open_interest_all'])})
        r = pd.DataFrame(rows); r['as_of'] = pd.to_datetime(r['as_of'])
        reports[c] = r
    u = CE.build_universe(sweekly, reports)
    final = [w for w in CE.final_weeks(u, now) if w >= LEDGER_START]
    prev_ledger = CE.ledger_from_payload(prev_sig) if prev_sig else {}
    issued = now.strftime('%Y-%m-%dT%H:%MZ') if prev_ledger else 'backfill'
    ledger = CE.merge_ledger(prev_ledger, CE.calls_from_universe(u), final, issued)
    if not prev_ledger and final:
        # fresh ledger: history is backtest, but the newest week counts as live if it is frozen before the market
        # reopens (Sunday 17:00 New York), because a trader could still act on it
        reopen = (pd.Timestamp(final[-1]) + pd.Timedelta(days=2, hours=17)).tz_localize('America/New_York').tz_convert('UTC')
        if now < reopen:
            ledger[final[-1]]['issued'] = now.strftime('%Y-%m-%dT%H:%MZ')
    sig = CE.build_payload(u, sdaily, reports, ledger, now)
    sig_msg = f"cotsig week {sig['week']} calls {sum(1 for r in sig['calls']['rows'] if r[0] == sig['week'])}"
except Exception as e:                                    # keep the last good signals, flag them as stale
    traceback.print_exc()
    sig = dict(prev_sig) if prev_sig else {'v': 0}
    sig['stale'] = True; sig['error'] = f'{type(e).__name__}: {e}'[:200]
    sig_msg = 'WARN cotsig failed: ' + sig['error']

def frozen_rows(p):
    """The frozen part of every issued call (outcome columns excluded: those update while a call is running)."""
    try:
        cols = p['calls']['cols']; keep = [cols.index(k) for k in ('week', 'market', 'side', 'score', 'rank', 'entry', 'atr', 'report_as_of', 'issued')]
        return {(r[0], r[1]): tuple(r[i] for i in keep) for r in p['calls']['rows']}, {w: iss for w, iss in p['weeks']}
    except (KeyError, TypeError, ValueError):
        return {}, {}

# Append-only guarantee: every call and week frozen in the previous page must be in the new page, unchanged.
if prev_sig:
    old_c, old_w = frozen_rows(prev_sig); new_c, new_w = frozen_rows(sig)
    lost = [k for k, v in old_c.items() if new_c.get(k) != v] + [w for w, i in old_w.items() if new_w.get(w) != i]
    if lost:
        raise SystemExit(f'COT Signals ledger check failed, frozen entries would change: {lost[:5]}')
    sig_msg += f' ledger ok ({len(new_w)} weeks)'

t = open(os.path.join(W, 'template.html'), encoding='utf-8').read()
html = t.replace('/*DATA*/', json.dumps(fx, separators=(',', ':'))).replace('/*COT*/', json.dumps(cot, separators=(',', ':'))).replace('/*TFF*/', json.dumps(tff, separators=(',', ':'))).replace('/*COTSIG*/', json.dumps(sig, separators=(',', ':'), allow_nan=False))
open(os.path.join(W, 'seasonality.html'), 'w', encoding='utf-8').write(html)
print('OK fx', fx['dates'][-1], 'fred', fx['fredLast'], 'ecb', fx['ecbLast'], 'cot', cot['EUR']['d'][-1], 'tff', tff['EUR']['d'][-1], sig_msg, 'bytes', len(html))
