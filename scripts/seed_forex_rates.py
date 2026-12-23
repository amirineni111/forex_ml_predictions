#!/usr/bin/env python3
"""
Seed / refresh the shared ``forex_rates_daily`` table.

This table powers the rate- and yield-differential features consumed by
``ExternalDataSources.get_rates_data`` -> ``external_merge.merge_rate_features``.
Per currency it holds the policy rate and 2Y / 10Y sovereign yields:

  FRED  USD policy/2Y/10Y and EUR policy (daily); JPY/GBP/AUD/CAD/NZD/CHF 10Y
        (OECD monthly averages)
  BIS   JPY/GBP/AUD/CAD/NZD/CHF policy rates (daily, released weekly)
  ECB   EUR 10Y (daily yield curve)

Three rules keep the table honest. Breaking any of them is what left six
currencies frozen at 2026-06-22 while this job reported success every day:

  1. The FETCH window is longer than the WRITE window. A monthly value is dated
     the 1st but published ~6 weeks later, so asking FRED only for the last 10
     days can never return one.
  2. A missing value never overwrites a stored one (COALESCE in the MERGE).
  3. A row holds what was PUBLISHED by that day, not what later turned out to be
     true for it. Dating November's average from Nov 1 puts data released on
     Dec 15 into training rows six weeks earlier.

``policy_rate_obs_date`` / ``yield_10y_obs_date`` record which observation each
row carries, because a forward-filled table otherwise always looks current.

Usage
-----
    python scripts/seed_forex_rates.py                 # full history (default 2y)
    python scripts/seed_forex_rates.py --start 2018-01-01
    python scripts/seed_forex_rates.py --days-back 30  # daily incremental refresh
    python scripts/seed_forex_rates.py --days-back 30 --dry-run   # no DB access

Exit codes: 0 = every series fetched and current; 1 = at least one series failed
or is too old (the healthy ones are still written).

Requires a (free) FRED API key in ``.env`` as ``FRED_API_KEY``
(https://fredaccount.stlouisfed.org/apikey).
"""

import argparse
import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pandas as pd
import requests
from dotenv import load_dotenv

# Make src/ importable (callers elsewhere in the repo use this same pattern)
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from forex_config import (  # noqa: E402
    BIS_POLICY_AREAS, ECB_YIELD_10Y_SERIES, FRED_API_KEY, FRED_RATE_SERIES, RATES_TABLE,
)

load_dotenv()

try:
    import pyodbc
except ImportError:
    pyodbc = None

FRED_URL = "https://api.stlouisfed.org/fred/series/observations"
BIS_URL = "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/"
ECB_URL = "https://data-api.ecb.europa.eu/service/data/YC/"
RATE_FIELDS = ['policy_rate', 'yield_2y', 'yield_10y']
OBS_DATE_FIELDS = {'policy_rate': 'policy_rate_obs_date', 'yield_10y': 'yield_10y_obs_date'}
COLUMNS = ['trading_date', 'ccy'] + RATE_FIELDS + list(OBS_DATE_FIELDS.values())

# Days fetched before the first written row, so a monthly value published well
# before the write window is still there to carry forward.
FETCH_LOOKBACK_DAYS = 150

# Oldest acceptable latest observation (calendar days) before a series counts as
# stale. Monthly: dated the 1st, published ~45 days later, then current for ~31.
MAX_AGE_DAYS = {'daily': 7, 'weekly_release': 21, 'monthly': 85}

OBS_COLUMNS = ['obs_date', 'known_date', 'value']


def _get_connection():
    """pyodbc connection using the same env vars as the rest of the repo."""
    if pyodbc is None:
        raise SystemExit("pyodbc is required (pip install pyodbc)")
    server = os.getenv('SQL_SERVER', '192.168.86.28,1444')
    database = os.getenv('SQL_DATABASE', 'stockdata_db')
    driver = os.getenv('SQL_DRIVER', 'ODBC Driver 17 for SQL Server')
    username = os.getenv('SQL_USERNAME', '')
    password = os.getenv('SQL_PASSWORD', '')
    trusted = os.getenv('SQL_TRUSTED_CONNECTION', 'no').lower() == 'yes'
    if trusted:
        conn_str = (f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};"
                    f"Trusted_Connection=yes;")
    else:
        conn_str = (f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};"
                    f"UID={username};PWD={password};")
    return pyodbc.connect(conn_str)


# ── Fetching ─────────────────────────────────────────────────────────────────

def _get(url: str, params: dict, attempts: int = 3) -> requests.Response:
    """
    GET with retries on network errors, 429 and 5xx.

    Errors are re-raised without the request URL: FRED takes its key as a query
    parameter, and this job's output is written to a log file.
    """
    problem = "no attempt made"
    for attempt in range(attempts):
        if attempt:
            time.sleep(2 ** attempt)
        try:
            resp = requests.get(url, params=params, timeout=45)
        except requests.RequestException as exc:
            problem = type(exc).__name__
            continue
        if resp.ok:
            return resp
        problem = f"HTTP {resp.status_code}"
        if resp.status_code != 429 and resp.status_code < 500:
            break
    raise RuntimeError(problem)


def _observations(obs_date, known_date, value) -> pd.DataFrame:
    df = pd.DataFrame({
        'obs_date': pd.to_datetime(pd.Series(obs_date, dtype='object')),
        'known_date': pd.to_datetime(pd.Series(known_date, dtype='object')),
        'value': pd.to_numeric(pd.Series(value, dtype='object'), errors='coerce'),
    })
    return df.dropna().reset_index(drop=True)


def fetch_fred(series_id: str, api_key: str, start: str) -> pd.DataFrame:
    """
    First-release values with the date FRED first published each one.

    ``output_type=4`` returns the initial release only, and its ``realtime_start``
    is the publication date. FRED marks missing values with '.'.
    """
    obs = _get(FRED_URL, {
        'series_id': series_id, 'api_key': api_key, 'file_type': 'json',
        'observation_start': start, 'realtime_start': start,
        'realtime_end': '9999-12-31', 'output_type': 4,
    }).json().get('observations', [])
    return _observations([o['date'] for o in obs], [o['realtime_start'] for o in obs],
                         [o['value'] for o in obs])


def fetch_bis_policy(areas, start: str) -> dict:
    """``{area: observations}``. A policy rate is public the day it takes effect."""
    text = _get(f"{BIS_URL}D.{'+'.join(areas)}", {'startPeriod': start, 'format': 'csv'}).text
    df = pd.read_csv(io.StringIO(text), dtype=str)
    return {area: _observations(g['TIME_PERIOD'].tolist(), g['TIME_PERIOD'].tolist(),
                                g['OBS_VALUE'].tolist())
            for area, g in df.groupby('REF_AREA')}


def fetch_ecb(series_key: str, start: str) -> pd.DataFrame:
    """ECB yield curve; each day's curve is published the next business day."""
    text = _get(f"{ECB_URL}{series_key}", {'startPeriod': start, 'format': 'csvdata'}).text
    df = pd.read_csv(io.StringIO(text), dtype=str)
    days = pd.to_datetime(df['TIME_PERIOD'])
    return _observations(days.tolist(), (days + pd.offsets.BDay(1)).tolist(),
                         df['OBS_VALUE'].tolist())


# ── Assembly ─────────────────────────────────────────────────────────────────

def as_known_on(obs: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.DataFrame:
    """For each day in ``idx``, the newest observation already published by then."""
    grid = pd.DataFrame({'day': idx})
    if obs.empty:
        return pd.DataFrame({'value': float('nan'), 'obs_date': pd.NaT}, index=idx)
    known = obs.sort_values(['known_date', 'obs_date'])
    # A late release of an old period must not displace a newer one.
    known = known[known['obs_date'] >= known['obs_date'].cummax()]
    known = known.drop_duplicates('known_date', keep='last')
    out = pd.merge_asof(grid, known, left_on='day', right_on='known_date')
    return out.set_index('day')[['value', 'obs_date']]


def collect_series(fetch_start: str, api_key: str) -> tuple:
    """
    Fetch every configured series. Returns ``(series, problems)`` where ``series``
    maps ``(ccy, field)`` to ``(source, cadence, observations)``.
    """
    jobs = []   # (label, fetch returning {(ccy, field): (source, cadence, obs)}, expected keys)

    def _single(key, source, cadence, fetch):
        jobs.append((source, lambda: {key: (source, cadence, fetch())}, [key]))

    for ccy, fields in FRED_RATE_SERIES.items():
        for field, sid in fields.items():
            if sid:
                cadence = 'monthly' if sid.startswith('IRLTLT01') else 'daily'
                _single((ccy, field), sid, cadence,
                        lambda sid=sid: fetch_fred(sid, api_key, fetch_start))
    for ccy, key in ECB_YIELD_10Y_SERIES.items():
        _single((ccy, 'yield_10y'), 'ECB:SR_10Y', 'daily',
                lambda key=key: fetch_ecb(key, fetch_start))

    def _bis():
        by_area = fetch_bis_policy(BIS_POLICY_AREAS.values(), fetch_start)
        return {(ccy, 'policy_rate'): (f'BIS:{area}', 'weekly_release', by_area.get(area))
                for ccy, area in BIS_POLICY_AREAS.items()}
    jobs.append(('BIS', _bis, [(ccy, 'policy_rate') for ccy in BIS_POLICY_AREAS]))

    series, problems = {}, []
    # Three at a time: quick enough, and well inside FRED's rate limit.
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [(label, keys, pool.submit(fetch)) for label, fetch, keys in jobs]
        for label, keys, future in futures:
            names = ', '.join(f'{c} {f}' for c, f in keys)
            try:
                fetched = future.result()
            except Exception as exc:
                problems.append(f"{names} ({label}): fetch failed: {exc}")
                continue
            for (ccy, field), (source, cadence, obs) in fetched.items():
                if obs is None or obs.empty:
                    problems.append(f"{ccy} {field} ({source}): no observations returned")
                else:
                    series[(ccy, field)] = (source, cadence, obs)
    return series, problems


def stale_series(series: dict, today: datetime = None) -> list:
    """Series whose newest observation is older than its cadence allows."""
    today = pd.Timestamp(today or datetime.today()).normalize()
    out = []
    for (ccy, field), (source, cadence, obs) in series.items():
        latest = obs['obs_date'].max()
        age = (today - latest).days
        if age > MAX_AGE_DAYS[cadence]:
            out.append(f"{ccy} {field} ({source}): newest observation {latest.date()} "
                       f"is {age} days old (limit {MAX_AGE_DAYS[cadence]})")
    return out


def build_rates_frame(series: dict, write_start: str, today: datetime = None) -> pd.DataFrame:
    """Long frame with one row per business day and currency, in ``COLUMNS`` order."""
    idx = pd.date_range(write_start, today or datetime.today(), freq='B', normalize=True)
    frames = []
    for ccy in dict.fromkeys(c for c, _ in series):
        df = pd.DataFrame(index=idx)
        for field in RATE_FIELDS:
            entry = series.get((ccy, field))
            carried = as_known_on(entry[2], idx) if entry else None
            df[field] = carried['value'] if carried is not None else float('nan')
            if field in OBS_DATE_FIELDS:
                df[OBS_DATE_FIELDS[field]] = (
                    carried['obs_date'] if carried is not None else pd.NaT)
        df['ccy'] = ccy
        df['trading_date'] = idx
        frames.append(df.dropna(subset=RATE_FIELDS, how='all'))
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(frames, ignore_index=True)[COLUMNS]


# ── Storage ──────────────────────────────────────────────────────────────────

def ensure_table(cur):
    cur.execute(f"""
        IF NOT EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.TABLES
                       WHERE TABLE_NAME = '{RATES_TABLE}')
        CREATE TABLE {RATES_TABLE} (
            trading_date DATE        NOT NULL,
            ccy          VARCHAR(3)  NOT NULL,
            policy_rate  DECIMAL(7,4) NULL,
            yield_2y     DECIMAL(7,4) NULL,
            yield_10y    DECIMAL(7,4) NULL,
            updated_at   DATETIME    DEFAULT GETDATE(),
            CONSTRAINT PK_{RATES_TABLE} PRIMARY KEY (trading_date, ccy)
        );
    """)
    for col in OBS_DATE_FIELDS.values():
        cur.execute(f"IF COL_LENGTH('{RATES_TABLE}', '{col}') IS NULL "
                    f"ALTER TABLE {RATES_TABLE} ADD {col} DATE NULL;")


VALUE_COLUMNS = RATE_FIELDS + list(OBS_DATE_FIELDS.values())

# A NULL from this run means "not known", never "now empty".
MERGE_SQL = f"""
    MERGE {RATES_TABLE} AS t
    USING (SELECT {', '.join(f'? AS {c}' for c in COLUMNS)}) AS s
    ON t.trading_date = s.trading_date AND t.ccy = s.ccy
    WHEN MATCHED THEN UPDATE SET
        {', '.join(f'{c} = COALESCE(s.{c}, t.{c})' for c in VALUE_COLUMNS)},
        updated_at = GETDATE()
    WHEN NOT MATCHED THEN
        INSERT ({', '.join(COLUMNS)}) VALUES ({', '.join(f's.{c}' for c in COLUMNS)});
"""


def merge_params(df: pd.DataFrame) -> list:
    def _v(x):
        if pd.isna(x):
            return None
        # ISO text rather than a date: the MERGE's bare parameters are untyped, and a
        # NULL date in one row would otherwise fix the type for the whole batch.
        return x.date().isoformat() if isinstance(x, (datetime, pd.Timestamp)) else (
            x if isinstance(x, str) else float(x))
    return [tuple(_v(x) for x in row) for row in df[COLUMNS].itertuples(index=False)]


def upsert(cur, df: pd.DataFrame) -> int:
    params = merge_params(df)
    cur.fast_executemany = False  # MERGE + executemany: keep simple/correct
    cur.executemany(MERGE_SQL, params)
    return len(params)


def print_report(series: dict) -> None:
    for (ccy, field), (source, cadence, obs) in series.items():
        last = obs.sort_values('obs_date').iloc[-1]
        print(f"  [OK] {ccy} {field:11s} <- {source:16s} {last['value']:8.4f}  "
              f"observed {last['obs_date'].date()}, published {last['known_date'].date()} "
              f"({len(obs)} obs, {cadence})")


def main() -> int:
    ap = argparse.ArgumentParser(description="Seed forex_rates_daily from FRED, BIS and ECB")
    ap.add_argument('--start', default=None,
                    help="First date to write, YYYY-MM-DD (default: 2 years ago)")
    ap.add_argument('--days-back', type=int, default=None,
                    help="Incremental: only write the last N days")
    ap.add_argument('--dry-run', action='store_true',
                    help="Fetch and report without connecting to the database")
    args = ap.parse_args()

    api_key = os.getenv('FRED_API_KEY', FRED_API_KEY)
    if not api_key:
        raise SystemExit(
            "FRED_API_KEY is not set. Get a free key at "
            "https://fredaccount.stlouisfed.org/apikey and add it to .env:\n"
            "    FRED_API_KEY=your_key_here")

    if args.days_back:
        start = (datetime.today() - timedelta(days=args.days_back)).strftime('%Y-%m-%d')
    else:
        start = args.start or (datetime.today() - timedelta(days=730)).strftime('%Y-%m-%d')
    fetch_start = (pd.Timestamp(start) - timedelta(days=FETCH_LOOKBACK_DAYS)).strftime('%Y-%m-%d')

    print(f"[INFO] Fetching rate/yield series from {fetch_start}, writing from {start} ...")
    series, problems = collect_series(fetch_start, api_key)
    print_report(series)
    problems += stale_series(series)

    df = build_rates_frame(series, start)
    if df.empty:
        problems.append("no rate data assembled, nothing to write")
    elif args.dry_run:
        print(f"[DRY RUN] Would upsert {len(df)} rows across {df['ccy'].nunique()} currencies. "
              f"Latest rows:")
        print(df.sort_values('trading_date').groupby('ccy').tail(1).to_string(index=False))
    else:
        print(f"[INFO] Assembled {len(df)} rows across {df['ccy'].nunique()} currencies. "
              f"Upserting...")
        conn = _get_connection()
        try:
            cur = conn.cursor()
            ensure_table(cur)
            n = upsert(cur, df)
            conn.commit()
            print(f"[OK] Upserted {n} rows into {RATES_TABLE}.")
        finally:
            conn.close()

    for p in problems:
        print(f"[ERROR] {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
