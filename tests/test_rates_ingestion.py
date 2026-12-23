"""Rate ingestion rules: publication dating, carry-forward, NULL protection, staleness."""
import os
import sqlite3
import sys
from datetime import datetime

import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, ROOT)
import seed_forex_rates as seed  # noqa: E402


def _obs(rows):
    return seed._observations(*zip(*rows))


# November's average is dated 11-01 and published 12-15.
MONTHLY = _obs([('2026-10-01', '2026-11-16', '2.755'), ('2026-11-01', '2026-12-15', '2.64')])


def test_monthly_value_applies_from_publication_not_from_the_first():
    idx = pd.date_range('2026-12-10', '2026-12-22', freq='B')
    out = seed.as_known_on(MONTHLY, idx)
    assert out.loc['2026-12-14', 'value'] == 2.755
    assert out.loc['2026-12-15', 'value'] == 2.64
    assert out.loc['2026-12-22', 'obs_date'] == pd.Timestamp('2026-11-01')


def test_monthly_value_survives_a_short_write_window():
    """The original bug: a 10-day window contains no monthly observation date."""
    df = seed.build_rates_frame({('JPY', 'yield_10y'): ('X', 'monthly', MONTHLY)},
                                '2026-12-16', datetime(2026, 12, 22))
    assert len(df) == 5 and (df['yield_10y'] == 2.64).all()
    assert df['policy_rate'].isna().all()


def test_nothing_is_known_before_the_first_publication():
    out = seed.as_known_on(MONTHLY, pd.date_range('2026-11-02', '2026-11-13', freq='B'))
    assert out['value'].isna().all()


def test_a_late_release_of_an_old_period_does_not_displace_a_newer_one():
    obs = _obs([('2026-12-10', '2026-12-11', '4.0'), ('2026-12-09', '2026-12-14', '3.0')])
    out = seed.as_known_on(obs, pd.DatetimeIndex(['2026-12-15']))
    assert out['value'].iloc[0] == 4.0


def test_missing_markers_are_dropped():
    assert len(_obs([('2026-12-24', '2026-12-28', '.'), ('2026-12-23', '2026-12-24', '4.9')])) == 1


def test_stale_series_are_named_by_cadence():
    series = {('JPY', 'yield_10y'): ('M', 'monthly', MONTHLY),
              ('USD', 'yield_10y'): ('D', 'daily', _obs([('2026-12-10', '2026-12-11', '4.9')]))}
    assert [s.split(' (')[0] for s in seed.stale_series(series, datetime(2026, 12, 22))] == [
        'USD yield_10y']
    assert len(seed.stale_series(series, datetime(2027, 3, 1))) == 2


def test_null_never_overwrites_a_stored_value():
    """Run the MERGE's own SET expressions as an equivalent SQLite upsert."""
    assert 'COALESCE(s.policy_rate, t.policy_rate)' in seed.MERGE_SQL
    sets = ', '.join(f'{c} = COALESCE(excluded.{c}, t.{c})' for c in seed.VALUE_COLUMNS)
    cols = ', '.join(seed.COLUMNS)
    db = sqlite3.connect(':memory:')
    db.execute(f"CREATE TABLE t ({cols}, PRIMARY KEY (trading_date, ccy))")
    sql = (f"INSERT INTO t AS t ({cols}) VALUES ({','.join('?' * len(seed.COLUMNS))}) "
           f"ON CONFLICT (trading_date, ccy) DO UPDATE SET {sets}")
    good = {'trading_date': pd.Timestamp('2026-12-11'), 'ccy': 'USD', 'policy_rate': 4.14,
            'yield_2y': 4.7, 'yield_10y': 4.88,
            'policy_rate_obs_date': pd.Timestamp('2026-12-10'),
            'yield_10y_obs_date': pd.Timestamp('2026-12-10')}
    failed = dict(good, policy_rate=float('nan'), yield_2y=float('nan'),
                  yield_10y=4.90, policy_rate_obs_date=pd.NaT)
    for row in (good, failed):
        db.executemany(sql, seed.merge_params(pd.DataFrame([row])))
    assert db.execute("SELECT policy_rate, yield_2y, yield_10y, policy_rate_obs_date FROM t"
                      ).fetchall() == [(4.14, 4.7, 4.90, '2026-12-10')]


def test_one_failed_series_is_reported_and_the_rest_survive(monkeypatch):
    good = _obs([('2026-12-21', '2026-12-22', '1.0')])

    def fred(sid, key, start):
        if sid == 'DFF':
            raise RuntimeError('HTTP 503')
        return good
    monkeypatch.setattr(seed, 'fetch_fred', fred)
    monkeypatch.setattr(seed, 'fetch_ecb', lambda key, start: good)
    monkeypatch.setattr(seed, 'fetch_bis_policy',
                        lambda areas, start: {a: good for a in areas if a != 'NZ'})
    series, problems = seed.collect_series('2026-06-01', 'k')
    assert ('USD', 'yield_10y') in series and ('USD', 'policy_rate') not in series
    assert sorted(p.split(' (')[0] for p in problems) == ['NZD policy_rate', 'USD policy_rate']


def test_fetch_errors_never_contain_the_api_key(monkeypatch):
    class Resp:
        ok, status_code = False, 400
    monkeypatch.setattr(seed.requests, 'get', lambda *a, **k: Resp())
    with pytest.raises(RuntimeError) as err:
        seed.fetch_fred('DFF', 'SECRETKEY', '2026-01-01')
    assert 'SECRETKEY' not in str(err.value)


@pytest.mark.parametrize('now, allowed', [
    (datetime(2026, 12, 21, 20, 55), 0),   # Monday evening: Friday's close is not enough
    (datetime(2026, 12, 21, 9, 0), 1),     # Monday morning: Friday's close is the newest
    (datetime(2026, 12, 20, 20, 55), 1),   # Sunday
])
def test_evening_run_requires_the_same_day_close(now, allowed):
    pytest.importorskip('schedule')
    from daily_forex_automation import ForexDailyAutomation
    assert ForexDailyAutomation.allowed_staleness(now) == allowed
