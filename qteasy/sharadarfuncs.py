# coding=utf-8
# ======================================
# File:     sharadarfuncs.py
# Author:   Jackie PENG
# Contact:  jackie.pengzhao@gmail.com
# Created:  2026-10-20
# Desc:
#   Interfaces to Sharadar direct api,
#   api.sharadar.com/v1.0 (not Nasdaq Data Link).
# ======================================

import io
import os
import time
import warnings

import requests
import numpy as np
import pandas as pd

from qteasy.__init__ import logger_core, QT_CONFIG
from qteasy.utilfuncs import retry, regulate_date_format, to_timezone_datetime
from qteasy.api_guard import guard, cached_request
from qteasy.datatables import get_built_in_table_schema

ERRORS_TO_CHECK_ON_RETRY = Exception

EXTRA_RETRY_API = [

]

_SHR_BASE = 'https://api.sharadar.com/v1.0'
_US_TZ = 'America/New_York'   # 美股表的时区：时间按表所属市场换算，不按数据源
_RATE_LIMIT_TRIES = 30        # 撞限(429)后按 Retry-After 或窗口重置等待再试同一请求，最多这么多次


# sharadarfuncs interface function, call this function to extract data
def acquire_data(api_name, **kwargs):
    """ DataSource模块的接口函数，根据根据table的内容调用相应的 Sharadar API下载数据，并以DataFrame的形式返回数据"""
    data_download_retry_count = QT_CONFIG.hist_dnld_retry_cnt
    data_download_retry_wait = QT_CONFIG.hist_dnld_retry_wait
    data_download_retry_backoff = QT_CONFIG.hist_dnld_backoff

    if api_name in EXTRA_RETRY_API:
        data_download_retry_count += 3

    retry_decorator = retry(
            exception_to_check=ERRORS_TO_CHECK_ON_RETRY,
            mute=True,
            tries=data_download_retry_count,
            delay=data_download_retry_wait,
            backoff=data_download_retry_backoff,
            logger=logger_core,
    )
    func = globals()[api_name]
    decorated_func = retry_decorator(func)
    res = decorated_func(**kwargs)
    return res


def _get_key() -> str:
    key = QT_CONFIG.get('sharadar_api_key', '') or os.environ.get('SHARADAR_API_KEY', '')
    if not key:
        raise ValueError('sharadar_api_key is not configured (qteasy.cfg or env SHARADAR_API_KEY)')
    return key


class SharadarError(RuntimeError):
    """Sharadar 请求失败，kind 区分原因：rate_limit 撞限(429) / quota 该表当天单独请求用完(429 '... today'，等到次日，不重试) /
    auth 密钥无效(401) / plan 套餐不含该表或按免费层处理(403 'Exceeds free tier') / server 服务器出错(5xx) / other。"""

    def __init__(self, table: str, status: int, text: str):
        if status == 429 and 'today' in text:
            kind = 'quota'
        elif status == 429:
            kind = 'rate_limit'
        elif status == 401:
            kind = 'auth'
        elif status == 403:
            kind = 'plan'
        elif status >= 500:
            kind = 'server'
        else:
            kind = 'other'
        self.kind = kind
        super().__init__(f'sharadar {table} failed ({kind}): HTTP {status}, {text[:300]}')


def _check(table: str, resp: requests.Response) -> pd.DataFrame:
    """所有请求的状态判定：200 → 表；没有数据(周末、无此代码、次要类别)时 200 只给表头，是空表不是错误；其余抛 SharadarError。
    Sharadar 用字面 "N/A" 表示没有值(actions 的 contraticker 等)；只把它和空字段当缺失，pandas 默认的 NA、NULL、nan 等
    不当缺失，否则代码叫 NA 的公司会被读丢。"""
    if resp.status_code != 200:
        raise SharadarError(table, resp.status_code, resp.text)
    return (pd.read_csv(io.StringIO(resp.text), keep_default_na=False, na_values=['', 'N/A'])
            if resp.text.strip() else pd.DataFrame())


@cached_request('sharadar')
def _shr_get(table: str, **params) -> pd.DataFrame:
    """向 Sharadar 发起单次 GET 请求(csv)，返回表。调用方一律经 guard 调用。

    限流(文档未写，实测)，两种都返回 429：
    1. 同一账户最多同时 5 个请求，多的返回 "Too many requests in progress" 并带 Retry-After(5 秒)；
    2. 每 15 分钟 5000 次请求的固定窗口，从窗口里第一个请求起算；另有加权额度 25000/窗口，每次扣 X-RateLimit-Cost
       (按代码、日期取数据实测都是 1)；
    3. 每张表每天(UTC)的单独请求另有上限，用完返回 "Too many individual requests for this table today"，Retry-After 到次日
       (实测 stocks 一天约 4000 次后被拒)，不等待，直接报错。
    撞限时有 Retry-After 按它等，没有就等到 X-RateLimit-Reset，再试同一请求，等完仍撞限则报错；主动节流由 refill 的
    process_count(≤ 5)和 download_batch_size/interval 负责。密钥放请求头，报错不带密钥。
    """
    for attempt in range(_RATE_LIMIT_TRIES + 1):
        with requests.get(f'{_SHR_BASE}/data/{table}', params={**params, 'format': 'csv'},
                          headers={'x-api-key': _get_key()}, timeout=120) as resp:
            try:
                return _check(table, resp)
            except SharadarError as error:
                if error.kind != 'rate_limit' or attempt == _RATE_LIMIT_TRIES:
                    raise
                retry_after = resp.headers.get('Retry-After')
                wait = (float(retry_after) if retry_after else
                        int(resp.headers.get('X-RateLimit-Reset', time.time() + 60)) - time.time() + 1)
        time.sleep(max(wait, 1))


def _frame(raw: pd.DataFrame, fields: dict) -> pd.DataFrame:
    """Sharadar 返回值的共性，统一在这里处理，各下载函数之后按列名直接取：
    1. 没有数据时只有表头(或空表) —— 按 fields 补成空列；
    2. 日期是不带时区的日历日 —— 按美股表的时区解释(to_timezone_datetime)后取日期，不截字符串；
    3. 金额单位是百万美元(descriptions 表 unittype 'USD millions') —— 'musd' 列乘 1e6 换成美元。
    fields: 接口字段 → 'date' / 'num' / 'musd' / 'str'。
    """
    raw = raw.reindex(columns=list(fields))
    for col, kind in fields.items():
        if kind == 'date':
            raw[col] = to_timezone_datetime(raw[col], _US_TZ).dt.normalize()
        elif kind in ('num', 'musd'):
            raw[col] = pd.to_numeric(raw[col], errors='coerce') * (1e6 if kind == 'musd' else 1)
    return raw


def _to_shr_ticker(ts_code: str) -> str:
    """qteasy(FMP)代码 → Sharadar 代码：类别分隔符 '-' 换成 '.'(BRK-B → BRK.B)。"""
    return ts_code.replace('-', '.')


def _from_shr_ticker(ticker: str) -> str:
    """Sharadar 代码 → qteasy(FMP)代码：'.' 换成 '-'(BRK.B → BRK-B)。"""
    return ticker.replace('.', '-')


def _ticker_batches(codes: list) -> list:
    """多个代码(本库写法)放进一个 ticker 参数：最多 30 个、逗号连接最长 200 字符(超出返回 400，报错原文)，切批，返回 Sharadar 写法"""
    batches, batch = [], []
    for ticker in map(_to_shr_ticker, codes):
        if batch and (len(batch) == 30 or len(','.join(batch + [ticker])) > 200):
            batches.append(batch)
            batch = []
        batch.append(ticker)
    return batches + [batch] if batch else batches


def _shr_code_events(start: str, end: str, codes: list = None) -> pd.DataFrame:
    """actions 里的改代码、改名、退市 → _history_rows 的事件表(ticker, date, kind, old, new；代码为本库写法)，[start, end] 左右闭。
    ticker 是 Sharadar 现在的代码(来源把历史挪到它下面)；改代码、改名各 from/to 两行，按(代码, 日期)合成一行，缺一边的
    是数据源的脏数据，丢弃并警告；新旧相同的不是变化，不要。给 codes(本库写法)时分批只拉这些代码，否则拉全市场。"""
    kinds = 'tickerchangefrom,tickerchangeto,namechangefrom,namechangeto,delisted'
    raws = []
    for batch in _ticker_batches(codes) if codes is not None else [None]:
        tickers = {} if batch is None else {'ticker': ','.join(batch)}
        raws.append(guard('actions', dict(start=start, end=end),
                          lambda start, end: _shr_get('actions', action=kinds, **tickers, **{'from': start, 'to': end}),
                          fmt='%Y-%m-%d'))
    raw = _frame(pd.concat(raws, ignore_index=True) if raws else pd.DataFrame(),
                 {'date': 'date', 'action': 'str', 'ticker': 'str', 'contraticker': 'str', 'contraname': 'str'})
    if raw['date'].isna().any():   # 日期缺失是数据源的脏数据：丢弃并警告
        warnings.warn(f'sharadar actions code/name change: dropped {raw["date"].isna().sum()} records without date')
        raw = raw[raw['date'].notna()]
    out = []
    for kind, old, new, col in (('code', 'tickerchangefrom', 'tickerchangeto', 'contraticker'),
                                ('name', 'namechangefrom', 'namechangeto', 'contraname')):
        part = raw[raw['action'].isin([old, new])]
        if part.empty:
            continue
        pair = (part.pivot_table(index=['ticker', 'date'], columns='action', values=col, aggfunc='first')
                .reindex(columns=[old, new]).reset_index())
        bad = pair[old].isna() | pair[new].isna()
        if bad.any():
            warnings.warn(f'sharadar actions {old}/{new}: dropped {bad.sum()} records without both sides: '
                          f'{sorted(set(pair.loc[bad, "ticker"]))[:5]}')
        pair = pair[~bad & (pair[old] != pair[new])]
        out.append(pd.DataFrame({'ticker': pair['ticker'], 'date': pair['date'], 'kind': kind,
                                 'old': pair[old], 'new': pair[new]}))
    gone = raw[raw['action'] == 'delisted']
    out.append(pd.DataFrame({'ticker': gone['ticker'], 'date': gone['date'], 'kind': 'delist', 'old': None, 'new': None}))
    res = pd.concat(out, ignore_index=True)
    res['ticker'] = res['ticker'].map(_from_shr_ticker)
    code = res['kind'] == 'code'
    res.loc[code, 'old'] = res.loc[code, 'old'].map(_from_shr_ticker)
    res.loc[code, 'new'] = res.loc[code, 'new'].map(_from_shr_ticker)
    return res


def _shr_securities(codes: list) -> pd.DataFrame:
    """tickers 表里这些代码(本库写法)的 stocks 行 → index 本库代码，列 list_date(最早价格日)、name、delist_date(已退市的最后
    价格日，在交易的为空)。同一代码在交易的优先，都退市了取最后价格日最晚的。Sharadar stocks 不收的(优先股、权证、票据)、
    还没有价格的不返回。分批(每只 ≤5 行：stocks、fundamentals 等各一行)。"""
    raws = [guard('tickers', dict(), lambda: _shr_get('tickers', ticker=','.join(batch))) for batch in _ticker_batches(codes)]
    raw = pd.concat(raws, ignore_index=True) if raws else pd.DataFrame(columns=['table'])
    raw = _frame(raw[raw['table'] == 'stocks'], {'ticker': 'str', 'name': 'str', 'isdelisted': 'str', 'firstpricedate': 'date',
                                                  'lastpricedate': 'date'}).dropna(subset=['firstpricedate'])
    live = raw[raw['isdelisted'] == 'N']
    if live['ticker'].duplicated().any():
        raise RuntimeError(f'sharadar tickers: more than one live stock for {sorted(set(live.loc[live["ticker"].duplicated(), "ticker"]))}')
    raw = raw.sort_values(['isdelisted', 'lastpricedate'], ascending=[True, False]).drop_duplicates('ticker')
    return pd.DataFrame({'list_date': raw['firstpricedate'].values, 'name': raw['name'].values,
                         'delist_date': raw['lastpricedate'].where(raw['isdelisted'] == 'Y').values},
                        index=raw['ticker'].map(_from_shr_ticker).values)


def us_basic_rows(snapshot: pd.DataFrame) -> pd.DataFrame:
    """按 Sharadar 算 us_stock_basic 要写回的行(代码、名称历史，见 _history_rows)。snapshot：今天的股票池(本库代码 + 属性列)。

    股票池里本地没有现在行的代码：查 tickers 得上市日、名称，再拉它的全部改代码、改名历史倒推出各行(Sharadar stocks 不收的
    不加)；本地已有的：拉最近一段全市场的改代码、改名、退市套用，从本地最晚的起止日往前推 lookback 天起(Sharadar 事后补登)。
    """
    from qteasy import QT_DATA_SOURCE
    lookback = 30
    columns = get_built_in_table_schema('us_stock_basic')[0]
    stored = QT_DATA_SOURCE.read_table_data('us_stock_basic', primary_key_in_index=False).reindex(columns=columns)
    today = pd.Timestamp.now(tz=_US_TZ).strftime('%Y-%m-%d')
    new_codes = sorted(set(snapshot['ts_code']) - set(stored.loc[stored['end_date'].isna(), 'ts_code']))
    info = _shr_securities(new_codes) if new_codes else pd.DataFrame(columns=['list_date', 'name'])
    if len(new_codes) > len(info):
        logger_core.info(f'us_stock_basic: {len(new_codes) - len(info)} codes not live stocks in sharadar, not added: '
                         f'{sorted(set(new_codes) - set(info.index))[:10]}')
    none = pd.DataFrame(columns=['ticker', 'date', 'kind', 'old', 'new'])
    new_events = _shr_code_events('1900-01-01', today, list(info.index)) if len(info) else none
    if stored.empty:
        events = none
    else:
        last = pd.to_datetime(pd.concat([stored['start_date'], stored['end_date']])).max()
        events = _shr_code_events((last - pd.Timedelta(days=lookback)).strftime('%Y-%m-%d'), today)
    return _history_rows(stored, events, info, new_events, snapshot.set_index('ts_code'))


# ---- us_stock_basic 的代码、名称历史：一行 = 一只证券用某个代码、某个名称的一段时间，主键(代码, 起始日)；
# 同一只证券各行的现代码、上市日相同。数据表按下载时的代码存、永不挪，读的时候按这张表拼(tools/database_api/kline.py)。

_KIND_ORDER = {'code': 0, 'name': 1, 'delist': 2}   # 同一天先改代码再改名：改名落在改代码新开的行上，不必改主键


def _as_dates(rows: pd.DataFrame) -> pd.DataFrame:
    """起止日、上市日统一成 Timestamp(数据库读出来可能是 date)"""
    return rows.assign(**{c: pd.to_datetime(rows[c], format='mixed') for c in ('start_date', 'end_date', 'list_date')})


def _history_rows(stored: pd.DataFrame, events: pd.DataFrame, new_info: pd.DataFrame, new_events: pd.DataFrame,
           attrs: pd.DataFrame) -> pd.DataFrame:
    """把数据源的事件、新证券并进基本信息表，返回要写回的行(改过的和新加的)，列同 stored。

    stored:     本地全部行(含历史)，主键在列里；
    events:     一段时间里全市场的事件：ticker(数据源现在的代码，来源把历史挪到它下面)、date、kind(code/name/delist)、
                old、new(改代码为代码，改名为名称)；只用本地在跟的证券的；
    new_info:   本地没有现在行、数据源收了的代码 → list_date、name，index 为代码；
    new_events: new_info 各代码的全部历史事件，格式同 events；
    attrs:      今天股票池的属性(index 代码)，就地更新现在的行，不开新行；名称以事件为准，不在这里更新。
    任何一天一个代码只属于一只证券；事件与本地对不上(顺序颠倒、改代码撞上别的证券)时报错，不写。
    """
    columns = list(stored.columns)
    rows = _as_dates(stored).to_dict('records')
    changed = set()
    pending, build = [events], []
    stored_live = {r['ts_code']: r['list_date'] for r in rows if pd.isna(r['end_date'])}

    for code, info in new_info.iterrows():
        hist = new_events[new_events['ticker'] == code]
        olds = hist.loc[hist['kind'] == 'code', 'old']
        if any(stored_live.get(c) == info['list_date'] for c in olds):   # 本地还以旧代码在跟(上市日相同，是同一只)：
            pending.append(hist)                                         # 数据源事后才登记的改代码，按事件处理
        else:
            build.append((code, info, hist))

    events = pd.concat([e for e in pending if not e.empty], ignore_index=True) if any(not e.empty for e in pending) \
        else pd.DataFrame(columns=['ticker', 'date', 'kind', 'old', 'new'])
    events = (events.drop_duplicates(['ticker', 'date', 'kind', 'old', 'new'])
              .assign(order=lambda e: e['kind'].map(_KIND_ORDER)).sort_values(['date', 'order'], kind='stable'))
    for ticker, group in events.groupby('ticker', sort=False):
        # 这串事件经过的代码从新往旧找本地现在的行：套用过的停在新代码上，没套用的停在旧代码上；
        # 同一代码当天被别的证券接手(BAM 2022-12-12)时，从新往旧不会认错
        steps = group.loc[group['kind'] == 'code', ['new', 'old']].to_numpy()[::-1].ravel()
        i = next((j for c in dict.fromkeys([ticker, *steps]) if (j := _live_row(rows, c)) is not None), None)
        if i is not None:
            _apply_events(rows, i, group, changed)

    for code, info, hist in build:   # 新证券最后加：它可能接手当天刚被改走的代码(BAM 2022-12-12)
        first = len(rows)
        rows.extend(_build_rows(code, info, hist, columns, attrs))
        changed.update(range(first, len(rows)))

    attr_cols = [c for c in attrs.columns if c in columns and c not in ('ts_code', 'name')]
    for i, r in enumerate(rows):
        if pd.isna(r['end_date']) and r['ts_code'] in attrs.index:
            new = attrs.loc[r['ts_code'], attr_cols]
            diff = [c for c in attr_cols if not (pd.isna(new[c]) and pd.isna(r[c])) and new[c] != r[c]]
            if diff:
                r.update({c: new[c] for c in diff})
                changed.add(i)

    _check_rows(rows)
    return pd.DataFrame([rows[i] for i in sorted(changed)], columns=columns)


def _live_row(rows: list, code: str):
    """code 现在的行的下标，没有返回 None"""
    hit = [i for i, r in enumerate(rows) if r['ts_code'] == code and pd.isna(r['end_date'])]
    if len(hit) > 1:
        raise RuntimeError(f'code history: {code} has {len(hit)} live rows')
    return hit[0] if hit else None


def _build_rows(code: str, info: pd.Series, hist: pd.DataFrame, columns: list, attrs: pd.DataFrame) -> list:
    """新证券：从现在的代码、名称按历史事件倒推出各行；最早一行从上市日起，上市日前的、同一天连发造成的空行不要。
    已退市的(info 的 delist_date 不空)最后一行截止到退市日，退市后的事件不管。"""
    delist = info.get('delist_date')
    segs, ts_code, name, end = [], code, info['name'], (None if pd.isna(delist) else delist)
    hist = hist[hist['kind'] != 'delist']
    if not pd.isna(delist):
        hist = hist[hist['date'] <= delist]
    hist = hist.assign(order=hist['kind'].map(_KIND_ORDER))
    for ev in hist.sort_values(['date', 'order'], kind='stable').iloc[::-1].itertuples():
        segs.append(dict(ts_code=ts_code, name=name, start_date=ev.date, end_date=end))
        end = ev.date - pd.Timedelta(days=1)
        if ev.kind == 'code':
            if ev.new != ts_code:
                raise RuntimeError(f'code history: {code} history breaks at {ev.date:%Y-%m-%d}: {ev.old}→{ev.new}, '
                                   f'expected →{ts_code}')
            ts_code = ev.old
        else:
            name = ev.old
    segs.append(dict(ts_code=ts_code, name=name, start_date=info['list_date'], end_date=end))
    segs = [s for s in segs if pd.isna(s['end_date']) or s['end_date'] >= max(s['start_date'], info['list_date'])]
    segs[-1]['start_date'] = info['list_date']
    base = dict.fromkeys(columns)
    live = {c: attrs.loc[code, c] for c in attrs.columns if c in columns and c not in ('ts_code', 'name')} \
        if code in attrs.index else {}
    return [{**base, **(live if pd.isna(s['end_date']) else {}), **s, 'cur_code': code, 'list_date': info['list_date']}
            for s in segs]


def _apply_events(rows: list, i: int, group: pd.DataFrame, changed: set):
    """一只证券(现在的行下标 i)按日期顺序套用事件；已套用过的(重跑、窗口重叠)跳过"""
    key = (rows[i]['cur_code'], rows[i]['list_date'])
    for ev in group.itertuples():
        members = [j for j, r in enumerate(rows) if (r['cur_code'], r['list_date']) == key]
        live = [j for j in members if pd.isna(rows[j]['end_date'])]
        if ev.kind == 'code' and any(rows[j]['ts_code'] == ev.new and rows[j]['start_date'] == ev.date for j in members):
            continue
        if ev.kind == 'name' and any(rows[j]['name'] == ev.new and rows[j]['start_date'] == ev.date for j in members):
            continue
        if not live:   # 退市后的事件不管：Sharadar 把退市证券的代码让给别人时给它改名(SUPN → SUPN1 2026-11-02)
            continue
        r = rows[live[0]]
        if ev.date < r['start_date'] or (ev.kind == 'code' and ev.date == r['start_date']):
            raise RuntimeError(f'code history: {r["ts_code"]} {ev.kind} on {ev.date:%Y-%m-%d} is not after its live row '
                               f'(from {r["start_date"]:%Y-%m-%d}); fix by hand')
        if ev.kind == 'delist':
            r['end_date'] = ev.date
            changed.add(live[0])
            continue
        if ev.kind == 'code':
            if r['ts_code'] != ev.old:
                raise RuntimeError(f'code history: {ev.old}→{ev.new} on {ev.date:%Y-%m-%d}, but live code is {r["ts_code"]}')
            if _live_row(rows, ev.new) is not None:
                raise RuntimeError(f'code history: {ev.old}→{ev.new} on {ev.date:%Y-%m-%d}, but {ev.new} is live '
                                   f'for another security')
        if ev.date == r['start_date']:   # 同一天改代码后又改名：改在新开的行上
            r['name'] = ev.new
            changed.add(live[0])
            continue
        r['end_date'] = ev.date - pd.Timedelta(days=1)
        rows.append({**r, 'start_date': ev.date, 'end_date': None,
                     **({'ts_code': ev.new} if ev.kind == 'code' else {'name': ev.new})})
        changed.update([live[0], len(rows) - 1])
        if ev.kind == 'code':
            for j in members + [len(rows) - 1]:
                rows[j]['cur_code'] = ev.new
                changed.add(j)
            key = (ev.new, key[1])


def _check_rows(rows: list):
    """1. 同一代码的各段不重叠：任何一天一个代码只属于一只证券；
    2. 代码被重用时，新证券的上市日要晚于老证券用这个代码的最后一天：数据源把新证券改用这个代码之前的历史也放在
       这个代码下，上市日早了，补历史就会覆盖老证券存在这个代码下的数据。违反时报错，手动处理。"""
    df = pd.DataFrame(rows, columns=['ts_code', 'start_date', 'end_date', 'cur_code', 'list_date'])
    df = df.sort_values(['ts_code', 'start_date'])
    prev = df.groupby('ts_code').shift()
    after = df.duplicated('ts_code')
    overlap = after & (prev['end_date'].isna() | (prev['end_date'] >= df['start_date']))
    reused = after & ((prev['cur_code'] != df['cur_code']) | (prev['list_date'] != df['list_date']))
    bad = df[overlap | (reused & (df['list_date'] <= prev['end_date']))]
    if not bad.empty:
        raise RuntimeError(f'code history: rows of the same code overlap, or a reused code\'s new security listed before '
                           f'the old one left it: {sorted(set(bad["ts_code"]))[:10]}')


def _local_codes():
    """本地 us_stock_basic 的代码：Sharadar 写法 → 本库写法。"""
    from qteasy import QT_DATA_SOURCE
    basic = QT_DATA_SOURCE.read_table_data('us_stock_basic')
    codes = {_to_shr_ticker(c): c for c in basic[basic['end_date'].isna()].index.get_level_values('ts_code')}   # 只要现在的行
    if not codes:
        raise RuntimeError('filtered by us_stock_basic, which is empty')
    return codes


def _shr_by_ticker(table: str, ts_code: str, start: str, end: str, fields: dict) -> pd.DataFrame:
    """逐股按 [start, end] 拉一张 Sharadar 表，原样返回(键名换成 ts_code / trade_date)。"""
    start = regulate_date_format(start, force_format='date') if start else None
    end = regulate_date_format(end, force_format='date') if end else None
    raw = guard(table, dict(ts_code=_to_shr_ticker(ts_code), start=start, end=end),
                lambda ts_code, start, end: _shr_get(table, ticker=ts_code, **{'from': start, 'to': end}),
                fmt='%Y-%m-%d')
    raw = _frame(raw, {'date': 'date', **fields})
    if raw['date'].isna().any():
        warnings.warn(f'sharadar {table} {ts_code}: {raw["date"].isna().sum()} rows without date dropped')
        raw = raw.dropna(subset=['date'])
    if raw.empty:
        return pd.DataFrame()
    return raw.rename(columns={'date': 'trade_date'}).assign(ts_code=ts_code)[['ts_code', 'trade_date', *fields]]


def us_stock_daily(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """美股日线(Sharadar stocks)，[start, end] 左右闭。
    原始价(closeunadj)、全复权(closeadj)只给收盘；closeunadj 是当天的真实收盘(文档：不按拆股、分红、分拆调整)；
    开高低收量按之后的拆股调整过(文档 FAQ)，以后再拆股还会变，乘本地 us_split 之后的拆股换回当天的值：价格乘、成交量除，写入后不改。
    不用 closeunadj ÷ close：两者只给 3 位小数，低价股的比值偏离拆股比例可达 0.56%(RGC)；5 年 166 万行的比值都在舍入内等于表里的拆股连乘。
    调整后只剩几毛钱的(大比例合股的 RGC、MAAS、BVC)乘回后误差可达 0.02，最高价取开高收的最大、最低价取开低收的最小。
    套餐只有滚动 5 年；没有这个代码、次要类别时接口返回空表。"""
    if ts_code is None:
        return pd.DataFrame()
    raw = _shr_by_ticker('stocks', ts_code, start, end,
                         {c: 'num' for c in ('open', 'high', 'low', 'close', 'volume', 'closeunadj')})
    if raw.empty:
        return raw
    r = _later_splits(raw.rename(columns={'trade_date': 'date'}), _local_splits(ts_code))
    o, h, l, c = raw['open'] * r, raw['high'] * r, raw['low'] * r, raw['closeunadj']
    return pd.DataFrame({'ts_code': ts_code, 'trade_date': raw['trade_date'], 'open': o,
                         'high': np.maximum.reduce([o, h, c]), 'low': np.minimum.reduce([o, l, c]),   # 乘回后舍入误差可越过真实收盘(RGC)
                         'close': c, 'vol': raw['volume'] / r})


def us_stock_indicator(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """美股每日估值指标(Sharadar daily)，[start, end] 左右闭；总股本 = 总市值 / 本地 us_stock_daily 当日收盘价(不复权)。

    市值口径：拆股当天调整；财报股数在 10-Q/10-K 申报日切换(无未来函数)；多类股按全部类别折算合计，一家公司只在主类别
    代码下有行(GOOG、BF-A 这类次要类别返回空)；分拆不往回除；ADR 按 ADS 份数(与 ADR 股价同口径)。
    pe、ps 用最近 4 个季度合计(AAPL 实测)，存 pe_ttm、ps_ttm(同港股 hk_indicators)；ev = 市值 + 债务 − 现金。
    套餐只有滚动 5 年，更早的不返回。区间里没有交易日、Sharadar 没有这个代码、次要类别时，接口返回空表，函数返回空。
    流通股本、换手率没有，留空。
    """
    if ts_code is None:
        return pd.DataFrame()
    fields = {'date': 'date', 'marketcap': 'musd', 'ev': 'musd', 'pe': 'num', 'pb': 'num', 'ps': 'num',
              'evebit': 'num', 'evebitda': 'num'}   # 除 ticker、lastupdated(Sharadar 自己的维护日期，不是这只股票的数据)外的全部字段
    start = regulate_date_format(start, force_format='date') if start else None
    end = regulate_date_format(end, force_format='date') if end else None
    raw = guard('daily', dict(ts_code=_to_shr_ticker(ts_code), start=start, end=end),
                lambda ts_code, start, end:
                _shr_get('daily', ticker=ts_code, **{'from': start, 'to': end}),
                fmt='%Y-%m-%d')
    raw = _frame(raw, fields)
    if raw['date'].isna().any():
        warnings.warn(f'sharadar daily {ts_code}: {raw["date"].isna().sum()} rows without date dropped')
        raw = raw.dropna(subset=['date'])
    if raw.empty:
        return pd.DataFrame()
    res = pd.DataFrame({
        'ts_code':    ts_code,
        'trade_date': raw['date'].values,
        'total_mv':   raw['marketcap'].values,
        'ev':         raw['ev'].values,
        'pe_ttm':     raw['pe'].values,
        'pb':         raw['pb'].values,
        'ps_ttm':     raw['ps'].values,
        'ev_ebit':    raw['evebit'].values,
        'ev_ebitda':  raw['evebitda'].values,
    })
    from qteasy import QT_DATA_SOURCE
    daily = QT_DATA_SOURCE.read_table_data('us_stock_daily', shares=ts_code, start=start, end=end,
                                           primary_key_in_index=False)
    if not daily.empty:
        close = daily.assign(trade_date=pd.to_datetime(daily['trade_date'])).set_index('trade_date')['close']
        res['total_share'] = res['total_mv'] / res['trade_date'].map(close).astype('float64')
    return res


def _shr_actions(kinds: tuple, start: str, end: str = None) -> pd.DataFrame:
    """actions 全市场按 [start, end] 拉指定几类(不传 end 拉到今天)，只留 us_stock_basic 里的代码，加一列本库代码 ts_code。
    请求一律带 ABCD 用到的全部几类、拉回来再筛，各表的请求一模一样，开了请求缓存时只真发一次。"""
    every = ('split', 'dividend', 'spinoff', 'spinoffdividend')
    start = regulate_date_format(start, force_format='date')
    end = regulate_date_format(end, force_format='date') if end else pd.Timestamp.now(tz=_US_TZ).strftime('%Y-%m-%d')
    raw = guard('actions', dict(start=start, end=end),
                lambda start, end: _shr_get('actions', action=','.join(every), **{'from': start, 'to': end}),
                fmt='%Y-%m-%d')
    raw = _frame(raw, {'date': 'date', 'action': 'str', 'ticker': 'str', 'value': 'num', 'contraticker': 'str'})
    raw = raw[raw['action'].isin(kinds)]
    codes = _local_codes()
    raw = raw[raw['ticker'].isin(codes)]
    dirty = raw['date'].isna() | raw['value'].isna()
    if dirty.any():   # 日期、数值缺失是数据源自己的脏数据：丢弃并警告，不报错
        warnings.warn(f'sharadar actions {kinds}: dropped {dirty.sum()} records without date/value: '
                      f'{sorted(set(raw.loc[dirty, "ticker"]))[:5]}')
        raw = raw[~dirty]
    return raw.assign(ts_code=raw['ticker'].map(codes)).reset_index(drop=True)


def _later_splits(rows: pd.DataFrame, spl: pd.DataFrame) -> np.ndarray:
    """rows 每行(ts_code, date)之后这只股票全部拆股比例的连乘，当天的不算。
    Sharadar 的分红金额、分拆比例和价值、财报股数都按事件之后的拆股调整过(文档)，以后再拆股还会变，乘(除)以它换回当时的值。
    spl 只传 split：ADR 比例变化(adrratiosplit)时 ADS 价不变，Sharadar 不调整(HMC 2023-10、SMFG 2024-10 实测)。"""
    by_code = dict(list(spl.groupby('ts_code')))
    out = []
    for code, t in zip(rows['ts_code'], rows['date']):
        g = by_code.get(code)
        out.append(1.0 if g is None else g.loc[g['date'] > t, 'value'].prod())
    return np.array(out, dtype='float64')


def us_split(start: str = None, end: str = None) -> pd.DataFrame:
    """A 事件表：Sharadar split，日期在 [start, end] 内，照表写入，同日多行相乘；上市前的拆股也照存。
    adrratiosplit 不写：ADR 换比例那天 ADS 价不变(HMC 2023-10、SMFG 2024-10)；ADS 跟着拆的另有一行 split(EDU 2022-04、VEON 2023-03)，
    两行都乘就抵消了拆股。不按复权价核对：只读 split 行与核对后的结果相同(4 年 93/93)。
    比例照存在 numerator、denominator 为 1：公式定的比例本身就是小数(TRI 2023-06 合股 0.963957、SCCO 2024-05 送股 1.0104)。"""
    spl = _shr_actions(('split',), start, end)
    dirty = spl['value'] <= 0
    if dirty.any():   # 比例不为正是数据源自己的脏数据：丢弃并警告
        warnings.warn(f'sharadar actions split: dropped {dirty.sum()} records with value <= 0: {sorted(set(spl.loc[dirty, "ticker"]))[:5]}')
        spl = spl[~dirty]
    if spl.empty:
        return pd.DataFrame()
    res = spl.groupby(['ts_code', 'date'], as_index=False)['value'].prod()
    return pd.DataFrame({'ts_code': res['ts_code'], 'ex_date': res['date'], 'numerator': res['value'], 'denominator': 1.0,
                         'split_type': 'split'})


def us_dividend(start: str = None, end: str = None) -> pd.DataFrame:
    """B 事件表：Sharadar dividend，除息日在 [start, end] 内，金额乘回之后的拆股得到当时的每股分红，同日多笔合计，照表写入。
    不按复权价改：同一时刻的复权价按表算，两者一致，复权价发现不了表错。Sharadar 事后会改表(AQN 2025-12-31 由 0.13 改为 0.065)，以下载时为准。
    ADR 是每份 ADS 的金额，与 ADS 价格同口径。单位按文档是美元，个别加拿大公司实为加元，复权价也用的同一个数，只靠 Sharadar 分辨不出，照存。
    之后的拆股读本地 us_split(依赖它先下到今天)，不再从 actions 拉到今天。
    公告、登记、派息日 Sharadar 没有，留空。"""
    dv = _shr_actions(('dividend',), start, end)
    if dv.empty:
        return pd.DataFrame()
    dv = dv.assign(value=dv['value'] * _later_splits(dv, _local_splits()))
    dv = dv.groupby(['ts_code', 'date'], as_index=False)['value'].sum()
    return pd.DataFrame({'ts_code': dv['ts_code'], 'ex_date': dv['date'], 'cash_div_tax': dv['value'],
                         'ann_date': pd.NaT, 'record_date': pd.NaT, 'pay_date': pd.NaT})


def us_spinoff(start: str = None, end: str = None) -> pd.DataFrame:
    """C 事件表：Sharadar spinoff(每股配发子公司股数)和 spinoffdividend(每股价值)按(除权日, 子公司)合一行，除权日在 [start, end] 内。
    两者都乘回之后的拆股(读本地 us_split)；同日的拆股不乘，价值按拆股后的股算，与复权价一致(HON 2026-06-29 合股 1:2 同时配 HONA，价值 221)。
    5 年 53 次与复权价全部一致；ALKS、UHAL 各一行没有价值，复权价也没反应，照存。"""
    sp = _shr_actions(('spinoff', 'spinoffdividend'), start, end)
    if sp['contraticker'].isna().any():   # 不知道分出的是哪家：数据源的脏数据，丢弃并警告
        warnings.warn(f'sharadar actions spinoff: dropped {sp["contraticker"].isna().sum()} records without contraticker: '
                      f'{sorted(set(sp.loc[sp["contraticker"].isna(), "ticker"]))[:5]}')
        sp = sp.dropna(subset=['contraticker'])
    if sp.empty:
        return pd.DataFrame()
    sp = sp.assign(value=sp['value'] * _later_splits(sp, _local_splits()))
    p = sp.pivot_table(index=['ts_code', 'date', 'contraticker'], columns='action', values='value', aggfunc='first') \
        .reindex(columns=['spinoff', 'spinoffdividend']).reset_index()
    return pd.DataFrame({'ts_code': p['ts_code'], 'ex_date': p['date'],
                         'spin_code': p['contraticker'].str.replace('.', '-', regex=False),
                         'ratio': p['spinoff'], 'value': p['spinoffdividend']})


def _local_splits(ts_code: str = None) -> pd.DataFrame:
    """本地 us_split(照表存的 Sharadar split) → _later_splits 用的 ts_code、date、value；不传代码读全部。"""
    from qteasy import QT_DATA_SOURCE
    local = QT_DATA_SOURCE.read_table_data('us_split', shares=ts_code, primary_key_in_index=False)
    if local.empty:
        return pd.DataFrame(columns=['ts_code', 'date', 'value'])
    return pd.DataFrame({'ts_code': local['ts_code'], 'date': pd.to_datetime(local['ex_date']),
                         'value': local['numerator'] / local['denominator']})


def _us_filings(raw: pd.DataFrame, spl: pd.DataFrame) -> pd.Series:
    """fundamentals ARQ/ARY 的行(已加 ts_code) → 每个(ts_code, 申报日)的总股本：sharesbas × sharefactor 除以申报日之后的拆股换回当时的值。
    同一申报日多行取最后一行；缺申报日或股数是数据源的脏数据，丢弃并警告。spl：_local_splits 的拆股。
    ADR 的 sharefactor(每股原股折几份 ADS)接口只给 3 位小数(BSAC 1/400 给 0.003，LTM 1/2000 给 0.001)；同一行的 marketcap
    = sharesbas × price × 准确的 sharefactor，反推的四舍五入到 3 位就是接口的值(5 年 60 只 1775 行全部如此)、
    且与接口的值相差超过 price 的舍入 → 用反推的。
    上市前的财报没有 price、marketcap，照接口的值。"""
    raw = _frame(raw, {'ts_code': 'str', 'date': 'date', 'sharesbas': 'num', 'sharefactor': 'num', 'price': 'num', 'marketcap': 'num'})
    dirty = raw[['ts_code', 'date', 'sharesbas', 'sharefactor']].isna().any(axis=1)
    if dirty.any():
        warnings.warn(f'sharadar fundamentals: dropped {dirty.sum()} rows without date/shares: '
                      f'{sorted(set(raw.loc[dirty, "ts_code"]))[:5]}')
        raw = raw[~dirty]
    later = pd.Series(_later_splits(raw, spl), index=raw.index)
    exact = raw['marketcap'] / (raw['sharesbas'] * raw['price'])
    noise = exact * 0.0005 / raw['price']   # price 只给 3 位小数
    use = (raw['sharefactor'] != 1) & ((exact.round(3) - raw['sharefactor']).abs() < 1e-9) & ((exact - raw['sharefactor']).abs() > noise)
    factor = exact.where(use, raw['sharefactor'])
    share = raw['sharesbas'] * factor / later
    return share.groupby([raw['ts_code'], raw['date']]).last()


def us_equity_change(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """D 事件表(与 hk_equity_change 同一张表的形式)：总股本每变一次一行，变动日在 [start, end] 内；每日股本 = 不晚于当天的最新一行。

    Sharadar 的市值 = 原始价 × 这里的股本(文档：sharesbas × 价格 × sharefactor；5 年 174 只抽样逐日一致)，股本只在两种日子变：
        财报：10-Q/10-K 申报日(ARQ)，只交 20-F 年报的外国公司没有 ARQ，用年度的 ARY(同一申报日两者股数相同)；sharesbas × sharefactor 除以申报日之后的拆股换回当时的值；增发、回购、行权只在这里体现
        拆股：本地 us_split 那天，上一行 × 比例；与申报日同一天的，申报的股数已是拆后的
    多类股合计、ADR 按 ADS 份数，与市值同口径；分拆不改股数。
    区间里第一份财报之前有拆股时，基数是区间前最后一份财报(同一次请求从文档的历史起点查起)，连同它和之间的拆股行一起写回；
    之前没有财报的不写拆股行：上市前的拆股，或订阅窗口之前的财报拉不到；拆股前本来没有股数，之后的第一份财报已是拆后的。
    """
    if ts_code is None:
        return pd.DataFrame()
    history = '1998-01-01'       # 文档 History January 1998
    code = _to_shr_ticker(ts_code)
    start = regulate_date_format(start, force_format='date') if start else None
    end = regulate_date_format(end, force_format='date') if end else None

    spl = _local_splits(ts_code)
    ratio = spl.groupby('date')['value'].prod() if not spl.empty else pd.Series(dtype='float64', index=pd.DatetimeIndex([]))
    split = ratio[(ratio.index >= pd.Timestamp(start)) & (ratio.index <= pd.Timestamp(end))]
    raw = guard('fundamentals', dict(ts_code=code, start=history, end=end),
                lambda ts_code, start, end:
                _shr_get('fundamentals', ticker=ts_code, dimension='ARQ,ARY', **{'from': start, 'to': end}),
                fmt='%Y-%m-%d').assign(ts_code=ts_code)
    if not raw.empty:
        day = pd.to_datetime(raw['date'])
        prior, raw = raw[day < pd.Timestamp(start)], raw[day >= pd.Timestamp(start)]
        first = pd.to_datetime(raw['date']).min() if not raw.empty else pd.NaT
        if not split.empty and not split.index.min() >= first and not prior.empty:
            raw = pd.concat([prior[prior['date'] == prior['date'].max()], raw], ignore_index=True)
    if raw.empty:
        return pd.DataFrame()
    filing = _us_filings(raw, spl).droplevel(0)
    split = ratio[(ratio.index >= filing.index.min()) & (ratio.index <= pd.Timestamp(end))]
    rows, cur = [], np.nan
    for day in sorted(set(filing.index) | set(split.index)):
        if day in filing.index:
            cur, reason = filing[day], '财报+拆股' if day in split.index else '财报'
        else:
            cur, reason = cur * split[day], '拆股'
        rows.append((day, reason, cur))
    res = pd.DataFrame(rows, columns=['change_date', 'change_reason', 'total_share'])
    res.insert(0, 'ts_code', ts_code)
    return res


def us_equity_change_latest(start: str = None, end: str = None) -> pd.DataFrame:
    """D 事件表日更专用：申报日在 [start, end] 内的新财报直接算股本；下面两种股票交给 us_equity_change 逐股重算：
        老财报被改：申报日在 start 之前、lastupdated(Sharadar 最后修改这一行的日期)在 [start, end] 内(事后更正)，从被改的申报日起
        有拆股：区间里本地 us_split 有拆股，拆股行要用上一行，从 start 起
    区间超过 30 天报错，整张清单退到逐股行(全量下载走逐股行)。
    """
    max_days = 30                # 日更专用的区间上限
    history = '1998-01-01'       # 老财报申报日的下限：文档 History January 1998；不传 from 时接口默认只给一年内申报的
    start = regulate_date_format(start, force_format='date') if start else None
    end = regulate_date_format(end, force_format='date') if end else None
    if not (start and end) or pd.Timestamp(end) - pd.Timestamp(start) > pd.Timedelta(days=max_days):
        raise RuntimeError(f'us_equity_change_latest is for daily updates, [{start}, {end}] exceeds {max_days} days')
    new = guard('fundamentals', dict(start=start, end=end),
                lambda start, end: _shr_get('fundamentals', dimension='ARQ,ARY', **{'from': start, 'to': end}),
                fmt='%Y-%m-%d')
    # 一天被改的行可超过单次上限，lastupdated 不可切；固定它，按申报日切
    fix = guard('fundamentals', dict(start=history, end=(pd.Timestamp(start) - pd.Timedelta(days=1)).strftime('%Y-%m-%d'),
                                     lu_start=start, lu_end=end),
                lambda start, end, lu_start, lu_end:
                _shr_get('fundamentals', dimension='ARQ,ARY', fields='ticker,date',
                         **{'from': start, 'to': end, 'lastupdated.gte': lu_start, 'lastupdated.lte': lu_end}),
                fmt='%Y-%m-%d')
    codes = _local_codes()
    new, fix = [df.assign(ts_code=df['ticker'].map(codes)).dropna(subset=['ts_code']) if not df.empty
                else pd.DataFrame(columns=['ts_code', 'date']) for df in (new, fix)]
    redo = pd.to_datetime(fix['date']).groupby(fix['ts_code']).min()
    from qteasy import QT_DATA_SOURCE
    local = QT_DATA_SOURCE.read_table_data('us_split', primary_key_in_index=False)
    if not local.empty:
        day = pd.to_datetime(local['ex_date'])
        hit = local.loc[(day >= pd.Timestamp(start)) & (day <= pd.Timestamp(end)), 'ts_code'].unique()
        redo = pd.concat([redo, pd.Series(pd.Timestamp(start), index=hit)]).groupby(level=0).min()
    plain = new[~new['ts_code'].isin(redo.index)]
    res = []
    if not plain.empty:
        filing = _us_filings(plain, _local_splits())
        res.append(pd.DataFrame({'ts_code': filing.index.get_level_values(0), 'change_date': filing.index.get_level_values(1),
                                 'change_reason': '财报', 'total_share': filing.values}))
    res += [us_equity_change(code, first.strftime('%Y-%m-%d'), end) for code, first in redo.items()]
    res = [df for df in res if not df.empty]
    return pd.concat(res, ignore_index=True) if res else pd.DataFrame()


def us_stock_adj_factor(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """美股除权比率(与 hk_stock_adj_factor 同一张表的形式)：只有事件日有行，adj_ratio = 当天 ÷ 前一天的复权倍数，
    复权因子 = 比率从任一起点往后累乘。没有基准日，所以不必从上市第一天算起，更早的事件以后补上也不改已有的行。

    只读本地真实原始价 us_stock_daily 和三张事件表，公式同 Sharadar 的复权价：
    拆股 r(拆后 ÷ 拆前)，分红和分拆价值 1 + 当天合计 ÷ 当天收盘，同一天相乘。非交易日的事件归到下一个交易日。
    本地第一天价格之前的事件(上市前的拆股)不影响收益，不写。
    """
    if ts_code is None:
        return pd.DataFrame()
    from qteasy import QT_DATA_SOURCE as ds
    raw = ds.read_table_data('us_stock_daily', shares=ts_code, primary_key_in_index=False)
    if raw.empty:
        return pd.DataFrame()
    close = raw.assign(trade_date=pd.to_datetime(raw['trade_date'])).set_index('trade_date')['close'].sort_index()

    def read(table):  # 事件归到下一个交易日；超出本地价格的不写
        df = ds.read_table_data(table, shares=ts_code, start=start, end=end, primary_key_in_index=False)
        if df.empty:
            return df
        date = pd.to_datetime(df['ex_date'])
        pos = close.index.searchsorted(date)
        keep = (pos < len(close)) & (date >= close.index[0])
        return df[keep].assign(day=close.index[pos[keep]])
    ratio = {}
    spl = read('us_split')
    for t, r in zip(spl['day'], spl['numerator'] / spl['denominator']) if not spl.empty else []:
        ratio[t] = ratio.get(t, 1.0) * r
    cash = [df.set_index('day')[col] for df, col in ((read('us_dividend'), 'cash_div_tax'), (read('us_spinoff'), 'value'))
            if not df.empty]
    for t, d in (pd.concat(cash).dropna().groupby(level=0).sum().items() if cash else []):
        if not (d > 0 and close[t] > 0):
            continue
        ratio[t] = ratio.get(t, 1.0) * (1 + d / close[t])
    if not ratio:
        return pd.DataFrame()
    res = pd.DataFrame(sorted(ratio.items()), columns=['trade_date', 'adj_ratio'])
    res.insert(0, 'ts_code', ts_code)
    return res
