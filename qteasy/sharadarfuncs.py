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
from qteasy import api_guard
from qteasy.utilfuncs import retry, regulate_date_format, to_timezone_datetime, keep_trade_days, later_factor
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


def _shr_securities(codes: list) -> pd.DataFrame:
    """tickers 表里这些代码(本库写法)的 stocks 行 → index 本库代码，列 list_date(最早价格日)、delist_date(已退市的最后
    价格日，在交易的为空)、related(用过的、相关的代码，本库写法)。同一代码在交易的优先，都退市了取最后价格日最晚的。
    Sharadar stocks 不收的(优先股、权证、票据)、还没有价格的不返回。分批(每只 ≤5 行：stocks、fundamentals 等各一行)。"""
    raws = [guard('tickers', dict(), lambda: _shr_get('tickers', ticker=','.join(batch))) for batch in _ticker_batches(codes)]
    raw = pd.concat(raws, ignore_index=True) if raws else pd.DataFrame(columns=['table'])
    raw = _frame(raw[raw['table'] == 'stocks'], {'ticker': 'str', 'isdelisted': 'str', 'firstpricedate': 'date',
                                                  'lastpricedate': 'date', 'relatedtickers': 'str'}).dropna(subset=['firstpricedate'])
    live = raw[raw['isdelisted'] == 'N']
    if live['ticker'].duplicated().any():
        raise RuntimeError(f'sharadar tickers: more than one live stock for {sorted(set(live.loc[live["ticker"].duplicated(), "ticker"]))}')
    raw = raw.sort_values(['isdelisted', 'lastpricedate'], ascending=[True, False]).drop_duplicates('ticker')
    return pd.DataFrame({'list_date': raw['firstpricedate'].values,
                         'delist_date': raw['lastpricedate'].where(raw['isdelisted'] == 'Y').values,
                         'related': [[_from_shr_ticker(t) for t in str(r).split()] if pd.notna(r) else []
                                     for r in raw['relatedtickers']]},
                        index=raw['ticker'].map(_from_shr_ticker).values)


def us_renames(start: str = None, end: str = None) -> dict:
    """旧代码 → 新代码，给 VTI 持仓换代码用(持仓更新滞后，改了名的还是旧代码)：本地 us_stock_basic 已接上的
    (旧代码没被别的证券接着用)，加上 actions 在 [start, end] 内的改代码(tickerchangefrom：ticker 新、contraticker 旧)；
    同一旧代码改过几次(代码被重用)，最近的一次为准。"""
    from qteasy import QT_DATA_SOURCE
    stored = QT_DATA_SOURCE.read_table_data('us_stock_basic', primary_key_in_index=False)
    renames = {}
    if not stored.empty:
        live = set(stored.loc[stored['end_date'].isna(), 'ts_code'])
        old = stored[stored['end_date'].notna() & (stored['ts_code'] != stored['cur_code']) & ~stored['ts_code'].isin(live)]
        renames = dict(zip(old['ts_code'], old['cur_code']))
    if start:
        if not end:
            raise ValueError('end is required')
        raw = guard('actions', dict(start=regulate_date_format(start, force_format='date'),
                                    end=regulate_date_format(end, force_format='date')),
                    lambda start, end: _shr_get('actions', action='tickerchangefrom', **{'from': start, 'to': end}),
                    fmt='%Y-%m-%d')
        raw = _frame(raw, {'date': 'date', 'ticker': 'str', 'contraticker': 'str'}).dropna(subset=['ticker', 'contraticker'])
        raw = raw.sort_values('date', kind='stable')   # 同一旧代码改过几次(代码被重用)：最近的一次为准
        renames.update(zip(raw['contraticker'].map(_from_shr_ticker), raw['ticker'].map(_from_shr_ticker)))
    return renames


def us_basic_rows(snapshot: pd.DataFrame) -> pd.DataFrame:
    """us_stock_basic 要写回的行：本地上次的样子和此刻找不同(_diff_rows)，中间发生过什么不管。snapshot：此刻的股票池
    (本库代码 + 属性列)。tickers 只查有变化嫌疑的代码：上次在池、此刻不在的，和股票池里新出现的、锁住后回来的。"""
    from qteasy import QT_DATA_SOURCE
    columns = get_built_in_table_schema('us_stock_basic')[0]
    stored = QT_DATA_SOURCE.read_table_data('us_stock_basic', primary_key_in_index=False).reindex(columns=columns)
    live, pool = set(stored.loc[stored['end_date'].isna() & (stored['in_pool'] == 'Y'), 'ts_code']), set(snapshot['ts_code'])
    asked = sorted((live - pool) | (pool - live))
    info = _shr_securities(asked) if asked else pd.DataFrame(columns=['list_date', 'delist_date', 'related'])
    point = pd.Timestamp.now(tz=_US_TZ).normalize().tz_localize(None)
    return _diff_rows(stored, info, snapshot.set_index('ts_code'), point)


# ---- us_stock_basic、hk_stock_basic 只记此刻的状态：一行 = 一只证券用某个代码的一段时间，主键(代码, 起始日)；同一只证券各行的现代码、上市日相同。
# 改代码才分行，名称等属性就地覆盖。写回后数据表里旧代码的行改成新代码(data_channels.move_renamed_codes)，新代码再全量重拉。

def _as_dates(rows: pd.DataFrame) -> pd.DataFrame:
    """起止日、上市日统一成 Timestamp(数据库读出来可能是 date)"""
    return rows.assign(**{c: pd.to_datetime(rows[c], format='mixed') for c in ('start_date', 'end_date', 'list_date')})


def _diff_rows(stored: pd.DataFrame, info: pd.DataFrame, attrs: pd.DataFrame, point: pd.Timestamp) -> pd.DataFrame:
    """上次(stored 的现在的行)和此刻(attrs 是此刻的股票池，info 是数据源查到的此刻状态：list_date、delist_date、related；
    美股是 Sharadar tickers，港股是理杏仁 hk/company，related 为空)找不同，返回要写回的行(改过的和新加的)，列同 stored。

    不在股票池的代码 c(锁住 = in_pool 为 N、全量标记清成 N，不下载，DOWNLOAD_DESIGN #10)：
      数据源里 c 还是同一只(上市日相同)：已退市 → 截止到最后交易日，之后不再下载；在交易 → 锁住；
      不是了(锁住的不查，也算)：在新出现的代码里找相关代码含 c、上市日相同的 n → 从此刻起改成 n(旧行截止到前一天，各行现代码改成 n)；
      找不到 → 锁住，上次在池的记一条警告(多半是改了代码、指数还没跟上新代码)，等新代码进股票池再接上。
    锁住后回到股票池的解锁，标记还是 N，下次全量。
    还在股票池里、info 里上市日变了的(代码换给了别的证券，如 0001 长实 → 长和)：旧行截止到新上市日前一天，按新出现的代码加一行，
    记一条警告；美股 info 只查消失的、新出现的和回来的，查不到在池里一直没动的。
    股票池里新出现、没被认领的代码各加一行，从上市日起(info 里没有的不加)；股票池里的现在的行就地覆盖名称等属性。
    新加的行在池、全量标记为空。任何一天一个代码只属于一只证券，违反时报错，不写。
    """
    columns = list(stored.columns)
    flags = columns[columns.index('in_pool') + 1:]   # 全量标记列：in_pool 之后的都是
    rows = _as_dates(stored).to_dict('records')
    changed = set()
    live = {r['ts_code']: i for i, r in enumerate(rows) if pd.isna(r['end_date'])}
    new = [n for n in attrs.index if n not in live and n in info.index]
    claimed, lost, swapped = set(), [], []

    def lock(i):
        if rows[i]['in_pool'] != 'N':
            rows[i].update({'in_pool': 'N', **dict.fromkeys(flags, 'N')})
            changed.add(i)

    for c, i in list(live.items()):
        r = rows[i]
        if c in attrs.index:
            if r['in_pool'] != 'Y':
                r['in_pool'] = 'Y'
                changed.add(i)
            if c in info.index and info.loc[c, 'list_date'] != r['list_date']:
                r['end_date'] = info.loc[c, 'list_date'] - pd.Timedelta(days=1)
                changed.add(i)
                new.append(c)
                swapped.append(c)
            continue
        if c in info.index and info.loc[c, 'list_date'] == r['list_date']:
            if pd.notna(info.loc[c, 'delist_date']):
                r['end_date'] = info.loc[c, 'delist_date']
                changed.add(i)
            else:
                lock(i)
            continue
        to = [n for n in new if n not in claimed and c in info.loc[n, 'related'] and info.loc[n, 'list_date'] == r['list_date']]
        if len(to) != 1:
            if r['in_pool'] == 'Y':
                lost.append(c)
            lock(i)
            continue
        claimed.add(to[0])
        key = (r['cur_code'], r['list_date'])
        r['end_date'] = point - pd.Timedelta(days=1)
        rows.append({**r, 'ts_code': to[0], 'start_date': point, 'end_date': None, 'in_pool': 'Y', **dict.fromkeys(flags)})
        changed.update([i, len(rows) - 1])
        for j, s in enumerate(rows):
            if (s['cur_code'], s['list_date']) == key:
                s['cur_code'] = to[0]
                changed.add(j)
    if swapped:
        logger_core.warning(f'basic: {swapped} stayed in the pool but the source now gives another list_date, '
                            f'taken as another security: old rows closed, new rows added')
    if lost:
        logger_core.warning(f'basic: {lost} left the pool and the source no longer has them as the same stock, '
                            f'and no new code claims them (code changed before the index caught up?): locked')

    for n in new:
        if n not in claimed:
            own = {c: attrs.loc[n, c] for c in attrs.columns if c in columns and c != 'ts_code'}
            delist = info.loc[n, 'delist_date']
            rows.append({**dict.fromkeys(columns), **own, 'ts_code': n, 'start_date': info.loc[n, 'list_date'],
                         'end_date': None if pd.isna(delist) else delist, 'cur_code': n, 'list_date': info.loc[n, 'list_date'],
                         'in_pool': 'Y'})
            changed.add(len(rows) - 1)

    attr_cols = [c for c in attrs.columns if c in columns and c != 'ts_code']
    for i, r in enumerate(rows):
        if pd.isna(r['end_date']) and r['ts_code'] in attrs.index:
            now = attrs.loc[r['ts_code'], attr_cols]
            diff = [c for c in attr_cols if not (pd.isna(now[c]) and pd.isna(r[c])) and now[c] != r[c]]
            if diff:
                r.update({c: now[c] for c in diff})
                changed.add(i)

    _check_rows(rows)
    return pd.DataFrame([rows[i] for i in sorted(changed)], columns=columns)


def _check_rows(rows: list):
    """0. 每行截止日不早于起始日；
    1. 同一代码的各段不重叠：任何一天一个代码只属于一只证券；
    2. 代码被重用时，新证券的上市日要晚于老证券用这个代码的最后一天：数据源把新证券改用这个代码之前的历史也放在
       这个代码下，上市日早了，补历史就会覆盖老证券存在这个代码下的数据。违反时报错，手动处理。"""
    df = pd.DataFrame(rows, columns=['ts_code', 'start_date', 'end_date', 'cur_code', 'list_date'])
    df = df.sort_values(['ts_code', 'start_date'])
    prev = df.groupby('ts_code').shift()
    after = df.duplicated('ts_code')
    overlap = after & (prev['end_date'].isna() | (prev['end_date'] >= df['start_date']))
    reused = after & ((prev['cur_code'] != df['cur_code']) | (prev['list_date'] != df['list_date']))
    bad = df[overlap | (reused & (df['list_date'] <= prev['end_date'])) | (df['end_date'] < df['start_date'])]
    if not bad.empty:
        raise RuntimeError(f'code history: a row ends before it starts, rows of the same code overlap, or a reused code\'s new security listed before '
                           f'the old one left it: {sorted(set(bad["ts_code"]))[:10]}')


def _local_codes():
    """本地 us_stock_basic 的代码：Sharadar 写法 → 本库写法。"""
    from qteasy import QT_DATA_SOURCE
    basic = QT_DATA_SOURCE.read_table_data('us_stock_basic')
    codes = {_to_shr_ticker(c): c for c in basic[basic['end_date'].isna() & (basic['in_pool'] == 'Y')].index.get_level_values('ts_code')}   # 只要现在的、在池的行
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


def _shr_market(table: str, start: str, end: str, fields: dict) -> pd.DataFrame:
    """全市场按 [start, end] 拉一张 Sharadar 表，只留本地 us_stock_basic 里在池的代码，返回列同 _shr_by_ticker。
    声明全量时报错：全量走逐股行(bulk 文件)。"""
    if api_guard.is_full():
        raise RuntimeError(f'sharadar {table} for the whole market is for daily updates, a full download goes per stock')
    start, end = [regulate_date_format(d, force_format='date') for d in (start, end)]
    raw = guard(table, dict(start=start, end=end),
                lambda start, end: _shr_get(table, **{'from': start, 'to': end}), fmt='%Y-%m-%d')
    raw = _frame(raw, {'date': 'date', 'ticker': 'str', **fields})
    if raw['date'].isna().any():
        warnings.warn(f'sharadar {table}: {raw["date"].isna().sum()} rows without date dropped')
        raw = raw.dropna(subset=['date'])
    raw = raw.assign(ts_code=raw['ticker'].map(_local_codes())).dropna(subset=['ts_code'])
    return raw.rename(columns={'date': 'trade_date'})[['ts_code', 'trade_date', *fields]].reset_index(drop=True)


def us_stock_daily(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """美股日线(Sharadar stocks)，[start, end] 左右闭。
    原始价(closeunadj)、全复权(closeadj)只给收盘；closeunadj 是当天的真实收盘(文档：不按拆股、分红、分拆调整)；
    开高低收量按之后的拆股调整过(文档 FAQ)，以后再拆股还会变，乘本地 us_split 之后的拆股换回当天的值：价格乘、成交量除，写入后不改；
    乘的因子存 split_factor，接口原值 = 开高低 ÷ 因子、成交量 × 因子(最高、最低被下面的舍入修正改过的行除外)。
    不用 closeunadj ÷ close：两者只给 3 位小数，低价股的比值偏离拆股比例可达 0.56%(RGC)；5 年 166 万行的比值都在舍入内等于表里的拆股连乘。
    调整后只剩几毛钱的(大比例合股的 RGC、MAAS、BVC)乘回后误差可达 0.02，最高价取开高收的最大、最低价取开低收的最小。
    套餐只有滚动 5 年；没有这个代码、次要类别时接口返回空表。不传代码拉全市场(日更，见 _shr_market)。"""
    fields = {c: 'num' for c in ('open', 'high', 'low', 'close', 'volume', 'closeunadj')}
    raw = _shr_by_ticker('stocks', ts_code, start, end, fields) if ts_code else _shr_market('stocks', start, end, fields)
    if raw.empty:
        return raw
    raw = keep_trade_days(raw, 'NYSE', f'sharadar stocks {ts_code or "all"}', 'trade_date')
    r = later_factor(raw['ts_code'], raw['trade_date'], 'us', 'A')
    o, h, l, c = raw['open'] * r, raw['high'] * r, raw['low'] * r, raw['closeunadj']
    return pd.DataFrame({'ts_code': raw['ts_code'], 'trade_date': raw['trade_date'], 'open': o,
                         'high': np.maximum.reduce([o, h, c]), 'low': np.minimum.reduce([o, l, c]),   # 乘回后舍入误差可越过真实收盘(RGC)
                         'close': c, 'vol': raw['volume'] / r, 'split_factor': r})


def us_stock_indicator(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """美股每日估值指标(Sharadar daily)，[start, end] 左右闭；每日股本在 us_equity_change(不晚于当天的最新一行)，不重复存。

    市值口径：拆股当天调整；财报股数在 10-Q/10-K 申报日切换(无未来函数)；多类股按全部类别折算合计，一家公司只在主类别
    代码下有行(GOOG、BF-A 这类次要类别返回空)；分拆不往回除；ADR 按 ADS 份数(与 ADR 股价同口径)。
    pe、ps 用最近 4 个季度合计(AAPL 实测)，存 pe_ttm、ps_ttm(同港股 hk_indicators)；ev = 市值 + 债务 − 现金。
    套餐只有滚动 5 年，更早的不返回。区间里没有交易日、Sharadar 没有这个代码、次要类别时，接口返回空表，函数返回空。
    流通股本、换手率没有，留空。不传代码拉全市场(日更，见 _shr_market)。
    """
    fields = {'marketcap': 'musd', 'ev': 'musd', 'pe': 'num', 'pb': 'num', 'ps': 'num',
              'evebit': 'num', 'evebitda': 'num'}   # 除 ticker、lastupdated(Sharadar 自己的维护日期，不是这只股票的数据)外的全部字段
    start = regulate_date_format(start, force_format='date') if start else None
    end = regulate_date_format(end, force_format='date') if end else None
    raw = _shr_by_ticker('daily', ts_code, start, end, fields) if ts_code else _shr_market('daily', start, end, fields)
    if raw.empty:
        return pd.DataFrame()
    raw = keep_trade_days(raw, 'NYSE', f'sharadar daily {ts_code or "all"}', 'trade_date')
    res = pd.DataFrame({
        'ts_code':    raw['ts_code'].values,
        'trade_date': raw['trade_date'].values,
        'total_mv':   raw['marketcap'].values,
        'ev':         raw['ev'].values,
        'pe_ttm':     raw['pe'].values,
        'pb':         raw['pb'].values,
        'ps_ttm':     raw['ps'].values,
        'ev_ebit':    raw['evebit'].values,
        'ev_ebitda':  raw['evebitda'].values,
    })
    return res


def _shr_actions(kinds: tuple, start: str, end: str = None, ts_code: str = None) -> pd.DataFrame:
    """actions 按 [start, end] 拉指定几类(不传 end 拉到今天)，加一列本库代码 ts_code。不给 ts_code 拉全市场(日更)，只留
    us_stock_basic 里的代码；给了只拉这一只(全量，不给 start 从头拉；按代码查时接口默认只给近两年，所以 from 一定要传)。
    请求一律带 ABCD 用到的全部几类、拉回来再筛，各表的请求一模一样，开了请求缓存时只真发一次。"""
    every = ('split', 'dividend', 'spinoff', 'spinoffdividend')
    start = regulate_date_format(start, force_format='date') if start else '1900-01-01'
    if not end:
        raise ValueError('end is required')
    end = regulate_date_format(end, force_format='date')
    one = {} if ts_code is None else {'ticker': _to_shr_ticker(ts_code)}
    raw = guard('actions', dict(start=start, end=end),
                lambda start, end: _shr_get('actions', action=','.join(every), **one, **{'from': start, 'to': end}),
                fmt='%Y-%m-%d')
    raw = _frame(raw, {'date': 'date', 'action': 'str', 'ticker': 'str', 'value': 'num', 'contraticker': 'str'})
    raw = raw[raw['action'].isin(kinds)]
    codes = _local_codes() if ts_code is None else {_to_shr_ticker(ts_code): ts_code}
    raw = raw[raw['ticker'].isin(codes)]
    dirty = raw['date'].isna() | raw['value'].isna()
    if dirty.any():   # 日期、数值缺失是数据源自己的脏数据：丢弃并警告，不报错
        warnings.warn(f'sharadar actions {kinds}: dropped {dirty.sum()} records without date/value: '
                      f'{sorted(set(raw.loc[dirty, "ticker"]))[:5]}')
        raw = raw[~dirty]
    return raw.assign(ts_code=raw['ticker'].map(codes)).reset_index(drop=True)


def us_split(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """A 事件表：Sharadar split，日期在 [start, end] 内，照表写入，同日多行相乘；上市前的拆股也照存。
    adrratiosplit 不写：ADR 换比例那天 ADS 价不变(HMC 2023-10、SMFG 2024-10)；ADS 跟着拆的另有一行 split(EDU 2022-04、VEON 2023-03)，
    两行都乘就抵消了拆股。不按复权价核对：只读 split 行与核对后的结果相同(4 年 93/93)。
    比例照存在 numerator、denominator 为 1：公式定的比例本身就是小数(TRI 2023-06 合股 0.963957、SCCO 2024-05 送股 1.0104)。
    公告日 Sharadar 没有，留空。"""
    spl = _shr_actions(('split',), start, end, ts_code)
    dirty = spl['value'] <= 0
    if dirty.any():   # 比例不为正是数据源自己的脏数据：丢弃并警告
        warnings.warn(f'sharadar actions split: dropped {dirty.sum()} records with value <= 0: {sorted(set(spl.loc[dirty, "ticker"]))[:5]}')
        spl = spl[~dirty]
    if spl.empty:
        return pd.DataFrame()
    res = spl.groupby(['ts_code', 'date'], as_index=False)['value'].prod()
    return pd.DataFrame({'ts_code': res['ts_code'], 'ex_date': res['date'], 'numerator': res['value'], 'denominator': 1.0,
                         'ann_date': pd.NaT})


def us_dividend(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """B 事件表：Sharadar dividend，除息日在 [start, end] 内，金额乘回之后的拆股得到当时的每股分红，同日多笔合计，照表写入。
    不按复权价改：同一时刻的复权价按表算，两者一致，复权价发现不了表错。Sharadar 事后会改表(AQN 2025-12-31 由 0.13 改为 0.065)，以下载时为准。
    ADR 是每份 ADS 的金额，与 ADS 价格同口径。单位按文档是美元，个别加拿大公司实为加元，复权价也用的同一个数，只靠 Sharadar 分辨不出，照存。
    之后的拆股读本地 us_split(依赖它先下到今天)，不再从 actions 拉到今天。
    公告、登记、派息日 Sharadar 没有，留空。"""
    dv = _shr_actions(('dividend',), start, end, ts_code)
    if dv.empty:
        return pd.DataFrame()
    dv = dv.groupby(['ts_code', 'date'], as_index=False)['value'].sum()
    f = later_factor(dv['ts_code'], dv['date'], 'us', 'A')   # 乘回之后的拆股，因子存 split_factor
    return pd.DataFrame({'ts_code': dv['ts_code'], 'ex_date': dv['date'], 'cash_div_tax': dv['value'] * f, 'currency': 'USD',
                         'ann_date': pd.NaT, 'record_date': pd.NaT, 'pay_date': pd.NaT, 'split_factor': f})


def us_spinoff(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """C 事件表：Sharadar spinoff(每股配发子公司股数)和 spinoffdividend(每股价值)按(除权日, 子公司)合一行，除权日在 [start, end] 内。
    两者都乘回之后的拆股(读本地 us_split)；同日的拆股不乘，价值按拆股后的股算，与复权价一致(HON 2026-06-29 合股 1:2 同时配 HONA，价值 221)。
    5 年 53 次与复权价全部一致；ALKS、UHAL 各一行没有价值，复权价也没反应，照存。公告日 Sharadar 没有，留空。"""
    sp = _shr_actions(('spinoff', 'spinoffdividend'), start, end, ts_code)
    if sp['contraticker'].isna().any():   # 不知道分出的是哪家：数据源的脏数据，丢弃并警告
        warnings.warn(f'sharadar actions spinoff: dropped {sp["contraticker"].isna().sum()} records without contraticker: '
                      f'{sorted(set(sp.loc[sp["contraticker"].isna(), "ticker"]))[:5]}')
        sp = sp.dropna(subset=['contraticker'])
    if sp.empty:
        return pd.DataFrame()
    p = sp.pivot_table(index=['ts_code', 'date', 'contraticker'], columns='action', values='value', aggfunc='first') \
        .reindex(columns=['spinoff', 'spinoffdividend']).reset_index()
    f = later_factor(p['ts_code'], p['date'], 'us', 'A')   # 乘回之后的拆股，因子存 split_factor
    return pd.DataFrame({'ts_code': p['ts_code'], 'ex_date': p['date'],
                         'spin_code': p['contraticker'].str.replace('.', '-', regex=False),
                         'ratio': p['spinoff'] * f, 'value': p['spinoffdividend'] * f, 'currency': 'USD', 'ann_date': pd.NaT,
                         'split_factor': f})


def _local_splits(ts_code: str = None) -> pd.DataFrame:
    """本地 us_split(照表存的 Sharadar split) → D 表拆合股行用的 ts_code、date、value；不传代码读全部。"""
    from qteasy import QT_DATA_SOURCE
    local = QT_DATA_SOURCE.read_security_data('us_split', shares=ts_code, primary_key_in_index=False)
    if local.empty:
        return pd.DataFrame(columns=['ts_code', 'date', 'value'])
    return pd.DataFrame({'ts_code': local['ts_code'], 'date': pd.to_datetime(local['ex_date']),
                         'value': local['numerator'] / local['denominator']})


def _us_filings(raw: pd.DataFrame) -> pd.Series:
    """fundamentals ARQ/ARY 的行(已加 ts_code) → 每个(ts_code, 申报日)的总股本：sharesbas × sharefactor 除以申报日之后的拆股换回当时的值。
    同一申报日多行取最后一行；缺申报日或股数是数据源的脏数据，丢弃并警告。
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
    later = pd.Series(later_factor(raw['ts_code'], raw['date'], 'us', 'A'), index=raw.index)
    exact = raw['marketcap'] / (raw['sharesbas'] * raw['price'])
    noise = exact * 0.0005 / raw['price']   # price 只给 3 位小数
    use = (raw['sharefactor'] != 1) & ((exact.round(3) - raw['sharefactor']).abs() < 1e-9) & ((exact - raw['sharefactor']).abs() > noise)
    factor = exact.where(use, raw['sharefactor'])
    share = raw['sharesbas'] * factor / later
    return share.groupby([raw['ts_code'], raw['date']]).last()


def _change_rows(ts_code: str, filing: pd.Series, ratio: pd.Series, cur: float = np.nan) -> pd.DataFrame:
    """数据源给的总股本 filing(美股财报、港股理杏仁记录)、拆股比例 ratio(都按日期索引) → D 表的行；cur 是第一天之前的总股本，没有为空。
    同一天先拆股后校准：拆合股 = 上一行 × (比例 − 1) 按股取整，校准 = 数据源的股数 − 拆股后的股数；当天各行的总股本都是当天最后的。
    还没有总股本时的拆股不写：上市前的拆股，或订阅窗口之前的数据拉不到；之后的第一条已是拆后的。港股 lxrfuncs.hk_equity_change 共用。"""
    rows = []
    for day in sorted(set(filing.index) | set(ratio.index)):
        today = []
        if day in ratio.index:   # 送转按股取整，零碎股的差额进校准
            today.append(('拆合股', round(cur * (ratio[day] - 1)) if cur == cur else cur))
            cur = cur + today[-1][1]
        if day in filing.index:
            today.append(('校准', filing[day] - cur))
            cur = filing[day]
        rows += [(ts_code, day, kind, shares, cur) for kind, shares in today]
    res = pd.DataFrame(rows, columns=['ts_code', 'change_date', 'change_type', 'change_shares', 'total_share'])
    return res.dropna(subset=['total_share'])


def us_equity_change(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """D 事件表(与 hk_equity_change 同一张表的形式)：变动日在 [start, end] 内的行；每日股本 = 不晚于当天的最新一行。

    Sharadar 的市值 = 原始价 × 这里的股本(文档：sharesbas × 价格 × sharefactor；5 年 174 只抽样逐日一致)，股本只在两种日子变：
        校准：10-Q/10-K 申报日(ARQ)，只交 20-F 年报的外国公司没有 ARQ，用年度的 ARY(同一申报日两者股数相同)；sharesbas × sharefactor 除以申报日之后的拆股换回当时的值；
              增发、回购、行权分不开，只有这一期的净额
        拆合股：本地 us_split 那天
    多类股合计、ADR 按 ADS 份数，与市值同口径；分拆不改股数。
    每次都从文档的历史起点查起(同一次请求)，从第一份财报往后推，区间前的行只用来算区间里第一行的变动股数。
    """
    if ts_code is None:
        return pd.DataFrame()
    history = '1998-01-01'       # 文档 History January 1998
    code = _to_shr_ticker(ts_code)
    start = regulate_date_format(start, force_format='date') if start else history
    if not end:
        raise ValueError('end is required')
    end = regulate_date_format(end, force_format='date')

    spl = _local_splits(ts_code)
    ratio = spl.groupby('date')['value'].prod() if not spl.empty else pd.Series(dtype='float64', index=pd.DatetimeIndex([]))
    raw = guard('fundamentals', dict(ts_code=code, start=history, end=end),
                lambda ts_code, start, end:
                _shr_get('fundamentals', ticker=ts_code, dimension='ARQ,ARY', **{'from': start, 'to': end}),
                fmt='%Y-%m-%d').assign(ts_code=ts_code)
    if raw.empty:
        return pd.DataFrame()
    res = _change_rows(ts_code, _us_filings(raw).droplevel(0), ratio[ratio.index <= pd.Timestamp(end)])
    return _with_factor(res[res['change_date'] >= pd.Timestamp(start)].reset_index(drop=True))


def _with_factor(res: pd.DataFrame) -> pd.DataFrame:
    """D 表的行加 split_factor = 变动日之后的拆股(_us_filings 除回用的同一个 F)；校准行接口原值 = total_share × 因子。"""
    return res.assign(split_factor=later_factor(res['ts_code'], res['change_date'], 'us', 'A')) if not res.empty else res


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
    local = QT_DATA_SOURCE.read_security_data('us_split', shares=sorted(set(codes.values())), start=start, end=end,
                                              primary_key_in_index=False, relabel=True)   # 按证券读：旧代码归到现在的代码
    if not local.empty:
        day = pd.to_datetime(local['ex_date'])
        hit = local.loc[(day >= pd.Timestamp(start)) & (day <= pd.Timestamp(end)), 'ts_code'].unique()
        redo = pd.concat([redo, pd.Series(pd.Timestamp(start), index=hit)]).groupby(level=0).min()
    plain = new[~new['ts_code'].isin(redo.index)]
    res = []
    if not plain.empty:   # 变动股数接着本地区间前的最后一行算
        spl = _local_splits()
        filing = _us_filings(plain)
        before = QT_DATA_SOURCE.read_security_data('us_equity_change', shares=','.join(filing.index.unique(0)), start=history,
                                                   end=(pd.Timestamp(start) - pd.Timedelta(days=1)).strftime('%Y-%m-%d'),
                                                   primary_key_in_index=False, relabel=True)
        last = (before.assign(change_date=pd.to_datetime(before['change_date'])).sort_values('change_date')
                .groupby('ts_code').last() if not before.empty else pd.DataFrame(columns=['change_date', 'total_share']))
        for code, f in filing.groupby(level=0):
            prev = last.loc[code] if code in last.index else None
            s = spl[spl['ts_code'] == code]
            s = s[(s['date'] > prev['change_date']) & (s['date'] <= pd.Timestamp(end))] if prev is not None else s.iloc[0:0]
            res.append(_with_factor(_change_rows(code, f.droplevel(0), s.groupby('date')['value'].prod(),
                                                 prev['total_share'] if prev is not None else np.nan)))
    res += [us_equity_change(code, first.strftime('%Y-%m-%d'), end) for code, first in redo.items()]
    res = [df for df in res if not df.empty]
    return pd.concat(res, ignore_index=True) if res else pd.DataFrame()


def us_stock_conv_factor(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """美股转换因子：自算，只读本地表，见 utilfuncs.conv_factor"""
    from qteasy.utilfuncs import conv_factor
    return conv_factor(ts_code, 'us', start, end)


def us_stock_adj_factor(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """美股除权比率(与 hk_stock_adj_factor 同一张表的形式)：只有事件日有行，adj_ratio = 当天 ÷ 前一天的复权倍数，
    复权因子 = 比率从任一起点往后累乘。没有基准日，所以不必从上市第一天算起，更早的事件以后补上也不改已有的行。

    只读本地真实原始价 us_stock_daily 和三张事件表，公式同 Sharadar 的复权价：
    拆股 r(拆后 ÷ 拆前)，分红和分拆价值 1 + 当天合计 ÷ 当天收盘，同一天相乘。非交易日的事件归到下一个交易日。
    只写 [start, end] 的行，事件从 start 前最后一个有价格的日子之后读起(同 hk_stock_adj_factor)，周末、停牌期间除权、落到区间里的才不漏。
    本地第一天价格之前的事件不影响收益，不写；上市日(本地 us_stock_basic 现在的行)当天及之前的(上市前的股份转换)没有前收，也不写。
    """
    if ts_code is None:
        return pd.DataFrame()
    from qteasy import QT_DATA_SOURCE as ds

    def closes(since):
        raw = ds.read_security_data('us_stock_daily', shares=ts_code, start=since, end='21001231',
                                    primary_key_in_index=False)
        if raw.empty:   # 这段没有价格(停牌、新上市)：读出的空表没有列
            return pd.Series(dtype='float64', index=pd.DatetimeIndex([]))
        return raw.assign(trade_date=pd.to_datetime(raw['trade_date'])).set_index('trade_date')['close'].sort_index()
    begin = pd.Timestamp(start) if start else pd.Timestamp.min
    # 只读 start 前几天起的价格(跨过周末)；那几天没价格(长停牌、新上市)时才读全段，才知道 start 前最后一个有价格的日子
    close = closes((begin - pd.Timedelta(days=7)).strftime('%Y%m%d')) if start else closes('19000101')
    if start and not (close.index < begin).any():
        close = closes('19000101')
    if close.empty:
        return pd.DataFrame()
    before = close.index[close.index < begin]
    since = (before[-1] + pd.Timedelta(days=1)).strftime('%Y%m%d') if len(before) else '19000101'
    events = {table: ds.read_security_data(table, shares=ts_code, start=since, end=end, primary_key_in_index=False)
              for table in ('us_split', 'us_dividend', 'us_spinoff')}
    if all(df.empty for df in events.values()):
        return pd.DataFrame()
    basic = ds.read_security_data('us_stock_basic', shares=ts_code, primary_key_in_index=False)
    listed = pd.to_datetime(basic.loc[basic['end_date'].isna(), 'list_date']).max() if not basic.empty else pd.NaT
    listed = pd.Timestamp.min if pd.isna(listed) else listed

    def read(table):  # 事件归到下一个交易日；超出本地价格的、上市日及之前的不写
        df = events[table]
        if df.empty:
            return df
        date = pd.to_datetime(df['ex_date'])
        pos = close.index.searchsorted(date)
        keep = (pos < len(close)) & (date >= close.index[0]) & (date > listed)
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
    ratio = {t: r for t, r in ratio.items() if t >= begin}
    if not ratio:
        return pd.DataFrame()
    res = pd.DataFrame(sorted(ratio.items()), columns=['trade_date', 'adj_ratio'])
    res.insert(0, 'ts_code', ts_code)
    return res


EVENT_LOOKBACK_DAYS = 365   # us_split 日更往前同步的天数(downloader/us.py 用它)；两张因子表日更按它找拆股


def _window_codes(kinds: tuple, start: str, end: str) -> set:
    """[start, end] 里有这几类事件的代码：与事件表日更同样按 us_split 全市场行的天数分段请求 actions，开着请求缓存时直接取事件表
    那批请求的结果，不发请求、不读库；没有缓存就重发这一批。"""
    from qteasy.data_channels import get_table_fetch_spec, _parse_additional_time_args
    chunk = next(s.start_end_chunk_size for s in get_table_fetch_spec('sharadar', 'us_split') if s.fill_arg_type == 'none')
    return set().union(*(_shr_actions(kinds, c['start'], c['end'])['ts_code']
                         for c in _parse_additional_time_args(chunk, start, end)))


def _factor_rows(table: str, args: list) -> pd.DataFrame:
    """名单里的股票用 table 的逐股行算并合并返回；复用下载器的并行下载(同 fmpfuncs._us_latest_statements)"""
    from qteasy.data_channels import fetch_batched_table_data, route_table_specs
    if not args:
        return pd.DataFrame()
    spec = route_table_specs('sharadar', table, [a['ts_code'] for a in args])[0]
    frames = [res['data'] for res in fetch_batched_table_data(
            table=table, channel='sharadar', fetch_spec=spec, arg_list=args,
            download_batch_size=api_guard._throttle['size'],  # 沿用本次下载任务的节流设置
            download_batch_interval=api_guard._throttle['interval'],
    ) if not res['data'].empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def us_stock_conv_factor_latest(start: str = None, end: str = None) -> pd.DataFrame:
    """日更：us_split 这次覆盖写的窗口 [start, end] 里有拆股的股票，逐只重算转换因子(us_allotment 没有数据源，是空表)。
    全量直接报错，整张清单退到逐股行(全部股票)。"""
    if api_guard.is_full():
        raise RuntimeError('us_stock_conv_factor_latest is for daily updates, a full download goes per stock')
    codes = _window_codes(('split',), start, end)
    return _factor_rows('us_stock_conv_factor', [{'ts_code': c, 'start': start, 'end': end} for c in sorted(codes)])


def us_stock_adj_factor_latest(start: str = None, end: str = None) -> pd.DataFrame:
    """日更：事件表这次写了谁就重算谁。us_split 往前同步了 EVENT_LOOKBACK_DAYS 天，这期间有拆股的从那天起重算；
    分红、分拆在本次窗口 [start, end] 里有事件的按本次窗口；窗口里本地已有行的也重算：窗口前非交易日的事件归到窗口里，名单里没有它。
    全量直接报错，整张清单退到逐股行(全部股票)。"""
    if api_guard.is_full():
        raise RuntimeError('us_stock_adj_factor_latest is for daily updates, a full download goes per stock')
    split_start = (pd.Timestamp(start) - pd.Timedelta(days=EVENT_LOOKBACK_DAYS)).strftime('%Y%m%d')
    split = _window_codes(('split',), split_start, end)
    from qteasy import QT_DATA_SOURCE
    local = QT_DATA_SOURCE.read_table_data('us_stock_adj_factor', start=start, end=end, primary_key_in_index=False)
    stored = set(local['ts_code']) & set(_local_codes().values()) if not local.empty else set()
    cash = (_window_codes(('dividend', 'spinoff', 'spinoffdividend'), start, end) | stored) - split
    return _factor_rows('us_stock_adj_factor', [{'ts_code': c, 'start': split_start, 'end': end} for c in sorted(split)] +
                        [{'ts_code': c, 'start': start, 'end': end} for c in sorted(cash)])
