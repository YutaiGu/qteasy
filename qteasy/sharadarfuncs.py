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
from qteasy.api_guard import guard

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
    """Sharadar 请求失败，kind 区分原因：rate_limit 撞限(429) / auth 密钥无效(401) /
    plan 套餐不含该表或按免费层处理(403 'Exceeds free tier') / server 服务器出错(5xx) / other。"""

    def __init__(self, table: str, status: int, text: str):
        if status == 429:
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


def _shr_get(table: str, **params) -> pd.DataFrame:
    """向 Sharadar 发起单次 GET 请求(csv)，返回表。调用方一律经 guard 调用。

    限流(文档未写，实测)，两种都返回 429：
    1. 同一账户最多同时 5 个请求，多的返回 "Too many requests in progress" 并带 Retry-After(5 秒)；
    2. 每 15 分钟 5000 次请求的固定窗口，从窗口里第一个请求起算；另有加权额度 25000/窗口，每次扣 X-RateLimit-Cost
       (按代码、日期取数据实测都是 1)。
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


def us_ticker_change(start: str = None, end: str = None) -> pd.DataFrame:
    """美股代码变更(Sharadar actions)，[start, end] 左右闭，只留本地 us_stock_basic 里的代码。
    每次改名两行：ticker 都是现在的代码(来源把历史挪到新代码下)，tickerchangefrom 的 contraticker 是旧代码，
    tickerchangeto 的是当时改成的代码；按(代码, 日期)合成一行。value、contraname 这两列对改名没有值，不存。
    """
    start = regulate_date_format(start, force_format='date') if start else None
    end = regulate_date_format(end, force_format='date') if end else None
    raw = guard('actions', dict(start=start, end=end),
                lambda start, end:
                _shr_get('actions', action='tickerchangefrom,tickerchangeto', **{'from': start, 'to': end}),
                fmt='%Y-%m-%d')
    raw = _frame(raw, {'date': 'date', 'action': 'str', 'ticker': 'str', 'name': 'str', 'contraticker': 'str'})
    from qteasy import QT_DATA_SOURCE
    codes = {_to_shr_ticker(c): c for c in QT_DATA_SOURCE.read_table_data('us_stock_basic').index}
    if not codes:
        raise RuntimeError('us_ticker_change is filtered by us_stock_basic, which is empty')
    raw = raw[raw['ticker'].isin(codes)]
    if raw['date'].isna().any():   # 日期缺失是数据源的脏数据：丢弃并警告
        warnings.warn(f'sharadar actions tickerchange: dropped {raw["date"].isna().sum()} records without date')
        raw = raw[raw['date'].notna()]
    if raw.empty:
        return pd.DataFrame()
    pair = raw.pivot_table(index=['ticker', 'date', 'name'], columns='action', values='contraticker', aggfunc='first').reset_index()
    return pd.DataFrame({
        'ts_code':     pair['ticker'].map(codes),
        'change_date': pair['date'],
        'old_code':    pair.get('tickerchangefrom'),
        'new_code':    pair.get('tickerchangeto'),
        'name':        pair['name'],
    })


def _local_codes():
    """本地 us_stock_basic 的代码：Sharadar 写法 → 本库写法。"""
    from qteasy import QT_DATA_SOURCE
    codes = {_to_shr_ticker(c): c for c in QT_DATA_SOURCE.read_table_data('us_stock_basic').index}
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


def sharadar_stocks(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """Sharadar stocks 原样：open/high/low/close/volume 按拆股调整，closeunadj 不按拆股调(送股、ADR 比例变化会往回除)，
    closeadj 全复权。真实原始价由转换函数从 closeunadj、daily 市值和 split 推出。"""
    if ts_code is None:
        return pd.DataFrame()
    return _shr_by_ticker('stocks', ts_code, start, end,
                          {c: 'num' for c in ('open', 'high', 'low', 'close', 'volume', 'closeadj', 'closeunadj')})


def sharadar_daily(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """Sharadar daily 原样：市值、EV 换成美元(接口是百万美元)，估值倍数照存。"""
    if ts_code is None:
        return pd.DataFrame()
    return _shr_by_ticker('daily', ts_code, start, end,
                          {'marketcap': 'musd', 'ev': 'musd', 'pe': 'num', 'pb': 'num', 'ps': 'num', 'evebit': 'num', 'evebitda': 'num'})


def _shr_actions(kinds: tuple, start: str, end: str, keep_contra: bool) -> pd.DataFrame:
    """actions 全市场按 [start, end] 拉指定几类，只留 us_stock_basic 里的代码；去掉 name / contraname。"""
    start = regulate_date_format(start, force_format='date') if start else None
    end = regulate_date_format(end, force_format='date') if end else None
    raw = guard('actions', dict(start=start, end=end, kinds=kinds),
                lambda start, end, kinds: _shr_get('actions', action=','.join(kinds), **{'from': start, 'to': end}),
                fmt='%Y-%m-%d')
    raw = _frame(raw, {'date': 'date', 'action': 'str', 'ticker': 'str', 'value': 'num', 'contraticker': 'str'})
    codes = _local_codes()
    raw = raw[raw['ticker'].isin(codes)]
    dirty = raw['date'].isna() | raw['value'].isna() | (raw['contraticker'].isna() if keep_contra else False)
    if dirty.any():   # 主键或数值缺失是数据源自己的脏数据：丢弃并警告，不报错
        warnings.warn(f'sharadar actions {kinds}: dropped {dirty.sum()} records without date/value/contraticker: '
                      f'{sorted(set(raw.loc[dirty, "ticker"]))[:5]}')
        raw = raw[~dirty]
    if raw.empty:
        return pd.DataFrame()
    res = pd.DataFrame({'ts_code': raw['ticker'].map(codes), 'trade_date': raw['date'], 'action': raw['action']})
    if keep_contra:
        res['contraticker'] = raw['contraticker']
    res['value'] = raw['value']
    return res.reset_index(drop=True)


def sharadar_actions(start: str = None, end: str = None) -> pd.DataFrame:
    """Sharadar actions 原样，三类：split / adrratiosplit(比例 = 拆后 ÷ 拆前)、dividend(每股金额，按之后的拆股调整过)。"""
    return _shr_actions(('split', 'adrratiosplit', 'dividend'), start, end, keep_contra=False)


def sharadar_spinoffs(start: str = None, end: str = None) -> pd.DataFrame:
    """Sharadar actions 原样，分拆三类：spinoff(每股配发子公司股数)、spinoffdividend(每股价值)、spunofffrom(子公司侧)；
    同日可分拆多个子公司，contraticker 进主键。"""
    return _shr_actions(('spinoff', 'spinoffdividend', 'spunofffrom'), start, end, keep_contra=True)


def _true_close(ts_code: str) -> pd.DataFrame:
    """从本地 sharadar_stocks / sharadar_daily / sharadar_actions 还原真实收盘价，返回按日期索引的表(含 Sharadar 原列和 marketcap)。

    Sharadar 的 closeunadj 不按拆股调整；股票池内 5 年 110 次 split 全是真实跳空，没有被吸收进价格的。这里仍按规则识别，
    以防以后出现：被吸收的事件之前整段 ÷ r、股数 × r、市值不变。识别：split 行当天 股数(市值 ÷ closeunadj)按 r 变了 → 价格是真的；股数没变 → 被吸收。
    真实收盘 = closeunadj × 之后所有被吸收事件的 r 连乘。日更写入的是当天的 closeunadj，当天就是真实价，写入后不改。
    """
    from qteasy import QT_DATA_SOURCE as ds
    px = ds.read_table_data('sharadar_stocks', shares=ts_code, primary_key_in_index=False)
    if px.empty:
        return pd.DataFrame()
    px = px.assign(trade_date=pd.to_datetime(px['trade_date'])).set_index('trade_date').sort_index()
    mc = ds.read_table_data('sharadar_daily', shares=ts_code, primary_key_in_index=False)
    px['marketcap'] = (mc.assign(trade_date=pd.to_datetime(mc['trade_date'])).set_index('trade_date')['marketcap']
                       .reindex(px.index) if not mc.empty else np.nan)
    shares = px['marketcap'] / px['closeunadj']
    px['restore'] = 1.0
    ev = ds.read_table_data('sharadar_actions', shares=ts_code, primary_key_in_index=False)
    ev = ev[ev['action'] == 'split'] if not ev.empty else ev   # adrratiosplit 不是 ADS 价格事件(HMC：换比例与母股拆股同日，ADS 价不变)
    for t, r in zip(pd.to_datetime(ev['trade_date']), ev['value']) if not ev.empty else []:
        i = px.index.searchsorted(t)
        if i == 0 or i >= len(px) or not r > 0:
            continue
        before, after = shares.iloc[i - 1], shares.iloc[i]
        if pd.isna(before) or pd.isna(after):                   # 次要类别没有 daily：退而看价格当天有没有按 1/r 跳
            before, after = 1.0, px['closeunadj'].iloc[i - 1] / px['closeunadj'].iloc[i]
        if abs(np.log(after / before)) < abs(np.log(r)) / 2:     # 股数(或价格)没按 r 变：事件已被吸收进价格
            px.loc[px.index < px.index[i], 'restore'] *= r
    px['true_close'] = px['closeunadj'] * px['restore']
    return px


def us_stock_daily(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """美股真实原始价(转换)：收盘 = 还原后的 closeunadj；开高低从拆股调整价按 真实收盘 ÷ 拆股调整收盘 换回；
    成交量照 Sharadar(拆股调整)。只读本地 Sharadar 原样表，不调 API。"""
    if ts_code is None:
        return pd.DataFrame()
    px = _true_close(ts_code)
    if px.empty:
        return pd.DataFrame()
    if start:
        px = px[px.index >= pd.Timestamp(regulate_date_format(start, force_format='date'))]
    if end:
        px = px[px.index <= pd.Timestamp(regulate_date_format(end, force_format='date'))]
    k = px['true_close'] / px['close']
    return pd.DataFrame({'ts_code': ts_code, 'trade_date': px.index, 'open': (px['open'] * k).values,
                         'high': (px['high'] * k).values, 'low': (px['low'] * k).values,
                         'close': px['true_close'].values, 'vol': px['volume'].values})


def us_stock_indicator(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """美股每日市值估值(转换)：市值和估值倍数照 sharadar_daily，总股本 = 市值 ÷ 真实原始价(同源，口径一致)。只读本地表。"""
    if ts_code is None:
        return pd.DataFrame()
    px = _true_close(ts_code)
    if px.empty:
        return pd.DataFrame()
    from qteasy import QT_DATA_SOURCE as ds
    mc = ds.read_table_data('sharadar_daily', shares=ts_code, start=start, end=end, primary_key_in_index=False)
    if mc.empty:
        return pd.DataFrame()
    mc['trade_date'] = pd.to_datetime(mc['trade_date'])
    close = mc['trade_date'].map(px['true_close'])
    return pd.DataFrame({
        'ts_code':     ts_code,
        'trade_date':  mc['trade_date'].values,
        'total_share': (mc['marketcap'] / close).values,
        'total_mv':    mc['marketcap'].values,
        'ev':          mc['ev'].values,
        'pe_ttm':      mc['pe'].values,
        'pb':          mc['pb'].values,
        'ps_ttm':      mc['ps'].values,
        'ev_ebit':     mc['evebit'].values,
        'ev_ebitda':   mc['evebitda'].values,
    })
