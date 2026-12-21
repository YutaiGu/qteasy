# coding=utf-8
# ======================================
# File:     lxrfuncs.py
# Author:   Jackie PENG
# Contact:  jackie.pengzhao@gmail.com
# Created:  2026-10-19
# Desc:
#   Interfaces to lixingren (理杏仁) open api,
#   open.lixinger.com.
# ======================================

import os
import time
import warnings

import requests
import pandas as pd

from qteasy.__init__ import logger_core, QT_CONFIG
from qteasy.utilfuncs import retry, regulate_date_format, to_timezone_datetime, keep_trade_days
from qteasy.api_guard import guard, cached_request
from qteasy.datatables import get_built_in_table_schema

ERRORS_TO_CHECK_ON_RETRY = Exception

EXTRA_RETRY_API = [

]

NO_RETRY_API = [   # 出错不整个函数重跑，直接报错由人决定：重跑会再调有永久次数额度的接口
    'hk_stock_basic',   # hk/index/constituents
]

_LXR_BASE = 'https://open.lixinger.com/api'
_HK_TZ = 'Asia/Hong_Kong'   # 港股表的时区：时间按表所属市场换算，不按数据源
# 撞限(HTTP 429：一个 token 2 秒内最多 36 次)后依次等待这些秒数再重试同一请求，等完仍撞限则报错
_RATE_LIMIT_WAITS = (2, 5, 10)


# lxrfuncs interface function, call this function to extract data
def acquire_data(api_name, **kwargs):
    """ DataSource模块的接口函数，根据根据table的内容调用相应的理杏仁 API下载数据，并以DataFrame的形式返回数据"""
    data_download_retry_count = QT_CONFIG.hist_dnld_retry_cnt
    data_download_retry_wait = QT_CONFIG.hist_dnld_retry_wait
    data_download_retry_backoff = QT_CONFIG.hist_dnld_backoff

    if api_name in EXTRA_RETRY_API:
        data_download_retry_count += 3
    if api_name in NO_RETRY_API:
        return globals()[api_name](**kwargs)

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


def _get_token() -> str:
    token = QT_CONFIG.get('lixingren_token', '') or os.environ.get('LIXINGREN_TOKEN', '')
    if not token:
        raise ValueError('lixingren_token is not configured (qteasy.cfg or env LIXINGREN_TOKEN)')
    return token


class LxrServerError(RuntimeError):
    """理杏仁服务器自己出错(HTTP 5xx，如营收构成接口对个别股票报 TypeError)：是数据源对这只股票的问题，不是请求错误。"""


@cached_request('lixinger')
def _lxr_post(path: str, **body) -> list:
    """向理杏仁 API 发起单次 POST 请求，返回 data list。调用方一律经 guard 调用。
    理杏仁按请求次数计额度，一次请求可带多个代码。报错不带 token。
    限流识别：HTTP 429 依次等待 _RATE_LIMIT_WAITS 后重试同一请求，等完仍撞限则报错。
    """
    for wait in (*_RATE_LIMIT_WAITS, None):
        with requests.post(f'{_LXR_BASE}/{path}', json={'token': _get_token(), **body}, timeout=60) as resp:
            payload = resp.json() if resp.ok else None
        if resp.status_code != 429 or wait is None:
            break
        time.sleep(wait)
    if payload is None or payload.get('code') != 1:
        error = LxrServerError if resp.status_code >= 500 else RuntimeError
        raise error(f'lixingren {path} failed: HTTP {resp.status_code}, '
                    f'{payload.get("message") if payload else resp.text[:300]}')
    return payload.get('data') or []


def _frame(data: list, time_zone: str, fields: dict) -> pd.DataFrame:
    """理杏仁返回值的共性，统一在这里处理，各下载函数之后按列名直接取：
    1. 没有值的字段整个键不给，不是给 null —— 按 fields 补成空列；
    2. 数值、文本字段偶有 '' 空串(如快手的 capitalizationH) —— 当空值；
    3. 时间戳写法不一(多数接口 '+08:00'，营收构成是 UTC 'Z') —— 按表所属市场的时区换算后取日期(to_timezone_datetime)，不截字符串。
    time_zone: 表所属市场的时区(港股表 _HK_TZ)，同一张表不管哪个源写都是这个时区。
    fields: 接口字段 → 'date' / 'num' / 'str' / 'obj'(嵌套结构原样保留)。
    """
    raw = pd.DataFrame(data).reindex(columns=list(fields))
    for col, kind in fields.items():
        s = raw[col].astype(object).where(raw[col].notna() & (raw[col].astype(object) != ''), None)
        if kind == 'date':
            raw[col] = to_timezone_datetime(s, time_zone).dt.normalize()
        elif kind == 'num':
            raw[col] = pd.to_numeric(s, errors='coerce')
        else:
            raw[col] = s
    return raw


def _to_ts_code(code: str, area: str, market: str) -> str:
    """理杏仁 stockCode + areaCode/market → qteasy 代码。A 股 6 位按前缀定交易所(同 akfuncs)；港股 4 位 + .HK；美股原样。"""
    code = str(code).strip()
    if area == 'cn' and market == 'a':
        code = code.zfill(6)
        suffix = 'BJ' if code.startswith(('4', '8')) else 'SH' if code.startswith('6') else 'SZ'
        return f'{code}.{suffix}'
    if area == 'hk':
        return f'{int(code):04d}.HK'
    return code


def _to_lxr_code(ts_code: str) -> str:
    """qteasy 代码 → 理杏仁 stockCode(请求参数)：去后缀，港股补足 5 位。"""
    symbol, _, suffix = ts_code.partition('.')
    return symbol.zfill(5) if suffix == 'HK' else symbol


def _normalize_stock_basic(constituents: list, companies: list, industries: dict = None) -> pd.DataFrame:
    """理杏仁成分列表(stockCode, stockName{cmn_hans_cn, cmn_hant_hk, en}, areaCode, market) + hk/company 的公司信息
    → hk_stock_basic 结构。name 取英文名，cnname 取简体中文名(繁体与简体只差字形，不存；hk/company 的 name 与之重复)；
    exchange、ipoDate、sharesPerLot、fsTableType、mutualMarkets(list，逗号连接)、stockCodeA(转成 A 股 ts_code)来自 hk/company；
    industries 是 hk/company/industries 的结果(代码 → 恒生行业分类三级列表)：sector/industry/sub_industry 取一二三级名，
    industry_code 取三级代码；areaCode 是上市地不是国家，country 与 isin/cusip 留空；listingStatus、mutualMarketFlag 不存。
    """
    columns = ['ts_code', 'name', 'cnname', 'exchange', 'sector', 'industry', 'sub_industry', 'industry_code', 'country', 'isin', 'cusip',
               'list_date', 'shares_per_lot', 'fs_type', 'mutual_markets', 'a_code']
    out = pd.DataFrame(columns=columns)
    if not constituents:
        return out
    info = {_to_ts_code(c['stockCode'], c.get('areaCode'), c.get('market')): c for c in companies}
    out['ts_code'] = [_to_ts_code(i['stockCode'], i.get('areaCode'), i.get('market')) for i in constituents]
    out['name'] = [(i.get('stockName') or {}).get('en') for i in constituents]
    out['cnname'] = [(i.get('stockName') or {}).get('cmn_hans_cn') for i in constituents]
    rows = [info.get(c, {}) for c in out['ts_code']]
    out['exchange'] = [r.get('exchange') for r in rows]
    out['list_date'] = to_timezone_datetime([r.get('ipoDate') for r in rows], _HK_TZ).dt.normalize().values
    out['shares_per_lot'] = [r.get('sharesPerLot') for r in rows]
    out['fs_type'] = [r.get('fsTableType') for r in rows]
    out['mutual_markets'] = [','.join(r['mutualMarkets']) if r.get('mutualMarkets') else None for r in rows]
    out['a_code'] = [_to_ts_code(r['stockCodeA'], 'cn', 'a') if r.get('stockCodeA') else None for r in rows]
    levels = [sorted(((industries or {}).get(c) or []), key=lambda x: len(x.get('stockCode', ''))) for c in out['ts_code']]
    out['sector'] = [lv[0]['name'] if len(lv) > 0 else None for lv in levels]
    out['industry'] = [lv[1]['name'] if len(lv) > 1 else None for lv in levels]
    out['sub_industry'] = [lv[-1]['name'] if len(lv) > 2 else None for lv in levels]
    out['industry_code'] = [lv[-1]['stockCode'] if lv else None for lv in levels]
    return out.drop_duplicates('ts_code').reset_index(drop=True)


def hk_stock_basic(**_) -> pd.DataFrame:  # C 行附带 start/end，用不上：基本信息只看此刻
    """港股基本信息：此刻的股票池和本地上次的样子找不同(sharadarfuncs._diff_rows，同美股)，返回要写回的行。
    股票池只决定加哪些证券、更新现在的行的属性；掉出股票池的锁住、不再下载(DOWNLOAD_DESIGN #10)，退市才截止。

    股票池 = 恒生综合指数当前成分 = 理杏仁 hk/index/constituents 的大型(HSLI)、中型(HSMI)、小型(HSSI)三个分指数之和，
    三个代码放在同一个请求里(文档：stockCodes ≤100，date=latest)，缺任一指数或成分为空即 raise。股票池和上次在池的代码查 hk/company(includeDelisted，
    已退市的也给，带 ipoDate、delistedDate；文档：stockCodes ≤100，按 100 只一批；按 pageIndex 翻到空页)，股票池逐只查
    hk/company/industries 补恒生行业分类(一次返回全部层级)，经 _normalize_stock_basic 转成表结构。
    理杏仁一个代码只给现在这家、没有改代码记录(related 为空)：掉出股票池又不再是同一只(上市日不同)的锁住，记警告。

    自保：hk/index/constituents 有永久的次数额度，成分每季检讨一次，只在每月 1/7/13/19/25 日(香港时间)取；其他日子不调任何接口，
    返回空。本地表为空时不受日期限制，取一次初始化。
    """
    from qteasy import QT_DATA_SOURCE
    from qteasy.sharadarfuncs import _diff_rows
    index_codes = ['HSLI', 'HSMI', 'HSSI']   # 恒生综合 = 大型 + 中型 + 小型
    refresh_days = (1, 7, 13, 19, 25)
    batch = 100                              # hk/company 文档：stockCodes ≤100
    today = pd.Timestamp.now(tz=_HK_TZ)
    columns = get_built_in_table_schema('hk_stock_basic')[0]
    stored = QT_DATA_SOURCE.read_table_data('hk_stock_basic', primary_key_in_index=False).reindex(columns=columns)

    if not stored.empty and today.day not in refresh_days:
        logger_core.info(f'hk_stock_basic refreshes only on days {refresh_days}, skipped')
        return pd.DataFrame()

    data = guard('lixingren-hk-index-constituents', dict(), lambda:
                 _lxr_post('hk/index/constituents', stockCodes=index_codes, date='latest'))
    got = [item.get('stockCode') for item in data]
    if sorted(got) != sorted(index_codes) or any(not item.get('constituents') for item in data):
        raise RuntimeError(f'lixingren hk/index/constituents: expected {index_codes} with constituents, got {got}')
    constituents = [c for item in data for c in item['constituents']]
    pool = sorted({c['stockCode'] for c in constituents})
    codes = sorted(set(pool) | {_to_lxr_code(c) for c in stored.loc[stored['end_date'].isna() & (stored['in_pool'] == 'Y'), 'ts_code']})
    companies = []
    for i in range(0, len(codes), batch):
        page = 0
        while True:   # 按 pageIndex 翻到空页(越界返回空 data)，页大小由接口默认
            rows = guard('lixingren-hk-company', dict(), lambda:
                         _lxr_post('hk/company', stockCodes=codes[i:i + batch], includeDelisted=True, pageIndex=page))
            if not rows:
                break
            companies.extend(rows)
            page += 1
    from concurrent.futures import ThreadPoolExecutor
    from qteasy import api_guard
    from qteasy.data_channels import _hist_dnld_thread_pool_max_workers
    row = getattr(api_guard._row, 'spec', None)   # guard 认的当前行存在线程局部变量里，带进新线程

    def industry(code):
        api_guard.set_row(row)
        return guard('lixingren-hk-company-industries', dict(ts_code=code), lambda ts_code:
                     _lxr_post('hk/company/industries', stockCode=ts_code))

    with ThreadPoolExecutor(max_workers=_hist_dnld_thread_pool_max_workers()) as executor:   # 逐只请求，并发数同 refill
        industries = dict(zip([f'{int(c):04d}.HK' for c in pool], executor.map(industry, pool)))
    snapshot = _normalize_stock_basic(constituents, companies, industries)
    raw = _frame(companies, _HK_TZ, {'stockCode': 'str', 'ipoDate': 'date', 'delistedDate': 'date'}).dropna(subset=['ipoDate'])
    info = pd.DataFrame({'list_date': raw['ipoDate'].values, 'delist_date': raw['delistedDate'].values,
                         'related': [[] for _ in range(len(raw))]}, index=[f'{int(c):04d}.HK' for c in raw['stockCode']])
    point = today.normalize().tz_localize(None)
    res = _diff_rows(stored, info, snapshot.drop(columns='list_date').set_index('ts_code'), point)
    logger_core.info(f'{len(res)} rows of hk_stock_basic to write, pool {len(pool)} from lixingren {"+".join(index_codes)}')
    return res


def _lxr_factor(ts_code: str, start: str, end: str) -> pd.DataFrame:
    """理杏仁 hk/company/candlestick 的复权比率：[start, end] 两端包含，跨度 ≤10 年(文档)，start 截到上市日(_listed)；按日期升序。
    接口每天一行，只有除权日的 backwardComplexFactor 有值(当天 ÷ 前一天的复权倍数，含拆股、分红、实物分派、供股)；
    这一列只在不复权 ex_rights 里有：后复权 bc_rights 原来也给，2026-12 起不给了，数值相同。"""
    fields = {'date': 'date', 'volume': 'num', 'backwardComplexFactor': 'num'}
    listed = _listed(ts_code, start, end)
    if listed is None:
        return _frame([], _HK_TZ, fields)
    start = listed[1]
    end = regulate_date_format(end, force_format='date') if end else None
    data = guard('lixingren-hk-candlestick', dict(ts_code=ts_code, start=start, end=end),
                 lambda ts_code, start, end:
                 _lxr_post('hk/company/candlestick', stockCode=_to_lxr_code(ts_code), type='ex_rights',
                           startDate=start, endDate=end),
                 fmt='%Y-%m-%d')
    return _frame(data, _HK_TZ, fields).sort_values('date').reset_index(drop=True)


def _factor_rows(raw: pd.DataFrame, days) -> list:
    """每个除权日的比率在 _lxr_factor 结果里的哪一行 → [(除权日, 除权日所在行 p, 比率所在行 i 或 None)]。
    落在停牌日的，理杏仁记在停牌中或复牌那天，停牌期间每天还有一个等于价格变化的比率(2473 2024-12)：从除权日到第一个有成交的行，只取第一个比率。
    区间第一天之前、最后一天之后的不管。"""
    if raw.empty:
        return []
    factor, traded = list(raw['backwardComplexFactor']), list(raw['volume'] > 0)
    res = []
    for day in days:
        p = raw['date'].searchsorted(day)
        if day < raw['date'].iloc[0] or p >= len(raw):
            continue
        q = traded.index(True, p) if True in traded[p:] else len(raw) - 1
        given = [i for i in range(p, q + 1) if pd.notna(factor[i])]
        res.append((day, p, given[0] if given else None))
    return res


def hk_stock_conv_factor(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """港股转换因子：自算，只读本地表，见 utilfuncs.conv_factor"""
    from qteasy.utilfuncs import conv_factor
    return conv_factor(ts_code, 'hk', start, end)


def hk_stock_adj_factor(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """港股除权比率(与 us_stock_adj_factor 同一张表的形式)：自算，只读本地日线 hk_stock_daily 和四张事件表，公式同美股：
    拆股 r(拆后 ÷ 拆前)；现金分红、实物分派按每股价值 v 合计，r + v ÷ 当天收盘(港股分红、实物分派按除权前的每股给，当天收盘是
    除权后的每股价，同日没有拆股时即美股的 1 + v ÷ 收盘)；实物分派价值是 hk_spinoff 手填的 value。四张事件表经读取函数
    readers.events(currency='HKD') 读，金额按除权日折成港币，没有汇率的分红丢弃并警告、供股不调。
    供股同 us_allotment 表注：乘 前收 ÷ 理论除权价，理论除权价 = (前收 + 每股配股数 × 配股价) ÷ (1 + 每股配股数)，配股价不低于前收的不调；同一天的各项相乘。
    事件归到日线里除权日当天或之后的第一天(停牌日日线没有行，即复牌日)；本地第一天价格之前、上市日及之前的不写。
    只写 [start, end] 的行，每天累积落库；事件从 start 前最后一个有价格的日子之后读起(同原来"从 start 的上一交易日取起")，
    周末、停牌期间除权、落到窗口里的才不漏。
    Compustat Global 核对(2026-12)：拆股 175/177；与理杏仁复权比率不一致的 29 次，Compustat 支持自算 19、理杏仁 1。
    """
    if ts_code is None:
        return pd.DataFrame()
    from qteasy import QT_DATA_SOURCE as ds

    def closes(frm):
        raw = ds.read_security_data('hk_stock_daily', shares=ts_code, start=frm, end=end, primary_key_in_index=False)
        if raw.empty:   # 这段没有价格(停牌、新上市)：读出的空表没有列
            return pd.Series(dtype='float64', index=pd.DatetimeIndex([]))
        return raw.assign(trade_date=pd.to_datetime(raw['trade_date'])).set_index('trade_date')['close'].sort_index()
    begin = pd.Timestamp(start) if start else pd.Timestamp.min
    # 日更只读 start 前几天起的价格(跨过周末)；那几天没价格(长停牌、新上市)时才读全段，才知道 start 前最后一个有价格的日子
    close = closes((begin - pd.Timedelta(days=7)).strftime('%Y%m%d')) if start else closes(None)
    if start and not (close.index < begin).any():
        close = closes(None)
    if close.empty:
        return pd.DataFrame()
    before = close.index[close.index < begin]
    since = (before[-1] + pd.Timedelta(days=1)).strftime('%Y%m%d') if len(before) else None
    from qteasy.readers import events as read_events   # 金额经读取函数折成港币(没有汇率的为空)
    events = {table: read_events(ts_code, table, since, end, currency='HKD')
              for table in ('hk_split', 'hk_dividend', 'hk_spinoff', 'hk_allotment')}
    if all(df.empty for df in events.values()):
        return pd.DataFrame()
    basic = ds.read_security_data('hk_stock_basic', shares=ts_code, primary_key_in_index=False)
    listed = pd.to_datetime(basic.loc[basic['end_date'].isna(), 'list_date']).max() if not basic.empty else pd.NaT
    listed = pd.Timestamp.min if pd.isna(listed) else listed

    def read(table):  # 事件归到日线里当天或之后的第一天；超出本地价格的、上市日及之前的不写
        df = events[table]
        if df.empty:
            return df
        date = pd.to_datetime(df['ex_date'])
        pos = close.index.searchsorted(date)
        keep = (pos < len(close)) & (date >= close.index[0]) & (date > listed)
        return df[keep].assign(day=close.index[pos[keep]], ex_date=date[keep])
    split = {}
    spl = read('hk_split')
    for t, r in zip(spl['day'], spl['numerator'] / spl['denominator']) if not spl.empty else []:
        split[t] = split.get(t, 1.0) * r
    div = read('hk_dividend')
    if not div.empty:
        lost = div['cash_div_tax'].isna()
        if lost.any():
            warnings.warn(f'hk_stock_adj_factor {ts_code}: dropped dividends without fx rate to HKD on '
                          f'{sorted(div.loc[lost, "ex_date"].dt.strftime("%Y-%m-%d"))}')
    rights = {}
    alt = read('hk_allotment')
    prev = close.shift()
    for t, q, s in zip(alt['day'], alt['ratio'], alt['price']) if not alt.empty else []:
        if pd.notna(prev[t]) and prev[t] > s:   # 本地第一天的没有前收，不写
            rights[t] = rights.get(t, 1.0) * prev[t] * (1 + q) / (prev[t] + q * s)
    cash = [df.set_index('day')[col] for df, col in ((div, 'cash_div_tax'), (read('hk_spinoff'), 'value')) if not df.empty]
    cash = pd.concat(cash).dropna().groupby(level=0).sum() if cash else pd.Series(dtype='float64')
    ratio = {}
    for t in set(split) | set(cash.index) | set(rights):
        v = cash.get(t, 0.0)
        r = (split.get(t, 1.0) + (v / close[t] if v > 0 and close[t] > 0 else 0.0)) * rights.get(t, 1.0)
        if r != 1.0:
            ratio[t] = r
    ratio = {t: r for t, r in ratio.items() if t >= begin}
    if not ratio:
        return pd.DataFrame()
    res = pd.DataFrame(sorted(ratio.items()), columns=['trade_date', 'adj_ratio'])
    res.insert(0, 'ts_code', ts_code)
    return res


def hk_stock_daily(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """港股日线行情(理杏仁 hk/company/candlestick，不复权 ex_rights)：[start, end] 两端包含，跨度 ≤10 年(文档)；start 截到上市日(_listed)。
    存开高低收、成交量、成交额；change(涨跌幅，可由收盘算出)不存，to_r(换手率)属于 indicator 表，这里不存。
    """
    if ts_code is None:
        return pd.DataFrame()
    listed = _listed(ts_code, start, end)
    if listed is None:
        return pd.DataFrame()
    start = listed[1]
    end = regulate_date_format(end, force_format='date') if end else None
    data = guard('lixingren-hk-candlestick', dict(ts_code=ts_code, start=start, end=end),
                 lambda ts_code, start, end:
                 _lxr_post('hk/company/candlestick', stockCode=_to_lxr_code(ts_code), type='ex_rights',
                           startDate=start, endDate=end),
                 fmt='%Y-%m-%d')
    raw = _frame(data, _HK_TZ, {'date': 'date', 'open': 'num', 'high': 'num', 'low': 'num', 'close': 'num',
                        'volume': 'num', 'amount': 'num'})
    raw = keep_trade_days(raw, 'XHKG', f'lixingren candlestick {ts_code}')
    if raw.empty:
        return pd.DataFrame()
    return pd.DataFrame({
        'ts_code':    ts_code,
        'trade_date': raw['date'],
        'open':       raw['open'],
        'high':       raw['high'],
        'low':        raw['low'],
        'close':      raw['close'],
        'vol':        raw['volume'],
        'amount':     raw['amount'],
    })


def _back(start: str, days: int) -> str:
    """接口区间按事件日过滤、记录晚于事件日才出现的表：start 往前倒 days 天，日更才拉得到事件日在区间之前、公告在区间之内的记录。"""
    return (pd.Timestamp(start) - pd.Timedelta(days=days)).strftime('%Y-%m-%d') if start else None


def _listed(ts_code: str, start: str, end: str) -> tuple:
    """上市日截断：代码以前别的公司用过时(0020 之前是会德丰)，理杏仁的行情、指标、股本变动、财报把旧公司的也给在这个代码下，
    分红、拆股、配股、营收构成只给现在这家；一律按本地 hk_stock_basic 的上市日截掉。
    返回 (上市日, start)：start 为空或早于上市日的改成上市日；区间整个在上市日之前返回 None；没有上市日的不截(上市日为 Timestamp.min)。
    理杏仁的上市日个别记错(0901 记成旧公司的 2002-02-28，现在这家 2026-05-27 上市)，旧公司的数据截不掉，照存。"""
    basic = _live_basic(ts_code)
    listed = pd.to_datetime(basic['list_date']).iloc[0] if not basic.empty else pd.NaT
    listed = pd.Timestamp.min if pd.isna(listed) else listed
    start = regulate_date_format(start, force_format='date') if start else None
    if listed > pd.Timestamp.min and (start is None or pd.Timestamp(start) < listed):
        start = listed.strftime('%Y-%m-%d')
    if start and end and pd.Timestamp(start) > pd.Timestamp(regulate_date_format(end, force_format='date')):
        return None
    return listed, start


def _lxr_dated(path: str, ts_code: str, start: str, end: str, time_zone: str, fields: dict, cut: str, back: int = 0,
               span: int = 0) -> pd.DataFrame:
    """按股票 + [start, end](两端包含，跨度 ≤10 年)取理杏仁的逐条事件表，经 _frame(time_zone, fields) 规整；back 见 _back。
    start 先截到上市日(_listed)，cut 字段早于上市日的行丢掉(back 倒回去拉到的)。
    span > 0 时在函数里按 span 天一段依次请求(map 第 7 列分段会并行，要接着前一段算的表用这个)。"""
    listed = _listed(ts_code, start, end)
    if listed is None:
        return _frame([], time_zone, fields)
    listed, start = listed
    start = _back(start, back)
    end = regulate_date_format(end, force_format='date') if end else None
    windows = [(start, end)]
    if span and start and end:
        bounds = pd.date_range(start, end, freq=f'{span}D')
        windows = [(s.strftime('%Y-%m-%d'), (e - pd.Timedelta(days=1)).strftime('%Y-%m-%d'))
                   for s, e in zip(bounds, list(bounds[1:]) + [pd.Timestamp(end) + pd.Timedelta(days=1)])]
    data = [row for s, e in windows for row in
            guard(f'lixingren-{path}', dict(ts_code=ts_code, start=s, end=e),
                  lambda ts_code, start, end:
                  _lxr_post(path, stockCode=_to_lxr_code(ts_code), startDate=start, endDate=end),
                  fmt='%Y-%m-%d')]
    raw = _frame(data, time_zone, fields)
    return raw[~(raw[cut] < listed)]


def _live_basic(ts_code: str) -> pd.DataFrame:
    """本地 hk_stock_basic 里这个代码现在的行(多行表，见 _diff_rows)"""
    basic = _local_rows('hk_stock_basic', ts_code)
    return basic[basic['end_date'].isna()]


def _local_rows(table: str, ts_code: str) -> pd.DataFrame:
    """本地事件表里这只股票的全部行(下载函数读依赖表用)"""
    from qteasy import QT_DATA_SOURCE
    return QT_DATA_SOURCE.read_security_data(table, shares=ts_code, primary_key_in_index=False)


def hk_split(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """A 事件表(与 us_split 同一张表的形式)：理杏仁 hk/company/split，拆细、合并、红股都在这里，
    splitRatio = 拆后 ÷ 拆前(0700 2014 一拆五为 5，0981 2016 十合一为 0.1，0012 十送一为 1.1)，照存在 numerator、denominator 为 1，同一除权日多行相乘。
    接口区间按公告日过滤，除权晚公告 1~3 个月：start 倒 366 天，区间内公告的全部写回。缺除权日或比例不为正的丢弃并警告。
    公告日(date)同一除权日多行取最早的。"""
    if ts_code is None:
        return pd.DataFrame()
    raw = _lxr_dated('hk/company/split', ts_code, start, end, cut='exDate', back=366, time_zone=_HK_TZ,
                     fields={'date': 'date', 'exDate': 'date', 'splitRatio': 'num'})
    dirty = raw['exDate'].isna() | ~(raw['splitRatio'] > 0)
    if dirty.any():
        warnings.warn(f'lixingren split {ts_code}: dropped {int(dirty.sum())} records without exDate or with splitRatio <= 0')
        raw = raw[~dirty]
    if raw.empty:
        return pd.DataFrame()
    res = raw.groupby('exDate', as_index=False).agg(ratio=('splitRatio', 'prod'), ann=('date', 'min'))
    return pd.DataFrame({'ts_code': ts_code, 'ex_date': res['exDate'], 'numerator': res['ratio'], 'denominator': 1.0,
                         'ann_date': res['ann']})


def hk_allotment(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """E 事件表(与 us_allotment 同一张表的形式)：理杏仁 hk/company/allotment，供股、公开发售。
    allotmentRatio = 每股配几股(1398 2010 每 10 股配 0.45 股为 0.045)，allotmentPrice 为配股价，照存。
    同一除权日多条：配股数相加、配股价按配股数加权(理论除权价不变)，币种不一的丢弃并警告。
    接口区间按公告日过滤，除权晚公告 1~4 个月(1398 公告 2010-07-28、除权 11-22)：start 倒 366 天，区间内公告的全部写回。缺除权日或比例不为正的丢弃并警告。"""
    if ts_code is None:
        return pd.DataFrame()
    raw = _lxr_dated('hk/company/allotment', ts_code, start, end, cut='exDate', back=366, time_zone=_HK_TZ,
                     fields={'date': 'date', 'exDate': 'date', 'currency': 'str',
                             'allotmentRatio': 'num', 'allotmentPrice': 'num', 'allotmentShares': 'num'})
    dirty = raw['exDate'].isna() | ~(raw['allotmentRatio'] > 0)
    if dirty.any():
        warnings.warn(f'lixingren allotment {ts_code}: dropped {int(dirty.sum())} records without exDate or with allotmentRatio <= 0')
        raw = raw[~dirty]
    mixed = raw.groupby('exDate')['currency'].transform('nunique') > 1
    if mixed.any():
        warnings.warn(f'lixingren allotment {ts_code}: dropped ex-dates with mixed currencies {sorted(set(raw.loc[mixed, "exDate"].dt.strftime("%Y-%m-%d")))}')
        raw = raw[~mixed]
    if raw.empty:
        return pd.DataFrame()
    g = raw.assign(paid=raw['allotmentRatio'] * raw['allotmentPrice']).groupby('exDate')
    ratio = g['allotmentRatio'].sum()
    return pd.DataFrame({'ratio': ratio, 'price': g['paid'].sum() / ratio, 'currency': g['currency'].first(),
                         'ann_date': g['date'].min(), 'shares': g['allotmentShares'].sum(min_count=1)}) \
        .rename_axis('ex_date').reset_index().assign(ts_code=ts_code)


def hk_equity_change(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """D 事件表(与 us_equity_change 同一张表的形式，多 h_share)：每日股本 = 不晚于当天的最新一行。
    理杏仁每条记录只给变动后的总股本(capitalization)和 H 股(capitalizationH)；原因是公司自填的文本(一只股票几十种写法、简繁混用、
    2635 拆股写成"并股")，不按原因分类，只有两类：
        拆合股：本地 hk_split 的除权日，上一行 × (比例 − 1) 按股取整；理杏仁当天自己的记录已是拆后的股数，余下的差额记校准
        校准：其余每条记录，变动股数 = 与上一行之差
    同一次变动常记两遍：一条精确、带 capitalizationH，一条四舍五入到万、不带 H；7 天内有带 H、相差不到 1 万股的，丢掉不带 H 的那条
    (样本 44 只 10 年：不带 H 的 292 条里 92 条如此；其余是真实记录，如 0005 2020~2021 的月报，照留)。
    接口区间按变动日过滤，公告晚 0~7 天、录入再晚几天：start 倒 30 天；区间第一行的变动股数接着本地区间前的最后一行算，
    所以全量也不分段(map 第 7 列为空)，函数里按 10 年一段依次请求。"""
    if ts_code is None:
        return pd.DataFrame()
    listed = _listed(ts_code, start, end)
    if listed is None:
        return pd.DataFrame()
    start = listed[1]
    raw = _lxr_dated('hk/company/equity-change', ts_code, start, end, cut='date', back=30, span=3600, time_zone=_HK_TZ,
                     fields={'date': 'date', 'capitalization': 'num', 'capitalizationH': 'num'})
    since = _back(start, 30)
    until = pd.Timestamp(regulate_date_format(end, force_format='date')) if end else None
    return _hk_equity_rows(ts_code, raw, since, until)


def _hk_equity_rows(ts_code: str, raw: pd.DataFrame, since, until) -> pd.DataFrame:
    """理杏仁记录(date, capitalization, capitalizationH) → hk_equity_change 的行：去重、拆合股、变动股数接着本地 since 之前的最后一行。
    since 为空时不接本地(全量)；until 为空时拆股取到最后一条记录。"""
    dirty = raw['date'].isna() | raw['capitalization'].isna()
    if dirty.any():
        warnings.warn(f'lixingren equity-change {ts_code}: dropped {int(dirty.sum())} records without date or capitalization')
        raw = raw[~dirty]
    if raw.empty:
        return pd.DataFrame()
    exact = raw[raw['capitalizationH'].notna()]
    rounded = raw[raw['capitalizationH'].isna() & (raw['capitalization'] % 10000 == 0)]
    twin = [((exact['date'] - t).abs() <= pd.Timedelta(days=7)) & ((exact['capitalization'] - c).abs() < 10000)
            for t, c in zip(rounded['date'], rounded['capitalization'])]
    raw = raw.drop(rounded.index[[bool(t.any()) for t in twin]])
    if raw['date'].duplicated().any():   # 去重后同一天仍有两条：数据源的脏记录，留带 H 的那条并警告
        warnings.warn(f'lixingren equity-change {ts_code}: several records on {sorted(set(raw.loc[raw["date"].duplicated(), "date"].dt.strftime("%Y-%m-%d")))[:5]}, kept one')
    raw = raw.sort_values(['date', 'capitalizationH'], na_position='first').groupby('date').last()
    from qteasy.sharadarfuncs import _change_rows
    prev = _local_rows('hk_equity_change', ts_code) if since else pd.DataFrame()
    prev = prev.assign(change_date=pd.to_datetime(prev['change_date']), total_share=pd.to_numeric(prev['total_share']),
                       h_share=pd.to_numeric(prev['h_share'])) if not prev.empty else prev   # 同股不同权的没有 H 股股本，全空的列读出来是 None
    prev = prev[prev['change_date'] < pd.Timestamp(since)].sort_values('change_date') if since and not prev.empty else prev.iloc[0:0]
    last = prev.iloc[-1] if not prev.empty else None
    spl = _local_rows('hk_split', ts_code)
    ratio = ((spl['numerator'] / spl['denominator']).groupby(pd.to_datetime(spl['ex_date'])).prod()
             if not spl.empty else pd.Series(dtype='float64', index=pd.DatetimeIndex([])))
    ratio = ratio[(ratio.index > (last['change_date'] if last is not None else pd.Timestamp.min))
                  & (ratio.index <= (until if until is not None else raw.index.max()))]
    res = _change_rows(ts_code, raw['capitalization'], ratio, last['total_share'] if last is not None else float('nan'))
    h = _change_rows(ts_code, raw['capitalizationH'], ratio, last['h_share'] if last is not None else float('nan'))
    return res.merge(h[['change_date', 'change_type', 'total_share']].rename(columns={'total_share': 'h_share'}),
                     on=['change_date', 'change_type'], how='left')


def hk_mainbz(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """港股营收构成(理杏仁 operation-revenue-constitution)：每期按业务、按地区两棵树，子项带父项名；合計行没有父项，父项记它自己；
    只作标题的行(没有数值)不存。接口的 date 是结账日(UTC 格式，转成香港日期)，存 end_date；值是年初累计(同 hk_income 的
    q.t_o)，cumulative 1。接口没有 reportType：每个结账日一份财报，期别和财年取本地依赖表 hk_income 同一结账日那一行的；
    hk_income 里没有这个结账日的对不上是哪份财报，丢弃并警告。
    接口区间按期末过滤，公告晚 1~4 个月：start 倒 366 天。
    个别股票接口服务器报 500(它自己的 TypeError)：是数据源对这只股票的问题，跳过这只并警告。
    """
    if ts_code is None:
        return pd.DataFrame()
    from qteasy import QT_DATA_SOURCE
    try:
        raw = _lxr_dated('hk/company/operation-revenue-constitution', ts_code, start, end, cut='date', back=366, time_zone=_HK_TZ,
                         fields={'date': 'date', 'declarationDate': 'date', 'currency': 'str', 'dataList': 'obj'})
    except LxrServerError as e:
        warnings.warn(f'lixingren operation-revenue-constitution {ts_code} [{start}, {end}]: server error, skipped ({e})')
        return pd.DataFrame()
    if raw.empty:
        return pd.DataFrame()
    income = QT_DATA_SOURCE.read_security_data('hk_income', shares=ts_code, primary_key_in_index=False)
    rows = []
    for _, r in raw.iterrows():
        for item in r['dataList'] or []:
            if item.get('revenue') is None and item.get('costs') is None:
                continue
            rows.append((r['date'], r['declarationDate'], r['currency'],
                         item.get('parentItemName') or item['itemName'], item['itemName'],
                         item.get('revenue'), item.get('costs'), item.get('grossProfitMargin')))
    res = pd.DataFrame(rows, columns=['end_date', 'ann_date', 'curr_type', 'bz_parent', 'bz_item',
                                      'bz_sales', 'bz_cost', 'gross_margin'])
    res['ts_code'] = ts_code
    res['end_date'] = pd.to_datetime(res['end_date'])
    res['ann_date'] = pd.to_datetime(res['ann_date'])
    if not income.empty:
        income = income[(income['source'] == 'lixingren') & (income['cumulative'] == 1)]
    labels = (income.assign(end_date=pd.to_datetime(income['end_date']))[['end_date', 'period', 'fiscal_year']]
              .drop_duplicates('end_date') if not income.empty else pd.DataFrame(columns=['end_date', 'period', 'fiscal_year']))
    res = res.merge(labels, on='end_date', how='left').assign(cumulative=1)
    dirty = res['period'].isna()
    if dirty.any():
        warnings.warn(f'hk_mainbz {ts_code}: dropped {int(dirty.sum())} rows whose end_date is not in hk_income '
                      f'({sorted(set(res.loc[dirty, "end_date"].dt.strftime("%Y-%m-%d")))[:5]})')
        res = res[~dirty]
    return res[['ts_code', 'end_date', 'bz_parent', 'bz_item', 'period', 'cumulative', 'fiscal_year', 'ann_date',
                'bz_sales', 'bz_cost', 'gross_margin', 'curr_type']]


# ── 财报：理杏仁 hk/company/fs/<fsTableType>，按 hk_stock_basic.fs_type 路由；列对现有 hk_income / hk_balance 结构 ──

_FS_INCOME_COMMON = {   # hk_income 列 → 理杏仁利润表字段，六类财报都有的科目
    'total_profit': 'ps.tp', 'income_tax': 'ps.ite', 'bottom_line_net_income': 'ps.np',
    'n_income_attr_p': 'ps.npatoshopc', 'basic_eps': 'ps.beps', 'diluted_eps': 'ps.deps',
}
_FS_INCOME = {   # 按 fs_type 的上半部分。只对有明确对应的科目；FMP 的 da/ebitda/ebit/operating_income 等没有对应，留空
    'non_financial': {'revenue': 'ps.toi', 'oper_cost': 'ps.oc', 'gross_profit': 'ps.gp', 'rd_exp': 'ps.rade',
                      'sell_exp': 'ps.se', 'admin_exp': 'ps.ae', 'interest_income': 'ps.iiife', 'interest_expense': 'ps.fc'},
    'bank':          {'revenue': 'ps.toi', 'interest_income': 'ps.ii', 'interest_expense': 'ps.ie', 'net_interest_income': 'ps.nii',
                      'operating_expense': 'ps.toe', 'admin_exp': 'ps.baae'},
    'security':      {'revenue': 'ps.toi', 'interest_income': 'ps.ii', 'interest_expense': 'ps.ie', 'net_interest_income': 'ps.nii',
                      'operating_expense': 'ps.toe', 'admin_exp': 'ps.baae'},
    'insurance':     {'revenue': 'ps.toi', 'operating_expense': 'ps.toe', 'admin_exp': 'ps.baae'},
    'other_financial': {'revenue': 'ps.toi', 'net_interest_income': 'ps.nii', 'operating_expense': 'ps.toe', 'admin_exp': 'ps.baae'},
    'reit':          {'revenue': 'ps.toi', 'admin_exp': 'ps.baae', 'interest_income': 'ps.iiife', 'interest_expense': 'ps.fc'},
}
_FS_BALANCE_COMMON = {  # hk_balance 列 → 理杏仁资产负债表字段，六类都有的科目
    'total_assets': 'bs.ta', 'total_liab': 'bs.tl', 'total_equity': 'bs.toe', 'common_stock': 'bs.sc',
    'cap_rese': 'bs.capr', 'treasury_stock': 'bs.is', 'retained_earnings': 'bs.rtp', 'preferred_stock': 'bs.psioei',
    'oth_eqt_tools': 'bs.oei', 'total_hldr_eqy_exc_min_int': 'bs.tetshaoehopc', 'minority_int': 'bs.etmsh',
    'goodwill': 'bs.gw', 'intan_assets': 'bs.ia', 'goodwill_intang': 'bs.gwaia', 'ppe_net': 'bs.ppe',
    'defer_tax_liab_ncur': 'bs.ditl', 'taxes_payable': 'bs.tp',
}
_DITA = {'defer_tax_assets': 'bs.dita'}   # REIT 的资产负债表没有递延所得税资产
_FS_BALANCE_CURRENT = {  # 有流动/非流动划分的类型(非金融、REIT)
    'cash': 'bs.cabb', 'net_receivables': 'bs.nraar', 'accounts_receiv': 'bs.ar', 'inventories': 'bs.i',
    'total_cur_assets': 'bs.tca', 'total_nca': 'bs.tnca', 'acct_payable': 'bs.ap', 'total_payable': 'bs.npaap',
    'st_debt': 'bs.stl', 'lease_liab_cur': 'bs.stll', 'total_cur_liab': 'bs.tcl', 'lt_debt': 'bs.ltl',
    'lease_liab_ncur': 'bs.ll', 'total_ncl': 'bs.tncl',
}
_FS_BALANCE = {
    'non_financial': {**_FS_BALANCE_CURRENT, **_DITA, 'st_investments': 'bs.sti', 'lt_investments': 'bs.olti',
                      'deferred_revenue': 'bs.cl', 'defer_rev_ncur': 'bs.ltcl'},
    'reit':          _FS_BALANCE_CURRENT,
    'bank':          {**_DITA, 'cash': 'bs.cabwcb'},
    'security':      {**_DITA, 'cash': 'bs.cabb', 'accounts_receiv': 'bs.ar', 'acct_payable': 'bs.ap', 'st_debt': 'bs.stl',
                      'lt_debt': 'bs.ltl', 'lease_liab': 'bs.ll', 'deferred_revenue': 'bs.cl'},
    'insurance':     {**_DITA, 'cash': 'bs.cabb', 'accounts_receiv': 'bs.ar', 'acct_payable': 'bs.ap', 'st_debt': 'bs.stl', 'lt_debt': 'bs.ltl'},
    'other_financial': {**_DITA, 'cash': 'bs.cabb', 'total_debt': 'bs.l'},
}
_FS_FIELDS = {   # 理杏仁六类财报各自认的字段(文档)，利润表 ps / 资产负债表 bs；取数时整类全取，对不上现有列的存成 ps_代码 / bs_代码
                 # 不取专用表已有的：bs.mc/pe_ttm/pb/ps_ttm/pcf_ttm/dyr(hk_stock_indicator)、bs.tsc(hk_equity_change)
    'ps': {
        'non_financial': ["toi", "oi", "ii", "faci", "or", "oc", "ie", "face", "gp", "gp_m", "se", "ae", "fe", "fc", "iiife", "nfceg", "rade", "sbcc", "se_r", "ae_r", "oe_r", "fe_r", "rade_r", "foe_r", "ivi", "iifaajv", "iftdofamaac", "ciofv", "fvcoip", "ailor", "cilor", "ooi", "ooe", "tp", "rade_tp_r", "ite", "ite_tp_r", "np", "np_s_r", "npatshaoehopc", "npatoshopc", "npatmsh", "adddicwrornci", "nonifrs_op", "nonifrs_opatoehopc", "beps", "deps", "natooci", "tci", "tciatshaoehopc", "tciatoshopc", "tciatmsh", "tciatrnci", "da", "da_om", "d_np_r", "ra", "spc_a"],
        'bank': ["toi", "nii", "ii", "ie", "nfaci", "faci", "face", "ep", "ivi", "iifaajv", "iftdofamaac", "ooi", "toe", "tas", "baae", "ailor", "cilor", "oail", "ooe", "tp", "ite", "ite_tp_r", "np", "np_s_r", "npatshaoehopc", "npatoshopc", "npatmsh", "adddicwrornci", "nonifrs_op", "nonifrs_opatoehopc", "beps", "deps", "natooci", "tci", "tciatshaoehopc", "tciatoshopc", "tciatmsh", "tciatrnci", "da", "da_om", "d_np_r", "ra", "spc_a"],
        'security': ["toi", "nii", "ii", "ie", "nfaci", "nfifb", "nfifib", "nfifam", "ivi", "iifaajv", "iftdofamaac", "oic", "ciofv", "ei", "adi", "ooi", "toe", "tas", "baae", "ailor", "cilor", "oail", "ooe", "tp", "ite", "ite_tp_r", "np", "np_s_r", "npatshaoehopc", "npatoshopc", "npatmsh", "adddicwrornci", "nonifrs_op", "nonifrs_opatoehopc", "beps", "deps", "natooci", "tci", "tciatshaoehopc", "tciatoshopc", "tciatmsh", "tciatrnci", "da", "da_om", "d_np_r", "ra", "spc_a"],
        'insurance': ["toi", "ep", "ir", "iifb", "ii", "nifaci", "ivi", "iifaajv", "iftdofamaac", "oic", "ciofv", "ei", "adi", "ooi", "toe", "s", "ce", "crcfri", "iiicr", "irrcfri", "phdrfpip", "rie", "ise", "aoripp", "arfri", "iifefici", "nrifefrich", "tas", "baae", "wdopr", "ercfri", "ie", "face", "niface", "cilor", "ailor", "oail", "ooe", "tp", "ite", "ite_tp_r", "np", "np_s_r", "npatshaoehopc", "npatoshopc", "npatmsh", "adddicwrornci", "nonifrs_op", "nonifrs_opatoehopc", "beps", "deps", "natooci", "tci", "tciatshaoehopc", "tciatoshopc", "tciatmsh", "tciatrnci", "da", "da_om", "d_np_r", "ra", "spc_a"],
        'reit': ["toi", "poe", "mpf", "npi", "baae", "fe", "fc", "iiife", "nfceg", "fvcoip", "ivi", "iifaajv", "iftdofamaac", "tp", "ite", "ite_tp_r", "np", "np_s_r", "npatshaoehopc", "npatoshopc", "npatmsh", "adddicwrornci", "nonifrs_op", "nonifrs_opatoehopc", "beps", "deps", "natooci", "tci", "tciatshaoehopc", "tciatoshopc", "twuh", "tciatmsh", "tciatrnci", "da", "da_om", "d_np_r", "ra", "spc_a", "tda", "dtuh", "dtuh_tda_r"],
        'other_financial': ["toi", "nii", "nfaci", "ep", "ivi", "iifaajv", "iftdofamaac", "ooi", "toe", "tas", "baae", "ailor", "cilor", "oail", "ooe", "tp", "ite", "ite_tp_r", "np", "np_s_r", "npatshaoehopc", "npatoshopc", "npatmsh", "adddicwrornci", "nonifrs_op", "nonifrs_opatoehopc", "beps", "deps", "natooci", "tci", "tciatshaoehopc", "tciatoshopc", "tciatmsh", "tciatrnci", "da", "da_om", "d_np_r", "ra", "spc_a"],
    },
    'bs': {
        'non_financial': ["ta", "tca", "tca_ta_r", "cabb", "cabb_ta_r", "lcabb", "std", "laatc", "i", "nraar", "nr", "ar", "rf", "lr", "tr", "ca", "sti", "osti", "dfa", "fiafvtpol", "fiaac", "fiafvtoci", "afsfa", "ahfs", "cpdoraoa", "tnca", "tnca_ta_r", "td", "nclcabb", "nclaatc", "ncca", "nclr", "ppe", "ppe_ta_r", "lur", "roua", "ba", "oaga", "cip", "rei", "ltei", "olti", "iiaajv", "iia", "iijv", "gwaia", "gw", "ia", "dita", "ncdfa", "ncfiafvtpol", "ncfiaac", "ncfiafvtoci", "ncafsfa", "htmi", "ncahfs", "ltar", "ncpdoraoa", "tl", "tl_ta_r", "tcl", "tcl_tl_r", "stl", "stpl", "stbp", "cbistbp", "snistbp", "ostbp", "tp", "otp", "npaap", "np", "ap", "didwioy", "cl", "al", "stll", "dfl", "flafvtpol", "stafcrdaoraol", "tncl", "tncl_tl_r", "ltl", "ltpl", "bp", "psibp", "cpsibp", "pcsibp", "cbibp", "snibp", "obp", "ditl", "ltdi", "ltcl", "ncal", "ll", "ltdfl", "ltflafvtpol", "ltafcrdaoraol", "toe", "toe_ta_r", "sc", "spa", "oei", "psioei", "pcsioei", "cbioei", "capr", "is", "r", "rr", "ors", "surr", "rtp", "shfsas", "tetshaoehopc", "tetoshopc", "etmsh", "rnci", "ep_stn"],
        'bank': ["ta", "cabwcb", "pm", "bwbaofi", "pwbaofi", "fahursa", "laatc", "hkgcoi", "dfa", "fi", "fiafvtpol", "fiaac", "diafvtoci", "deiafvtoci", "afsfa", "htmi", "ppe", "ppe_ta_r", "ltei", "roua", "iiaajv", "iia", "iijv", "gwaia", "gw", "ia", "tr", "dita", "oa", "tl", "tl_ta_r", "bfcb", "dfbaofi", "pfbaofi", "fasurpa", "cd", "hkcnic", "dfl", "flafvtpol", "sawp", "tp", "cl", "ll", "al", "bp", "psibp", "cpsibp", "pcsibp", "cbibp", "snibp", "obp", "intp", "ditl", "ol", "toe", "toe_ta_r", "sc", "spa", "oei", "psioei", "pcsioei", "cbioei", "capr", "is", "r", "rr", "ors", "surr", "rtp", "shfsas", "tetshaoehopc", "tetoshopc", "etmsh", "rnci", "ep_stn"],
        'security': ["ta", "cabb", "choboc", "cabb_ta_r", "sr", "dhoboc", "fahursa", "ma", "rfd", "ar", "ir", "dfa", "fi", "fiafvtpol", "fiaac", "diafvtoci", "deiafvtoci", "afsfa", "htmi", "ahfs", "ltei", "rei", "ppe", "ppe_ta_r", "cip", "roua", "gwaia", "gw", "ia", "dita", "oa", "tl", "tl_ta_r", "stl", "stfip", "pfbaofi", "fasurpa", "dfl", "flafvtpol", "stoa", "ssoa", "sawp", "tp", "ap", "intp", "cl", "al", "ltl", "bp", "psibp", "cpsibp", "pcsibp", "cbibp", "snibp", "obp", "ll", "ditl", "ol", "toe", "toe_ta_r", "sc", "spa", "oei", "psioei", "pcsioei", "cbioei", "capr", "is", "r", "rr", "ors", "surr", "rtp", "shfsas", "tetshaoehopc", "tetoshopc", "etmsh", "rnci", "ep_stn"],
        'insurance': ["ta", "cabb", "cabb_ta_r", "td", "sr", "pwbaofi", "fahursa", "rica", "ar", "ir", "pr", "rir", "uprrfri", "crrfri", "lirrfri", "lthirrfri", "ica", "crorir", "phpl", "ltar", "laatc", "dfa", "fi", "fiafvtpol", "fiaac", "diafvtoci", "deiafvtoci", "afsfa", "htmi", "ltei", "sd", "rei", "ppe", "ppe_ta_r", "gwaia", "gw", "ia", "roua", "dita", "oa", "saa", "tl", "tl_ta_r", "stl", "bfcb", "dfbaofi", "pfbaofi", "fasurpa", "cd", "dfl", "flafvtpol", "icl", "ricl", "stoa", "ap", "afc", "pria", "facp", "rip", "sawp", "tp", "intp", "cp", "phdp", "phd", "icr", "uepr", "cr", "lir", "lthir", "ltl", "bp", "psibp", "cpsibp", "pcsibp", "cbibp", "snibp", "obp", "ll", "ditl", "sal", "al", "ol", "toe", "toe_ta_r", "sc", "spa", "oei", "psioei", "pcsioei", "cbioei", "capr", "is", "r", "rr", "ors", "surr", "rtp", "shfsas", "tetshaoehopc", "tetoshopc", "etmsh", "rnci", "ev", "evolahib", "evolib", "evohib", "ep_stn"],
        'reit': ["ta", "tca", "tca_ta_r", "cabb", "cabb_ta_r", "lcabb", "i", "nraar", "nr", "ar", "tr", "dfa", "cpdoraoa", "tnca", "tnca_ta_r", "ppe", "rei", "iiaajv", "iia", "iijv", "gwaia", "gw", "ia", "ncdfa", "ncpdoraoa", "tl", "tl_ta_r", "tcl", "tcl_tl_r", "stl", "tp", "npaap", "np", "ap", "stll", "dfl", "stafcrdaoraol", "tncl", "tncl_tl_r", "ltl", "ll", "ditl", "ltdfl", "ltafcrdaoraol", "toe", "toe_ta_r", "sc", "spa", "oei", "psioei", "pcsioei", "cbioei", "capr", "is", "r", "rr", "ors", "surr", "rtp", "shfsas", "tetshaoehopc", "tetoshopc", "etmsh", "rnci", "uii", "ep_stn"],
        'other_financial': ["ta", "cabb", "cabb_ta_r", "laatc", "dfa", "fiafvtpol", "fiafvtoci", "ppe", "ppe_ta_r", "roua", "rei", "iiaajv", "iia", "iijv", "gwaia", "gw", "ia", "dita", "oa", "tl", "tl_ta_r", "l", "dfl", "flafvtpol", "tp", "ditl", "ol", "toe", "toe_ta_r", "sc", "spa", "oei", "psioei", "pcsioei", "cbioei", "capr", "is", "r", "rr", "ors", "surr", "rtp", "shfsas", "tetshaoehopc", "tetoshopc", "etmsh", "rnci", "ep_stn"],
    },
}
_FS_ENDPOINT = {t: f'hk/company/fs/{t}' for t in
                ('non_financial', 'bank', 'security', 'insurance', 'reit', 'other_financial')}
_FS_PERIOD = {   # reportType → (季度期别, 半年期别)
    'first_quarterly_report': ('Q1', None), 'interim_report': ('Q2', 'H1'),
    'third_quarterly_report': ('Q3', None), 'annual_report': ('Q4', 'H2')}


def _lxr_fs(ts_code: str, start: str, end: str, kind: str, common: dict, by_type: dict, flow: bool) -> pd.DataFrame:
    """单只股票的理杏仁财报：[start, end] 两端包含，跨度 ≤10 年(文档)，单只股票一次最多 128 个指标(文档)，超过分批请求。
    接口区间按财报日过滤，公告晚 1~4 个月：start 截到上市日(_listed)后倒 366 天(_back)，财报日早于上市日的丢掉。
    财报类型读本地依赖表 hk_stock_basic 的 fs_type，六类各认一套字段(_FS_FIELDS[kind][fs_type])，整类全取：
    能对上现有列的(common + by_type[fs_type])填进那一列，其余存成 kind_代码 列；没有 fs_type 的返回空。
    接口给什么落什么，不加减：每份财报一个口径一行，期别按 reportType(一季报 Q1、中报 Q2 / H1、三季报 Q3、年报 Q4 / H2)。
    q.t_o(利润表是年初累计到本期，资产负债表是期末余额)记 Q1–Q4、cumulative 1；利润表另有 q.c_o 单季记 Q1–Q4、cumulative 0，
    hy.c_o 单个半年记 H1 / H2、cumulative 0；接口没给的口径(只出半年报的公司没有 q.c_o)没有那一行。
    reportType 不认识的记录无法定期，缺币种的金额无法解释，丢弃并警告。
    end_date 是财报日(实际截止日)，filing_date 是 reportDate(公告日)；利润表另存 auditOpinionType。
    fiscal_year 取 standardDate 的年份：理杏仁不给公司自称的年份，standardDate 是它的"标准财年时间"(文档：1-1 至 6-30
    结账的年报记上一年 Q4，季报、中报同样平移)，是接口里唯一的年份标识。它和公司自称可能不同(阿里截至 2026-03-31 的
    财年自称 2026，standardDate 是 2025-12-31)，公司自称见同一截止日的 FMP 行。
    """
    max_metrics = 128
    basic = _live_basic(ts_code)
    fs_type = basic['fs_type'].iloc[0] if not basic.empty else None
    if fs_type not in _FS_ENDPOINT:
        logger_core.info(f'lixingren fs {ts_code}: fs_type={fs_type} unknown, skipped')
        return pd.DataFrame()
    named = {m.split('.')[1]: col for col, m in {**common, **by_type[fs_type]}.items()}   # 代码 → 现有列
    fields = {code: named.get(code, f'{kind}_{code}') for code in _FS_FIELDS[kind][fs_type]}  # 代码 → 落到哪一列
    listed = _listed(ts_code, start, end)
    if listed is None:
        return pd.DataFrame()
    listed, start = listed
    start = _back(start, 366)   # 区间按财报日过滤，公告晚 1~4 个月
    end = regulate_date_format(end, force_format='date') if end else None
    groups = [('q', 't_o', 1)] + ([('q', 'c_o', 0), ('hy', 'c_o', 0)] if flow else [])   # (粒度, 口径, cumulative)
    metrics = sorted(f'{g}.{kind}.{c}.{v}' for g, v, _ in groups for c in fields)
    data = {}
    for i in range(0, len(metrics), max_metrics):
        chunk = metrics[i:i + max_metrics]
        part = guard(f'lixingren-{_FS_ENDPOINT[fs_type]}', dict(ts_code=ts_code, start=start, end=end),
                     lambda ts_code, start, end:
                     _lxr_post(_FS_ENDPOINT[fs_type], stockCodes=[_to_lxr_code(ts_code)],
                               startDate=start, endDate=end, metricsList=chunk),
                     fmt='%Y-%m-%d')
        for item in part:                                   # 同一份财报的各批合并(按财报日)
            got = data.setdefault(item['date'], item)
            for g in ('q', 'hy', 'y'):
                if g in item:
                    got.setdefault(g, {}).setdefault(kind, {}).update(item[g].get(kind, {}))
    if not data:
        return pd.DataFrame()

    def pick(item, gran, code, ctype):
        node = item.get(gran, {}).get(kind, {}).get(code, {})
        return node.get(ctype) if isinstance(node, dict) else None

    rows = []
    for item in data.values():
        report = item.get('reportType')
        if report not in _FS_PERIOD or not item.get('currency'):
            warnings.warn(f'lixingren fs {ts_code}: dropped a record with unknown reportType or without currency '
                          f'(date={item.get("date")!r}, reportType={report!r}, currency={item.get("currency")!r})')
            continue
        quarter, half = _FS_PERIOD[report]
        end_date = to_timezone_datetime(item['date'], _HK_TZ)
        base = dict(ts_code=ts_code, end_date=end_date,
                    filing_date=to_timezone_datetime(item.get('reportDate'), _HK_TZ),
                    fiscal_year=str(to_timezone_datetime(item['standardDate'], _HK_TZ).year) if item.get('standardDate') else None, currency=item['currency'], source='lixingren')
        if flow:
            base['audit_opinion'] = item.get('auditOpinionType')
        for gran, ctype, cumulative in groups:
            values = {col: pick(item, gran, c, ctype) for c, col in fields.items()}
            if not any(v is not None for v in values.values()):
                continue
            period = quarter if gran == 'q' else half
            if period is None:   # 一季报、三季报没有半年值，给了就是脏数据(9988 2026Q1 给的是上一整年 + 本季)
                warnings.warn(f'lixingren fs {ts_code}: dropped a {gran} value in a {report} (date={item.get("date")!r}), which has no such period')
                continue
            rows.append({**base, 'period': period, 'cumulative': cumulative, **values})
    res = pd.DataFrame(rows)
    return res[res['end_date'] >= listed] if not res.empty else res   # 上市前的财报(旧公司的，或招股书里的)不要


def hk_income(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """港股利润表(理杏仁，原始值)：该类全部 ps 字段，对上现有列的见 _FS_INCOME_COMMON + _FS_INCOME[fs_type]，其余 ps_代码。"""
    if ts_code is None:
        return pd.DataFrame()
    return _lxr_fs(ts_code, start, end, 'ps', _FS_INCOME_COMMON, _FS_INCOME, flow=True)


def hk_balance(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """港股资产负债表(理杏仁，原始值)：该类全部 bs 字段，对上现有列的见 _FS_BALANCE_COMMON + _FS_BALANCE[fs_type]，其余 bs_代码。"""
    if ts_code is None:
        return pd.DataFrame()
    return _lxr_fs(ts_code, start, end, 'bs', _FS_BALANCE_COMMON, _FS_BALANCE, flow=False)


_INDICATOR = {   # hk_stock_indicator 列 → 理杏仁 fundamental 指标。sp/spc/spa/tv/ta 与日线表重复、sharesPerLot 在股票表、估值统计是派生值，不存
    'turnover_rate': 'to_r', 'pe_ttm': 'pe_ttm', 'pb': 'pb', 'ps_ttm': 'ps_ttm', 'pcf_ttm': 'pcf_ttm', 'dv_ratio': 'dyr',
    'total_mv': 'mc', 'h_mv': 'mc_om', 'sc_hold': 'ah_sh', 'sc_hold_mv': 'ah_shm', 'sc_net_buy': 'mm_nba',
}


def hk_stock_indicator(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """港股每日估值指标(理杏仁 hk/company/fundamental/<fs_type>，按本地 hk_stock_basic 的 fs_type 路由)：
    [start, end] 两端包含，跨度 ≤10 年(文档)，start 截到上市日(_listed)；列见 _INDICATOR。
    """
    if ts_code is None:
        return pd.DataFrame()
    basic = _live_basic(ts_code)
    fs_type = basic['fs_type'].iloc[0] if not basic.empty else None
    if fs_type not in _FS_ENDPOINT:
        logger_core.info(f'lixingren fundamental {ts_code}: fs_type={fs_type} unknown, skipped')
        return pd.DataFrame()
    path = f'hk/company/fundamental/{fs_type}'
    listed = _listed(ts_code, start, end)
    if listed is None:
        return pd.DataFrame()
    start = listed[1]
    end = regulate_date_format(end, force_format='date') if end else None
    data = guard(f'lixingren-{path}', dict(ts_code=ts_code, start=start, end=end),
                 lambda ts_code, start, end:
                 _lxr_post(path, stockCodes=[_to_lxr_code(ts_code)], startDate=start, endDate=end,
                           metricsList=list(_INDICATOR.values())),
                 fmt='%Y-%m-%d')
    raw = _frame(data, _HK_TZ, {'date': 'date', **{m: 'num' for m in _INDICATOR.values()}})
    raw = keep_trade_days(raw, 'XHKG', f'lixingren fundamental {ts_code}')
    if raw.empty:
        return pd.DataFrame()
    res = pd.DataFrame({'ts_code': ts_code, 'trade_date': raw['date']})
    for col, m in _INDICATOR.items():
        res[col] = raw[m]
    return res


def _lxr_dividend(ts_code: str, start: str, end: str) -> pd.DataFrame:
    """理杏仁 hk/company/dividend，B、C 两张表同一个请求(开请求缓存时只发一次)。
    接口区间按公告日过滤，理杏仁录入晚于公告 8 天以上(实测中电 10-12 公告、10-20 未录)：start 倒 366 天，区间内公告的全部写回。"""
    return _lxr_dated('hk/company/dividend', ts_code, start, end, cut='exDate', back=366, time_zone=_HK_TZ,
                      fields={'date': 'date', 'dividend': 'num', 'currency': 'str',
                              'registerDate': 'date', 'exDate': 'date', 'paymentDate': 'date'})


def hk_dividend(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """B 事件表(与 us_dividend 同一张表的形式)：现金分红按除息日一行，同日多笔(季息 + 特别息)合计；金额是公告的币种(H 股多为人民币，
    汇丰为美元)。"无股息"的公告没有除息日，不写；有除息日没有金额的是实物分派，归 hk_spinoff。同日币种不一的丢弃并警告。"""
    if ts_code is None:
        return pd.DataFrame()
    return _dividend_rows(ts_code, _lxr_dividend(ts_code, start, end))


def _dividend_rows(ts_code: str, raw: pd.DataFrame) -> pd.DataFrame:
    """理杏仁分红记录(_lxr_dividend 的列) → hk_dividend 的行"""
    raw = raw[raw['exDate'].notna() & (raw['dividend'] > 0)]
    mixed = raw.groupby('exDate')['currency'].transform('nunique') > 1
    if mixed.any():
        warnings.warn(f'lixingren dividend {ts_code}: dropped ex-dates with mixed currencies {sorted(set(raw.loc[mixed, "exDate"].dt.strftime("%Y-%m-%d")))}')
        raw = raw[~mixed]
    if raw.empty:
        return pd.DataFrame()
    g = raw.groupby('exDate')
    return pd.DataFrame({'cash_div_tax': g['dividend'].sum(), 'currency': g['currency'].first(), 'ann_date': g['date'].min(),
                         'record_date': g['registerDate'].first(), 'pay_date': g['paymentDate'].first()}) \
        .rename_axis('ex_date').reset_index().assign(ts_code=ts_code)


def hk_spinoff(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """C 事件表(与 us_spinoff 同一张表的形式)：理杏仁把实物分派(分派子公司股份)记成一条分红：有除息日、没有现金金额。
    同样形式的还有"保证配额"(优先认购子公司新股，不分走价值，股价不调)，两者只在公告文字里分得开，
    所以再取理杏仁 hk/company/candlestick 的复权比率(_lxr_factor)，只认当天比率 > 1.001 的(1.00005 这类是比率的尾差)；
    日线从第一个候选除息日倒 30 天取起(区间第一天的比率接口不给)。
    同日另有现金分红的，比率分不开，不写并警告。子公司、配发比例只在公告文字里(0700 2023-01-05 每 10 股派 1 股美团)，
    不解析：spin_code、ratio、value、currency 为空；公告日取这条分红记录的公告日。"""
    if ts_code is None:
        return pd.DataFrame()
    return _spinoff_rows(ts_code, _lxr_dividend(ts_code, start, end), end)


def _spinoff_rows(ts_code: str, raw: pd.DataFrame, end: str) -> pd.DataFrame:
    """理杏仁分红记录(_lxr_dividend 的列) + 理杏仁复权比率 → hk_spinoff 的行"""
    raw = raw[raw['exDate'].notna()]
    cash = set(raw.loc[raw['dividend'] > 0, 'exDate'])
    days = set(raw.loc[raw['dividend'].isna(), 'exDate'])
    if days & cash:
        warnings.warn(f'lixingren dividend {ts_code}: in-specie on cash-dividend days {sorted(t.strftime("%Y-%m-%d") for t in days & cash)}, skipped')
    days = sorted(days - cash)
    if not days:
        return pd.DataFrame()
    candle = _lxr_factor(ts_code, _back(days[0].strftime('%Y-%m-%d'), 30), end)
    days = [day for day, p, i in _factor_rows(candle, days) if i is not None and candle['backwardComplexFactor'].iloc[i] > 1.001]
    if not days:
        return pd.DataFrame()
    ann = raw[raw['dividend'].isna()].groupby('exDate')['date'].min()
    return pd.DataFrame({'ts_code': ts_code, 'ex_date': days, 'spin_code': None, 'ratio': float('nan'), 'value': float('nan'), 'currency': None,
                         'ann_date': ann.reindex(days).values})
