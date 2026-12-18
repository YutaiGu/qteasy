# coding=utf-8
# ======================================
# File:     fmpfuncs.py
# Desc:
#   FMP (Financial Modeling Prep) data acquisition.
#   Pattern mirrors tsfuncs.py / akfuncs.py:
#     acquire_data(api_name, **kwargs) is
#     the single entry point called by
#     data_channels._fetch_table_data_from_fmp.
#
#   API key is read from qteasy.cfg:
#     fmp_api_key = YOUR_KEY
# ======================================

import io
import time
import warnings
import requests
import numpy as np
import pandas as pd

from qteasy._arg_validators import QT_CONFIG
from qteasy.__init__ import logger_core
from qteasy.utilfuncs import is_market_trade_day, regulate_date_format, to_timezone_datetime, get_current_timezone_datetime, \
    later_factor
from qteasy import api_guard
from qteasy.api_guard import guard, cached_request

_FMP_BASE = 'https://financialmodelingprep.com/stable'

# 撞限(HTTP 429)后依次等待这些秒数再重试同一请求，等完仍撞限则报错
_RATE_LIMIT_WAITS = (60, 120, 240)

def _get_api_key() -> str:
    return QT_CONFIG.get('fmp_api_key', '')


def _get_proxy():
    """qteasy.cfg 配置 fmp_proxy(如 http://127.0.0.1:7890)时仅 FMP 请求走该代理; 不配则直连。"""
    proxy = QT_CONFIG.get('fmp_proxy', '')
    return {'http': proxy, 'https': proxy} if proxy else None


class APIError(RuntimeError):
    """FMP 请求失败。按 HTTP 状态码和返回内容归类到 kind(FMP 出错时有时仍返回 200，错误信息在 body 里)：
    rate_limit 撞限 / auth 密钥无效 / plan 套餐不含该接口或参数 / not_found 无此接口或代码 /
    server 服务端或网络故障(status 为 None) / bad_body 返回了非数据的内容
    """
    def __init__(self, endpoint: str, status: int = None, text: str = ''):
        if status is None or status >= 500:
            kind = 'server'
        elif status == 429 or 'Limit Reach' in text:
            kind = 'rate_limit'
        elif status == 401 or 'Invalid API KEY' in text:
            kind = 'auth'
        elif status in (402, 403) or any(k in text for k in ('Premium', 'subscription', 'Restricted', 'Upgrade')):
            kind = 'plan'
        elif status == 404:
            kind = 'not_found'
        else:
            kind = 'bad_body'
        super().__init__(f'[{kind}] FMP {endpoint} HTTP {status}: {text}')
        self.kind, self.status = kind, status


@cached_request('fmp')
def _fmp_get(endpoint: str, **params) -> list:
    """向 FMP stable API 发起单次 GET 请求，返回 JSON list。调用方一律经 guard 调用。

    限流识别：HTTP 429 依次等待 _RATE_LIMIT_WAITS 后重试同一请求，等完仍撞限则报错；
    主动节流由 refill 的 download_batch_size/interval 统一负责。
    报错不带 url（含 apikey），避免泄露密钥。
    """
    params['apikey'] = _get_api_key()
    retry_delays = (1, 5, 30, 60)
    retry_statuses = {500, 502, 503, 504}
    attempt = 0
    limit_hits = 0
    while True:
        try:
            with requests.get(f'{_FMP_BASE}/{endpoint}', params=params, timeout=10,
                              proxies=_get_proxy()) as resp:
                if resp.ok and resp.headers.get('content-type', '').startswith('text/csv'):   # bulk 接口返回 CSV：值一律原样文本
                    return pd.read_csv(io.BytesIO(resp.content), dtype=str, keep_default_na=False).to_dict('records')
                body = resp.json() if resp.ok else None
                if isinstance(body, list):  # 正常数据一律是 list
                    return body
                error = APIError(endpoint, resp.status_code, str(body) if body is not None else resp.text[:300])
                if error.kind == 'rate_limit':  # 每分钟超限：等待后重试同一请求，不计入普通重试次数
                    if limit_hits == len(_RATE_LIMIT_WAITS):
                        raise error
                    time.sleep(_RATE_LIMIT_WAITS[limit_hits])
                    limit_hits += 1
                    continue
                if resp.status_code not in retry_statuses or attempt == len(retry_delays):
                    raise error
        except requests.exceptions.RequestException:
            if attempt == len(retry_delays):
                raise APIError(endpoint, None, 'request failed after 4 retries')
        time.sleep(retry_delays[attempt])
        attempt += 1


def us_index_basic(**_) -> pd.DataFrame:  # C 行附带 start/end，用不上
    """美股指数基本信息(FMP index-list)，只留 USD 计价的指数。"""
    raw = pd.DataFrame(guard('index-list', dict(), lambda: _fmp_get('index-list')))
    if raw.empty:
        raise ValueError('index-list returned no data')
    raw = raw[raw['currency'] == 'USD']
    return pd.DataFrame({
        'ts_code':  raw['symbol'].values,
        'name':     raw['name'].values,
        'exchange': raw['exchange'].values,
        'currency': raw['currency'].values,
    })


def fx_basic(**_) -> pd.DataFrame:  # C 行附带 start/end，用不上
    """外汇货币对基本信息(FMP forex-list)，只留对 USD 报价的货币对：库里的外币金额都是折成 USD 用的。"""
    raw = pd.DataFrame(guard('forex-list', dict(), lambda: _fmp_get('forex-list')))
    if raw.empty:
        raise ValueError('forex-list returned no data')
    raw = raw[raw['toCurrency'] == 'USD']
    return pd.DataFrame({
        'ts_code':       raw['symbol'].values,
        'from_currency': raw['fromCurrency'].values,
        'to_currency':   raw['toCurrency'].values,
        'from_name':     raw['fromName'].values,
        'to_name':       raw['toName'].values,
    })


def fx_daily(ts_code: str = None,
             start: str = None,
             end: str = None) -> pd.DataFrame:
    """外汇日线行情(FMP historical-price-eod/full)，[start, end] 左右闭。"""
    if ts_code is None:
        return pd.DataFrame()
    start = regulate_date_format(start, force_format='date') if start else None
    end = regulate_date_format(end, force_format='date') if end else None
    data = guard('historical-price-eod/full', dict(ts_code=ts_code, start=start, end=end),
                 lambda ts_code, start, end:
                 _fmp_get('historical-price-eod/full', symbol=ts_code, **{'from': start, 'to': end}),
                 fmt='%Y-%m-%d')
    if not data:
        return pd.DataFrame()
    raw = pd.DataFrame(data)
    return pd.DataFrame({
        'ts_code':    ts_code,
        'trade_date': pd.to_datetime(raw['date']),
        'open':       raw['open'],
        'high':       raw['high'],
        'low':        raw['low'],
        'close':      raw['close'],
        'vol':        raw['volume'],
    })


def acquire_data(api_name, **kwargs):
    """data_channels 的统一入口，按 api_name 分发到本模块的具体函数。"""
    func = globals()[api_name]
    return func(**kwargs)


def us_trade_calendar(start: str = None,
                      end: str = None,
                      is_open: int = None):
    """NYSE 交易日历：工作日减去交易所公布的全天休市日(FMP holidays-by-exchange)，提前收盘日算交易日。

    忽略 refill 的 start/end，返回 FMP 覆盖的全段(1970 至今后数年，日历必须超前于今天)，同港股 tsfuncs.hk_trade_cal。
    """
    data = guard('holidays-by-exchange', dict(start='1900-01-01', end='2100-12-31'),
                 lambda start, end:  # 该接口 from 不含当日，前推一天
                 _fmp_get('holidays-by-exchange', exchange='NYSE',
                          **{'from': (pd.Timestamp(start) - pd.Timedelta(days=1)).strftime('%Y-%m-%d'), 'to': end}),
                 fmt='%Y-%m-%d')
    if not data:
        raise ValueError('holidays-by-exchange(NYSE) returned no data')
    holidays = pd.DataFrame(data)
    closed = set(pd.to_datetime(holidays.loc[holidays['isClosed'] == True, 'date']))  # noqa: E712，None 为提前收盘
    cover_start = pd.Timestamp(f'{holidays["date"].min()[:4]}-01-01')
    cover_end = pd.Timestamp(f'{holidays["date"].max()[:4]}-12-31')

    days = pd.date_range(cover_start, cover_end, freq='D')
    cal = pd.DataFrame({'exchange': 'NYSE', 'cal_date': days.strftime('%Y%m%d'),
                        'is_open': [int(d.weekday() < 5 and d not in closed) for d in days]})
    cal['pretrade_date'] = cal['cal_date'].where(cal['is_open'] == 1).ffill().shift(1)

    if is_open is None:
        return cal.reset_index(drop=True)  # 交易日历无金额列，不折算
    return list(pd.to_datetime(cal.loc[cal['is_open'] == 1, 'cal_date'])[::-1])


def us_stock_basic(exchange: str = 'ALL', start: str = None, end: str = None, **_) -> pd.DataFrame:
    """美股基本信息：此刻的股票池(_us_pool) 和本地上次的样子找不同(sharadarfuncs.us_basic_rows)，返回要写回的行。
    股票池只决定加哪些证券、更新现在的行的属性；掉出股票池的锁住、不再下载(DOWNLOAD_DESIGN #10)，退市才截止。
    start/end(C 行附带)只用来查这段时间的改代码(sharadarfuncs.us_renames)；声明全量(api_guard.is_full)时不查：全时间段的改名太长，basic 只记当下，不追溯。"""
    from qteasy.sharadarfuncs import us_basic_rows, us_renames
    return us_basic_rows(_us_pool(exchange, us_renames(None if api_guard.is_full() else start, end)))


def _us_pool(exchange: str = 'ALL', renames: dict = None) -> pd.DataFrame:
    """美股股票池：(VTI 持仓 ∩ screener) ∪ 在美国上市、市值 ≥ $2B 的外国公司(含 ADR)。

    VTI(Vanguard Total Stock Market ETF)跟踪 CRSP 美国全市场指数(约 3500 只，20261204 换掉 VONE/Russell 1000)；持仓与
    screener(NASDAQ、NYSE、AMEX、CBOE 四个交易所、在交易、非 ETF/基金、含全部股份类别)交叉认证，去掉现金、CVR、托管、OTC 等非交易所股票。
    名称、交易所、行业、国家取自 screener；ISIN、CUSIP 取自 VTI 持仓(外国公司部分为空)，
    同一代码有多行时(正股与附带的 CVR/权证共用代码)取权重最大的一行，即正股本身。
    ETF 持仓更新滞后，改了名的还是旧代码：交叉前按 renames(旧代码 → 新代码，可能改过几次)换成新代码；
    screener 里还有的代码不换(旧代码被别的公司接着用了)。
    exchange 为 ALL / 空时不过滤，否则只返回该交易所的股票。
    """
    columns = ['ts_code', 'name', 'exchange', 'sector', 'industry', 'country', 'isin', 'cusip']
    foreign_min_cap = 2_000_000_000   # 约 140 亿人民币；20261011 由 $5B 下调，外国公司 330 → 466 只

    holdings = pd.DataFrame(guard('etf/holdings', dict(), lambda:
                                  _fmp_get('etf/holdings', symbol='VTI')))
    rows, page = [], 0
    while True:  # company-screener 按 page 翻到空页，页大小由接口默认
        data = guard('company-screener', dict(), lambda:
                     _fmp_get('company-screener', exchange='NASDAQ,NYSE,AMEX,CBOE', isEtf='false', isFund='false',
                              isActivelyTrading='true', includeAllShareClasses='true', page=page))
        if not data:
            break
        rows.extend(data)
        page += 1
    screener = pd.DataFrame(rows)
    if holdings.empty or screener.empty:
        raise ValueError('etf/holdings(VTI) or company-screener returned no data')
    screener = screener.drop_duplicates('symbol').set_index('symbol')

    def current(code):
        seen = set()
        while code not in screener.index and code in (renames or {}) and code not in seen:
            seen.add(code)
            code = renames[code]
        return code
    holdings['asset'] = holdings['asset'].map(current)

    index_codes = screener.index.intersection(holdings['asset'].dropna().unique())
    foreign = screener.index[(screener['country'].fillna('US') != 'US') & (screener['marketCap'] >= foreign_min_cap)]
    info = screener.loc[index_codes.union(foreign)]
    ids = (holdings.sort_values('weightPercentage', ascending=False)
           .drop_duplicates('asset').set_index('asset').reindex(info.index))

    res = pd.DataFrame({
        'ts_code':  info.index,
        'name':     info['companyName'].values,
        'exchange': info['exchangeShortName'].values,
        'sector':   info['sector'].values,
        'industry': info['industry'].values,
        'country':  info['country'].values,
        'isin':     ids['isin'].replace('', None).values,
        'cusip':    ids['securityCusip'].replace('', None).values,
    }, columns=columns)
    if exchange and str(exchange).upper() not in ('ALL', 'NONE', ''):
        res = res[res['exchange'] == str(exchange).upper()]
    return res


def global_stock_basic(**_) -> pd.DataFrame:  # C 行附带 start/end，用不上：基本信息只看此刻
    """全球(美股、港股、A 股以外)股票基本信息：此刻的股票池和本地上次的样子找不同(sharadarfuncs._diff_rows，同美股)，
    返回要写回的行。股票池只决定加哪些证券、更新现在的行的属性；掉出股票池的锁住、不再下载(DOWNLOAD_DESIGN #10)。

    股票池 = IXUS(iShares Core MSCI Total International Stock ETF，跟踪 MSCI ACWI ex USA IMI)持仓 ∩ profile-bulk 在交易的。
    持仓只留有交易所后缀、有 ISIN 的(没后缀的是现金、在美国上市的外国公司等)，去掉港股 .HK、A 股 .SS/.SZ(各有自己的表)；
    同一代码有多行时取权重最大的一行。ISIN 取自持仓；名称、交易所、板块、行业、国家、交易币种、上市日取自 profile-bulk
    (FMP 全部公司)；同一代码在 profile-bulk 里有多行的是数据源自己的脏数据，丢弃并警告。
    FMP 没有改代码记录、不给退市日：上次在池、此刻不在的代码，和新出现的代码 ISIN 相同、上市日相同的算改了代码，其余锁住。
    上市日只用有变化嫌疑的代码的(同美股)：上次在池、此刻不在的，和股票池里新出现的、锁住后回来的；没有上市日的新代码不加，记警告。
    """
    from qteasy import QT_DATA_SOURCE
    from qteasy.datatables import get_built_in_table_schema
    from qteasy.sharadarfuncs import _diff_rows
    etf = 'IXUS'
    excluded = ('.HK', '.SS', '.SZ')   # 港股、A 股
    columns = get_built_in_table_schema('global_stock_basic')[0]
    stored = QT_DATA_SOURCE.read_table_data('global_stock_basic', primary_key_in_index=False).reindex(columns=columns)

    holdings = pd.DataFrame(guard('etf/holdings', dict(), lambda: _fmp_get('etf/holdings', symbol=etf)))
    rows, part = [], 0
    while True:   # 按 part 从 0 翻，越界报 400
        try:
            data = guard('profile-bulk', dict(), lambda: _fmp_get('profile-bulk', part=part))
        except APIError as e:
            if part > 0 and e.status == 400 and 'part' in str(e):
                break
            raise
        rows.extend(data)
        part += 1
    profiles = pd.DataFrame(rows)
    if holdings.empty or profiles.empty:
        raise ValueError(f'etf/holdings({etf}) or profile-bulk returned no data')

    asset, isin = holdings['asset'].fillna(''), holdings['isin'].fillna('')
    held = holdings[asset.str.contains('.', regex=False) & ~asset.str.endswith(excluded) & (isin != '')]
    held = held.sort_values('weightPercentage', ascending=False).drop_duplicates('asset').set_index('asset')
    profiles = profiles[profiles['symbol'] != '']
    several = profiles['symbol'].duplicated(keep=False)
    dirty = sorted(held.index.intersection(profiles.loc[several, 'symbol']))
    if dirty:
        warnings.warn(f'profile-bulk: {dirty} have several rows, dropped')
    profiles = profiles[~several].set_index('symbol').replace('', None)
    codes = held.index.intersection(profiles.index[profiles['isActivelyTrading'] == 'true'])
    p = profiles.loc[codes]
    snapshot = pd.DataFrame({
        'name':     p['companyName'],
        'exchange': p['exchange'],
        'sector':   p['sector'],
        'industry': p['industry'],
        'country':  p['country'],
        'currency': p['currency'],
        'isin':     held.loc[codes, 'isin'],
    }, index=codes)

    live = stored[stored['end_date'].isna()].set_index('ts_code')
    was = set(live.index[live['in_pool'] == 'Y'])
    gone, came = was - set(codes), set(codes) - was
    asked = sorted((gone | came) & set(profiles.index))
    list_date = pd.to_datetime(profiles.loc[asked, 'ipoDate'], format='%Y-%m-%d')
    no_date = sorted(came & set(list_date.index[list_date.isna()]))
    if no_date:
        warnings.warn(f'profile-bulk: {no_date} have no ipoDate, not added')
    list_date = list_date.dropna()
    old_isin = live.loc[sorted(gone), 'isin'].dropna()
    info = pd.DataFrame({'list_date': list_date, 'delist_date': pd.NaT,
                         'related': [list(old_isin.index[old_isin == snapshot.loc[c, 'isin']]) if c in came else []
                                     for c in list_date.index]}, index=list_date.index)
    point = get_current_timezone_datetime('America/New_York').normalize()   # 随美股日更
    res = _diff_rows(stored, info, snapshot, point)
    logger_core.info(f'{len(res)} rows of global_stock_basic to write, pool {len(codes)} from {etf} holdings')
    return res


# hk_stock_basic 改由理杏仁下载(lxrfuncs.hk_stock_basic，多行结构)，这个单行版本停用
# def hk_stock_basic(**_) -> pd.DataFrame:  # C 行附带 start/end，用不上
#     """港股股票池基本信息：HKSE 在交易、非 ETF/基金的股票中，有分析师预期(未来目标期)的那些。
#
#     池子跟着预期走：这套表是为 estimates 建的，只收有人覆盖的股票：任一未来目标期 EPS 预测人数 > 1(只有 1 人的
#     不是共识，约占一半)。候选来自 screener(约 2600 只)，每只查一次 analyst-estimates；通过的再查 profile 取
#     ISIN、CUSIP 和交易币种：双柜台(如 89988.HK 人民币柜台)与港币柜台
#     ISIN 相同，同一 ISIN 优先留 currency 为 HKD 的那个。缺 ISIN 的丢弃并警告。列与 us_stock_basic 相同。
#     一次刷新约 3600 次调用：本地表非空时不调接口、不写入，返回空；要重建先清表。
#     """
#     from qteasy import QT_DATA_SOURCE
#     if not QT_DATA_SOURCE.read_table_data('hk_stock_basic').empty:
#         logger_core.info('hk_stock_basic is not empty, skipped; clear the table to rebuild')
#         return pd.DataFrame()
#     columns = ['ts_code', 'name', 'exchange', 'sector', 'industry', 'country', 'isin', 'cusip']
#     today = pd.Timestamp.now(tz='America/New_York').strftime('%Y-%m-%d')
#     trading_currency = 'HKD'
#     min_analysts = 2
#
#     rows, page = [], 0
#     while True:
#         data = guard('company-screener', dict(), lambda:
#                      _fmp_get('company-screener', exchange='HKSE', isEtf='false', isFund='false',
#                               isActivelyTrading='true', page=page))
#         if not data:
#             break
#         rows.extend(data)
#         page += 1
#     screener = pd.DataFrame(rows)
#     if screener.empty:
#         raise ValueError('company-screener(HKSE) returned no data')
#     screener = screener.drop_duplicates('symbol').set_index('symbol')
#
#     covered = []
#     for symbol in screener.index:
#         data = guard('analyst-estimates', dict(ts_code=symbol), lambda ts_code:
#                      _fmp_get('analyst-estimates', symbol=ts_code, period='annual', page=0, limit=1000))
#         if any((item.get('date') or '') >= today and (item.get('numAnalystsEps') or 0) >= min_analysts
#                for item in data):
#             covered.append(symbol)
#     profiles = pd.DataFrame([item for symbol in covered for item in
#                              guard('profile', dict(ts_code=symbol), lambda ts_code: _fmp_get('profile', symbol=ts_code))])
#     profiles = profiles.drop_duplicates('symbol').set_index('symbol').reindex(covered)
#     dirty = profiles['isin'].fillna('').eq('')
#     if dirty.any():
#         warnings.warn(f'FMP profile(HKSE): dropped {dirty.sum()} stocks without isin: {list(profiles.index[dirty])[:5]}')
#     kept = profiles[~dirty]
#     prefer = (kept.assign(_hkd=kept['currency'] == trading_currency)
#               .sort_values('_hkd', ascending=False, kind='stable').drop_duplicates('isin'))
#     kept = kept[kept.index.isin(prefer.index)]
#     info = screener.loc[kept.index]
#
#     return pd.DataFrame({
#         'ts_code':  info.index,
#         'name':     info['companyName'].values,
#         'exchange': info['exchangeShortName'].values,
#         'sector':   info['sector'].values,
#         'industry': info['industry'].values,
#         'country':  info['country'].values,
#         'isin':     kept['isin'].values,
#         'cusip':    kept['cusip'].replace('', None).values,
#     }, columns=columns)


def us_stock_daily(ts_code: str = None,
                   start: str = None,
                   end: str = None) -> pd.DataFrame:
    """美股日线行情(不复权，交易所原始价格)，FMP Unadjusted Stock Price API。

    [start, end] 左右闭。接口单次有行数上限，截断由下载器的二叉树验证处理。
    """
    if ts_code is None:
        return pd.DataFrame()
    start = regulate_date_format(start, force_format='date') if start else None
    end = regulate_date_format(end, force_format='date') if end else None
    data = guard('historical-price-eod/non-split-adjusted', dict(ts_code=ts_code, start=start, end=end),
                 lambda ts_code, start, end:
                 _fmp_get('historical-price-eod/non-split-adjusted', symbol=ts_code, **{'from': start, 'to': end}),
                 fmt='%Y-%m-%d')
    if not data:
        return pd.DataFrame()
    raw = pd.DataFrame(data)
    return pd.DataFrame({  # 接口字段名带 adj，但值是未复权的原始价格
        'ts_code':    ts_code,
        'trade_date': pd.to_datetime(raw['date']),
        'open':       raw['adjOpen'],
        'high':       raw['adjHigh'],
        'low':        raw['adjLow'],
        'close':      raw['adjClose'],
        'vol':        raw['volume'],
    })


def index_5min(ts_code: str = None,
               start: str = None,
               end: str = None) -> pd.DataFrame:
    """指数 5 分钟 K 线(FMP historical-chart/5min)，[start, end] 左右闭。

    FMP 代码：.SH → .SS，.SZ 不变；入库仍用 tushare 代码。接口只返回 to 往前 10 个自然日，更早的静默丢弃，
    由 map 第 7 列按 9 天分段保证取全。时间为交易所当地时间，原样入库；成交额接口没有，留空。
    """
    if ts_code is None:
        return pd.DataFrame()
    symbol = ts_code[:-3] + '.SS' if ts_code.endswith('.SH') else ts_code
    start = regulate_date_format(start, force_format='date') if start else None
    end = regulate_date_format(end, force_format='date') if end else None
    data = guard('historical-chart/5min', dict(ts_code=symbol, start=start, end=end),
                 lambda ts_code, start, end:
                 _fmp_get('historical-chart/5min', symbol=ts_code, **{'from': start, 'to': end}),
                 fmt='%Y-%m-%d')
    if not data:
        return pd.DataFrame()
    raw = pd.DataFrame(data)
    return pd.DataFrame({
        'ts_code':    ts_code,
        'trade_time': pd.to_datetime(raw['date']),
        'open':       raw['open'],
        'high':       raw['high'],
        'low':        raw['low'],
        'close':      raw['close'],
        'vol':        raw['volume'],
    })


def us_fund_1min_basic(ts_code: str = None, **_) -> pd.DataFrame:  # C 行附带 start/end，用不上
    """美股 ETF 1 分钟线的清单：不调接口，清单在 map 里，一次一只。"""
    names = {'QQQ': 'Invesco QQQ Trust', 'GLD': 'SPDR Gold Shares'}
    return pd.DataFrame({'ts_code': [ts_code], 'name': [names.get(ts_code)]}) if ts_code else pd.DataFrame()


def index_1min_basic(ts_code: str = None, **_) -> pd.DataFrame:  # C 行附带 start/end，用不上
    """指数 1 分钟线的清单：不调接口，清单在 map 里，一次一只；FMP 的 A 股指数只有上证。"""
    names = {'000001.SH': '上证指数'}
    return pd.DataFrame({'ts_code': [ts_code], 'name': [names.get(ts_code)]}) if ts_code else pd.DataFrame()


def index_1min(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """A 股指数 1 分钟线，见 _bars_1min；FMP 从 2023-10-30 起(实测)。"""
    first = '2023-10-30'
    return _bars_by_day(ts_code, max(pd.Timestamp(start), pd.Timestamp(first)), end, 'SSE') if ts_code else pd.DataFrame()


def us_fund_1min(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """美股 ETF 1 分钟线，见 _bars_1min。"""
    return _bars_by_day(ts_code, start, end, 'NYSE') if ts_code else pd.DataFrame()


def _bars_by_day(ts_code: str, start, end, exchange: str) -> pd.DataFrame:
    """[start, end] 内按交易日一天一次；非交易日不请求，日历没覆盖到的日子报错"""
    days = [d for d in pd.date_range(pd.Timestamp(start), pd.Timestamp(end)) if is_market_trade_day(d, exchange)]
    frames = [f for f in (_bars_1min(ts_code, d) for d in days) if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _bars_1min(ts_code: str, trade_date: str) -> pd.DataFrame:
    """一只、一个交易日的 1 分钟 K 线(FMP historical-chart/1min)；指数、ETF 同一个接口，加密货币见 crypto_1min。

    FMP 代码：.SH → .SS，.SZ 不变；入库仍用 tushare 代码。接口按天数截断(只返回 to 当天和之前 2 个自然日)、不按行数截断
    (同一接口 BTCUSD 三天 4318 行)：按交易日一次取一天，取全不靠 guard(C 行)。时间为交易所当地时间；成交额接口没有，留空。
    bar 时刻：美股按开始时刻原样入库(09:30–15:59)。A 股按国内惯例(通达信、tushare)标结束时刻：接口标开始时刻，每天 242 根，
    09:30 那根含开盘集合竞价，另有 11:30(上午收盘那几秒的成交)、15:00(收盘集合竞价)两根；每根 +1 分钟，11:31、15:01
    并回 11:30、15:00，得 09:31–11:30、13:01–15:00 共 240 根。tushare 单列的 09:30 竞价拆不出，在 09:31 那根里。
    """
    symbol = ts_code[:-3] + '.SS' if ts_code.endswith('.SH') else ts_code
    day = regulate_date_format(trade_date, force_format='date')
    data = guard('historical-chart/1min', dict(ts_code=symbol, trade_date=day),
                 lambda ts_code, trade_date:
                 _fmp_get('historical-chart/1min', symbol=ts_code, **{'from': trade_date, 'to': trade_date}))
    if not data:
        return pd.DataFrame()
    raw = pd.DataFrame(data)
    res = pd.DataFrame({
        'ts_code':    ts_code,
        'trade_time': pd.to_datetime(raw['date']),
        'open':       raw['open'],
        'high':       raw['high'],
        'low':        raw['low'],
        'close':      raw['close'],
        'vol':        raw['volume'],
    })
    if not ts_code.endswith(('.SH', '.SZ')):
        return res
    res = res.sort_values('trade_time')   # 合并的两根按原始先后取 open / close
    t = res['trade_time'] + pd.Timedelta(minutes=1)
    hm = t.dt.strftime('%H:%M')
    t = t.mask(hm.isin(['11:31', '15:01']), t - pd.Timedelta(minutes=1))
    return (res.assign(trade_time=t)
            .groupby(['ts_code', 'trade_time'], as_index=False)
            .agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'),
                 vol=('vol', 'sum')))


def crypto_basic(ts_code: str = None, **_) -> pd.DataFrame:  # C 行附带 start/end，用不上
    """加密货币基本信息：不调接口，清单在 map 里，一次一只；代码是 FMP 的写法(对 USD 报价)。"""
    if ts_code is None:
        return pd.DataFrame()
    names = {'BTCUSD': 'Bitcoin', 'ETHUSD': 'Ethereum'}
    return pd.DataFrame({'ts_code': [ts_code], 'name': [names.get(ts_code)]})


def crypto_1min(ts_code: str = None,
                start: str = None,
                end: str = None) -> pd.DataFrame:
    """加密货币 1 分钟 K 线(FMP historical-chart/1min)，[start, end] 左右闭，按 UTC 入库(加密货币行业惯例，全天交易无收盘)。

    接口给美东当地时间(不带时区)，换算到 UTC。夏令时回拨那天美东 01:xx 出现两次，接口只给第一次(夏令时，实测 00:59→01:00
    价格连续、01:59→02:00 跳空)，第二次的 60 根源头就没有；前拨那天 02:xx 不存在，接口也不给。
    start/end 按美东日期传给接口，换算后两端各差 4~5 小时，下一段会补上。
    """
    if ts_code is None:
        return pd.DataFrame()
    start = regulate_date_format(start, force_format='date') if start else None
    end = regulate_date_format(end, force_format='date') if end else None
    data = guard('historical-chart/1min', dict(ts_code=ts_code, start=start, end=end),
                 lambda ts_code, start, end:
                 _fmp_get('historical-chart/1min', symbol=ts_code, **{'from': start, 'to': end}),
                 fmt='%Y-%m-%d')
    if not data:
        return pd.DataFrame()
    raw = pd.DataFrame(data)
    return pd.DataFrame({
        'ts_code':    ts_code,
        'trade_time': to_timezone_datetime(raw['date'], 'UTC', naive_time_zone='America/New_York', ambiguous=True),
        'open':       raw['open'],
        'high':       raw['high'],
        'low':        raw['low'],
        'close':      raw['close'],
        'amount':     raw['volume'],   # 美元额，不是币数
    })


def crypto_daily(ts_code: str = None,
                 start: str = None,
                 end: str = None) -> pd.DataFrame:
    """加密货币日线，与 us_stock_daily 同一个接口；volume 是美元额(实测 BTC 每天几百亿)，放成交额。"""
    return us_stock_daily(ts_code, start, end).rename(columns={'vol': 'amount'})


def _fmp_indicator(ts_code: str, start: str, end: str) -> pd.DataFrame:
    """每日市值(FMP historical-market-capitalization，交易币种)，[start, end] 左右闭。FMP 的市值是股价 × 最近一期财报股本，
    拆股日调整、财报发布日切换，期中增发反映不出来。其他列(流通股本、换手率)FMP 没有，留空；每日股本在 D 表，不重复存。
    """
    start = regulate_date_format(start, force_format='date') if start else None
    end = regulate_date_format(end, force_format='date') if end else None
    data = guard('historical-market-capitalization', dict(ts_code=ts_code, start=start, end=end),
                 lambda ts_code, start, end:
                 _fmp_get('historical-market-capitalization', symbol=ts_code, **{'from': start, 'to': end}),
                 fmt='%Y-%m-%d')
    if not data:
        return pd.DataFrame()
    return pd.DataFrame({'ts_code': ts_code, 'trade_date': pd.to_datetime(pd.DataFrame(data)['date']),
                         'total_mv': pd.DataFrame(data)['marketCap'].astype('float64')})


def us_stock_indicator(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    if ts_code is None:
        return pd.DataFrame()
    return _fmp_indicator(ts_code, start, end)


def hk_stock_indicator(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    if ts_code is None:
        return pd.DataFrame()
    return _fmp_indicator(ts_code, start, end)


def us_stock_daily_adj(ts_code: str = None,
                   trade_date: str = None,
                   start: str = None,
                   end: str = None) -> pd.DataFrame:
    """从 FMP Dividend-Adjusted Price Chart API 下载美股股票或 ETF 的日线行情(按拆股、分红复权)。

    Parameters
    ----------
    ts_code : str, optional
        股票代码，如 'AAPL'
    trade_date : str, optional
        单日查询，格式 'YYYYMMDD'
    start : str, optional
        格式 'YYYYMMDD' 或 'YYYY-MM-DD'
    end : str, optional
    """
    if ts_code is None:
        return pd.DataFrame()

    trade_date = regulate_date_format(trade_date, force_format='date') if trade_date else None
    start = regulate_date_format(start, force_format='date') if start else None
    end = regulate_date_format(end, force_format='date') if end else None
    data = guard('historical-price-eod/dividend-adjusted',
                 dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                 lambda ts_code, trade_date, start, end:  # 该接口没有单日参数，单日用 from = to 传
                 _fmp_get('historical-price-eod/dividend-adjusted', symbol=ts_code,
                          **{'from': start or trade_date, 'to': end or trade_date}),
                 fmt='%Y-%m-%d')
    if not data:
        return pd.DataFrame()

    raw = pd.DataFrame(data).sort_values('date').reset_index(drop=True)
    close = raw['adjClose']
    pre_close = close.shift(1)
    change = (close - pre_close).round(4)
    pct_chg = (change / pre_close * 100).round(4)

    return pd.DataFrame({
        'ts_code':    ts_code,
        'trade_date': pd.to_datetime(raw['date']),
        'open':       raw['adjOpen'].values,
        'high':       raw['adjHigh'].values,
        'low':        raw['adjLow'].values,
        'close':      close.values,
        'pre_close':  pre_close.values,
        'change':     change.values,
        'pct_chg':    pct_chg.values,
        'vol':        raw['volume'].values,
        'amount':     None,
    })


def us_stock_adj_factor(ts_code: str = None, start: str = None, end: str = None,
                        daily: str = 'us_stock_daily', split: str = 'us_split', dividend: str = 'us_dividend',
                        indicator: str = 'us_stock_indicator') -> pd.DataFrame:
    """美股除权比率(与 hk_stock_adj_factor 同一张表的形式)：只有事件日有行，adj_ratio = 当天 ÷ 前一天的复权倍数，
    复权因子 = 比率从任一起点往后累乘。没有基准日，所以不必从上市第一天算起，更早的事件以后补上也不改已有的行。

    只按本地表算，不调 FMP：拆股表 us_split 的比例 r = 拆后 ÷ 拆前，分红表 us_dividend 按 前收 ÷ (前收 − 股息)，
    同一天两者相乘。FMP 把分拆也记进拆股表，且有的分拆它把"不复权"价往回除过了(没有标记、前后不一致)，这种再乘 r
    就重复调整；用 us_stock_indicator.total_share(Sharadar 真实市值 ÷ 本地 FMP 价)在事件日前后的变化分辨：
        股数 × r   → 真拆股，乘 r
        股数不变   → 分拆、价格没被调，乘 r
        股数 × 1/r → 分拆、价格已被 FMP 往回除，不乘(不写行)
    没有股数可比的(2021-10 以前、次要类别)一律乘 r。非交易日的事件归到下一个交易日；前收取不到的分红不写，下次再来。
    表名可换，ETF 用自己的三张表、indicator=None(没有分拆，不用分辨)。
    """
    if ts_code is None:
        return pd.DataFrame()
    from qteasy import QT_DATA_SOURCE as ds
    start = regulate_date_format(start, force_format='date') if start else None
    end = regulate_date_format(end, force_format='date') if end else None
    raw = ds.read_security_data(daily, shares=ts_code, primary_key_in_index=False)
    if raw.empty:
        return pd.DataFrame()
    close = raw.assign(trade_date=pd.to_datetime(raw['trade_date'])).set_index('trade_date')['close'].sort_index()
    shares = ds.read_security_data(indicator, shares=ts_code, primary_key_in_index=False) if indicator else pd.DataFrame()
    shares = (shares.assign(trade_date=pd.to_datetime(shares['trade_date'])).set_index('trade_date')['total_share']
              .pipe(pd.to_numeric, errors='coerce').dropna().sort_index()) if not shares.empty \
              else pd.Series(dtype='float64', index=pd.DatetimeIndex([]))

    def on_day(dates):  # 非交易日的事件归到下一个交易日
        pos = close.index.searchsorted(pd.to_datetime(dates))
        return close.index[pos.clip(max=len(close) - 1)]
    ratio = {}
    spl = ds.read_security_data(split, shares=ts_code, start=start, end=end, primary_key_in_index=False)
    for t, r in zip(on_day(spl['ex_date']), spl['numerator'] / spl['denominator']) if not spl.empty else []:
        before, after = shares[shares.index < t], shares[shares.index >= t]
        if len(before) and len(after) and abs(after.iloc[0] / before.iloc[-1] * r - 1) < 0.02:
            continue  # 分拆且价格已被往回除
        ratio[t] = ratio.get(t, 1.0) * r
    div = ds.read_security_data(dividend, shares=ts_code, start=start, end=end, primary_key_in_index=False)
    for t, d in (div.groupby(on_day(div['ex_date']))['cash_div_tax'].sum().items() if not div.empty else []):
        i = close.index.get_loc(t)
        if i == 0 or not close.iloc[i - 1] > d > 0:
            continue
        ratio[t] = ratio.get(t, 1.0) * close.iloc[i - 1] / (close.iloc[i - 1] - d)
    if not ratio:
        return pd.DataFrame()
    res = pd.DataFrame(sorted(ratio.items()), columns=['trade_date', 'adj_ratio'])
    res.insert(0, 'ts_code', ts_code)
    return res


def us_fund_adj_factor(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    return us_stock_adj_factor(ts_code, start, end, 'us_fund_daily', 'us_fund_split', 'us_fund_dividend', None)


def us_fund_basic(ts_code: str = None, **_) -> pd.DataFrame:  # C 行附带 start/end，用不上
    """美股 ETF 基本信息(FMP etf/info)，一次一只。只存不随时间变的字段：规模、成交量、净值、持仓数等快照
    不存；行业分布(sectorsList)是一对多的数据，也不在这张表里。"""
    if ts_code is None:
        return pd.DataFrame()
    data = guard('etf/info', dict(ts_code=ts_code), lambda ts_code:
                 _fmp_get('etf/info', symbol=ts_code))
    if not data:
        return pd.DataFrame()
    i = data[0]
    return pd.DataFrame([{
        'ts_code':        i['symbol'],
        'name':           i.get('name'),
        'fund_type':      i.get('assetClass'),
        'management':     i.get('etfCompany'),
        'found_date':     pd.to_datetime(i.get('inceptionDate') or None),
        'expense_ratio':  i.get('expenseRatio'),
        'nav_currency':   i.get('navCurrency'),
        'domicile':       i.get('domicile'),
        'isin':           i.get('isin') or None,
        'cusip':          i.get('securityCusip') or None,
        'website':        i.get('website'),
        'description':    i.get('description'),
    }])


def us_treasury(start: str = None, end: str = None) -> pd.DataFrame:
    """美国国债收益率(%，FMP treasury-rates)，[start, end] 左右闭，区间最多 90 天(文档，map 第 7 列分段)。
    早年部分期限没有数据，为空。
    """
    if not (start and end):
        raise ValueError('us_treasury needs start and end')
    start, end = pd.Timestamp(start).strftime('%Y-%m-%d'), pd.Timestamp(end).strftime('%Y-%m-%d')
    data = guard('treasury-rates', dict(start=start, end=end), lambda start, end:
                 _fmp_get('treasury-rates', **{'from': start, 'to': end}), fmt='%Y-%m-%d')
    if not data:
        return pd.DataFrame()
    raw = pd.DataFrame(data)
    tenors = {'month1': '1m', 'month2': '2m', 'month3': '3m', 'month6': '6m', 'year1': '1y', 'year2': '2y',
              'year3': '3y', 'year5': '5y', 'year7': '7y', 'year10': '10y', 'year20': '20y', 'year30': '30y'}
    res = raw.rename(columns=tenors)[['date', *tenors.values()]]
    res['date'] = pd.to_datetime(res['date'])
    return res


def _month_index(dates) -> pd.Series:
    """结账日所在月的序号(年 × 12 + 月 - 1)；落在月初 7 天内的(52/53 周财年跨月)按上月算。"""
    d = pd.to_datetime(pd.Series(dates)).reset_index(drop=True) - pd.Timedelta(days=7)
    return d.dt.year * 12 + d.dt.month - 1


def _income_currency(ts_code: str, income_table: str):
    """FMP 预期的币种 = 本地财报的申报币种(FMP 不给)，读本地依赖表 income_table(map 第 8 列声明，下载前已更新)；
    表里没有这只股(FMP 没有它的财报)或没有数值时为 None，并警告。"""
    from qteasy import QT_DATA_SOURCE
    income = QT_DATA_SOURCE.read_security_data(income_table, shares=ts_code, primary_key_in_index=False)
    if income.empty:
        warnings.warn(f'FMP analyst-estimates {ts_code}: not in {income_table}, currency unknown, skipped')
        return None
    # 预测是财报的申报币种。同一期还有财报日历的 EPS 行(_fmp_eps，只有 eps_adjusted，交易币种：ADR 是美元，港股是港元，
    # 常是空的)，取到它就把人民币、日元等的预测标成美元、港元，所以只看财报行：除 EPS 行那两列外还有数的行
    values = income.drop(columns=['ts_code', 'end_date', 'period', 'cumulative', 'currency', 'source',
                                  'filing_date', 'fiscal_year', 'eps_adjusted', 'split_factor'], errors='ignore')
    filled = income[values.notna().any(axis=1)]
    if filled.empty:
        warnings.warn(f'FMP analyst-estimates {ts_code}: {income_table} has no values, currency unknown, skipped')
        return None
    fmp_rows = filled[filled['source'] == 'fmp']   # 预测是 FMP 的币种；没有 FMP 财报的只能用本市场财报的
    return (filled if fmp_rows.empty else fmp_rows).sort_values('end_date').iloc[-1]['currency']


def _fmp_estimates(ts_code: str, db, time_zone: str, **fixed) -> pd.DataFrame:
    """单只股票的分析师一致预期快照(FMP analyst-estimates)，经 db.changelog 只留相对库内上一版有变化的行(任一列)。
    美股、港股、全球共用，db 决定写哪张表、留哪些列，time_zone 是下载日按哪个时区取；fixed 是每行相同的列(如 currency)。

    只留期末日在下载日前 1 年内的期，按 FMP 的期末日切，不看本地财报：已披露的期 FMP 给发布前最后一版(冻结)，
    原样存，经 changelog 和库内发布前那版相同而不多写；更早的期 FMP 一直回溯到上市初年(AAPL 1996)，按今天的股数
    重算，不存。按已披露切在读取时做。接口按 page 翻到空页，limit 最大 1000；quarter 不在套餐内时跳过并警告，
    annual 照常。
    FMP 只给 date(各期结账日，未披露时是 12-30 / 03-30 这类近似日)，原样存 target_date；period=annual 记 cumulative 1，
    quarter 记 0(半年报公司只有半年那两期)。不给期命名：和财报配对在读取时按截止日算。
    FMP 对没人预测的指标填 0 而不是空：numAnalystsEps 为 0 时 eps/net_profit 置空，numAnalystsRevenue 为 0 时
    revenue 置空，两者都为 0 的整条丢弃。另有人数不为 0 但 eps 和 net_profit 同时为 0 的(如腾讯 2030 年度，25 人)，
    也是没有预测，同样置空。缺 date(主键)的记录是数据源自己的脏数据，丢弃并警告。
    数值列不信任接口回传的类型，按 SCHEMA 转换后再交 changelog 比较。
    """
    fmp_map = {
        'epsAvg': 'eps', 'epsHigh': 'eps_high', 'epsLow': 'eps_low',
        'revenueAvg': 'revenue', 'revenueHigh': 'revenue_high', 'revenueLow': 'revenue_low',
        'netIncomeAvg': 'net_profit', 'netIncomeHigh': 'net_profit_high', 'netIncomeLow': 'net_profit_low',
        'ebitdaAvg': 'ebitda', 'ebitdaHigh': 'ebitda_high', 'ebitdaLow': 'ebitda_low',
        'ebitAvg': 'ebit', 'ebitHigh': 'ebit_high', 'ebitLow': 'ebit_low',
        'sgaExpenseAvg': 'sga_expense', 'sgaExpenseHigh': 'sga_expense_high', 'sgaExpenseLow': 'sga_expense_low',
        'numAnalystsEps': 'num_analysts_eps', 'numAnalystsRevenue': 'num_analysts_revenue',
    }

    frames = []
    for period in ('annual', 'quarter'):
        items, page = [], 0
        while True:
            try:
                data = guard('analyst-estimates', dict(ts_code=ts_code), lambda ts_code:
                             _fmp_get('analyst-estimates', symbol=ts_code, period=period, page=page, limit=1000))
            except APIError as e:
                if period == 'quarter' and e.kind == 'plan':
                    warnings.warn(f'FMP analyst-estimates {ts_code}: quarter not in plan, skipped ({e})')
                    items = []
                    break
                raise
            if not data:
                break
            items.extend(data)
            page += 1
        if items:
            frames.append(pd.DataFrame(items).assign(_annual=period == 'annual'))
    if not frames:
        return pd.DataFrame(columns=db.COLUMNS)
    raw = pd.concat([f.dropna(axis=1, how='all') for f in frames], ignore_index=True)  # 全空列不参与类型推断，后面 reindex 补回
    raw['date'] = to_timezone_datetime(raw['date'], 'America/New_York')
    dirty = raw['date'].isna()
    if dirty.any():
        warnings.warn(f'FMP analyst-estimates {ts_code}: dropped {dirty.sum()} records without date')
        raw = raw[~dirty].reset_index(drop=True)
    today = get_current_timezone_datetime(time_zone).normalize()                        # 下载日，按表所属市场
    raw = raw[raw['date'] > today - pd.DateOffset(years=1)].reset_index(drop=True)
    res = raw.rename(columns=fmp_map).assign(
        ts_code=ts_code,
        trade_date=today,
        target_date=raw['date'],
        cumulative=raw['_annual'].astype(int),
        **fixed,
    ).reindex(columns=db.COLUMNS)
    for col, dt in db.SCHEMA.items():
        if dt == 'date':
            res[col] = pd.to_datetime(res[col], errors='raise')
        elif dt == 'double':
            res[col] = pd.to_numeric(res[col], errors='raise')
        elif dt == 'int':
            res[col] = pd.to_numeric(res[col], errors='raise')
            if (res[col].dropna() % 1 != 0).any():
                raise ValueError(f'FMP analyst-estimates {ts_code}: non-integer value in {col}')
    no_eps = (res['num_analysts_eps'].fillna(0) == 0) | ((res['eps'] == 0) & (res['net_profit'] == 0))
    no_rev = res['num_analysts_revenue'].fillna(0) == 0
    res.loc[no_eps, ['eps', 'eps_high', 'eps_low', 'net_profit', 'net_profit_high', 'net_profit_low']] = None
    res.loc[no_rev, ['revenue', 'revenue_high', 'revenue_low']] = None
    res = res[~(no_eps & no_rev)]
    return db.changelog(res)


def us_estimates(ts_code: str = None, **_) -> pd.DataFrame:
    if ts_code is None:
        return pd.DataFrame()
    from .us_estimates_db import UsEstimateDatabase
    db, currency = UsEstimateDatabase(), _income_currency(ts_code, 'us_income')
    return pd.DataFrame(columns=db.COLUMNS) if currency is None else \
        _fmp_estimates(ts_code, db, 'America/New_York', currency=currency)


def hk_estimates(ts_code: str = None, **_) -> pd.DataFrame:
    if ts_code is None:
        return pd.DataFrame()
    from .us_estimates_db import HkEstimateDatabase
    db, currency = HkEstimateDatabase(), _income_currency(ts_code, 'hk_income')
    return pd.DataFrame(columns=db.COLUMNS) if currency is None else \
        _fmp_estimates(ts_code, db, 'Asia/Hong_Kong', currency=currency)


def global_estimates(ts_code: str = None, **_) -> pd.DataFrame:
    """全球(美港 A 以外)的 FMP 预期快照：同 _fmp_estimates，不存币种。下载日按美东取：随美股日更，一天一版。"""
    if ts_code is None:
        return pd.DataFrame()
    from .us_estimates_db import GlobalEstimateDatabase
    return _fmp_estimates(ts_code, GlobalEstimateDatabase(), 'America/New_York')


def estimates_fmp(ts_code: str = None, **_) -> pd.DataFrame:
    """A 股的 FMP 季度预期快照，只取 quarter：年度共识用 tushare report_rc 加权算的 estimates，FMP 人数少得多；
    季度 tushare 几乎没有，FMP 的作补充。写入 estimates_fmp，经 changelog 只留相对库内上一版有变化的行。

    FMP 代码：.SH → .SS，.SZ 不变；入库仍用 tushare 代码。币种恒为 CNY。只留期末日在下载日前 1 年内的期，
    规则同 _fmp_estimates(已披露的也存，按已披露切在读取时做)，不读本地财报。接口按 page 翻到空页，limit 最大 1000。
    date 是结账日，原样存 target_date；FMP 的季度预测是单季，cumulative 0。A 股法定按季末结账，结账月不是 3 / 6 / 9 / 12 的
    是 FMP 自己给错的，丢弃并警告。没人预测的指标 FMP 填 0：按人数为 0、或 eps 与 net_profit 同时为 0 置空，两个人数都为 0 整条丢弃；
    缺 date 的记录丢弃并警告；数值列按 SCHEMA 转换后再比较。
    """
    if ts_code is None:
        return pd.DataFrame()
    from .us_estimates_db import AFmpEstimateDatabase
    db = AFmpEstimateDatabase()
    symbol = ts_code[:-3] + '.SS' if ts_code.endswith('.SH') else ts_code
    fmp_map = {
        'epsAvg': 'eps', 'epsHigh': 'eps_high', 'epsLow': 'eps_low',
        'revenueAvg': 'revenue', 'revenueHigh': 'revenue_high', 'revenueLow': 'revenue_low',
        'netIncomeAvg': 'net_profit', 'netIncomeHigh': 'net_profit_high', 'netIncomeLow': 'net_profit_low',
        'ebitdaAvg': 'ebitda', 'ebitdaHigh': 'ebitda_high', 'ebitdaLow': 'ebitda_low',
        'ebitAvg': 'ebit', 'ebitHigh': 'ebit_high', 'ebitLow': 'ebit_low',
        'sgaExpenseAvg': 'sga_expense', 'sgaExpenseHigh': 'sga_expense_high', 'sgaExpenseLow': 'sga_expense_low',
        'numAnalystsEps': 'num_analysts_eps', 'numAnalystsRevenue': 'num_analysts_revenue',
    }
    items, page = [], 0
    while True:
        data = guard('analyst-estimates', dict(ts_code=symbol), lambda ts_code:
                     _fmp_get('analyst-estimates', symbol=ts_code, period='quarter', page=page, limit=1000))
        if not data:
            break
        items.extend(data)
        page += 1
    if not items:
        return pd.DataFrame(columns=db.COLUMNS)
    raw = pd.DataFrame(items)
    raw['date'] = to_timezone_datetime(raw['date'], 'America/New_York')
    dirty = raw['date'].isna()
    if dirty.any():
        warnings.warn(f'FMP analyst-estimates {ts_code}: dropped {dirty.sum()} records without date')
        raw = raw[~dirty]
    month = _month_index(raw['date']).values                                  # 年 × 12 + 月 - 1
    dirty = month % 3 != 2
    if dirty.any():
        warnings.warn(f'FMP analyst-estimates {ts_code}: dropped {int(dirty.sum())} records not at a quarter end '
                      f'({sorted(set(raw.loc[dirty, "date"].dt.strftime("%Y-%m-%d")))[:5]})')
    today = get_current_timezone_datetime('Asia/Shanghai').normalize()          # 下载日，按表所属市场
    raw = raw[~dirty & (raw['date'] > today - pd.DateOffset(years=1))]
    res = raw.rename(columns=fmp_map).assign(
        ts_code=ts_code,
        trade_date=today,
        target_date=raw['date'],
        cumulative=0,
        currency='CNY',
    ).reindex(columns=db.COLUMNS)
    for col, dt in db.SCHEMA.items():
        if dt == 'date':
            res[col] = pd.to_datetime(res[col], errors='raise')
        elif dt in ('double', 'int'):
            res[col] = pd.to_numeric(res[col], errors='raise')
    no_eps = (res['num_analysts_eps'].fillna(0) == 0) | ((res['eps'] == 0) & (res['net_profit'] == 0))
    no_rev = res['num_analysts_revenue'].fillna(0) == 0
    res.loc[no_eps, ['eps', 'eps_high', 'eps_low', 'net_profit', 'net_profit_high', 'net_profit_low']] = None
    res.loc[no_rev, ['revenue', 'revenue_high', 'revenue_low']] = None
    return db.changelog(res[~(no_eps & no_rev)])


def _us_financials_common(endpoint: str, ts_code: str) -> list:
    """拉取财报接口(income/balance/cashflow、营收构成)全部年报、季报，返回该股全部历史的 item 列表。

    end_date 是实际截止日(FMP 的 date，如 AAPL 06-27)；期别用 FMP 的 period，Q1–Q4 照原样(cumulative 0)，FY 记 Y
    (cumulative 1)，半年报公司只有 Q2 / Q4，是半年值；财年是 FMP 的 fiscalYear(公司自报)，原样存。
    period 不是 Q1–Q4 / FY 的记录无法定期，丢弃并警告。
    FMP 财报接口只认 symbol/limit/period，不认日期、不翻页，单次最多 1000 条：按最大值取该股全部历史，返回满 1000 条
    说明可能没取全，报错。不按日期筛选：接口的发布日(filingDate)不可靠(有的等于报告期末)，按它筛选会漏掉晚收录的
    财报；拉到一只股票就写入全部，由主键去重。缺截止日(主键)或币种(金额无法解释)的记录是数据源自己的脏数据，
    丢弃并警告；主键(截止日、期别、币种)相同的多条也是，留接口返回的第一条并警告。
    """
    items, seen = [], set()
    for period in ('annual', 'quarter'):
        data = guard(endpoint, dict(ts_code=ts_code), lambda ts_code:
                     _fmp_get(endpoint, symbol=ts_code, period=period, limit=1000))
        if len(data) >= 1000:
            raise RuntimeError(f'{endpoint} {ts_code} {period} returned {len(data)} rows = api max, may be incomplete')
        for item in data:
            period_end = to_timezone_datetime(item.get('date'), 'America/New_York')
            if pd.isna(period_end) or not item.get('reportedCurrency'):
                warnings.warn(f'FMP {endpoint} {ts_code} {period}: dropped a record without date or reportedCurrency '
                              f'(date={item.get("date")!r}, fiscalYear={item.get("fiscalYear")!r})')
                continue
            if item.get('period') not in (('Q1', 'Q2', 'Q3', 'Q4') if period == 'quarter' else ('FY',)):
                warnings.warn(f'FMP {endpoint} {ts_code} {period}: dropped a record with unknown period '
                              f'(date={item.get("date")!r}, period={item.get("period")!r})')
                continue
            item['_end_date'] = period_end
            item['_period'] = 'Y' if period == 'annual' else item['period']
            item['_cumulative'] = int(period == 'annual')
            key = (period_end, item['_period'], item['reportedCurrency'])
            if key in seen:
                warnings.warn(f'FMP {endpoint} {ts_code} {period}: more than one record for {item["date"]} {item["period"]}, '
                              f'kept the first')
                continue
            seen.add(key)
            items.append(item)
    return items


def _us_latest_statement_codes(start: str, end: str) -> list:
    """最近有新财报的股票(FMP latest-financial-statements)：收录日(dateAdded)在 [start, end] 内、且在股票表里的代码。

    该接口只认 page/limit，不认日期，返回全球公司：从最新一页往回翻，翻到收录日早于 start 为止；读本地的依赖表
    us_stock_basic(map 第 8 列声明，下载前已更新)只留股票表里的代码。两端各放宽 1 天(收录时间按美东)，多拉的
    股票只是多写已有的行。只能回看最近一段时间：翻到最后一页仍未到 start 时报错。
    """
    max_page = 100   # 文档：page 最大 100；页大小由接口默认(250，也是文档上限)
    if not start or not end:
        raise ValueError('latest-financial-statements needs start and end dates')
    start_ts = pd.Timestamp(regulate_date_format(start, force_format='date')) - pd.Timedelta(days=1)
    end_ts = pd.Timestamp(regulate_date_format(end, force_format='date')) + pd.Timedelta(days=1)
    from qteasy import QT_DATA_SOURCE
    basic = QT_DATA_SOURCE.read_table_data('us_stock_basic')
    stock_codes = set(basic[basic['end_date'].isna() & (basic['in_pool'] == 'Y')].index.get_level_values('ts_code'))   # 只要现在的、在池的行
    if not stock_codes:
        raise RuntimeError('latest-financial-statements is filtered by us_stock_basic, which is empty')

    codes = set()
    for page in range(max_page + 1):
        data = guard('latest-financial-statements', dict(), lambda:
                     _fmp_get('latest-financial-statements', page=page))
        if not data:
            raise RuntimeError(f'latest-financial-statements page {page} is empty before reaching start={start}')
        added = pd.DatetimeIndex(to_timezone_datetime([r.get('dateAdded') for r in data], 'America/New_York').dt.normalize())
        codes.update(r['symbol'] for r, d in zip(data, added)
                     if start_ts <= d <= end_ts and r['symbol'] in stock_codes)
        if added.min() < start_ts:
            return sorted(codes)
    raise RuntimeError(f'latest-financial-statements reached the last page before start={start}')


def _us_latest_statements(table: str, start: str, end: str, api: str = None) -> pd.DataFrame:
    """对最近有新财报的每只股票，用 table 的逐股行下载并合并返回；复用下载器的并行下载。api 给出时换用这个逐股函数。"""
    from dataclasses import replace
    from qteasy.data_channels import fetch_batched_table_data, route_table_specs
    if api_guard.is_full():   # 只能回看最近一段(最多 101 页)，全量翻完才报错：直接报错，整张清单退到逐股行
        raise RuntimeError('latest-financial-statements is for daily updates, a full download goes per stock')
    codes = _us_latest_statement_codes(start, end)
    if not codes:
        return pd.DataFrame()
    spec = route_table_specs('fmp', table, codes)[0]
    frames = [res['data'] for res in fetch_batched_table_data(
            table=table, channel='fmp', fetch_spec=replace(spec, api=api) if api else spec,
            arg_list=[{'ts_code': ts_code} for ts_code in codes],
            download_batch_size=api_guard._throttle['size'],  # 沿用本次下载任务的节流设置
            download_batch_interval=api_guard._throttle['interval'],
    ) if not res['data'].empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def us_income_latest(start: str = None, end: str = None) -> pd.DataFrame:
    """最近有新财报的美股的利润表(见 _us_latest_statement_codes，只取财报)，加上 earnings-calendar 的 eps_adjusted(见 _fmp_eps，换成原始值见 _eps_original)"""
    res = _us_latest_statements('us_income', start, end, api='_us_income_rows')
    return _eps_original(_with_eps(res, _fmp_eps('USD', 'us_stock_basic', start=start, end=end)), 'us_income')


def us_balance_latest(start: str = None, end: str = None) -> pd.DataFrame:
    """最近有新财报的美股的资产负债表，见 _us_latest_statement_codes"""
    return _us_latest_statements('us_balance', start, end)


def us_cashflow_latest(start: str = None, end: str = None) -> pd.DataFrame:
    """最近有新财报的美股的现金流量表，见 _us_latest_statement_codes"""
    return _us_latest_statements('us_cashflow', start, end)


def us_mainbz_latest(start: str = None, end: str = None) -> pd.DataFrame:
    """最近有新财报的美股的营收构成，见 _us_latest_statement_codes"""
    return _us_latest_statements('us_mainbz', start, end)


def _us_dividend_frame(data: list, start: str, end: str, daily_table: str = 'us_stock_daily', currency: str = 'USD') -> pd.DataFrame:
    """把 FMP 分红记录(dividends / dividends-calendar 字段相同)整理成 us_dividend 表，只留除息日在 [start, end] 内的。

    列名与 A 股 dividend 表相同含义的保持一致；cash_div_tax 为每股税前金额、交易币种(美股美元、港股港币)，不按之后的拆股调整：
    FMP 的 dividend 对美股外国公司是本币且无币种字段，写入时按前复权价反推成美元(见 _pick_same_day)。
    adjDividend 不存：它按下载当天为止的拆股折算，会随时间变。除息日或金额(均为主键)缺失的记录是数据源自己的脏数据，丢弃并警告。
    宣告日、登记日、派息日可以没有：FMP 用空字符串或 0001-01-01(日期类型的最小值)表示，都按空值。
    同一(代码, 除息日)多条(多数是同一笔分红按不同汇率/修正前后记了两遍，偶有真的两笔)：用 FMP 前复权价在除息日
    前后的变化反推实际金额，在"单独某条 / 全部相加"里取最接近的，只存选中的；前收从本地 daily_table 读，没有就全存。
    """
    if not data:
        return pd.DataFrame()
    raw = pd.DataFrame(data)
    dirty = raw['date'].fillna('').eq('') | raw['dividend'].isna()
    if dirty.any():
        warnings.warn(f'FMP dividends: dropped {dirty.sum()} records without ex-date or amount: '
                      f'{sorted(set(raw.loc[dirty, "symbol"]))[:5]}')
        raw = raw[~dirty]
    no_date = ('', '0001-01-01')
    res = pd.DataFrame({
        'ts_code':     raw['symbol'],
        'ex_date':     pd.to_datetime(raw['date']),
        'cash_div_tax': raw['dividend'].astype('float64'),
        'currency':    currency,
        'ann_date':    pd.to_datetime(raw['declarationDate'].replace(no_date, None)),
        'record_date': pd.to_datetime(raw['recordDate'].replace(no_date, None)),
        'pay_date':    pd.to_datetime(raw['paymentDate'].replace(no_date, None)),
    })
    if start:
        res = res[res['ex_date'] >= pd.Timestamp(regulate_date_format(start, force_format='date'))]
    if end:
        res = res[res['ex_date'] <= pd.Timestamp(regulate_date_format(end, force_format='date'))]
    return _pick_same_day(res.reset_index(drop=True), daily_table)


def _implied_dividend(tk, t, raw, k):
    """用 FMP 前复权价 / 原始价的比值 k 在除息日 t 前后的变化反推股息(交易币种)。
    窗口 t-2 → t：前两天防 FMP 早一天调；只到当天，当天就要出因子。全量时 t+1 已有的话查一下 FMP 是否晚一天才调，是就 warning。"""
    i = raw.index.get_loc(t)
    if i < 2 or raw.index[i - 2] not in k.index or t not in k.index:
        return None
    implied = raw.iloc[i - 1] * (1 - k[raw.index[i - 2]] / k[t])
    if i + 1 < len(raw) and raw.index[i + 1] in k.index:
        n = raw.index[i + 1]
        late = k[n] / k[t] - 1
        if abs(late) > 0.01 / (k[t] * raw[t]) + 0.01 / (k[n] * raw[n]):  # 两天 adj 价各 ±0.01(FMP 两次舍入，实测到 0.0087)
            warnings.warn(f'{tk} {t.date()}: FMP 前复权价在除息日后一天又变了 {late:.4%}，可能晚一天才调')
    return implied


def _pick_same_day(res: pd.DataFrame, daily_table: str) -> pd.DataFrame:
    """分红表写入前的两件事，都靠 FMP 前复权价 / 本地原始价在除息日前后的变化反推 FMP 实际用的金额：
    1. 美股的外国公司(basic 表 country ≠ US)：FMP 给的是本币且无币种字段，金额改成反推出的美元；反推不了的不写，下次再来。
    2. 同一(代码, 除息日)多条：在"单独某条 / 全部相加"里取最接近反推值的，只存选中的；反推不了的全存。
    港股 FMP 已折成港币，只做第 2 件。"""
    if res.empty:
        return res
    from qteasy import QT_DATA_SOURCE as ds
    foreign = set()
    if daily_table == 'us_stock_daily':
        basic = ds.read_table_data('us_stock_basic', shares=','.join(sorted(set(res['ts_code']))), primary_key_in_index=False)
        basic = basic[basic['end_date'].isna()]   # 只要现在的行
        if not basic.empty:
            foreign = set(basic.loc[basic['country'] != 'US', 'ts_code'])
    dup = res.duplicated(['ts_code', 'ex_date'], keep=False)
    todo = res[dup | res['ts_code'].isin(foreign)]
    if todo.empty:
        return res
    res = res.copy()
    keep = pd.Series(True, index=res.index)
    for tk, g_all in todo.groupby('ts_code'):
        lo = (g_all['ex_date'].min() - pd.Timedelta(days=10)).strftime('%Y-%m-%d')
        hi = (g_all['ex_date'].max() + pd.Timedelta(days=10)).strftime('%Y-%m-%d')
        raw = ds.read_security_data(daily_table, shares=tk, start=lo, end=hi, primary_key_in_index=False)
        data = [] if raw.empty else guard('historical-price-eod/dividend-adjusted', dict(ts_code=tk, start=lo, end=hi),
                                          lambda ts_code, start, end:
                                          _fmp_get('historical-price-eod/dividend-adjusted', symbol=ts_code, **{'from': start, 'to': end}),
                                          fmt='%Y-%m-%d')
        if not data:
            if tk in foreign:
                keep[g_all.index] = False
            continue
        raw = raw.assign(trade_date=pd.to_datetime(raw['trade_date'])).set_index('trade_date')['close'].sort_index()
        adj = pd.DataFrame(data).assign(date=lambda d: pd.to_datetime(d['date'])).set_index('date')['adjClose']
        k = (adj.astype('float64') / raw).dropna()
        for t, g in g_all.groupby('ex_date'):
            implied = _implied_dividend(tk, t, raw, k) if t in raw.index else None
            if tk in foreign:
                if implied is None or implied <= 0:
                    keep[g.index] = False
                else:
                    keep[g.index] = False
                    keep[g.index[0]] = True
                    res.loc[g.index[0], 'cash_div_tax'] = round(float(implied), 6)
            elif len(g) > 1 and implied is not None:
                amounts = g['cash_div_tax'].tolist()
                best = min(amounts + [sum(amounts)], key=lambda x: abs(x - implied))
                if best in amounts:  # 只留最接近的那一条；最接近"全部相加"则都留
                    keep[g.index] = False
                    keep[g['cash_div_tax'].sub(best).abs().idxmin()] = True
    return res[keep].reset_index(drop=True)


def _earnings_calendar(basic_table: str) -> pd.DataFrame:
    """即将发布的财报(FMP earnings-calendar)：发布日在今天(美东)起 250 天内的，按本地股票表过滤，每个报告期一行。

    表只存将要发布的日期，区间为 [今天, 今天+250](港股中报到年报约 240 天)，不看传进来的 start/end(全量、日更都一样)；
    接口 ≤90 天，分段请求；from 当天只返回一部分、to 的下一天混进一部分(实测，见 _fmp_eps)，每段 from 往前多取一天、
    只留段内的，加上多取的一天每段 89 天。confirmed=0 表示发布日是 FMP 预估。
    """
    first = pd.Timestamp.now(tz='America/New_York').normalize().tz_localize(None)
    data, seg_start, last = [], first, first + pd.Timedelta(days=250)
    while seg_start <= last:
        seg_end = min(seg_start + pd.Timedelta(days=87), last)
        seg = guard('earnings-calendar', dict(start=(seg_start - pd.Timedelta(days=1)).strftime('%Y-%m-%d'),
                                              end=seg_end.strftime('%Y-%m-%d')),
                    lambda start, end:
                    _fmp_get('earnings-calendar', **{'from': start, 'to': end, 'includeReportTimes': 'true'}),
                    fmt='%Y-%m-%d')
        day = to_timezone_datetime([r.get('date') for r in seg], 'America/New_York')
        data.extend(r for r, d in zip(seg, day) if pd.isna(d) or seg_start <= d <= seg_end)   # 缺发布日的留给下面丢弃并警告
        seg_start = seg_end + pd.Timedelta(days=1)
    from qteasy import QT_DATA_SOURCE
    basic = QT_DATA_SOURCE.read_table_data(basic_table)
    if 'cur_code' in basic:   # 多行基本信息表(一行 = 一个代码的一段时间)：只要现在的、在池的行，主键里只取代码
        basic = basic[basic['end_date'].isna() & (basic['in_pool'] == 'Y')].droplevel('start_date')
    stock_codes = set(basic.index)
    if not stock_codes:
        raise RuntimeError(f'earnings calendar is filtered by {basic_table}, which is empty')
    rows = [r for r in data if r.get('symbol') in stock_codes]
    if not rows:
        return pd.DataFrame()
    raw = pd.DataFrame(rows)
    dirty = raw['periodEnding'].fillna('').eq('') | raw['date'].fillna('').eq('')
    if dirty.any():
        warnings.warn(f'FMP earnings-calendar: dropped {dirty.sum()} records without period end or report date: '
                      f'{sorted(set(raw.loc[dirty, "symbol"]))[:5]}')
        raw = raw[~dirty]
    return pd.DataFrame({
        'ts_code':          raw['symbol'],
        'end_date':         pd.to_datetime(raw['periodEnding']),
        'report_date':      pd.to_datetime(raw['date']),
        'report_time':      raw['time'],
        'fiscal_period':    raw['fiscalPeriod'],
        'fiscal_year':      raw['fiscalYear'],
        'confirmed':        raw['confirmed'].astype('Int64'),
        'eps_estimate':     raw['epsEstimated'],
        'revenue_estimate': raw['revenueEstimated'],
        'updated':          pd.to_datetime(raw['lastUpdated']),
    }).sort_values('report_date').drop_duplicates(['ts_code', 'end_date'], keep='last')


def us_earnings(**_) -> pd.DataFrame:
    return _earnings_calendar('us_stock_basic')


def hk_earnings(**_) -> pd.DataFrame:
    return _earnings_calendar('hk_stock_basic')


def us_dividend(ts_code: str = None,
                start: str = None,
                end: str = None,
                daily_table: str = 'us_stock_daily') -> pd.DataFrame:
    """单只美股的现金分红(FMP dividends)，返回除息日落在 [start, end] 内的记录。

    该接口只有 symbol、limit 两个参数(不认日期、不能翻页)，单次最多 1000 条：按最大值取该股全部历史，取回后再筛选；
    返回满 1000 条说明可能没取全，报错。
    """
    if ts_code is None:
        return pd.DataFrame()
    data = guard('dividends', dict(ts_code=ts_code), lambda ts_code:
                 _fmp_get('dividends', symbol=ts_code, limit=1000))
    if len(data) >= 1000:
        raise RuntimeError(f'dividends {ts_code} returned {len(data)} rows = api max, may be incomplete')
    return _us_dividend_frame(data, start, end, daily_table)


def us_fund_dividend(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    return us_dividend(ts_code, start, end, 'us_fund_daily')


def us_fund_dividend_calendar(start: str = None, end: str = None) -> pd.DataFrame:
    return _fmp_calendar('dividends-calendar', 'us_fund_basic', lambda d, a, b: _us_dividend_frame(d, a, b, 'us_fund_daily'), start, end)


def us_dividend_calendar(start: str = None,
                         end: str = None) -> pd.DataFrame:
    """全球股票的现金分红(FMP dividends-calendar)，返回除息日落在 [start, end] 内的记录，[start, end] 左右闭。

    接口返回全球所有交易所的股票，这里读本地的依赖表 us_stock_basic(map 第 8 列声明，下载前已更新)，只留股票表里的
    代码；股票表为空时报错。接口单次最多 4000 条、日期范围最多 90 天
    (map 第 7 列分段)；截断时会混入区间外的记录，取全后在这里筛掉。
    """
    if api_guard.is_full():   # 6 天一段，全历史约 3400 次请求，逐股快得多：报错，整张清单退到逐股行
        raise RuntimeError('dividends-calendar is for daily updates, a full download goes per stock')
    start = regulate_date_format(start, force_format='date') if start else None
    end = regulate_date_format(end, force_format='date') if end else None
    data = guard('dividends-calendar', dict(start=start, end=end),
                 lambda start, end:
                 _fmp_get('dividends-calendar', **{'from': start, 'to': end}),
                 fmt='%Y-%m-%d')
    from qteasy import QT_DATA_SOURCE
    basic = QT_DATA_SOURCE.read_table_data('us_stock_basic')
    stock_codes = set(basic[basic['end_date'].isna() & (basic['in_pool'] == 'Y')].index.get_level_values('ts_code'))   # 只要现在的、在池的行
    if not stock_codes:
        raise RuntimeError('us_dividend_calendar is filtered by us_stock_basic, which is empty')
    return _us_dividend_frame([r for r in data if r.get('symbol') in stock_codes], start, end)  # 先过滤再解析


def _fmp_calendar(endpoint: str, basic_table: str, frame, start: str, end: str) -> pd.DataFrame:
    """拉全球日历接口，只留本地 basic_table 里的代码，再交给 frame 解析。"""
    start = regulate_date_format(start, force_format='date') if start else None
    end = regulate_date_format(end, force_format='date') if end else None
    data = guard(endpoint, dict(start=start, end=end),
                 lambda start, end: _fmp_get(endpoint, **{'from': start, 'to': end}),
                 fmt='%Y-%m-%d')
    from qteasy import QT_DATA_SOURCE
    basic = QT_DATA_SOURCE.read_table_data(basic_table)
    if 'cur_code' in basic:   # 多行基本信息表(一行 = 一个代码的一段时间)：只要现在的、在池的行，主键里只取代码
        basic = basic[basic['end_date'].isna() & (basic['in_pool'] == 'Y')].droplevel('start_date')
    stock_codes = set(basic.index)
    if not stock_codes:
        raise RuntimeError(f'{endpoint} is filtered by {basic_table}, which is empty')
    return frame([r for r in data if r.get('symbol') in stock_codes], start, end)  # 先过滤再解析


def hk_dividend(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    if ts_code is None:
        return pd.DataFrame()
    data = guard('dividends', dict(ts_code=ts_code), lambda ts_code:
                 _fmp_get('dividends', symbol=ts_code, limit=1000))
    if len(data) >= 1000:
        raise RuntimeError(f'dividends {ts_code} returned {len(data)} rows = api max, may be incomplete')
    return _us_dividend_frame(data, start, end, 'hk_stock_daily', 'HKD')


def hk_dividend_calendar(start: str = None, end: str = None) -> pd.DataFrame:
    if api_guard.is_full():   # 6 天一段，全历史约 3400 次请求，逐股快得多：报错，整张清单退到逐股行
        raise RuntimeError('dividends-calendar is for daily updates, a full download goes per stock')
    return _fmp_calendar('dividends-calendar', 'hk_stock_basic', lambda d, a, b: _us_dividend_frame(d, a, b, 'hk_stock_daily', 'HKD'), start, end)


def _us_split_frame(data: list, start: str, end: str) -> pd.DataFrame:
    """把 FMP 拆股记录(splits / splits-calendar 字段相同)整理成 us_split 表，只留除权日在 [start, end] 内的。"""
    if not data:
        return pd.DataFrame()
    raw = pd.DataFrame(data)
    res = pd.DataFrame({
        'ts_code':     raw['symbol'],
        'ex_date':     pd.to_datetime(raw['date']),
        'numerator':   raw['numerator'].astype('float64'),
        'denominator': raw['denominator'].astype('float64'),
    })
    if start:
        res = res[res['ex_date'] >= pd.Timestamp(regulate_date_format(start, force_format='date'))]
    if end:
        res = res[res['ex_date'] <= pd.Timestamp(regulate_date_format(end, force_format='date'))]
    return res.reset_index(drop=True)


def us_split(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """单只股票的拆股/合股(FMP splits)，返回除权日落在 [start, end] 内的记录。

    该接口只有 symbol、limit 两个参数(不认日期、不能翻页)，单次最多 1000 条：按最大值取该股全部历史，取回后再筛选；
    返回满 1000 条说明可能没取全，报错。
    """
    if ts_code is None:
        return pd.DataFrame()
    data = guard('splits', dict(ts_code=ts_code), lambda ts_code:
                 _fmp_get('splits', symbol=ts_code, limit=1000))
    if len(data) >= 1000:
        raise RuntimeError(f'splits {ts_code} returned {len(data)} rows = api max, may be incomplete')
    return _us_split_frame(data, start, end)


def us_split_calendar(start: str = None, end: str = None) -> pd.DataFrame:
    """全球股票的拆股(FMP splits-calendar)，[start, end] 左右闭，只留 us_stock_basic 里的代码。"""
    return _fmp_calendar('splits-calendar', 'us_stock_basic', _us_split_frame, start, end)


def us_fund_split(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    return us_split(ts_code, start, end)


def us_fund_split_calendar(start: str = None, end: str = None) -> pd.DataFrame:
    return _fmp_calendar('splits-calendar', 'us_fund_basic', _us_split_frame, start, end)


def hk_split(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    return us_split(ts_code, start, end)


def hk_split_calendar(start: str = None, end: str = None) -> pd.DataFrame:
    return _fmp_calendar('splits-calendar', 'hk_stock_basic', _us_split_frame, start, end)


def _fmp_number(value) -> float:
    """FMP 的数值字段转 float：None、空串、'null'/'none'/'nan'/'n/a'/'na'/'-'/'--'(不分大小写，可带正负号，
    FMP 偶尔把空值写成字符串，如 '-null')都是空值 NaN。"""
    if value is None or (isinstance(value, str) and
                         value.strip().lstrip('+-').strip().lower() in ('', 'null', 'none', 'nan', 'n/a', 'na')):
        return np.nan
    return float(value)


def _fmp_eps(currency: str, basic_table: str = None, ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """FMP 的调整后 EPS(epsActual)，整理成财报表的行，只有 eps_adjusted 一列有值，写入用 patch；另带发布日 _release(不入库)。

    传 ts_code 用 earnings(逐股，全部历史)，否则用 earnings-calendar(全市场，发布日在 [start - 30 天, end] 内的：
    epsActual 发布后陆续补齐，实测约 2 周填到 98%)。两个接口字段相同。主键照接口：periodEnding、fiscalPeriod
    (只有 Q1–Q4，cumulative 0)；币种是上市地货币(美股 USD，外国公司按 ADR 计)，和报告币种相同时与财报
    同一行，不同时单独成行。还没有 epsActual 的不写。缺发布日、periodEnding，结账日晚于发布日，期别不是 Q1–Q4，同一期多条的，
    是数据源自己的脏数据，丢弃(多条留第一条)并警告。
    """
    if ts_code:
        # earnings：只认 symbol/limit，不翻页(page 不起作用)，一次返回全部历史
        data = guard('earnings', dict(ts_code=ts_code), lambda ts_code:
                     _fmp_get('earnings', symbol=ts_code, limit=1000, includeReportTimes='true'))
        if len(data) >= 1000:
            raise RuntimeError(f'earnings {ts_code} returned {len(data)} rows = api max, may be incomplete')
    else:
        # earnings-calendar：from 当天只返回一部分、to 的下一天混进一部分(实测；相邻区间首尾相接，guard 照常验证)：
        # 每段 from 往前多取一天，只留段内的；≤90 天(文档)，加上多取的一天每段 89 天
        last = pd.Timestamp(regulate_date_format(end, force_format='date'))
        data, seg_start = [], pd.Timestamp(regulate_date_format(start, force_format='date')) - pd.Timedelta(days=30)
        while seg_start <= last:
            seg_end = min(seg_start + pd.Timedelta(days=87), last)
            seg = guard('earnings-calendar', dict(start=(seg_start - pd.Timedelta(days=1)).strftime('%Y-%m-%d'),
                                                  end=seg_end.strftime('%Y-%m-%d')),
                        lambda start, end:
                        _fmp_get('earnings-calendar', **{'from': start, 'to': end, 'includeReportTimes': 'true'}),
                        fmt='%Y-%m-%d')
            day = to_timezone_datetime([r.get('date') for r in seg], 'America/New_York')
            data.extend(r for r, d in zip(seg, day) if pd.isna(d) or seg_start <= d <= seg_end)   # 缺发布日的留给下面丢弃并警告
            seg_start = seg_end + pd.Timedelta(days=1)
        from qteasy import QT_DATA_SOURCE
        basic = QT_DATA_SOURCE.read_table_data(basic_table)
        if 'cur_code' in basic:   # 多行基本信息表(一行 = 一个代码的一段时间)：只要现在的、在池的行，主键里只取代码
            basic = basic[basic['end_date'].isna() & (basic['in_pool'] == 'Y')].droplevel('start_date')
        stock_codes = set(basic.index)
        if not stock_codes:
            raise RuntimeError(f'earnings-calendar is filtered by {basic_table}, which is empty')
        data = [r for r in data if r.get('symbol') in stock_codes]
    data = [r for r in data if not np.isnan(_fmp_number(r.get('epsActual')))]
    if not data:
        return pd.DataFrame()
    raw = pd.DataFrame(data)
    day = to_timezone_datetime(raw['date'], 'America/New_York')
    period_end = to_timezone_datetime(raw['periodEnding'], 'America/New_York')
    dirty = (day.isna() | period_end.isna() | (period_end > day)   # 结账前不可能有实际值
             | ~raw['fiscalPeriod'].isin(['Q1', 'Q2', 'Q3', 'Q4']))
    if dirty.any():
        warnings.warn(f'FMP earnings: dropped {dirty.sum()} records without report date or period end, '
                      f'with period end after report date, or with unknown period: '
                      f'{sorted(set(raw.loc[dirty, "symbol"]))[:5]}')
        raw = raw[~dirty]
    dup = raw.duplicated(['symbol', 'periodEnding', 'fiscalPeriod'])
    if dup.any():
        warnings.warn(f'FMP earnings: more than one record for the same period, kept the first: '
                      f'{sorted(set(raw.loc[dup, "symbol"]))[:5]}')
        raw = raw[~dup]
    return pd.DataFrame({
        'ts_code':      raw['symbol'],
        'end_date':     to_timezone_datetime(raw['periodEnding'], 'America/New_York'),
        'period':       raw['fiscalPeriod'],
        'cumulative':   0,
        'currency':     currency,
        'source':       'fmp',
        'fiscal_year':  raw['fiscalYear'].map(lambda y: None if pd.isna(y) else str(int(y))),
        'eps_adjusted': raw['epsActual'].map(_fmp_number),
        '_release':     to_timezone_datetime(raw['date'], 'America/New_York'),
    }).reset_index(drop=True)


def _with_eps(statements: pd.DataFrame, eps: pd.DataFrame) -> pd.DataFrame:
    """财报行和 _fmp_eps 的行按主键合到一起：主键相同的并成一行(各列取有值的)，不同的各自成行。"""
    if eps.empty or statements.empty:
        return eps if statements.empty else statements
    pk = ['ts_code', 'end_date', 'period', 'cumulative', 'currency', 'source']
    return pd.concat([statements, eps], ignore_index=True).groupby(pk, sort=False, dropna=False).first().reset_index()


def _eps_original(rows: pd.DataFrame, local_table: str = None) -> pd.DataFrame:
    """美股 eps_adjusted 换成原始值：FMP earnings 给的是按之后的拆股调整过的最新值，乘这一行的拆股因子 split_factor。

    这一行没有因子的(只有 eps_adjusted 的行、EPS 股数都空的行)用 later_factor 现算存进 split_factor，日期按这一行的
    filing_date；没有的(只有 eps_adjusted)取本地 local_table 同一行的 filing_date(日更：财报行可能已先入库)，再没有用发布日。
    """
    rows = rows.copy()
    release = rows.pop('_release') if '_release' in rows else pd.Series(pd.NaT, index=rows.index)
    if rows.empty or 'eps_adjusted' not in rows:
        return rows
    for col, empty in (('split_factor', np.nan), ('filing_date', pd.NaT)):
        if col not in rows:
            rows[col] = empty
    need = rows['eps_adjusted'].notna() & rows['split_factor'].isna()
    day = rows['filing_date']
    if local_table and (need & day.isna()).any():
        from qteasy import QT_DATA_SOURCE
        pk = ['ts_code', 'end_date', 'period', 'cumulative', 'currency', 'source']
        ask = rows[need & day.isna()]
        local = QT_DATA_SOURCE.read_security_data(local_table, shares=sorted(set(ask['ts_code'])),
                                                  start=ask['end_date'].min().strftime('%Y%m%d'),
                                                  end=ask['end_date'].max().strftime('%Y%m%d'), relabel=True)
        if not local.empty:
            local = local['filing_date'].dropna()
            day = day.fillna(pd.Series([local.get(tuple(k)) for k in rows[pk].itertuples(index=False)],
                                       index=rows.index, dtype='datetime64[ns]'))
    day = day.fillna(release)
    rows.loc[need, 'split_factor'] = later_factor(rows.loc[need, 'ts_code'], day[need], 'us', 'AE')
    rows['eps_adjusted'] = rows['eps_adjusted'] * rows['split_factor']
    return rows


def us_income(ts_code: str = None,
              start: str = None,
              end: str = None) -> pd.DataFrame:
    """从 FMP income-statement 接口下载美股利润表，加上 earnings 的 eps_adjusted(见 _fmp_eps，换成原始值见 _eps_original)。"""
    if ts_code is None:
        return pd.DataFrame()
    return _eps_original(_with_eps(_us_income_rows(ts_code), _fmp_eps('USD', ts_code=ts_code)))


def _us_income_rows(ts_code: str) -> pd.DataFrame:
    """美股利润表的行：FMP income-statement，EPS、加权股数换成原始值(见 _as_reported_shares)。"""
    return _as_reported_shares(ts_code, _us_income_statements(ts_code))


def _us_income_statements(ts_code: str) -> pd.DataFrame:
    """FMP income-statement 的行(年报、季报全部历史)。"""
    items = _us_financials_common('income-statement', ts_code)
    if not items:
        return pd.DataFrame()

    rows = [{
        'ts_code':              ts_code,
        'end_date':             i['_end_date'],
        'period':               i['_period'],
        'cumulative':           i['_cumulative'],
        'currency':             i['reportedCurrency'],
        'source':               'fmp',
        'filing_date':          to_timezone_datetime(i.get('filingDate'), 'America/New_York'),
        'fiscal_year':          i.get('fiscalYear') or None,
        'revenue':              i.get('revenue'),
        'oper_cost':            i.get('costOfRevenue'),
        'gross_profit':         i.get('grossProfit'),
        'rd_exp':               i.get('researchAndDevelopmentExpenses'),
        'sga_expense':          i.get('sellingGeneralAndAdministrativeExpenses'),
        'operating_expense':    i.get('operatingExpenses'),
        'cost_and_expense':     i.get('costAndExpenses'),
        'interest_income':      i.get('interestIncome'),
        'interest_expense':     i.get('interestExpense'),
        'da':                   i.get('depreciationAndAmortization'),
        'ebitda':               i.get('ebitda'),
        'ebit':                 i.get('ebit'),
        'operating_income':     i.get('operatingIncome'),
        'other_income':         i.get('totalOtherIncomeExpensesNet'),
        'total_profit':         i.get('incomeBeforeTax'),
        'income_tax':           i.get('incomeTaxExpense'),
        'continued_net_profit': i.get('netIncomeFromContinuingOperations'),
        'n_income_attr_p':      i.get('netIncome'),
        'basic_eps':            i.get('eps'),
        'diluted_eps':          i.get('epsDiluted'),
        'shares_out':           i.get('weightedAverageShsOut'),
        'shares_out_dil':       i.get('weightedAverageShsOutDil'),
        'admin_exp':            i.get('generalAndAdministrativeExpenses'),
        'sell_exp':             i.get('sellingAndMarketingExpenses'),
        'other_expenses':       i.get('otherExpenses'),
        'net_interest_income':  i.get('netInterestIncome'),
        'non_oper_income_ex_int': i.get('nonOperatingIncomeExcludingInterest'),
        'discontinued_net_profit': i.get('netIncomeFromDiscontinuedOperations'),
        'other_adj_net_income': i.get('otherAdjustmentsToNetIncome'),
        'net_income_deductions': i.get('netIncomeDeductions'),
        'bottom_line_net_income': i.get('bottomLineNetIncome'),
    } for i in items]
    return pd.DataFrame(rows)  # 金额为报告原币，见 currency 列


def _as_reported_shares(ts_code: str, rows: pd.DataFrame) -> pd.DataFrame:
    """EPS、加权股数换成原始值(公司当时公布的)：income-statement 的这四列按之后的拆股调整过，以后还会变。

    Q1–Q3、Y：照 income-statement-as-reported(SEC XBRL 原值)按(截止日, 期别)替换；as-reported 没有的(2009 年前、
    按国际准则申报的外国公司、缺标签)写空。as-reported 的 Q4 是 FMP 用全年减前三季算的，EPS、加权股数不能相减，不用。
    Q4 = 全年 − 同一财年之前各期(前三季，或半年报公司的上半年)，按时间区间算：
        区间：各期从上一期截止日次日起，第一期从上一年报截止日次日起，Q4 到年报截止日
        股数：先用拆股因子(utilfuncs.later_factor，A、E)把之前各期换到年报披露时的口径，
              Q4 加权股数 = (全年天数 × 全年股数 − Σ 各期天数 × 各期股数) ÷ Q4 天数(全年股数是按天加权的平均)
        EPS = (全年净利润 − Σ 各期净利润) ÷ Q4 加权股数；净利润用归属普通股的(EPS 的分子)，没有这个标签用净利润
    基本、稀释各算一遍；缺上一年报、之前各期不全(不是前三季也不是只有上半年)、任一项为空的，Q4 写空。
    split_factor = F(提交日, 下载日]，Q4 取年报的；这四列都空的行为空。
    as-reported 自己的错照存(多类股公司混了股类：BRK-B 2023 Q1 是 A 股的 EPS 和股数)：没有确定的条件识别，
    EPS × 股数 = 净利润 的分子口径因公司而异(优先股、两类法)，不能当判据。
    """
    tags = {   # 列: XBRL 标签，前一个没有用后一个(BasicAndDiluted 是基本、稀释同一个数)
        'basic_eps':      ('earningspersharebasic', 'earningspersharebasicanddiluted'),
        'diluted_eps':    ('earningspersharediluted', 'earningspersharebasicanddiluted'),
        'shares_out':     ('weightedaveragenumberofsharesoutstandingbasic',
                           'weightedaveragenumberofshareoutstandingbasicanddiluted'),
        'shares_out_dil': ('weightedaveragenumberofdilutedsharesoutstanding',
                           'weightedaveragenumberofshareoutstandingbasicanddiluted'),
        'profit':         ('netincomelossavailabletocommonstockholdersbasic', 'netincomeloss'),
        'profit_dil':     ('netincomelossavailabletocommonstockholdersdiluted',
                           'netincomelossavailabletocommonstockholdersbasic', 'netincomeloss'),
    }
    cols = ['basic_eps', 'diluted_eps', 'shares_out', 'shares_out_dil']
    if rows.empty:
        return rows
    found = {}
    for period in ('annual', 'quarter'):
        data = guard('income-statement-as-reported', dict(ts_code=ts_code), lambda ts_code:
                     _fmp_get('income-statement-as-reported', symbol=ts_code, period=period, limit=1000))
        if len(data) >= 1000:
            raise RuntimeError(f'income-statement-as-reported {ts_code} {period} returned {len(data)} rows = api max, '
                               f'may be incomplete')
        for item in data:
            label = 'Y' if item.get('period') == 'FY' else item.get('period')
            if label not in ('Q1', 'Q2', 'Q3', 'Y'):
                continue
            values = item.get('data') or {}
            found[(to_timezone_datetime(item.get('date'), 'America/New_York'), label)] = \
                {col: next((v for v in map(_fmp_number, (values.get(t) for t in names)) if not np.isnan(v)), np.nan)
                 for col, names in tags.items()}
    ar = pd.DataFrame([found.get((e, p), {}) for e, p in zip(rows['end_date'], rows['period'])],
                      index=rows.index).reindex(columns=list(tags)).astype('float64')
    rows = rows.copy()
    rows[cols] = ar[cols].where(rows['period'] != 'Q4')

    single = (rows['cumulative'] == 0) & (rows['period'] != 'Q4')
    factor = pd.Series(later_factor([ts_code] * len(rows), rows['filing_date'], 'us', 'AE'), index=rows.index)
    for i in rows.index[(rows['period'] == 'Q4') & (rows['cumulative'] == 0)]:
        end, currency = rows.at[i, 'end_date'], rows.at[i, 'currency']
        same = rows['currency'] == currency
        year = rows.index[same & (rows['cumulative'] == 1) & (rows['end_date'] == end)]
        earlier = rows.loc[same & (rows['cumulative'] == 1) & (rows['end_date'] < end), 'end_date']
        if len(year) != 1 or earlier.empty:
            continue
        y, start = year[0], earlier.max()
        prior = rows[same & single & (rows['end_date'] > start) & (rows['end_date'] < end)].sort_values('end_date')
        if tuple(prior['period']) not in (('Q1', 'Q2', 'Q3'), ('Q2',)):
            continue
        bounds = [start, *prior['end_date'], end]
        days = pd.Series([(b - a).days for a, b in zip(bounds[:-1], bounds[1:])], index=[*prior.index, i])
        to_year = factor[prior.index] / factor[y]   # 之前各期的股数换到年报披露时的口径
        for eps, shares, profit in (('basic_eps', 'shares_out', 'profit'), ('diluted_eps', 'shares_out_dil', 'profit_dil')):
            w = ((days.sum() * ar.at[y, shares] - (days[prior.index] * ar.loc[prior.index, shares] * to_year).sum())
                 / days[i])
            p = ar.at[y, profit] - ar.loc[prior.index, profit].sum(min_count=len(prior))
            rows.at[i, shares], rows.at[i, eps] = w, p / w
        factor[i] = factor[y]   # Q4 是年报披露时的口径
    rows['split_factor'] = factor.where(rows[cols].notna().any(axis=1))
    return rows


def us_balance(ts_code: str = None,
               start: str = None,
               end: str = None) -> pd.DataFrame:
    """从 FMP balance-sheet-statement 接口下载美股资产负债表。"""
    if ts_code is None:
        return pd.DataFrame()

    items = _us_financials_common('balance-sheet-statement', ts_code)
    if not items:
        return pd.DataFrame()

    rows = [{
        'ts_code':                    ts_code,
        'end_date':                   i['_end_date'],
        'period':                     i['_period'],
        'cumulative':                 i['_cumulative'],
        'currency':                   i['reportedCurrency'],
        'source':                     'fmp',
        'filing_date':                to_timezone_datetime(i.get('filingDate'), 'America/New_York'),
        'fiscal_year':                i.get('fiscalYear') or None,
        'cash':                       i.get('cashAndCashEquivalents'),
        'st_investments':             i.get('shortTermInvestments'),
        'cash_and_st_inv':            i.get('cashAndShortTermInvestments'),
        'net_receivables':            i.get('netReceivables'),
        'inventories':                i.get('inventory'),
        'oth_cur_assets':             i.get('otherCurrentAssets'),
        'total_cur_assets':           i.get('totalCurrentAssets'),
        'ppe_net':                    i.get('propertyPlantEquipmentNet'),
        'goodwill':                   i.get('goodwill'),
        'intan_assets':               i.get('intangibleAssets'),
        'lt_investments':             i.get('longTermInvestments'),
        'defer_tax_assets':           i.get('taxAssets'),
        'oth_nca':                    i.get('otherNonCurrentAssets'),
        'total_nca':                  i.get('totalNonCurrentAssets'),
        'total_assets':               i.get('totalAssets'),
        'acct_payable':               i.get('accountPayables'),
        'st_debt':                    i.get('shortTermDebt'),
        'deferred_revenue':           i.get('deferredRevenue'),
        'oth_cur_liab':               i.get('otherCurrentLiabilities'),
        'total_cur_liab':             i.get('totalCurrentLiabilities'),
        'lt_debt':                    i.get('longTermDebt'),
        'oth_ncl':                    i.get('otherNonCurrentLiabilities'),
        'total_ncl':                  i.get('totalNonCurrentLiabilities'),
        'total_liab':                 i.get('totalLiabilities'),
        'common_stock':               i.get('commonStock'),
        'retained_earnings':          i.get('retainedEarnings'),
        'oth_comp_income':            i.get('accumulatedOtherComprehensiveIncomeLoss'),
        'total_hldr_eqy_exc_min_int': i.get('totalStockholdersEquity'),
        'minority_int':               i.get('minorityInterest'),
        'total_liab_hldr_eqy':        i.get('totalLiabilitiesAndTotalEquity'),
        'total_debt':                 i.get('totalDebt'),
        'net_debt':                   i.get('netDebt'),
        'accounts_receiv':            i.get('accountsReceivables'),
        'oth_receiv':                 i.get('otherReceivables'),
        'prepayment':                 i.get('prepaids'),
        'goodwill_intang':            i.get('goodwillAndIntangibleAssets'),
        'total_invest':               i.get('totalInvestments'),
        'oth_assets':                 i.get('otherAssets'),
        'accrued_exp':                i.get('accruedExpenses'),
        'oth_payable':                i.get('otherPayables'),
        'total_payable':              i.get('totalPayables'),
        'taxes_payable':              i.get('taxPayables'),
        'lease_liab_cur':             i.get('capitalLeaseObligationsCurrent'),
        'lease_liab_ncur':            i.get('capitalLeaseObligationsNonCurrent'),
        'lease_liab':                 i.get('capitalLeaseObligations'),
        'defer_rev_ncur':             i.get('deferredRevenueNonCurrent'),
        'defer_tax_liab_ncur':        i.get('deferredTaxLiabilitiesNonCurrent'),
        'oth_liab':                   i.get('otherLiabilities'),
        'preferred_stock':            i.get('preferredStock'),
        'cap_rese':                   i.get('additionalPaidInCapital'),
        'treasury_stock':             i.get('treasuryStock'),
        'oth_eqt_tools':              i.get('otherTotalStockholdersEquity'),
        'total_equity':               i.get('totalEquity'),
    } for i in items]
    return pd.DataFrame(rows)  # 金额为报告原币，见 currency 列


_HK_KEEP = ['ts_code', 'end_date', 'period', 'cumulative', 'currency', 'source', 'filing_date', 'fiscal_year']


def _hk_fmp_rows(res, columns):
    """港股 FMP 行只留 columns；filing_date 置空：FMP 给港股填的是报告期末日或空，不是披露日(安踏 2026 H1 填 06-30，实际 09-07)"""
    return res if res.empty else res[_HK_KEEP + columns].assign(filing_date=pd.NaT)


def hk_balance_debt(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """港股 hk_balance 里 FMP 的行(source fmp)：只有 total_debt、net_debt(理杏仁没有总债务：腾讯的长期票据不在它任何字段里)。
    照 FMP 自己的期别、币种落库，与理杏仁的行各占一行，读取时再拼。"""
    return _hk_fmp_rows(us_balance(ts_code, start, end), ['total_debt', 'net_debt'])


def hk_income_da(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """港股 hk_income 里 FMP 的行(source fmp)：只有 da、ebitda、ebit(理杏仁利润表没有折旧摊销)。
    照 FMP 自己的期别、币种落库，与理杏仁的行各占一行，读取时再拼。FMP earnings 的 eps_adjusted 不存：港股同一只股票里
    按之后拆股调过的和没调过的交错，币种也混(有的换成港币，有的是报告币种)，分不出来；non-GAAP 用理杏仁的非 IFRS 净利润。"""
    if ts_code is None:
        return pd.DataFrame()
    return _hk_fmp_rows(_us_income_statements(ts_code), ['da', 'ebitda', 'ebit'])


def us_cashflow(ts_code: str = None,
                start: str = None,
                end: str = None) -> pd.DataFrame:
    """从 FMP cash-flow-statement 接口下载美股现金流量表。"""
    if ts_code is None:
        return pd.DataFrame()

    items = _us_financials_common('cash-flow-statement', ts_code)
    if not items:
        return pd.DataFrame()

    rows = [{
        'ts_code':                ts_code,
        'end_date':               i['_end_date'],
        'period':                 i['_period'],
        'cumulative':             i['_cumulative'],
        'currency':               i['reportedCurrency'],
        'source':                 'fmp',
        'filing_date':            to_timezone_datetime(i.get('filingDate'), 'America/New_York'),
        'fiscal_year':            i.get('fiscalYear') or None,
        'net_income':             i.get('netIncome'),
        'da':                     i.get('depreciationAndAmortization'),
        'deferred_tax':           i.get('deferredIncomeTax'),
        'sbc':                    i.get('stockBasedCompensation'),
        'chg_working_capital':    i.get('changeInWorkingCapital'),
        'other_non_cash':         i.get('otherNonCashItems'),
        'n_cashflow_act':         i.get('netCashProvidedByOperatingActivities'),
        'capex':                  i.get('investmentsInPropertyPlantAndEquipment'),
        'acquisitions':           i.get('acquisitionsNet'),
        'purchases_inv':          i.get('purchasesOfInvestments'),
        'c_disp_withdrwl_invest': i.get('salesMaturitiesOfInvestments'),
        'other_investing':        i.get('otherInvestingActivities'),
        'n_cashflow_inv_act':     i.get('netCashProvidedByInvestingActivities'),
        'net_debt_issuance':      i.get('netDebtIssuance'),
        'net_stock_issuance':     i.get('netStockIssuance'),
        'dividends_paid':         i.get('netDividendsPaid'),
        'other_financing':        i.get('otherFinancingActivities'),
        'n_cash_flows_fnc_act':   i.get('netCashProvidedByFinancingActivities'),
        'eff_fx_flu_cash':        i.get('effectOfForexChangesOnCash'),
        'n_incr_cash_cash_equ':   i.get('netChangeInCash'),
        'c_cash_equ_end_period':  i.get('cashAtEndOfPeriod'),
        'ocf':                    i.get('operatingCashFlow'),
        'fcf':                    i.get('freeCashFlow'),
        'income_tax_paid':        i.get('incomeTaxesPaid'),
        'interest_paid':          i.get('interestPaid'),
        'chg_receiv':             i.get('accountsReceivables'),
        'chg_inventory':          i.get('inventory'),
        'chg_payable':            i.get('accountsPayables'),
        'chg_oth_working_cap':    i.get('otherWorkingCapital'),
        'capex_total':            i.get('capitalExpenditure'),
        'st_debt_issuance_net':   i.get('shortTermNetDebtIssuance'),
        'lt_debt_issuance_net':   i.get('longTermNetDebtIssuance'),
        'stock_issuance':         i.get('commonStockIssuance'),
        'stock_repurchase':       i.get('commonStockRepurchased'),
        'stock_issuance_net':     i.get('netCommonStockIssuance'),
        'pref_stock_issuance_net': i.get('netPreferredStockIssuance'),
        'div_paid_common':        i.get('commonDividendsPaid'),
        'div_paid_pref':          i.get('preferredDividendsPaid'),
        'cash_begin':             i.get('cashAtBeginningOfPeriod'),
    } for i in items]
    return pd.DataFrame(rows)  # 金额为报告原币，见 currency 列


def us_mainbz(ts_code: str = None,
              start: str = None,
              end: str = None) -> pd.DataFrame:
    """美股营收构成：FMP revenue-product-segmentation(bz_code P)、revenue-geographic-segmentation(bz_code D)，
    每期 data 里每个项目一行，原样存。期别、累计、币种、财年同 us_income(见 _us_financials_common)。"""
    if ts_code is None:
        return pd.DataFrame()
    rows = []
    for bz_code, endpoint in (('P', 'revenue-product-segmentation'), ('D', 'revenue-geographic-segmentation')):
        for i in _us_financials_common(endpoint, ts_code):
            rows += [(ts_code, i['_end_date'], i['_period'], i['_cumulative'], i['reportedCurrency'], 'fmp', bz_code, item,
                      i.get('fiscalYear') or None, value) for item, value in (i.get('data') or {}).items()]
    return pd.DataFrame(rows, columns=['ts_code', 'end_date', 'period', 'cumulative', 'currency', 'source', 'bz_code', 'bz_item',
                                       'fiscal_year', 'bz_sales'])
