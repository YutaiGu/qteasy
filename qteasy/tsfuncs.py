# coding=utf-8
# ======================================
# File:     tsfuncs.py
# Author:   Jackie PENG
# Contact:  jackie.pengzhao@gmail.com
# Created:  2020-07-30
# Desc:
#   Interfaces to tushare data api.
# ======================================

import time
import warnings

import pandas as pd
import tushare as ts

from qteasy.__init__ import logger_core, QT_CONFIG
from qteasy.api_guard import guard, cached_request, is_full
from qteasy.datatables import get_built_in_table_schema

from qteasy.utilfuncs import (
    regulate_date_format,
    list_to_str_format,
    retry,
    prev_market_trade_day,
    next_market_trade_day,
)

ERRORS_TO_CHECK_ON_RETRY = Exception

# 撞到每分钟限额（报错含此文本）后依次等待这些秒数再重试同一区间，等完仍撞限则报错。
# 每天/每小时额度、无权限等其他"最多访问该接口"类报错不等待，直接抛出
_MINUTE_LIMIT_MARKER = '每分钟最多访问该接口'   # 旧写法；2026-11 起是 "抱歉，您访问接口(report_rc)频率超限(300次/分钟)"
_RATE_LIMIT_WAITS = (60, 120, 240)

class APIError(RuntimeError):
    """tushare 请求失败。tushare 只抛带中文说明的 Exception、没有错误码，按报错文本归类到 kind：
    rate_limit 每分钟撞限 / quota 每天或每小时额度用完 / plan 无权限或积分不足 / unknown 其他
    """
    def __init__(self, api_name: str, error: Exception):
        text = str(error)
        if _MINUTE_LIMIT_MARKER in text or ('频率超限' in text and '/分钟' in text):
            kind = 'rate_limit'
        elif '最多访问该接口' in text or '频率超限' in text:   # 每天、每小时的额度
            kind = 'quota'
        elif '权限' in text or '积分' in text:
            kind = 'plan'
        else:
            kind = 'unknown'
        super().__init__(f'[{kind}] tushare {api_name}: {text}')
        self.kind = kind


EXTRA_RETRY_API = [
    'name_change',
    'stk_managers',
    'daily_basic',
    'index_daily',
    'options_daily',
    'fund_share',
    'fund_manager',
    'fund_portfolio',
    'hibor',
    'libor',
]


# tsfuncs interface function, call this function to extract data
def acquire_data(api_name, **kwargs):
    """ DataSource模块的接口函数，根据根据table的内容调用相应的tushare API下载数据，并以DataFrame的形式返回数据

    Parameters
    ----------
    api_name: str
        tushare API的函数名
    **kwargs:
        tushare API的参数
        除此之外，还可以传入以下参数：
        retry_count: int, optional, should be greater than 0 and smaller than 10
            重试次数
        retry_wait: float, optional, should be in [0, 1]
            重试等待时间, 单位秒
        retry_backoff: float, optional, should be in [1, 3]
            重试等待时间的指数增长因子
    """

    if 'retry_count' in kwargs:
        data_download_retry_count = kwargs.pop('retry_count')
    else:
        data_download_retry_count = QT_CONFIG.hist_dnld_retry_cnt

    if 'retry_wait' in kwargs:
        data_download_retry_wait = kwargs.pop('retry_wait')
    else:
        data_download_retry_wait = QT_CONFIG.hist_dnld_retry_wait

    if 'retry_backoff' in kwargs:
        data_download_retry_backoff = kwargs.pop('retry_backoff')
    else:
        data_download_retry_backoff = QT_CONFIG.hist_dnld_backoff

    # make sure that the retry parameters are set to a reasonable value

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
    try:
        func = globals()[api_name]
    except KeyError:
        raise KeyError(f'undefined API {api_name} for tushare')
    decorated_func = retry_decorator(func)
    for wait in (*_RATE_LIMIT_WAITS, None):
        try:
            return decorated_func(**kwargs)
        except Exception as e:
            if not isinstance(e, APIError):
                e = APIError(api_name, e)
            if e.kind != 'rate_limit' or wait is None:
                raise e
            logger_core.warning(f'{api_name} {kwargs}: minute rate limit hit, retry in {wait}s')
            time.sleep(wait)


def _concat_pages(pages: list, empty=None) -> pd.DataFrame:
    """翻页、逐天请求的结果拼成一张表：空页和全空列不进 concat(pandas 对它们的处理将变，FutureWarning)，拼完补回原来的列；
    没有页时返回 empty(默认空表)"""
    filled = [page.dropna(axis=1, how='all') for page in pages if not page.empty]
    if not filled:
        return pd.DataFrame() if empty is None else empty
    columns = list(dict.fromkeys(c for page in pages for c in page.columns))
    return pd.concat(filled, ignore_index=True).reindex(columns=columns)


def _all_pages(api: str, params: dict, fields: str) -> pd.DataFrame:
    """offset 翻到空页取全(接口须实测翻页稳定、越界返回空页)，页大小由接口默认，偏移按实际返回行数推进"""
    pro = ts.pro_api()
    pages, offset = [], 0
    while True:
        page = guard(api, params, lambda **kwargs: getattr(pro, api)(**kwargs, fields=fields, offset=offset))
        if page.empty:
            return _concat_pages(pages, page)
        pages.append(page)
        offset += len(page)


def delisted_stock_basic(list_status: str, **_) -> pd.DataFrame:   # C 行附带 start/end，用不上
    """A 股退市股票基本信息：全部退市的，结构同 stock_basic 表里退市的行"""
    res = _all_pages('stock_basic', dict(list_status=list_status), 'ts_code,name,market,exchange,list_date,delist_date')
    if res.empty:
        raise RuntimeError(f'stock_basic returned no stock with list_status {list_status}')
    return res.rename(columns={'delist_date': 'end_date'}).assign(start_date=res['list_date'], cur_code=res['ts_code'])


def stock_names(**_) -> pd.DataFrame:
    """A 股曾用名，全部历史：改名时上一个名字的截止日也变，只取窗口内公告的会漏掉它"""
    return _all_pages('namechange', {}, 'ts_code,start_date,name,end_date,ann_date,change_reason')


def stock_basic(**_):  # C 行附带 start/end，用不上：基本信息只看此刻
    """A 股基本信息：此刻的股票池和本地上次的样子找不同(sharadarfuncs._diff_rows，同美股、港股)，返回要写回的行。
    股票池 = tushare stock_basic 上市(L)的股票；退市(D)的另取一次，给上次在池、此刻退市的代码退市日。
    tushare 改代码后旧代码整个消失(L、D 里都没有)，历史挂到新代码下，上市日沿用旧代码的(000022 深赤湾A → 001872 招商港口，
    北交所 839729 → 920729)：有代码这样消失时，新出现的代码逐只查 namechange 全部历史，曾用名里有消失代码在表里的名称的，
    记为它的相关代码(related)，_diff_rows 再要求上市日相同才接上。"""
    from qteasy import QT_DATA_SOURCE
    from qteasy.sharadarfuncs import _diff_rows
    today = pd.Timestamp.now(tz='Asia/Shanghai')
    columns = get_built_in_table_schema('stock_basic')[0]
    stored = QT_DATA_SOURCE.read_table_data('stock_basic', primary_key_in_index=False).reindex(columns=columns)
    fields = 'ts_code,symbol,name,area,industry,fullname,enname,cnspell,market,exchange,curr_type,list_date,delist_date,is_hs'
    pro = ts.pro_api()

    def listed(list_status):   # offset 翻到空页取全(翻页实测稳定，越界返回空页)，页大小由接口默认，偏移按实际返回行数推进
        pages, offset = [], 0
        while True:
            page = guard('stock_basic', dict(list_status=list_status), lambda list_status:
                         pro.stock_basic(list_status=list_status, fields=fields, offset=offset))
            if page.empty:
                return _concat_pages(pages, page)
            pages.append(page)
            offset += len(page)

    now = listed('L')
    raw = pd.concat([now, listed('D')], ignore_index=True)
    live = stored.loc[stored['end_date'].isna()].set_index('ts_code')['name']
    lost = [c for c in live.index if c not in set(raw['ts_code'])]
    related = {}
    if lost:
        for n in sorted(set(now['ts_code']) - set(live.index)):
            names = set(namechange(ts_code=n, start='19900101', end=today.strftime('%Y%m%d'))['name'])
            related[n] = [c for c in lost if live[c] in names]
    info = pd.DataFrame({'list_date': pd.to_datetime(raw['list_date']).values,
                         'delist_date': pd.to_datetime(raw['delist_date']).values,
                         'related': [related.get(c, []) for c in raw['ts_code']]}, index=raw['ts_code'])
    attrs = now.drop(columns=['list_date', 'delist_date']).set_index('ts_code')
    res = _diff_rows(stored, info, attrs, today.normalize().tz_localize(None))
    logger_core.info(f'{len(res)} rows of stock_basic to write, pool {len(now)} listed from tushare stock_basic')
    return res


def hk_stock_basic(ts_code: str = None,
                   list_status: str = None, ):
    """ 获取港股基础信息数据，包括股票代码、名称、上市日期、退市日期等

    Parameters
    ----------
    ts_code: str
    list_status: str

    Returns
    -------
    """

    pro = ts.pro_api()
    res = guard('hk_basic', dict(ts_code=ts_code),
                lambda ts_code:
                pro.hk_basic(ts_code=ts_code, list_status=list_status))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table stock_basic with ts_code={ts_code}, list_status={list_status}')
    return res


def us_stock_basic(ts_code: str = None,
                   classify: str = None,
                   offset: int = None,
                   limit: int = None, ):
    """ 获取港股基础信息数据，包括股票代码、名称、上市日期、退市日期等

    Parameters
    ----------

    Returns
    -------
    """

    pro = ts.pro_api()
    res = guard('us_basic', dict(ts_code=ts_code),
                lambda ts_code:
                pro.us_basic(ts_code=ts_code, classify=classify, offset=offset, limit=limit))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table stock_basic with ts_code={ts_code}, classify={classify}, '
                     f'offset={offset}, limit={limit}')
    return res


def trade_cal(exchange: str = 'SSE',
              start: str = None,
              end: str = None,
              is_open: int = None):
    """ 获取各大交易所交易日历数据,默认提取的是上交所
        如果不指定is_open，则返回包含所有日期以及is_open代码的DataFrame
        如果指定is_open == 0 或者 1， 则返回相应的日期列表

    Parameters
    ----------
    exchange: str
        交易所 SSE上交所,SZSE深交所,CFFEX 中金所,SHFE 上期所,CZCE 郑商所,DCE 大商所,INE 上能源,IB 银行间,XHKG 港交所
    start: datetime like str
        开始日期
    end: datetime like str
        结束日期
    is_open: int, {0, 1}
        是否交易 '0'休市 '1'交易

    Returns
    -------
    pd.DataFrame:
        column          type    description
        exchange        str     交易所 SSE上交所 SZSE深交所
        cal_date        str     日历日期
        is_open         str     是否交易 0休市 1交易
        pretrade_date   str     默认不显示，  上一个交易日

    Examples
    --------
    >>> df = trade_cal(exchange='SSE', start='20200101', end='20200131')
    >>> df
        exchange    cal_date    is_open pretrade_date
    0   SSE         20200101    0       20191231
    1   SSE         20200102    1       20200101
    2   SSE         20200103    1       20200102
    ...
    """
    pro = ts.pro_api()
    pages, offset = [], 0   # C 行：忽略 refill 的 start/end，一次取交易所成立至明年底的全部日历(日历必须超前于今天)；
    while True:             # offset 翻到空页取全(翻页实测稳定，越界返回空页)，页大小由接口默认，偏移按实际返回行数推进
        page = guard('trade_cal', dict(exchange=exchange), lambda exchange:
                     pro.trade_cal(exchange=exchange, is_open=is_open, offset=offset))
        if page.empty:
            break
        pages.append(page)
        offset += len(page)
    res = _concat_pages(pages, page)
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table trade_calendar with exchange={exchange}, start_date={start}'
                     f'end_date={end}, is_open={is_open}')
    if is_open is None:
        return res
    else:
        return list(pd.to_datetime(res.cal_date))


def hk_trade_cal(start: str = None,
                 end: str = None,
                 is_open: int = None):
    """港股交易日历：忽略 refill 的 start/end，一次取 1990 至明年底的全部(日历必须超前于今天)。
    和 2012 → 2026 的实际交易日 3669 天完全一致；FMP 的 HKSE 有 5 天错，tushare trade_cal 的 XHKG 缺 2021、2022 两年。"""
    start, end = '19900101', f'{pd.Timestamp.now().year + 1}1231'
    pro = ts.pro_api()
    res = guard('hk_tradecal', dict(start=start, end=end),
                lambda start, end:
                pro.hk_tradecal(start_date=start, end_date=end, is_open=is_open)).assign(exchange='XHKG')
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table hk_trade_calendar with start_date={start}'
                     f'end_date={end}, is_open={is_open}')
    if is_open is None:
        return res
    else:
        return list(pd.to_datetime(res.cal_date))


def us_trade_cal(start: str = None,
                 end: str = None,
                 is_open: int = None):
    """"""
    pro = ts.pro_api()
    res = guard('us_tradecal', dict(start=start, end=end),
                lambda start, end:
                pro.us_tradecal(start_date=start, end_date=end, is_open=is_open))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table us_trade_calendar with start_date={start}'
                     f'end_date={end}, is_open={is_open}')
    if is_open is None:
        return res
    else:
        return list(pd.to_datetime(res.cal_date))


def namechange(ts_code: str = None,
               start: str = None,
               end: str = None):
    """ 历史名称变更记录

    Parameters
    ----------
    ts_code: str
        TS代码
    start: datetime like str
        开始日期
    end: datetime like str
        结束日期

    Returns
    -------
    pd.DataFrame
        column              type    default     description
        ts_code	            str	    Y	        TS代码
        name	            str	    Y	        证券名称
        start_date	        str	    Y	        开始日期
        end_date	        str	    Y	        结束日期
        ann_date	        str	    Y	        公告日期
        change_reason	    str	    Y	        变更原因

    Examples
    --------
    >>> from qteasy.tsfuncs import namechange
    >>> df = namechange(ts_code='600848.SH',
                        fields='ts_code,name,start_date,end_date,change_reason')
    >>> df
                ts_code     name      start_date   end_date      change_reason
        0       600848.SH   上海临港   20151118      None           改名
        1       600848.SH   自仪股份   20070514     20151117         撤销ST
        2       600848.SH   ST自仪     20061026    20070513         完成股改
        3       600848.SH   SST自仪   20061009     20061025        未股改加S
        4       600848.SH   ST自仪     20010508    20061008         ST
        5       600848.SH   自仪股份  19940324      20010507         其他
    """
    fields = 'ts_code,start_date,name,end_date,ann_date,change_reason'
    pro = ts.pro_api()
    res = guard('namechange', dict(ts_code=ts_code, start=start, end=end),
                lambda ts_code, start, end:
                pro.namechange(ts_code=ts_code, start_date=start, end_date=end, fields=fields))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table name_change with ts_code={ts_code}, start_date={start}'
                     f'end_date={end}, fields={fields}')
    return res


def new_share(start: str = None,
              end: str = None) -> pd.DataFrame:
    """ 新股上网发行列表

    Parameters
    ----------
    start: str, 上网发行开始日期
    end: str, 上网发行结束日期

    Returns
    -------
    pd.DataFrame
        column              type    default     description
        ts_code		        str	    Y	        TS股票代码
        sub_code	        str	    Y	        申购代码
        name		        str	    Y	        名称
        ipo_date	        str	    Y	        上网发行日期
        issue_date	        str	    Y	        上市日期
        amount		        float	Y	        发行总量（万股）
        market_amount	    float	Y	        上网发行总量（万股）
        price		        float	Y	        发行价格
        pe		            float	Y	        市盈率
        limit_amount	    float	Y	        个人申购上限（万股）
        funds		        float	Y	        募集资金（亿元）
        ballot		        float	Y	        中签率

    Examples
    --------
    >>> pro = ts.pro_api()
    >>> df = pro.new_share(start_date='20180901', end='20181018')
    >>> df
            ts_code     ub_code  name  ipo_date    issue_date   amount  market_amount  \
        0   002939.SZ   002939  长城证券  20181017       None  31034.0        27931.0
        1   002940.SZ   002940   昂利康  20181011   20181023   2250.0         2025.0
        2   601162.SH   780162  天风证券  20181009   20181019  51800.0        46620.0
        3   300694.SZ   300694  蠡湖股份  20180927   20181015   5383.0         4845.0
        4   300760.SZ   300760  迈瑞医疗  20180927   20181016  12160.0        10944.0
        5   300749.SZ   300749  顶固集创  20180913   20180925   2850.0         2565.0
        6   002937.SZ   002937  兴瑞科技  20180912   20180926   4600.0         4140.0
        7   601577.SH   780577  长沙银行  20180912   20180926  34216.0        30794.0
        8   603583.SH   732583  捷昌驱动  20180911   20180921   3020.0         2718.0
        9   002936.SZ   002936  郑州银行  20180907   20180919  60000.0        54000.0
        10  300748.SZ   300748  金力永磁  20180906   20180921   4160.0         3744.0
        11  603810.SH   732810  丰山集团  20180906   20180917   2000.0         2000.0
        12  002938.SZ   002938  鹏鼎控股  20180905   20180918  23114.0        20803.0

            price     pe  limit_amount   funds  ballot
        0    6.31  22.98          9.30  19.582    0.16
        1   23.07  22.99          0.90   5.191    0.03
        2    1.79  22.86         15.50   0.000    0.25
        3    9.89  22.98          2.15   5.324    0.04
        4   48.80  22.99          3.60  59.341    0.08
        5   12.22  22.99          1.10   3.483    0.03
        6    9.94  22.99          1.80   4.572    0.04
        7    7.99   6.97         10.20  27.338    0.17
        8   29.17  22.99          1.20   8.809    0.03
        9    4.59   6.50         18.00  27.540    0.25
        10   5.39  22.98          1.20   2.242    0.05
        11  25.43  20.39          2.00   5.086    0.02
        12  16.07  22.99          6.90  37.145    0.12
    """
    pro = ts.pro_api()
    res = guard('new_share', dict(start=start, end=end),
                lambda start, end:
                pro.new_share(start_date=start, end_date=end))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table new_share with start_date={start}'
                     f'end_date={end}')
    return res


# New, 个股资金流向!
def moneyflow(ts_code: str = None,
              trade_date: str = None,
              start: str = None,
              end: str = None) -> pd.DataFrame:
    """ 获取个股资金流向数据

    Parameters
    ----------
    ts_code: str, 股票代码
    trade_date: str, 交易日期
    start: 记录开始日期
    end: 记录结束日期

    Returns
    -------
    pd.DataFrame
        column          type    default     description
        ts_code	        str	    Y	        TS代码
        trade_date	    str	    Y	        交易日期
        buy_sm_vol	    int	    Y	        小单买入量（手）
        buy_sm_amount	float	Y	        小单买入金额（万元）
        sell_sm_vol	    int	    Y	        小单卖出量（手）
        sell_sm_amount	float	Y	        小单卖出金额（万元）
        buy_md_vol	    int	    Y	        中单买入量（手）
        buy_md_amount	float	Y	        中单买入金额（万元）
        sell_md_vol	    int	    Y	        中单卖出量（手）
        sell_md_amount	float	Y	        中单卖出金额（万元）
        buy_lg_vol	    int	    Y	        大单买入量（手）
        buy_lg_amount	float	Y	        大单买入金额（万元）
        sell_lg_vol	    int	    Y	        大单卖出量（手）
        sell_lg_amount	float	Y	        大单卖出金额（万元）
        buy_elg_vol	    int	    Y	        特大单买入量（手）
        buy_elg_amount	float	Y	        特大单买入金额（万元）
        sell_elg_vol	int	    Y	        特大单卖出量（手）
        sell_elg_amount	float	Y	        特大单卖出金额（万元）
        net_mf_vol	    int	    Y	        净流入量（手）
        net_mf_amount	float	Y	        净流入额（万元）
    """
    pro = ts.pro_api()
    res = guard('moneyflow', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.moneyflow(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table money_flow with ts_code={ts_code}, trade_date={trade_date}'
                     f'start_date={start}, end_date={end}')
    return res


# New, 涨跌停价格!
def stk_limit(ts_code: str = None, trade_date: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """A 股涨跌停价：全市场单日翻页取全，其余按日期范围"""
    fields = 'ts_code,trade_date,up_limit,down_limit'
    if trade_date and not ts_code:
        return _all_pages('stk_limit', dict(trade_date=trade_date), fields)
    pro = ts.pro_api()
    return guard('stk_limit', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                 lambda ts_code, trade_date, start, end:
                 pro.stk_limit(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end, fields=fields))


# New, 停复牌信息!
def suspend_d(ts_code: str = None,
              trade_date: str = None,
              start: str = None,
              end: str = None,
              suspend_type: str = None) -> pd.DataFrame:
    """ 获取个股停复牌信息
    """
    pro = ts.pro_api()
    res = guard('suspend_d', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.suspend_d(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end,
                              suspend_type=suspend_type))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table stock_suspend with ts_code={ts_code}, trade_date={trade_date}'
                     f'start_date={start}, end_date={end}, suspend_type={suspend_type}')
    return res


# New, 沪深股通资金流向!
def moneyflow_hsgt(trade_date: str = None,
                   start: str = None,
                   end: str = None) -> pd.DataFrame:
    """ 获取沪深股通资金流向数据
    """
    pro = ts.pro_api()
    res = guard('moneyflow_hsgt', dict(trade_date=trade_date, start=start, end=end),
                lambda trade_date, start, end:
                pro.moneyflow_hsgt(trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table moneyflow_hsgt with trade_date={trade_date}, start_date={start}'
                     f'end_date={end}')
    return res


# New, 沪深股通十大成交股!
def hsgt_top10(ts_code: str = None,
               trade_date: str = None,
               start: str = None,
               end: str = None,
               market_type: str = None) -> pd.DataFrame:
    """ 获取沪深股通十大成交股
    """
    pro = ts.pro_api()
    res = guard('hsgt_top10', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.hsgt_top10(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end,
                               market_type=market_type))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table hsgt_top10 with ts_code={ts_code}, trade_date={trade_date}'
                     f'start_date={start}, end_date={end}, market_type={market_type}')
    return res


# New, 港股通十大成交股!
def ggt_top10(ts_code: str = None,
              trade_date: str = None,
              start: str = None,
              end: str = None,
              market_type: str = None) -> pd.DataFrame:
    """ 获取港股通十大成交股
    """
    pro = ts.pro_api()
    res = guard('ggt_top10', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.ggt_top10(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end,
                              market_type=market_type))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table ggt_top10 with ts_code={ts_code}, trade_date={trade_date}'
                     f'start_date={start}, end_date={end}, market_type={market_type}')
    return res


def stock_company(ts_code: str = None,
                  exchange: str = None,
                  fields: str = None) -> pd.DataFrame:
    """ 获取上市公司基本信息

    Parameters
    ----------
    ts_code: str, 股票代码
    exchange: str, 交易所代码 ，SSE上交所 SZSE深交所
    fields: str, 逗号分隔的字段名称字符串，可选字段包括输出参数中的任意组合

    Returns
    -------
    pd.DataFrame
        column              type    default     description
        ts_code		        str	    Y	        股票代码
        exchange	        str	    Y	        交易所代码 ，SSE上交所 SZSE深交所
        chairman	        str	    Y	        法人代表
        manager		        str	    Y	        总经理
        secretary	        str	    Y	        董秘
        reg_capital	        float	Y	        注册资本
        setup_date	        str	    Y	        注册日期
        province	        str	    Y	        所在省份
        city		        str	    Y	        所在城市
        introduction	    str	    N	        公司介绍
        website		        str	    Y	        公司主页
        email		        str	    Y	        电子邮件
        office		        str	    N	        办公室
        employees	        int	    Y	        员工人数
        main_business	    str	    N	        主要业务及产品
        business_scope	    str	    N	        经营范围

    Examples
    --------
    >>> stock_company(exchange='SZSE',
                      fields='ts_code,chairman,manager,secretary,reg_capital,setup_date,province')
               ts_code     chairman manager     secretary   reg_capital setup_date province  \
    0     000001.SZ      谢永林     胡跃飞        周强  1.717041e+06   19871222       广东
    1     000002.SZ       郁亮     祝九胜        朱旭  1.103915e+06   19840530       广东
    2     000003.SZ      马钟鸿     马钟鸿        安汪  3.334336e+04   19880208       广东
    3     000004.SZ      李林琳     李林琳       徐文苏  8.397668e+03   19860505       广东
    4     000005.SZ       丁芃     郑列列       罗晓春  1.058537e+05   19870730       广东
    5     000006.SZ      赵宏伟     朱新宏        杜汛  1.349995e+05   19850525       广东
    6     000007.SZ      智德宇     智德宇       陈伟彬  3.464480e+04   19830311       广东
    7     000008.SZ      王志全      钟岩       王志刚  2.818330e+05   19891011       北京
    8     000009.SZ      陈政立     陈政立       郭山清  2.149345e+05   19830706       广东
    9     000010.SZ       曾嵘     李德友       金小刚  8.198547e+04   19881231       广东
    10    000011.SZ      刘声向     王航军       范维平  5.959791e+04   19830117       广东
    """
    if fields is None:
        fields = 'ts_code,exchange,chairman,manager,secretary,reg_capital,setup_date,province,city,introduction,' \
                 'website,email,office,employees,main_business,business_scope'
    pro = ts.pro_api()
    res = guard('stock_company', dict(ts_code=ts_code, exchange=exchange),
                lambda ts_code, exchange:
                pro.stock_company(ts_code=ts_code, exchange=exchange, fields=fields))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table stock_company with ts_code={ts_code}, exchange={exchange}'
                     f'fields={fields}')
    return res


def stk_managers(ts_code: str = None,
                 ann_date: str = None,
                 start: str = None,
                 end: str = None) -> pd.DataFrame:
    """ 获取上市公司高管持股变动情况

    Parameters
    ----------
    ts_code: str, 股票代码
    ann_date: str, 交易所代码 ，SSE上交所 SZSE深交所
    start: 记录开始日期
    end: 记录结束日期

    Returns
    -------
    pd.DataFrame
        column          type    default     description
        ts_code	        str	    Y	        TS股票代码
        ann_date	    str	    Y	        公告日期
        name	        str	    Y	        姓名
        gender	        str	    Y	        性别
        lev	            str	    Y	        岗位类别
        title	        str	    Y	        岗位
        edu	            str	    Y	        学历
        national	    str	    Y	        国籍
        birthday	    str	    Y	        出生年月
        begin_date	    str	    Y	        上任日期
        end_date	    str	    Y	        离任日期
        resume	        str	    N	        个人简历

    Examples
    --------
    >>> pro.stk_managers(ts_code='000001.SZ')
        ts_code  ann_date     name    gender  ... national  birthday begin_date  end_date
    0    000001.SZ  20190604  姚贵平      M  ...       中国     1961   20180815  20190604
    1    000001.SZ  20190604  姚贵平      M  ...       中国     1961   20170629  20190604
    2    000001.SZ  20190604  姚贵平      M  ...       中国     1961   20180129  20190604
    3    000001.SZ  20190309   吴鹏      M  ...       中国     1965   20110817  20190309
    4    000001.SZ  20190307  孙永桢      F  ...       中国     1968   20181025      None
    5    000001.SZ  20180816  杨志群      M  ...       中国     1970   20180815      None
    6    000001.SZ  20180816  郭世邦      M  ...       中国     1965   20180815      None
    7    000001.SZ  20180405  何之江      M  ...       中国     1965   20170513  20180405
    8    000001.SZ  20180203  项有志      M  ...       中国     1964   20170913      None
    9    000001.SZ  20180130  杨如生      M  ...       中国   196802   20161107      None
    10   000001.SZ  20180130  蔡方方      F  ...       中国     1974   20161107      None
    """
    fields = 'ts_code, ann_date, name, gender, lev, title, edu, national, birthday, begin_date, end_date, resume'
    pro = ts.pro_api()
    res = guard('stk_managers', dict(ts_code=ts_code, ann_date=ann_date, start=start, end=end),
                lambda ts_code, ann_date, start, end:
                pro.stk_managers(ts_code=ts_code, ann_date=ann_date, start=start, end=end, fields=fields))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table stk_managers with ts_code={ts_code}, ann_date={ann_date}'
                     f' start={start}, end={end}')
    return res


# Bar price data
# ==================

def daily_basic(ts_code: object = None,
                trade_date: object = None,
                start: object = None,
                end: object = None) -> pd.DataFrame:
    """ 获取个股每日技术指标

    Parameters
    ----------
    ts_code: str, 股票代码
    trade_date: str, 交易日期
    start: 记录开始日期
    end: 记录结束日期

    Returns
    -------
    pd.DataFrame
        column          type    default     description
        ts_code	        str	    Y	        TS股票代码
        trade_date	    str	    Y	        交易日期
        close	        float	Y	        当日收盘价
        turnover_rate	float	Y	        换手率
        turnover_rate_f	float	Y	        换手率(自由流通股)
        volume_ratio	float	Y	        量比
        pe	            float	Y	        市盈率
        pe_ttm	        float	Y	        市盈率TTM
        pb	            float	Y	        市净率
        ps	            float	Y	        市销率
        ps_ttm	        float	Y	        市销率TTM
        dv_ratio	    float	Y	        股息率(%)，如果是指数，则为股息率
        dv_ttm	        float	Y	        股息率TTM(%)，如果是指数，则为股息率TTM
        total_share	    float	Y	        总股本 （万）
        float_share	    float	Y	        流通股本 （万）
        free_share	    float	Y	        自由流通股本 （万）
        total_mv	    float	Y	        总市值 （万元）
        circ_mv	        float	Y	        流通市值（万元）

    Examples
    --------
    >>> from qteasy.tsfuncs import daily_basic
    >>> daily_basic(ts_code='000001.SZ', trade_date='20180713')
        ts_code  trade_date  close  turnover_rate  ...  free_share  total_mv      circ_mv
    0    000001.SZ    20180713  11.01         0.0000  ...     165.000  1845.000  1845.000000
    1    000001.SZ    20180712  11.01         0.0000  ...     165.000  1845.000  1845.000000
    2    000001.SZ    20180711  11.01         0.0000  ...     165.000  1845.000  1845.000000
    3    000001.SZ    20180710  11.01         0.0000  ...     165.000  1845.000  1845.000000
    4    000001.SZ    20180709  11.01         0.0000  ...     165.000  1845.000  1845.000000
    5    000001.SZ    20180706  11.01         0.0000  ...     165.000  1845.000  1845.000000
    6    000001.SZ    20180705  11.01         0.0000  ...     165.000  1845.000  1845.000000
    7    000001.SZ    20180704  11.01         0.0000  ...     165.000  1845.000  1845.000000
    8    000001.SZ    20180703  11.01         0.0000  ...     165.000  1845.000  1845.000000
    9    000001.SZ    20180702  11.01         0.0000  ...     165.000  1845.000  1845.000000
    """
    pro = ts.pro_api()
    if trade_date and not ts_code:  # 全市场单日：offset 翻到空页取全(C 行)，页大小由接口默认，偏移按实际返回行数推进
        pages, offset = [], 0
        while True:
            page = guard('daily_basic', dict(trade_date=trade_date), lambda trade_date:
                         pro.daily_basic(trade_date=trade_date, offset=offset))
            if page.empty:
                break
            pages.append(page)
            offset += len(page)
        res = _concat_pages(pages, pd.DataFrame())
    else:
        res = guard('daily_basic', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                    lambda ts_code, trade_date, start, end:
                    pro.daily_basic(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table daily_basic with ts_code={ts_code}, trade_date={trade_date}'
                     f'start_date={start}, end_date={end}')
    return res


def bak_daily(ts_code: object = None,
              trade_date: object = None,
              start: object = None,
              end: object = None) -> pd.DataFrame:
    """ 获取个股行情

    Parameters
    ----------
    ts_code: str, 股票代码
    trade_date: str, 交易日期
    start: 记录开始日期
    end: 记录结束日期

    Returns
    -------
    pd.DataFrame
        column          type    default     description
        ts_code	        str	    Y	        股票代码
        trade_date	    str	    Y	        交易日期
        name	        str	    Y	        股票名称
        pct_change	    float	Y	        涨跌幅
        close	        float	Y	        收盘价
        change	        float	Y	        涨跌额
        open	        float	Y	        开盘价
        high	        float	Y	        最高价
        low	            float	Y	        最低价
        pre_close	    float	Y	        昨收价
        vol_ratio	    float	Y	        量比
        turn_over	    float	Y	        换手率
        swing	        float	Y	        振幅
        vol	            float	Y	        成交量
        amount	        float	Y	        成交额
        selling	        float	Y	        内盘（主动卖，手）
        buying	        float	Y	        外盘（主动买， 手）
        total_share	    float	Y	        总股本(亿)
        float_share	    float	Y	        流通股本(亿)
        pe	            float	Y	        市盈(动)
        industry	    str	    Y	        所属行业
        area	        str	    Y	        所属地域
        float_mv	    float	Y	        流通市值
        total_mv	    float	Y	        总市值
        avg_price	    float	Y	        平均价
        strength	    float	Y	        强弱度(%)
        activity	    float	Y	        活跃度(%)
        avg_turnover	float	Y	        笔换手
        attack	        float	Y	        攻击波(%)
        interval_3	    float	Y	        近3月涨幅
        interval_6	    float	Y	        近6月涨幅

    Examples
    --------
    >>> from qteasy.tsfuncs import bak_daily
    >>> bak_daily(ts_code='000001.SZ', trade_date='20180713')

    """
    pro = ts.pro_api()
    res = guard('bak_daily', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.bak_daily(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table back_basic with ts_code={ts_code}, trade_date={trade_date}'
                     f'start_date={start}, end_date={end}')
    return res


def hk_stock_daily(ts_code: object = None,
                   trade_date: object = None,
                   start: object = None,
                   end: object = None):
    pro = ts.pro_api()
    res = guard('hk_daily', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.hk_daily(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table hk_stock_daily with ts_code={ts_code}, trade_date={trade_date}'
                     f'start_date={start}, end_date={end}')
    return res


def us_stock_daily(ts_code: object = None,
                   trade_date: object = None,
                   start: object = None,
                   end: object = None):
    pro = ts.pro_api()
    res = guard('us_daily', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.us_daily(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table us_stock_daily with ts_code={ts_code}, trade_date={trade_date}'
                     f'start_date={start}, end_date={end}')
    return res


def hk_indicators(ts_code: object = None,
                  trade_date: object = None,
                  start: object = None,
                  end: object = None):
    pro = ts.pro_api()
    res = guard('hk_daily_adj', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.hk_daily_adj(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table hk_indicators with ts_code={ts_code}, trade_date={trade_date}'
                     f'start_date={start}, end_date={end}')
    return res


def us_indicators(ts_code: object = None,
                  trade_date: object = None,
                  start: object = None,
                  end: object = None):
    pro = ts.pro_api()
    res = guard('us_daily_adj', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.us_daily_adj(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table us_indicators with ts_code={ts_code}, trade_date={trade_date}'
                     f'start_date={start}, end_date={end}')
    return res


def index_dailybasic(ts_code: object = None,
                     trade_date: object = None,
                     start: object = None,
                     end: object = None) -> pd.DataFrame:
    """ 获取指数行情

    Parameters
    ----------
    ts_code: str, 股票代码
    trade_date: str, 交易日期
    start: 记录开始日期
    end: 记录结束日期

    Returns
    -------
    pd.DataFrame
        column          type    default     description
        ts_code	        str	    Y	        TS代码
        trade_date	    str	    Y	        交易日期
        total_mv	    float	Y	        当日总市值（元）
        float_mv	    float	Y	        当日流通市值（元）
        total_share	    float	Y	        当日总股本（股）
        float_share	    float	Y	        当日流通股本（股）
        free_share	    float	Y	        当日自由流通股本（股）
        turnover_rate	float	Y	        换手率
        turnover_rate_f	float	Y	        换手率(基于自由流通股本)
        pe	            float	Y	        市盈率
        pe_ttm	        float	Y	        市盈率TTM
        pb	            float	Y	        市净率
    """
    pro = ts.pro_api()
    res = guard('index_dailybasic', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.index_dailybasic(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table index_dailybasic with ts_code={ts_code}, trade_date={trade_date}'
                     f'start_date={start}, end_date={end}')
    return res


def realtime_min(ts_code, freq):
    """ 获取实时分钟K线行情，freq可选值为1/5/15/30/60分钟，如果没有权限，会Raise Error

    Parameters
    ----------
    ts_code: str, 股票代码
    freq: str, 频率，可选值为1/5/15/30/60分钟

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    KeyError: 如果freq不合法，会Raise KeyError
    """
    freq = freq.upper()
    if freq == '60MIN':
        freq = 'H'

    if freq not in ['1MIN', '5MIN', '15MIN', '30MIN', 'H']:
        raise KeyError(f'freq={freq} is not supported from tushare at the moment, '
                       f'must be one of 1min, 5min, 15min, 30min, h')

    pro = ts.pro_api()
    res = pro.rt_min(ts_code=ts_code, freq=freq)
    res.index = pd.to_datetime(res['trade_time'])
    res = res.reindex(columns=['symbol', 'name', 'pre_close', 'open', 'close', 'high', 'low', 'vol', 'amount'])

    return res


def realtime_quote(ts_code, src):
    """ 获取实施交易盘口行情数据，包括日期时间、现价、竞买竞卖价格、成交价格、成交量、以及委买委卖1～5档数据"""
    res = ts.realtime_quote(ts_code=ts_code, src=src)
    return res


def mins1(ts_code,
          start=None,
          end=None):
    # 注意，分钟接口minsxx包含股票、基金、指数、期权的分钟数据，全部都在一张表中，必须先获取权限后下载
    pro = ts.pro_api()
    res = guard('stk_mins', dict(ts_code=ts_code, start=start, end=end),
                lambda ts_code, start, end:
                pro.stk_mins(ts_code=ts_code, start_date=start, end_date=end, freq='1min'))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table stk_mins with ts_code={ts_code}, freq="1min"'
                     f'start_date={start}, end_date={end}')
    return res


def mins5(ts_code,
          start=None,
          end=None):
    # 注意，分钟接口minsxx包含股票、基金、指数、期权的分钟数据，全部都在一张表中，必须先获取权限后下载
    pro = ts.pro_api()
    res = guard('stk_mins', dict(ts_code=ts_code, start=start, end=end),
                lambda ts_code, start, end:
                pro.stk_mins(ts_code=ts_code, start_date=start, end_date=end, freq='5min'))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table stk_mins with ts_code={ts_code}, freq="5min"'
                     f'start_date={start}, end_date={end}')
    return res


def mins15(ts_code,
           start=None,
           end=None):
    # 注意，分钟接口minsxx包含股票、基金、指数、期权的分钟数据，全部都在一张表中，必须先获取权限后下载
    pro = ts.pro_api()
    res = guard('stk_mins', dict(ts_code=ts_code, start=start, end=end),
                lambda ts_code, start, end:
                pro.stk_mins(ts_code=ts_code, start_date=start, end_date=end, freq='15min'))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table stk_mins with ts_code={ts_code}, freq="15min"'
                     f'start_date={start}, end_date={end}')
    return res


def mins30(ts_code,
           start=None,
           end=None):
    # 注意，分钟接口minsxx包含股票、基金、指数、期权的分钟数据，全部都在一张表中，必须先获取权限后下载
    pro = ts.pro_api()
    ts.pro_bar()
    res = guard('stk_mins', dict(ts_code=ts_code, start=start, end=end),
                lambda ts_code, start, end:
                pro.stk_mins(ts_code=ts_code, start_date=start, end_date=end, freq='30min'))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table stk_mins with ts_code={ts_code}, freq="30min"'
                     f'start_date={start}, end_date={end}')
    return res


def mins60(ts_code,
           start=None,
           end=None):
    # 注意，分钟接口minsxx包含股票、基金、指数、期权的分钟数据，全部都在一张表中，必须先获取权限后下载
    pro = ts.pro_api()
    res = guard('stk_mins', dict(ts_code=ts_code, start=start, end=end),
                lambda ts_code, start, end:
                pro.stk_mins(ts_code=ts_code, start_date=start, end_date=end, freq='60min'))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table stk_mins with ts_code={ts_code}, freq="60min"'
                     f'start_date={start}, end_date={end}')
    return res


def ft_mins1(ts_code,
             start=None,
             end=None):
    # 注意，分钟接口ft_minsxx包含期货的分钟数据，必须先获取权限后下载
    pro = ts.pro_api()
    res = guard('ft_mins', dict(ts_code=ts_code, start=start, end=end),
                lambda ts_code, start, end:
                pro.ft_mins(ts_code=ts_code, start_date=start, end_date=end, freq='1min'))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table future_mins with ts_code={ts_code}, freq="1min"'
                     f'start_date={start}, end_date={end}')
    return res


def ft_mins5(ts_code,
             start=None,
             end=None):
    # 注意，分钟接口ft_minsxx包含期货的分钟数据，必须先获取权限后下载
    pro = ts.pro_api()
    res = guard('ft_mins', dict(ts_code=ts_code, start=start, end=end),
                lambda ts_code, start, end:
                pro.ft_mins(ts_code=ts_code, start_date=start, end_date=end, freq='5min'))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table future_mins with ts_code={ts_code}, freq="5min"'
                     f'start_date={start}, end_date={end}')
    return res


def ft_mins15(ts_code,
              start=None,
              end=None):
    # 注意，分钟接口ft_minsxx包含期货的分钟数据，必须先获取权限后下载
    pro = ts.pro_api()
    res = guard('ft_mins', dict(ts_code=ts_code, start=start, end=end),
                lambda ts_code, start, end:
                pro.ft_mins(ts_code=ts_code, start_date=start, end_date=end, freq='15min'))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table future_mins with ts_code={ts_code}, freq="15min"'
                     f'start_date={start}, end_date={end}')
    return res


def ft_mins30(ts_code,
              start=None,
              end=None):
    # 注意，分钟接口ft_minsxx包含期货的分钟数据，必须先获取权限后下载
    pro = ts.pro_api()
    res = guard('ft_mins', dict(ts_code=ts_code, start=start, end=end),
                lambda ts_code, start, end:
                pro.ft_mins(ts_code=ts_code, start_date=start, end_date=end, freq='30min'))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table future_mins with ts_code={ts_code}, freq="30min"'
                     f'start_date={start}, end_date={end}')
    return res


def ft_mins60(ts_code,
              start=None,
              end=None):
    # 注意，分钟接口ft_minsxx包含期货的分钟数据，必须先获取权限后下载
    pro = ts.pro_api()
    res = guard('ft_mins', dict(ts_code=ts_code, start=start, end=end),
                lambda ts_code, start, end:
                pro.ft_mins(ts_code=ts_code, start_date=start, end_date=end, freq='60min'))
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table future_mins with ts_code={ts_code}, freq="60min"'
                     f'start_date={start}, end_date={end}')
    return res


def daily(ts_code=None,
          trade_date=None,
          start=None,
          end=None):
    """

    ts_code:
    trade_date:
    start:
    end:

    Returns
    -------
    """
    pro = ts.pro_api()
    if trade_date and not ts_code:  # 全市场单日：offset 翻到空页取全(C 行)，页大小由接口默认，偏移按实际返回行数推进
        pages, offset = [], 0
        while True:
            page = guard('daily', dict(trade_date=trade_date), lambda trade_date:
                         pro.daily(trade_date=trade_date, offset=offset))
            if page.empty:
                break
            pages.append(page)
            offset += len(page)
        res = _concat_pages(pages, page)
    else:
        res = guard('daily', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                    lambda ts_code, trade_date, start, end:
                    pro.daily(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: daily with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


def weekly(ts_code=None,
           trade_date=None,
           start=None,
           end=None):
    """

    ts_code:
    trade_date:
    start:
    end:

    Returns
    -------
    """
    pro = ts.pro_api()
    res = guard('weekly', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.weekly(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: weekly with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


def monthly(ts_code=None,
            trade_date=None,
            start=None,
            end=None):
    """

    ts_code:
    trade_date:
    start:
    end:

    Returns
    -------
    """
    pro = ts.pro_api()
    res = guard('monthly', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.monthly(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: monthly with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


def index_daily(ts_code=None,
                trade_date=None,
                start=None,
                end=None):
    """

    ts_code:
    trade_date:
    start:
    end:

    Returns
    -------
    """
    pro = ts.pro_api()
    res = guard('index_daily', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.index_daily(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: index_daily with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


def index_weekly(ts_code=None,
                 trade_date=None,
                 start=None,
                 end=None):
    """

    ts_code:
    trade_date:
    start:
    end:

    Returns
    -------
    """
    pro = ts.pro_api()
    res = guard('index_weekly', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.index_weekly(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: index_weekly with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


def index_monthly(ts_code=None,
                  trade_date=None,
                  start=None,
                  end=None):
    """

    ts_code:
    trade_date:
    start:
    end:

    Returns
    -------
    """
    pro = ts.pro_api()
    res = guard('index_monthly', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.index_monthly(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: index_monthly with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


def fund_daily(ts_code=None,
               trade_date=None,
               start=None,
               end=None):
    """

    ts_code:
    trade_date:
    start:
    end:

    Returns
    -------
    """
    pro = ts.pro_api()
    res = guard('fund_daily', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.fund_daily(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: fund_daily with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


def _adj_ratios(factors: pd.DataFrame, since=None) -> pd.DataFrame:
    """tushare 累计复权因子(每天一行) → 除权比率(adj_ratios 表，同美股、港股)：每只按日期，因子变了的那天存 当天 ÷ 前一天，
    没变的不存；每只第一行没有前一天，不算。给 since 时只留这天起的。"""
    df = factors.assign(adj_factor=pd.to_numeric(factors['adj_factor'], errors='coerce'),
                        trade_date=pd.to_datetime(factors['trade_date'])).dropna(subset=['adj_factor'])
    df = df.sort_values(['ts_code', 'trade_date'])
    df['adj_ratio'] = df['adj_factor'] / df.groupby('ts_code')['adj_factor'].shift()
    df = df[df['adj_ratio'].notna() & (df['adj_ratio'] != 1)]
    if since is not None:
        df = df[df['trade_date'] >= pd.Timestamp(since)]
    return df[['ts_code', 'trade_date', 'adj_ratio']].reset_index(drop=True)


def _factors_by_day(api: str, trade_date: str) -> pd.DataFrame:
    """全市场单日的累计复权因子：offset 翻到空页取全(C 行)，页大小由接口默认，偏移按实际返回行数推进"""
    pro = ts.pro_api()
    pages, offset = [], 0
    while True:
        page = guard(api, dict(trade_date=trade_date), lambda trade_date:
                     getattr(pro, api)(trade_date=trade_date, offset=offset))
        if page.empty:
            break
        pages.append(page)
        offset += len(page)
    return _concat_pages(pages, page)


def _ratios_of_day(api: str, trade_date: str) -> pd.DataFrame:
    """全市场单日的除权比率：当天和上一交易日的因子各拉一次相除(停牌的也有因子行)；上一交易日没有的(当天新上市，
    或没想到的缺行)逐只拉到上一交易日的历史补前一天，拉不到的是新上市，没有比率。"""
    prev = prev_market_trade_day(trade_date).strftime('%Y%m%d')
    today, before = _factors_by_day(api, trade_date), _factors_by_day(api, prev)
    pro = ts.pro_api()
    missing = sorted(set(today['ts_code']) - set(before['ts_code'])) if not today.empty else []
    extra = [guard(api, dict(ts_code=code, start='19900101', end=prev), lambda ts_code, start, end:
                   getattr(pro, api)(ts_code=ts_code, start_date=start, end_date=end)).sort_values('trade_date').tail(1)
             for code in missing]
    parts = [f for f in (before, today, *extra) if not f.empty]   # 空表不进 concat(pandas 对空表的处理将变，FutureWarning)
    return _adj_ratios(pd.concat(parts, ignore_index=True) if parts else today, since=trade_date)


def _prev_day_or_start(start: str) -> str:
    """start 的上一交易日；本地交易日历里找不到(早于日历)就从 start 起，start 当天没有比率，同刚上市的"""
    try:
        return prev_market_trade_day(start).strftime('%Y%m%d')
    except KeyError:
        return start


def stock_conv_factor(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """A 股转换因子：自算，只读本地表，见 utilfuncs.conv_factor"""
    from qteasy.utilfuncs import conv_factor
    return conv_factor(ts_code, 'cn', start, end)


def adj_factors(ts_code=None,
                trade_date=None,
                start=None,
                end=None):
    """股票除权比率(adj_ratios 表)：tushare adj_factor 给的是累计复权因子，每天一行，换成只在除权日有行的
    当天 ÷ 前一天(_adj_ratios)。全市场单日见 _ratios_of_day；逐只从 start 的上一交易日拉到 end，只留 [start, end] 的。
    """
    if trade_date and not ts_code:
        res = _ratios_of_day('adj_factor', trade_date)
    else:
        pro = ts.pro_api()
        frm = _prev_day_or_start(start) if start else None
        raw = guard('adj_factor', dict(ts_code=ts_code, trade_date=trade_date, start=frm, end=end),
                    lambda ts_code, trade_date, start, end:
                    pro.adj_factor(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
        res = _adj_ratios(raw, since=start)
    logger_core.info(f'Downloaded {len(res)} rows from tushare: adj_factors with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


def fund_adj(ts_code=None,
             trade_date=None,
             start=None,
             end=None):
    """基金除权比率(adj_ratios 表)：tushare fund_adj 同 adj_factor，是累计复权因子，换法同 adj_factors。"""
    if trade_date and not ts_code:
        res = _ratios_of_day('fund_adj', trade_date)
    else:
        pro = ts.pro_api()
        frm = _prev_day_or_start(start) if start else None
        raw = guard('fund_adj', dict(ts_code=ts_code, trade_date=trade_date, start=frm, end=end),
                    lambda ts_code, trade_date, start, end:
                    pro.fund_adj(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
        res = _adj_ratios(raw, since=start)
    logger_core.info(f'Downloaded {len(res)} rows from tushare: fund_adj with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


def fund_share(ts_code=None,
               trade_date=None,
               start=None,
               end=None):
    """

    ts_code: 基金代码，支持多只基金同时提取，用逗号分隔
    trade_date:  交易变动日期，格式YYYYMMDD
    start:
    end:

    Returns
    -------
    """
    pro = ts.pro_api()
    res = guard('fund_share', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.fund_share(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: fund_share with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


def fund_manager(ts_code=None,
                 ann_date=None,
                 offset=None):
    """

    ts_code: 基金代码，支持多只基金同时提取，用逗号分隔
    ann_date:  公告日期，格式YYYYMMDD
    offset:

    Returns
    -------
    """
    pro = ts.pro_api()
    res = guard('fund_manager', dict(ts_code=ts_code, ann_date=ann_date),
                lambda ts_code, ann_date:
                pro.fund_manager(ts_code=ts_code, ann_date=ann_date, offset=offset))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: fund_manager with ts_code={ts_code}, '
                     f'ann_date={ann_date}, offset={offset}')
    return res


_FUND_PORTFOLIO_PAGE_SIZE = 8000


def fund_portfolio(ts_code=None,
                   ann_date=None,
                   period=None,
                   start=None,
                   end=None):
    """获取公募基金持仓数据，并按Tushare实测上限分页。

    传入 ``ts_code`` 时先拉取该基金的全部持仓，再按 ``ann_date`` 在本地截取
    ``start`` / ``end``；传入 ``ann_date`` 时拉取该公告日的全市场数据。
    """
    if not any((ts_code, ann_date, period)):
        raise ValueError('ts_code, ann_date, and period can not all be None')

    pro = ts.pro_api()
    pages = []
    offset = 0
    while True:
        page = guard('fund_portfolio', dict(ts_code=ts_code, ann_date=ann_date, period=period),
                     lambda ts_code, ann_date, period:
                     pro.fund_portfolio(ts_code=ts_code, ann_date=ann_date, period=period,
                                        limit=_FUND_PORTFOLIO_PAGE_SIZE, offset=offset))
        if page.empty:
            if not pages:
                pages.append(page)
            break
        pages.append(page)
        row_count = len(page)
        offset += row_count
        if row_count < _FUND_PORTFOLIO_PAGE_SIZE:
            break

    non_empty = [page for page in pages if not page.empty]
    if len(non_empty) > 1:
        res = pd.concat(non_empty, ignore_index=True)
    elif non_empty:
        res = non_empty[0].reset_index(drop=True)
    else:
        res = pages[0]

    if ts_code and not res.empty and (start is not None or end is not None):
        announcement_dates = pd.to_datetime(res['ann_date'], errors='coerce')
        keep = announcement_dates.notna()
        if start is not None:
            keep &= announcement_dates >= pd.to_datetime(start)
        if end is not None:
            keep &= announcement_dates <= pd.to_datetime(end)
        res = res.loc[keep].reset_index(drop=True)

    logger_core.info(
        f'Downloaded {len(res)} rows from tushare: fund_portfolio with ts_code={ts_code}, '
        f'ann_date={ann_date}, period={period}, start={start}, end={end}, pages={len(pages)}'
    )
    return res


# Finance Data
# ================

def _statement(api, name, ts_code, rpt_date, start, end, period, max_rows=None, **kwargs) -> pd.DataFrame:
    """三大财报 / 业绩预告 / 快报的请求。

    不传 ts_code、传 start/end 是全市场模式：逐天按 f_ann_date(实际发布日)请求。公司修订财报时公告日(ann_date)
    不变、只有实际发布日是新的，按公告日区间拉会漏掉修订。f_ann_date 只能查单天(时点请求，guard 不切)，C 行：
    offset 翻页实测不稳定(排序变动、翻页重叠漏行)，文档无限额，只能依实测的静默截断上限 max_rows，单天达到即报错。
    其他情况是一次区间请求，交给 guard 切(Y 行)。
    """
    if not ts_code and rpt_date is None and period is None and start and end:
        pages = []
        for day in pd.date_range(pd.to_datetime(start), pd.to_datetime(end)).strftime('%Y%m%d'):
            page = guard(name, dict(ann_date=day), lambda ann_date: api(f_ann_date=ann_date, **kwargs))
            if max_rows and len(page) >= max_rows:
                raise RuntimeError(f'{name} f_ann_date={day} returned {len(page)} rows = api max, truncated')
            pages.append(page)
        non_empty = [page.dropna(axis=1, how='all') for page in pages if not page.empty]   # 全空列不参与 concat
        return pd.concat(non_empty, ignore_index=True) if non_empty else pages[-1]
    return guard(name, dict(ts_code=ts_code, ann_date=rpt_date, start=start, end=end, period=period),
                 lambda ts_code, ann_date, start, end, period:
                 api(ts_code=ts_code, ann_date=ann_date, start_date=start, end_date=end, period=period, **kwargs))


def _period_label(res: pd.DataFrame, name: str) -> pd.DataFrame:
    """三大财报加财年、期别、累计标记、币种和来源(fiscal_year / period / cumulative / currency / source，A 股全是 CNY)：A 股全部 12 月结年，期别按报告期月份记
    来自哪份报告，03 → Q1、06 → H1、09 → Q3、12 → Y；数值是年初累计，cumulative 全为 1；资产负债表是期末时点，同样记。
    报告期不在季末的(北交所招股书里的 07-31 这类)不是任何一期，丢弃并警告。"""
    if res.empty or 'end_date' not in res.columns:
        return res
    end = pd.to_datetime(res['end_date'], format='%Y%m%d', errors='coerce')
    period = end.dt.month.map({3: 'Q1', 6: 'H1', 9: 'Q3', 12: 'Y'})
    dirty = period.isna()
    if dirty.any():
        warnings.warn(f'tushare {name}: dropped {int(dirty.sum())} rows whose end_date is not a quarter end '
                      f'({sorted(set(res.loc[dirty, "end_date"].astype(str)))[:5]})')
    return res[~dirty].assign(fiscal_year=end[~dirty].dt.year.astype(str), period=period[~dirty], cumulative=1,
                              currency='CNY', source='tushare')


def income(ts_code: str = None,
           rpt_date: str = None,
           start: str = None,
           end: str = None,
           period: str = None,
           report_type: str = None,
           comp_type: str = None,
           fields: [str, list] = None,
           _vip: bool = False) -> pd.DataFrame:
    """ 获取上市公司财务利润表数据(普通接口，2000 积分，只能按单只股票取)

    :rtype: pd.DataFrame
    ts_code: 股票代码，注意一次只能读取一只股票的数据
    rpt_date: optional 公告日期
    start: optional 公告开始日期
    end: optional 公告结束日期
    period: optional 报告期(每个季度最后一天的日期，比如20171231表示年报)
    report_type: optional 报告类型： 参考下表说明
    comp_type: optional 公司类型：1一般工商业 2银行 3保险 4证券
    fields: str, 输出数据，结果DataFrame的数据列名，用逗号分隔

    Returns
    -------
    pd.DataFrame:
        column              type   dft  description
        ts_code	            str	    Y   TS代码
        ann_date	        str	    Y	公告日期
        f_ann_date	        str	    Y	实际公告日期
        end_date	        str	    Y	报告期
        report_type	        str	    Y	报告类型 1合并报表                  上市公司最新报表（默认）
                                                2单季合并                  单一季度的合并报表
                                                3调整单季合并表            调整后的单季合并报表（如果有）
                                                4调整合并报表             本年度公布上年同期的财务报表数据，报告期为上年度
                                                5调整前合并报表            数据发生变更，将原数据进行保留，即调整前的原数据
                                                6母公司报表              该公司母公司的财务报表数据
                                                7母公司单季表             母公司的单季度表
                                                8 母公司调整单季表         母公司调整后的单季表
                                                9母公司调整表             该公司母公司的本年度公布上年同期的财务报表数据
                                                10母公司调整前报表          母公司调整之前的原始财务报表数据
                                                11调整前合并报表           调整之前合并报表原数据
                                                12母公司调整前报表          母公司报表发生变更前保留的原数据
        comp_type	        str	    Y	公司类型(1一般工商业2银行3保险4证券)
        basic_eps	        float	Y	基本每股收益
        diluted_eps	        float	Y	稀释每股收益
        total_revenue	    float	Y	营业总收入
        revenue	            float	Y	营业收入
        int_income	        float	Y	利息收入
        prem_earned	        float	Y	已赚保费
        comm_income	        float	Y	手续费及佣金收入
        n_commis_income	    float	Y	手续费及佣金净收入
        n_oth_income	    float	Y	其他经营净收益
        n_oth_b_income	    float	Y	加:其他业务净收益
        prem_income	        float	Y	保险业务收入
        out_prem	        float	Y	减:分出保费
        une_prem_reser	    float	Y	提取未到期责任准备金
        reins_income	    float	Y	其中:分保费收入
        n_sec_tb_income	    float	Y	代理买卖证券业务净收入
        n_sec_uw_income	    float	Y	证券承销业务净收入
        n_asset_mg_income	float	Y	受托客户资产管理业务净收入
        oth_b_income	    float	Y	其他业务收入
        fv_value_chg_gain	float	Y	加:公允价值变动净收益
        invest_income	    float	Y	加:投资净收益
        ass_invest_income	float	Y	其中:对联营企业和合营企业的投资收益
        forex_gain	        float	Y	加:汇兑净收益
        total_cogs	        float	Y	营业总成本
        oper_cost	        float	Y	减:营业成本
        int_exp	            float	Y	减:利息支出
        comm_exp	        float	Y	减:手续费及佣金支出
        biz_tax_surchg	    float	Y	减:营业税金及附加
        sell_exp	        float	Y	减:销售费用
        admin_exp	        float	Y	减:管理费用
        fin_exp	            float	Y	减:财务费用
        assets_impair_loss	float	Y	减:资产减值损失
        prem_refund	        float	Y	退保金
        compens_payout	    float	Y	赔付总支出
        reser_insur_liab	float	Y	提取保险责任准备金
        div_payt	        float	Y	保户红利支出
        reins_exp	        float	Y	分保费用
        oper_exp	        float	Y	营业支出
        compens_payout_refu	float	Y	减:摊回赔付支出
        insur_reser_refu	float	Y	减:摊回保险责任准备金
        reins_cost_refund	float	Y	减:摊回分保费用
        other_bus_cost	    float	Y	其他业务成本
        operate_profit	    float	Y	营业利润
        non_oper_income	    float	Y	加:营业外收入
        non_oper_exp	    float	Y	减:营业外支出
        nca_disploss	    float	Y	其中:减:非流动资产处置净损失
        total_profit	    float	Y	利润总额
        income_tax	        float	Y	所得税费用
        n_income	        float	Y	净利润(含少数股东损益)
        n_income_attr_p	    float	Y	净利润(不含少数股东损益)
        minority_gain	    float	Y	少数股东损益
        oth_compr_income	float	Y	其他综合收益
        t_compr_income	    float	Y	综合收益总额
        compr_inc_attr_p	float	Y	归属于母公司(或股东)的综合收益总额
        compr_inc_attr_m_s	float	Y	归属于少数股东的综合收益总额
        ebit	            float	Y	息税前利润
        ebitda	            float	Y	息税折旧摊销前利润
        insurance_exp	    float	Y	保险业务支出
        undist_profit	    float	Y	年初未分配利润
        distable_profit	    float	Y	可分配利润
        update_flag	        str	    N	更新标识，0未修改1更正过
    :example
        income(ts_code='600000.SH', start_date='20180101',
               end='20180730',
               fields='ts_code,ann_date,f_ann_date,report_type,comp_type,basic_eps,diluted_eps')
    """
    if fields is None:
        fields = 'ts_code, ann_date, f_ann_date, end_date, report_type, comp_type, end_type, basic_eps, diluted_eps, ' \
                 'total_revenue, revenue, int_income, prem_earned, comm_income, n_commis_income, n_oth_income, ' \
                 'n_oth_b_income, prem_income, out_prem, une_prem_reser, reins_income, n_sec_tb_income, ' \
                 'n_sec_uw_income, n_asset_mg_income, oth_b_income, fv_value_chg_gain, invest_income, ' \
                 'ass_invest_income, forex_gain, total_cogs, oper_cost, int_exp, comm_exp, biz_tax_surchg, sell_exp, ' \
                 'admin_exp, fin_exp, assets_impair_loss, prem_refund, compens_payout, reser_insur_liab, div_payt, ' \
                 'reins_exp, oper_exp, compens_payout_refu, insur_reser_refu, reins_cost_refund, other_bus_cost, ' \
                 'operate_profit, non_oper_income, non_oper_exp, nca_disploss, total_profit, income_tax, n_income, ' \
                 'n_income_attr_p, minority_gain, oth_compr_income, t_compr_income, compr_inc_attr_p, ' \
                 'compr_inc_attr_m_s, ebit, ebitda, insurance_exp, undist_profit, distable_profit, rd_exp, ' \
                 'fin_exp_int_exp, fin_exp_int_inc, transfer_surplus_rese, transfer_housing_imprest, transfer_oth,' \
                 'adj_lossgain, withdra_legal_surplus, withdra_legal_pubfund, withdra_biz_devfund, withdra_rese_fund,' \
                 'withdra_oth_ersu, workers_welfare, distr_profit_shrhder, prfshare_payable_dvd, ' \
                 'comshare_payable_dvd, capit_comstock_div, net_after_nr_lp_correct, credit_impa_loss, ' \
                 'net_expo_hedging_benefits, oth_impair_loss_assets, total_opcost, amodcost_fin_assets, oth_income, ' \
                 'asset_disp_income, continued_net_profit, end_net_profit, update_flag'
    if isinstance(ts_code, list):
        ts_code = list_to_str_format(ts_code)
    if isinstance(fields, list):
        fields = list_to_str_format(fields)
    if start is not None:
        start = regulate_date_format(start, force_format="%Y%m%d")
    if end is not None:
        end = regulate_date_format(end, force_format="%Y%m%d")
    pro = ts.pro_api()
    api, name, max_rows = (pro.income_vip, 'income_vip', 9000) if _vip else (pro.income, 'income', None)
    res = _statement(api, name, ts_code, rpt_date, start, end, period, max_rows,
                     report_type=report_type, comp_type=comp_type, fields=fields)
    logger_core.info(f'Downloaded {len(res)} rows from tushare: {name} with ts_code={ts_code}, '
                     f'ann_date={rpt_date}, start_date={start}, end_date={end}, period={period}, '
                     f'report_type={report_type}, comp_type={comp_type}')
    return _period_label(res, name)


def income_vip(**kwargs) -> pd.DataFrame:
    """income 的 vip 接口(5000 积分)，参数一致，可不传 ts_code 拉全市场。单天实测上限 9000 行(最重的发布日约 2900 行)。"""
    return income(_vip=True, **kwargs)


def balance(ts_code: str = None,
            rpt_date: str = None,
            start: str = None,
            end: str = None,
            period: str = None,
            report_type: str = None,
            comp_type: str = None,
            fields: [str, list] = None,
            _vip: bool = False) -> pd.DataFrame:
    """ 获取上市公司财务数据资产负债表(普通接口 balancesheet，2000 积分，只能按单只股票取)

    Parameters
    ----------
    ts_code: 股票代码
    rpt_date: optional 公告日期
    start: optional 公告开始日期
    end: optional 公告结束日期
    period: optional 报告期(每个季度最后一天的日期，比如20171231表示年报)
    report_type: optional 报告类型： 参考下表说明
    comp_type: optional 公司类型：1一般工商业 2银行 3保险 4证券
    fields: str, 输出数据，结果DataFrame的数据列名，用逗号分隔

    Returns
    -------
    pd.DataFrame
        column              type    default description
        s_code			    str	        Y	TS股票代码
        ann_date		    str	        Y	公告日期
        f_ann_date		    str	        Y	实际公告日期
        end_date		    str	        Y	报告期
        report_type		    str	        Y	报表类型
        comp_type		    str	        Y	公司类型
        total_share		    float	    Y	期末总股本
        cap_rese		    float	    Y	资本公积金
        undistr_porfit		float	    Y	未分配利润
        surplus_rese		float	    Y	盈余公积金
        special_rese		float	    Y	专项储备
        money_cap		    float	    Y	货币资金
        trad_asset		    float	    Y	交易性金融资产
        notes_receiv		float	    Y	应收票据
        accounts_receiv		float	    Y	应收账款
        oth_receiv		    float	    Y  	其他应收款
        prepayment		    float	    Y	预付款项
        div_receiv		    float	    Y	应收股利
        int_receiv		    float   	Y	应收利息
        inventories		    float	    Y	存货
        amor_exp		    float	    Y	待摊费用
        nca_within_1y		float	    Y	一年内到期的非流动资产
        sett_rsrv		    float	    Y	结算备付金
        loanto_oth_bank_fi	float	    Y	拆出资金
        premium_receiv		float	    Y	应收保费
        reinsur_receiv		float	    Y	应收分保账款
        reinsur_res_receiv	float	    Y	应收分保合同准备金
        pur_resale_fa		float	    Y	买入返售金融资产
        oth_cur_assets		float	    Y	其他流动资产
        total_cur_assets	float	    Y	流动资产合计
        fa_avail_for_sale	float	    Y	可供出售金融资产
        htm_invest		    float	    Y   持有至到期投资
        lt_eqt_invest		float	    Y	长期股权投资
        invest_real_estate	float	    Y	投资性房地产
        time_deposits		float	    Y	定期存款
        oth_assets		    float	    Y	其他资产
        lt_rec			    float	    Y	长期应收款
        fix_assets		    float	    Y	固定资产
        cip			        float	    Y	在建工程
        const_materials		float	    Y	工程物资
        fixed_assets_disp	float	    Y	固定资产清理
        produc_bio_assets	float	    Y	生产性生物资产
        oil_and_gas_assets	float	    Y	油气资产
        intan_assets		float	    Y	无形资产
        r_and_d			    float	    Y	研发支出
        goodwill		    float	    Y	商誉
        lt_amor_exp		    float	    Y	长期待摊费用
        defer_tax_assets	float	    Y	递延所得税资产
        decr_in_disbur		float	    Y	发放贷款及垫款
        oth_nca			    float	    Y	其他非流动资产
        total_nca		    float	    Y	非流动资产合计
        cash_reser_cb		float	    Y	现金及存放中央银行款项
        depos_in_oth_bfi	float	    Y	存放同业和其它金融机构款项
        prec_metals		    float	    Y	贵金属
        deriv_assets		float	    Y	衍生金融资产
        rr_reins_une_prem	float	    Y	应收分保未到期责任准备金
        rr_reins_outstd_cla	float	    Y	应收分保未决赔款准备金
        rr_reins_lins_liab	float	    Y	应收分保寿险责任准备金
        rr_reins_lthins_liab	float	Y	应收分保长期健康险责任准备金
        refund_depos		float	    Y	存出保证金
        ph_pledge_loans		float	    Y	保户质押贷款
        refund_cap_depos	float	    Y	存出资本保证金
        indep_acct_assets	float	    Y	独立账户资产
        client_depos		float	    Y	其中：客户资金存款
        client_prov		    float	    Y	其中：客户备付金
        transac_seat_fee	float	    Y	其中:交易席位费
        invest_as_receiv	float	    Y	应收款项类投资
        total_assets		float	    Y	资产总计
        lt_borr			    float	    Y	长期借款
        st_borr			    float	    Y	短期借款
        cb_borr			    float	    Y	向中央银行借款
        depos_ib_deposits	float	    Y	吸收存款及同业存放
        loan_oth_bank		float	    Y	拆入资金
        trading_fl		    float	    Y	交易性金融负债
        notes_payable		float	    Y	应付票据
        acct_payable		float	    Y	应付账款
        adv_receipts		float	    Y	预收款项
        sold_for_repur_fa	float	    Y	卖出回购金融资产款
        comm_payable		float	    Y	应付手续费及佣金
        payroll_payable		float	    Y	应付职工薪酬
        taxes_payable		float	    Y	应交税费
        int_payable		    float	    Y	应付利息
        div_payable		    float	    Y	应付股利
        oth_payable		    float	    Y	其他应付款
        acc_exp			    float	    Y	预提费用
        deferred_inc		float	    Y	递延收益
        st_bonds_payable	float	    Y	应付短期债券
        payable_to_reinsurer	float	Y	应付分保账款
        rsrv_insur_cont		float	    Y	保险合同准备金
        acting_trading_sec	float	    Y	代理买卖证券款
        acting_uw_sec		float	    Y	代理承销证券款
        non_cur_liab_due_1y	float	    Y	一年内到期的非流动负债
        oth_cur_liab		float	    Y	其他流动负债
        total_cur_liab		float	    Y	流动负债合计
        bond_payable		float	    Y	应付债券
        lt_payable		    float	    Y	长期应付款
        specific_payables	float	    Y	专项应付款
        estimated_liab		float	    Y	预计负债
        defer_tax_liab		float	    Y	递延所得税负债
        defer_inc_non_cur_liab	float	Y	递延收益-非流动负债
        oth_ncl			    float	    Y	其他非流动负债
        total_ncl		    float	    Y	非流动负债合计
        depos_oth_bfi		float	    Y	同业和其它金融机构存放款项
        deriv_liab		    float	    Y	衍生金融负债
        depos			    float	    Y	吸收存款
        agency_bus_liab		float	    Y	代理业务负债
        oth_liab		    float	    Y	其他负债
        prem_receiv_adva	float	    Y	预收保费
        depos_received		float	    Y	存入保证金
        ph_invest		    float	    Y	保户储金及投资款
        reser_une_prem		float	    Y	未到期责任准备金
        reser_outstd_claims	float	    Y	未决赔款准备金
        reser_lins_liab		float	    Y	寿险责任准备金
        reser_lthins_liab	float	    Y	长期健康险责任准备金
        indept_acc_liab		float	    Y	独立账户负债
        pledge_borr		    float	    Y	其中:质押借款
        indem_payable		float	    Y	应付赔付款
        policy_div_payable	float	    Y	应付保单红利
        total_liab		    float	    Y	负债合计
        treasury_share		float	    Y	减:库存股
        ordin_risk_reser	float	    Y	一般风险准备
        forex_differ		float	    Y	外币报表折算差额
        invest_loss_unconf	float	    Y	未确认的投资损失
        minority_int		float	    Y	少数股东权益
        total_hldr_eqy_exc_min_int	float	Y	股东权益合计(不含少数股东权益)
        total_hldr_eqy_inc_min_int	float	Y	股东权益合计(含少数股东权益)
        total_liab_hldr_eqy	float	    Y	负债及股东权益总计
        lt_payroll_payable	float	    Y	长期应付职工薪酬
        oth_comp_income		float	    Y	其他综合收益
        oth_eqt_tools		float	    Y	其他权益工具
        oth_eqt_tools_p_shr	float	    Y	其他权益工具(优先股)
        lending_funds		float	    Y	融出资金
        acc_receivable		float	    Y	应收款项
        st_fin_payable		float	    Y	应付短期融资款
        payables		    float	    Y	应付款项
        hfs_assets		    float	    Y	持有待售的资产
        hfs_sales		    float	    Y	持有待售的负债
        update_flag		    str	        N	更新标识
    report types:
        code type           description
        1	合并报表	        上市公司最新报表（默认）
        2	单季合并	        单一季度的合并报表
        3	调整单季合并表	    调整后的单季合并报表（如果有）
        4	调整合并报表	    本年度公布上年同期的财务报表数据，报告期为上年度
        5	调整前合并报表	    数据发生变更，将原数据进行保留，即调整前的原数据
        6	母公司报表	    该公司母公司的财务报表数据
        7	母公司单季表	    母公司的单季度表
        8	母公司调整单季表	母公司调整后的单季表
        9	母公司调整表	    该公司母公司的本年度公布上年同期的财务报表数据
        10	母公司调整前报表	母公司调整之前的原始财务报表数据
        11	调整前合并报表 	调整之前合并报表原数据
        12	母公司调整前报表	母公司报表发生变更前保留的原数据

    Examples
    --------
    >>> df = balance(ts_code='600000.SH',
                     start_date='20180101',
                     end_date='20180730',
                     fields='ts_code,ann_date,f_ann_date,end_date,report_type,comp_type,cap_rese')
    """
    if fields is None:
        fields = 'ts_code, ann_date, f_ann_date, end_date, report_type, comp_type, end_type, total_share, cap_rese, ' \
                 'undistr_porfit, surplus_rese, special_rese, money_cap, trad_asset, notes_receiv, accounts_receiv, ' \
                 'oth_receiv, prepayment, div_receiv, int_receiv, inventories, amor_exp, nca_within_1y, sett_rsrv, ' \
                 'loanto_oth_bank_fi, premium_receiv, reinsur_receiv, reinsur_res_receiv, pur_resale_fa, ' \
                 'oth_cur_assets, total_cur_assets, fa_avail_for_sale, htm_invest, lt_eqt_invest, ' \
                 'invest_real_estate, time_deposits, oth_assets, lt_rec, fix_assets, cip, const_materials, ' \
                 'fixed_assets_disp, produc_bio_assets, oil_and_gas_assets, intan_assets, r_and_d, goodwill, ' \
                 'lt_amor_exp, defer_tax_assets, decr_in_disbur, oth_nca, total_nca, cash_reser_cb, ' \
                 'depos_in_oth_bfi, prec_metals, deriv_assets, rr_reins_une_prem, rr_reins_outstd_cla, ' \
                 'rr_reins_lins_liab, rr_reins_lthins_liab, refund_depos, ph_pledge_loans, refund_cap_depos, ' \
                 'indep_acct_assets, client_depos, client_prov, transac_seat_fee, invest_as_receiv, total_assets, ' \
                 'lt_borr, st_borr, cb_borr, depos_ib_deposits, loan_oth_bank, trading_fl, notes_payable, ' \
                 'acct_payable, adv_receipts, sold_for_repur_fa, comm_payable, payroll_payable, taxes_payable, ' \
                 'int_payable, div_payable, oth_payable, acc_exp, deferred_inc, st_bonds_payable, ' \
                 'payable_to_reinsurer, rsrv_insur_cont, acting_trading_sec, acting_uw_sec, non_cur_liab_due_1y, ' \
                 'oth_cur_liab, total_cur_liab, bond_payable, lt_payable, specific_payables, estimated_liab, ' \
                 'defer_tax_liab, defer_inc_non_cur_liab, oth_ncl, total_ncl, depos_oth_bfi, deriv_liab, depos, ' \
                 'agency_bus_liab, oth_liab, prem_receiv_adva, depos_received, ph_invest, reser_une_prem, ' \
                 'reser_outstd_claims, reser_lins_liab, reser_lthins_liab, indept_acc_liab, pledge_borr, ' \
                 'indem_payable, policy_div_payable, total_liab, treasury_share, ordin_risk_reser, forex_differ, ' \
                 'invest_loss_unconf, minority_int, total_hldr_eqy_exc_min_int, total_hldr_eqy_inc_min_int, ' \
                 'total_liab_hldr_eqy, lt_payroll_payable, oth_comp_income, oth_eqt_tools, oth_eqt_tools_p_shr, ' \
                 'lending_funds, acc_receivable, st_fin_payable, payables, hfs_assets, hfs_sales, cost_fin_assets, ' \
                 'fair_value_fin_assets, cip_total, oth_pay_total, long_pay_total, debt_invest, oth_debt_invest, ' \
                 'oth_eq_invest, oth_illiq_fin_assets, oth_eq_ppbond, receiv_financing, use_right_assets, ' \
                 'lease_liab, contract_assets, contract_liab, accounts_receiv_bill, accounts_pay, oth_rcv_total, ' \
                 'fix_assets_total, update_flag'
    if isinstance(ts_code, list):
        ts_code = list_to_str_format(ts_code)
    if isinstance(fields, list):
        fields = list_to_str_format(fields)
    if start is not None:
        start = regulate_date_format(start, force_format="%Y%m%d")
    if end is not None:
        end = regulate_date_format(end, force_format="%Y%m%d")
    pro = ts.pro_api()
    api, name, max_rows = ((pro.balancesheet_vip, 'balancesheet_vip', 7000) if _vip
                           else (pro.balancesheet, 'balancesheet', None))
    res = _statement(api, name, ts_code, rpt_date, start, end, period, max_rows,
                     report_type=report_type, comp_type=comp_type, fields=fields)
    logger_core.info(f'Downloaded {len(res)} rows from tushare: {name} with ts_code={ts_code}, '
                     f'ann_date={rpt_date}, start_date={start}, end_date={end}, period={period}, '
                     f'report_type={report_type}, comp_type={comp_type}')
    return _period_label(res, name)


def balance_vip(**kwargs) -> pd.DataFrame:
    """balance 的 vip 接口(balancesheet_vip，5000 积分)，参数一致，可不传 ts_code 拉全市场。单天实测上限 7000 行(最重的发布日约 3100 行)。"""
    return balance(_vip=True, **kwargs)


def cashflow(ts_code: str = None,
             rpt_date: str = None,
             start: str = None,
             end: str = None,
             period: str = None,
             report_type: str = None,
             comp_type: str = None,
             fields: [str, list] = None,
             _vip: bool = False) -> pd.DataFrame:
    """ 获取上市公司财务数据现金流量表(普通接口，2000 积分，只能按单只股票取)

    Parameters
    ----------
    ts_code:                     股票代码
    rpt_date: optional           公告日期
    start: optional         公告开始日期
    end: optional           公告结束日期
    period: optional             报告期(每个季度最后一天的日期，比如20171231表示年报)
    report_type: optional        报告类型： 参考下表说明
    comp_type: optional          公司类型：1一般工商业 2银行 3保险 4证券
    fields: str,                 输出数据，结果DataFrame的数据列名，用逗号分隔

    Returns
    -------
    pd.DataFrame
        column                      type    default description
        ts_code				        str	    Y	TS股票代码
        ann_date			        str	    Y	公告日期
        f_ann_date			        str	    Y	实际公告日期
        end_date			        str	    Y	报告期
        comp_type			        str	    Y	公司类型
        report_type			        str	    Y	报表类型
        net_profit			        float	Y	净利润
        finan_exp			        float	Y	财务费用
        c_fr_sale_sg			    float	Y	销售商品、提供劳务收到的现金
        recp_tax_rends			    float	Y	收到的税费返还
        n_depos_incr_fi			    float	Y	客户存款和同业存放款项净增加额
        n_incr_loans_cb			    float	Y	向中央银行借款净增加额
        n_inc_borr_oth_fi		    float	Y	向其他金融机构拆入资金净增加额
        prem_fr_orig_contr		    float	Y	收到原保险合同保费取得的现金
        n_incr_insured_dep		    float	Y	保户储金净增加额
        n_reinsur_prem			    float	Y	收到再保业务现金净额
        n_incr_disp_tfa			    float	Y	处置交易性金融资产净增加额
        ifc_cash_incr			    float	Y	收取利息和手续费净增加额
        n_incr_disp_faas		    float	Y	处置可供出售金融资产净增加额
        n_incr_loans_oth_bank		float	Y	拆入资金净增加额
        n_cap_incr_repur		    float	Y	回购业务资金净增加额
        c_fr_oth_operate_a		    float	Y	收到其他与经营活动有关的现金
        c_inf_fr_operate_a		    float	Y	经营活动现金流入小计
        c_paid_goods_s			    float	Y	购买商品、接受劳务支付的现金
        c_paid_to_for_empl		    float	Y	支付给职工以及为职工支付的现金
        c_paid_for_taxes		    float	Y	支付的各项税费
        n_incr_clt_loan_adv		    float	Y	客户贷款及垫款净增加额
        n_incr_dep_cbob			    float	Y	存放央行和同业款项净增加额
        c_pay_claims_orig_inco		float	Y	支付原保险合同赔付款项的现金
        pay_handling_chrg		    float	Y	支付手续费的现金
        pay_comm_insur_plcy		    float	Y	支付保单红利的现金
        oth_cash_pay_oper_act		float	Y	支付其他与经营活动有关的现金
        st_cash_out_act			    float	Y	经营活动现金流出小计
        n_cashflow_act			    float	Y	经营活动产生的现金流量净额
        oth_recp_ral_inv_act		float	Y	收到其他与投资活动有关的现金
        c_disp_withdrwl_invest		float	Y	收回投资收到的现金
        c_recp_return_invest		float	Y	取得投资收益收到的现金
        n_recp_disp_fiolta		    float	Y	处置固定资产、无形资产和其他长期资产收回的现金净额
        n_recp_disp_sobu		    float	Y	处置子公司及其他营业单位收到的现金净额
        stot_inflows_inv_act		float	Y	投资活动现金流入小计
        c_pay_acq_const_fiolta		float	Y	购建固定资产、无形资产和其他长期资产支付的现金
        c_paid_invest			    float	Y	投资支付的现金
        n_disp_subs_oth_biz		    float	Y	取得子公司及其他营业单位支付的现金净额
        oth_pay_ral_inv_act		    float	Y	支付其他与投资活动有关的现金
        n_incr_pledge_loan		    float	Y	质押贷款净增加额
        stot_out_inv_act		    float	Y	投资活动现金流出小计
        n_cashflow_inv_act		    float	Y	投资活动产生的现金流量净额
        c_recp_borrow			    float	Y	取得借款收到的现金
        proc_issue_bonds		    float	Y	发行债券收到的现金
        oth_cash_recp_ral_fnc_act	float	Y	收到其他与筹资活动有关的现金
        stot_cash_in_fnc_act		float	Y	筹资活动现金流入小计
        free_cashflow			    float	Y	企业自由现金流量
        c_prepay_amt_borr		    float	Y	偿还债务支付的现金
        c_pay_dist_dpcp_int_exp		float	Y	分配股利、利润或偿付利息支付的现金
        incl_dvd_profit_paid_sc_ms	float	Y	其中:子公司支付给少数股东的股利、利润
        oth_cashpay_ral_fnc_act		float	Y	支付其他与筹资活动有关的现金
        stot_cashout_fnc_act		float	Y	筹资活动现金流出小计
        n_cash_flows_fnc_act		float	Y	筹资活动产生的现金流量净额
        eff_fx_flu_cash			    float	Y	汇率变动对现金的影响
        n_incr_cash_cash_equ		float	Y	现金及现金等价物净增加额
        c_cash_equ_beg_period		float	Y	期初现金及现金等价物余额
        c_cash_equ_end_period		float	Y	期末现金及现金等价物余额
        c_recp_cap_contrib		    float	Y	吸收投资收到的现金
        incl_cash_rec_saims		    float	Y	其中:子公司吸收少数股东投资收到的现金
        uncon_invest_loss		    float	Y	未确认投资损失
        prov_depr_assets		    float	Y	加:资产减值准备
        depr_fa_coga_dpba		    float	Y	固定资产折旧、油气资产折耗、生产性生物资产折旧
        amort_intang_assets		    float	Y	无形资产摊销
        lt_amort_deferred_exp		float	Y	长期待摊费用摊销
        decr_deferred_exp		    float	Y	待摊费用减少
        incr_acc_exp			    float	Y	预提费用增加
        loss_disp_fiolta		    float	Y	处置固定、无形资产和其他长期资产的损失
        loss_scr_fa			        float	Y	固定资产报废损失
        loss_fv_chg			        float	Y	公允价值变动损失
        invest_loss			        float	Y	投资损失
        decr_def_inc_tax_assets		float	Y	递延所得税资产减少
        incr_def_inc_tax_liab		float	Y	递延所得税负债增加
        decr_inventories		    float	Y	存货的减少
        decr_oper_payable		    float	Y	经营性应收项目的减少
        incr_oper_payable		    float	Y	经营性应付项目的增加
        others				        float	Y	其他
        im_net_cashflow_oper_act	float	Y	经营活动产生的现金流量净额(间接法)
        conv_debt_into_cap		    float	Y	债务转为资本
        conv_copbonds_due_within_1y	float	Y	一年内到期的可转换公司债券
        fa_fnc_leases			    float	Y	融资租入固定资产
        end_bal_cash			    float	Y	现金的期末余额
        beg_bal_cash			    float	Y	减:现金的期初余额
        end_bal_cash_equ		    float	Y	加:现金等价物的期末余额
        beg_bal_cash_equ		    float	Y	减:现金等价物的期初余额
        im_n_incr_cash_equ		    float	Y	现金及现金等价物净增加额(间接法)
        update_flag			        str	    N	更新标识
    report types:
        1	合并报表	            上市公司最新报表（默认）
        2	单季合并	            单一季度的合并报表
        3	调整单季合并表     	调整后的单季合并报表（如果有）
        4	调整合并报表	        本年度公布上年同期的财务报表数据，报告期为上年度
        5	调整前合并报表	        数据发生变更，将原数据进行保留，即调整前的原数据
        6	母公司报表	        该公司母公司的财务报表数据
        7	母公司单季表	        母公司的单季度表
        8	母公司调整单季表	    母公司调整后的单季表
        9	母公司调整表	        该公司母公司的本年度公布上年同期的财务报表数据
        10	母公司调整前报表	    母公司调整之前的原始财务报表数据
        11	调整前合并报表	        调整之前合并报表原数据
        12	母公司调整前报表	    母公司报表发生变更前保留的原数据

    Examples
    --------
    >>> cashflow(ts_code='600000.SH',
                 start_date='20180101',
                 end_date='20180730',
                 fields = 'fa_fnc_leases, end_bal_cash, beg_bal_cash')
    """
    if fields is None:
        fields = 'ts_code, ann_date, f_ann_date, end_date, comp_type, report_type, end_type, net_profit, finan_exp, ' \
                 'c_fr_sale_sg, recp_tax_rends, n_depos_incr_fi, n_incr_loans_cb, n_inc_borr_oth_fi,' \
                 'prem_fr_orig_contr, n_incr_insured_dep, n_reinsur_prem, n_incr_disp_tfa, ifc_cash_incr,' \
                 ' n_incr_disp_faas, n_incr_loans_oth_bank, n_cap_incr_repur, c_fr_oth_operate_a, c_inf_fr_operate_a,' \
                 ' c_paid_goods_s, c_paid_to_for_empl, c_paid_for_taxes, n_incr_clt_loan_adv, n_incr_dep_cbob,' \
                 ' c_pay_claims_orig_inco, pay_handling_chrg, pay_comm_insur_plcy, oth_cash_pay_oper_act,' \
                 ' st_cash_out_act, n_cashflow_act, oth_recp_ral_inv_act, c_disp_withdrwl_invest,' \
                 ' c_recp_return_invest, n_recp_disp_fiolta, n_recp_disp_sobu, stot_inflows_inv_act,' \
                 ' c_pay_acq_const_fiolta, c_paid_invest, n_disp_subs_oth_biz, oth_pay_ral_inv_act,' \
                 ' n_incr_pledge_loan, stot_out_inv_act, n_cashflow_inv_act, c_recp_borrow, proc_issue_bonds,' \
                 ' oth_cash_recp_ral_fnc_act, stot_cash_in_fnc_act, free_cashflow, c_prepay_amt_borr,' \
                 ' c_pay_dist_dpcp_int_exp, incl_dvd_profit_paid_sc_ms, oth_cashpay_ral_fnc_act,' \
                 ' stot_cashout_fnc_act, n_cash_flows_fnc_act, eff_fx_flu_cash, n_incr_cash_cash_equ,' \
                 ' c_cash_equ_beg_period, c_cash_equ_end_period, c_recp_cap_contrib, incl_cash_rec_saims,' \
                 ' uncon_invest_loss, prov_depr_assets, depr_fa_coga_dpba, amort_intang_assets,' \
                 ' lt_amort_deferred_exp, decr_deferred_exp, incr_acc_exp, loss_disp_fiolta, loss_scr_fa,' \
                 ' loss_fv_chg, invest_loss, decr_def_inc_tax_assets, incr_def_inc_tax_liab, decr_inventories,' \
                 ' decr_oper_payable, incr_oper_payable, others, im_net_cashflow_oper_act, conv_debt_into_cap,' \
                 ' conv_copbonds_due_within_1y, fa_fnc_leases, im_n_incr_cash_equ, net_dism_capital_add,' \
                 ' net_cash_rece_sec, credit_impa_loss, use_right_asset_dep, oth_loss_asset, end_bal_cash,' \
                 ' beg_bal_cash, end_bal_cash_equ, beg_bal_cash_equ, update_flag'
    if isinstance(ts_code, list):
        ts_code = list_to_str_format(ts_code)
    if isinstance(fields, list):
        fields = list_to_str_format(fields)
    if start is not None:
        start = regulate_date_format(start, force_format="%Y%m%d")
    if end is not None:
        end = regulate_date_format(end, force_format="%Y%m%d")
    pro = ts.pro_api()
    api, name, max_rows = (pro.cashflow_vip, 'cashflow_vip', 6400) if _vip else (pro.cashflow, 'cashflow', None)
    res = _statement(api, name, ts_code, rpt_date, start, end, period, max_rows,
                     report_type=report_type, comp_type=comp_type, fields=fields)
    logger_core.info(f'Downloaded {len(res)} rows from tushare: {name} with ts_code={ts_code}, '
                     f'ann_date={rpt_date}, start_date={start}, end_date={end}, period={period}, '
                     f'report_type={report_type}, comp_type={comp_type}')
    return _period_label(res, name)


def cashflow_vip(**kwargs) -> pd.DataFrame:
    """cashflow 的 vip 接口(5000 积分)，参数一致，可不传 ts_code 拉全市场。单天实测上限 6400 行(最重的发布日约 4100 行)。"""
    return cashflow(_vip=True, **kwargs)


def fina_mainbz(ts_code: str = None, start: str = None, end: str = None, _vip: bool = False) -> pd.DataFrame:
    """A 股主营构成(fina_mainbz 逐股 / fina_mainbz_vip 全市场)：接口每行原样存，含合计、抵销等行。
    不传 type 一次返回全部拆分方式(bz_code：P 按产品 / D 按地区 / I 按行业 / S 按销售模式)；update_flag 要在 fields 里点名才返回。
    期别、财年、累计、来源同 income(见 _period_label)，币种取接口的 curr_type，没有币种的记录金额无法解释，丢弃并警告。
    start_date/end_date 按报告期过滤、两端包含；公告晚于报告期：区间两端转成所在季度，请求 start 往前 2 个到 end 往前 1 个季末的报告期
    (法定最晚的年报 4 个月，往前 2 个留出源的延迟；当季没结束，不会有数据)。
    按 offset 翻到空页取全，页大小由接口默认，偏移按实际返回行数推进。逐股一次请求整段；全市场 offset 上限 10 万(实测)，
    一个年报期全部拆分方式约 9.6 万行(2025 年报)，按报告期(区间内每个季末) × 拆分方式请求，单个约 4.4 万行，到上限报错。
    """
    if not ts_code and not (start and end):
        return pd.DataFrame()
    fields = 'ts_code,end_date,bz_item,bz_code,bz_sales,bz_profit,bz_cost,curr_type,update_flag'
    max_offset = 100000
    pro = ts.pro_api()
    api, name = (pro.fina_mainbz_vip, 'fina_mainbz_vip') if _vip else (pro.fina_mainbz, 'fina_mainbz')
    quarter = pd.offsets.QuarterEnd
    if start:
        start = (pd.Timestamp(regulate_date_format(start, force_format='date')) + quarter(0) - quarter(2)).strftime('%Y%m%d')
    if end:
        end = (pd.Timestamp(regulate_date_format(end, force_format='date')) + quarter(0) - quarter(1)).strftime('%Y%m%d')

    def paged(**kw) -> list:
        pages, offset = [], 0
        while True:
            page = guard(name, dict(ts_code=ts_code), lambda ts_code:
                         api(ts_code=ts_code, offset=offset, fields=fields, **kw))
            if page.empty:
                return pages
            pages.append(page)
            offset += len(page)
            if not ts_code and offset >= max_offset:
                raise RuntimeError(f'{name} {kw} reached offset {offset} = api max, truncated')

    if ts_code:
        pages = paged(start_date=start, end_date=end)
    else:
        pages = [p for period in pd.date_range(start, end, freq='QE').strftime('%Y%m%d') for bz_code in 'PDIS'
                 for p in paged(period=period, type=bz_code)]
    res = _concat_pages(pages, pd.DataFrame(columns=fields.split(',')))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: {name} with ts_code={ts_code}, '
                     f'start_date={start}, end_date={end}, pages={len(pages)}')
    no_cur = res['curr_type'].isna()
    if no_cur.any():
        warnings.warn(f'tushare {name}: dropped {int(no_cur.sum())} rows without curr_type '
                      f'({sorted(set(res.loc[no_cur, "ts_code"]))[:5]})')
        res = res[~no_cur]
    res = _period_label(res, name)
    return res.assign(currency=res['curr_type']).drop(columns='curr_type') if not res.empty else res


def fina_mainbz_vip(**kwargs) -> pd.DataFrame:
    """fina_mainbz 的 vip 接口(5000 积分)，参数一致，可不传 ts_code 按报告期区间拉全市场。"""
    return fina_mainbz(_vip=True, **kwargs)


def indicators(ts_code: str,
               rpt_date: str = None,
               start: str = None,
               end: str = None,
               period: str = None,
               fields: [str, list] = None) -> pd.DataFrame:
    """ 获取上市公司财务数据——财务指标

    Parameters
    ----------
    ts_code: str, TS股票代码,e.g. 600001.SH/000001.SZ
    rpt_date: str, 公告日期
    start: str, 报告期开始日期
    end: str, 报告期结束日期
    period: str, 报告期(每个季度最后一天的日期,比如20171231表示年报)
    fields: str, 输出数据字段，结果DataFrame的数据列名，用逗号分隔

    Returns
    -------
    pd.DataFrame
        column                      type    default description
        ts_code				        str	    Y	TS代码
        ann_date			        str	    Y	公告日期
        end_date			        str	    Y	报告期
        eps				            float	Y	基本每股收益
        dt_eps				        float	Y	稀释每股收益
        total_revenue_ps		    float	Y	每股营业总收入
        revenue_ps			        float	Y	每股营业收入
        capital_rese_ps			    float	Y	每股资本公积
        surplus_rese_ps			    float	Y	每股盈余公积
        undist_profit_ps		    float	Y	每股未分配利润
        extra_item			        float	Y	非经常性损益
        profit_dedt			        float	Y	扣除非经常性损益后的净利润
        gross_margin			    float	Y	毛利
        current_ratio			    float	Y	流动比率
        quick_ratio			        float	Y	速动比率
        cash_ratio			        float	Y	保守速动比率
        invturn_days			    float	N	存货周转天数
        arturn_days			        float	N	应收账款周转天数
        inv_turn			        float	N	存货周转率
        ar_turn				        float	Y	应收账款周转率
        ca_turn				        float	Y	流动资产周转率
        fa_turn				        float	Y	固定资产周转率
        assets_turn			        float	Y	总资产周转率
        op_income			        float	Y	经营活动净收益
        valuechange_income		    float	N	价值变动净收益
        interst_income			    float	N	利息费用
        daa				            float	N	折旧与摊销
        ebit				        float	Y	息税前利润
        ebitda				        float	Y	息税折旧摊销前利润
        fcff				        float	Y	企业自由现金流量
        fcfe				        float	Y	股权自由现金流量
        current_exint			    float	Y	无息流动负债
        noncurrent_exint		    float	Y	无息非流动负债
        interestdebt			    float	Y	带息债务
        netdebt				        float	Y	净债务
        tangible_asset			    float	Y	有形资产
        working_capital			    float	Y	营运资金
        networking_capital		    float	Y	营运流动资本
        invest_capital			    float	Y	全部投入资本
        retained_earnings		    float	Y	留存收益
        diluted2_eps			    float	Y	期末摊薄每股收益
        bps				            float	Y	每股净资产
        ocfps				        float	Y	每股经营活动产生的现金流量净额
        retainedps			        float	Y	每股留存收益
        cfps				        float	Y	每股现金流量净额
        ebit_ps				        float	Y	每股息税前利润
        fcff_ps				        float	Y	每股企业自由现金流量
        fcfe_ps				        float	Y	每股股东自由现金流量
        netprofit_margin		    float	Y	销售净利率
        grossprofit_margin		    float	Y	销售毛利率
        cogs_of_sales			    float	Y	销售成本率
        expense_of_sales		    float	Y	销售期间费用率
        profit_to_gr			    float	Y	净利润/营业总收入
        saleexp_to_gr			    float	Y	销售费用/营业总收入
        adminexp_of_gr			    float	Y	管理费用/营业总收入
        finaexp_of_gr			    float	Y	财务费用/营业总收入
        impai_ttm			        float	Y	资产减值损失/营业总收入
        gc_of_gr			        float	Y	营业总成本/营业总收入
        op_of_gr			        float	Y	营业利润/营业总收入
        ebit_of_gr			        float	Y	息税前利润/营业总收入
        roe				            float	Y	净资产收益率
        roe_waa				        float	Y	加权平均净资产收益率
        roe_dt				        float	Y	净资产收益率(扣除非经常损益)
        roa				            float	Y	总资产报酬率
        npta				        float	Y	总资产净利润
        roic				        float	Y	投入资本回报率
        roe_yearly			        float	Y	年化净资产收益率
        roa2_yearly			        float	Y	年化总资产报酬率
        roe_avg				        float	N	平均净资产收益率(增发条件)
        opincome_of_ebt			    float	N	经营活动净收益/利润总额
        investincome_of_ebt		    float	N	价值变动净收益/利润总额
        n_op_profit_of_ebt		    float	N	营业外收支净额/利润总额
        tax_to_ebt			        float	N	所得税/利润总额
        dtprofit_to_profit		    float	N	扣除非经常损益后的净利润/净利润
        salescash_to_or			    float	N	销售商品提供劳务收到的现金/营业收入
        ocf_to_or			        float	N	经营活动产生的现金流量净额/营业收入
        ocf_to_opincome			    float	N	经营活动产生的现金流量净额/经营活动净收益
        capitalized_to_da		    float	N	资本支出/折旧和摊销
        debt_to_assets			    float	Y	资产负债率
        assets_to_eqt			    float	Y	权益乘数
        dp_assets_to_eqt		    float	Y	权益乘数(杜邦分析)
        ca_to_assets			    float	Y	流动资产/总资产
        nca_to_assets			    float	Y	非流动资产/总资产
        tbassets_to_totalassets		float	Y	有形资产/总资产
        int_to_talcap			    float	Y	带息债务/全部投入资本
        eqt_to_talcapital		    float	Y	归属于母公司的股东权益/全部投入资本
        currentdebt_to_debt		    float	Y	流动负债/负债合计
        longdeb_to_debt			    float	Y	非流动负债/负债合计
        ocf_to_shortdebt		    float	Y	经营活动产生的现金流量净额/流动负债
        debt_to_eqt			        float	Y	产权比率
        eqt_to_debt			        float	Y	归属于母公司的股东权益/负债合计
        eqt_to_interestdebt		    float	Y	归属于母公司的股东权益/带息债务
        tangibleasset_to_debt		float	Y	有形资产/负债合计
        tangasset_to_intdebt		float	Y	有形资产/带息债务
        tangibleasset_to_netdebt	float	Y	有形资产/净债务
        ocf_to_debt			        float	Y	经营活动产生的现金流量净额/负债合计
        ocf_to_interestdebt		    float	N	经营活动产生的现金流量净额/带息债务
        ocf_to_netdebt			    float	N	经营活动产生的现金流量净额/净债务
        ebit_to_interest		    float	N	已获利息倍数(EBIT/利息费用)
        longdebt_to_workingcapital	float	N	长期债务与营运资金比率
        ebitda_to_debt			    float	N	息税折旧摊销前利润/负债合计
        turn_days			        float	Y	营业周期
        roa_yearly			        float	Y	年化总资产净利率
        roa_dp				        float	Y	总资产净利率(杜邦分析)
        fixed_assets			    float	Y	固定资产合计
        profit_prefin_exp		    float	N	扣除财务费用前营业利润
        non_op_profit			    float	N	非营业利润
        op_to_ebt			        float	N	营业利润／利润总额
        nop_to_ebt			        float	N	非营业利润／利润总额
        ocf_to_profit			    float	N	经营活动产生的现金流量净额／营业利润
        cash_to_liqdebt			    float	N	货币资金／流动负债
        cash_to_liqdebt_withinterest	float	N	货币资金／带息流动负债
        op_to_liqdebt			    float	N	营业利润／流动负债
        op_to_debt			        float	N	营业利润／负债合计
        roic_yearly			        float	N	年化投入资本回报率
        total_fa_trun			    float	N	固定资产合计周转率
        profit_to_op			    float	Y	利润总额／营业收入
        q_opincome			        float	N	经营活动单季度净收益
        q_investincome			    float	N	价值变动单季度净收益
        q_dtprofit			        float	N	扣除非经常损益后的单季度净利润
        q_eps				        float	N	每股收益(单季度)
        q_netprofit_margin		    float	N	销售净利率(单季度)
        q_gsprofit_margin		    float	N	销售毛利率(单季度)
        q_exp_to_sales			    float	N	销售期间费用率(单季度)
        q_profit_to_gr			    float	N	净利润／营业总收入(单季度)
        q_saleexp_to_gr			    float	Y	销售费用／营业总收入 (单季度)
        q_adminexp_to_gr		    float	N	管理费用／营业总收入 (单季度)
        q_finaexp_to_gr			    float	N	财务费用／营业总收入 (单季度)
        q_impair_to_gr_ttm		    float	N	资产减值损失／营业总收入(单季度)
        q_gc_to_gr			        float	Y	营业总成本／营业总收入 (单季度)
        q_op_to_gr			        float	N	营业利润／营业总收入(单季度)
        q_roe				        float	Y	净资产收益率(单季度)
        q_dt_roe			        float	Y	净资产单季度收益率(扣除非经常损益)
        q_npta				        float	Y	总资产净利润(单季度)
        q_opincome_to_ebt		    float	N	经营活动净收益／利润总额(单季度)
        q_investincome_to_ebt		float	N	价值变动净收益／利润总额(单季度)
        q_dtprofit_to_profit		float	N	扣除非经常损益后的净利润／净利润(单季度)
        q_salescash_to_or		    float	N	销售商品提供劳务收到的现金／营业收入(单季度)
        q_ocf_to_sales			    float	Y	经营活动产生的现金流量净额／营业收入(单季度)
        q_ocf_to_or			        float	N	经营活动产生的现金流量净额／经营活动净收益(单季度)
        basic_eps_yoy			    float	Y	基本每股收益同比增长率(%)
        dt_eps_yoy			        float	Y	稀释每股收益同比增长率(%)
        cfps_yoy			        float	Y	每股经营活动产生的现金流量净额同比增长率(%)
        op_yoy				        float	Y	营业利润同比增长率(%)
        ebt_yoy				        float	Y	利润总额同比增长率(%)
        netprofit_yoy			    float	Y	归属母公司股东的净利润同比增长率(%)
        dt_netprofit_yoy		    float	Y	归属母公司股东的净利润-扣除非经常损益同比增长率(%)
        ocf_yoy				        float	Y	经营活动产生的现金流量净额同比增长率(%)
        roe_yoy				        float	Y	净资产收益率(摊薄)同比增长率(%)
        bps_yoy				        float	Y	每股净资产相对年初增长率(%)
        assets_yoy			        float	Y	资产总计相对年初增长率(%)
        eqt_yoy				        float	Y	归属母公司的股东权益相对年初增长率(%)
        tr_yoy				        float	Y	营业总收入同比增长率(%)
        or_yoy				        float	Y	营业收入同比增长率(%)
        q_gr_yoy			        float	N	营业总收入同比增长率(%)(单季度)
        q_gr_qoq			        float	N	营业总收入环比增长率(%)(单季度)
        q_sales_yoy			        float	Y	营业收入同比增长率(%)(单季度)
        q_sales_qoq			        float	N	营业收入环比增长率(%)(单季度)
        q_op_yoy			        float	N	营业利润同比增长率(%)(单季度)
        q_op_qoq			        float	Y	营业利润环比增长率(%)(单季度)
        q_profit_yoy		    	float	N	净利润同比增长率(%)(单季度)
        q_profit_qoq			    float	N	净利润环比增长率(%)(单季度)
        q_netprofit_yoy			    float	N	归属母公司股东的净利润同比增长率(%)(单季度)
        q_netprofit_qoq			    float	N	归属母公司股东的净利润环比增长率(%)(单季度)
        equity_yoy			        float	Y	净资产同比增长率
        rd_exp				        float	N	研发费用
        update_flag			        str	    N	更新标识

    Examples
    --------
    >>> indicators(ts_code='600000.SH', fields = 'ts_code,ann_date,eps,dt_eps,total_revenue_ps,revenue_ps')
    output:
              ts_code  ann_date    eps  dt_eps  total_revenue_ps  revenue_ps
        0   600000.SH  20191030  1.620    1.62            4.9873      4.9873
        1   600000.SH  20190824  1.070    1.07            3.3251      3.3251
        2   600000.SH  20190430  0.530    0.53            1.7063      1.7063
        3   600000.SH  20190326  1.850    1.85            5.8443      5.8443
        4   600000.SH  20181031  1.440    1.44            4.3305      4.3305
    """
    if fields is None:
        fields = 'ts_code, ann_date, end_date, eps, dt_eps, total_revenue_ps, revenue_ps, capital_rese_ps,' \
                 ' surplus_rese_ps, undist_profit_ps, extra_item, profit_dedt, gross_margin, current_ratio,' \
                 ' quick_ratio, cash_ratio, invturn_days, arturn_days, inv_turn, ar_turn, ca_turn, fa_turn,' \
                 ' assets_turn, op_income, valuechange_income, interst_income, daa, ebit, ebitda, fcff, fcfe,' \
                 ' current_exint, noncurrent_exint, interestdebt, netdebt, tangible_asset, working_capital,' \
                 ' networking_capital, invest_capital, retained_earnings, diluted2_eps, bps, ocfps, retainedps, cfps,' \
                 ' ebit_ps, fcff_ps, fcfe_ps, netprofit_margin, grossprofit_margin, cogs_of_sales, expense_of_sales,' \
                 ' profit_to_gr, saleexp_to_gr, adminexp_of_gr, finaexp_of_gr, impai_ttm, gc_of_gr, op_of_gr,' \
                 ' ebit_of_gr, roe, roe_waa, roe_dt, roa, npta, roic, roe_yearly, roa2_yearly, roe_avg,' \
                 ' opincome_of_ebt, investincome_of_ebt, n_op_profit_of_ebt, tax_to_ebt, dtprofit_to_profit,' \
                 ' salescash_to_or, ocf_to_or, ocf_to_opincome, capitalized_to_da, debt_to_assets, assets_to_eqt,' \
                 ' dp_assets_to_eqt, ca_to_assets, nca_to_assets, tbassets_to_totalassets, int_to_talcap,' \
                 ' eqt_to_talcapital, currentdebt_to_debt, longdeb_to_debt, ocf_to_shortdebt, debt_to_eqt,' \
                 ' eqt_to_debt, eqt_to_interestdebt, tangibleasset_to_debt, tangasset_to_intdebt,' \
                 ' tangibleasset_to_netdebt, ocf_to_debt, ocf_to_interestdebt, ocf_to_netdebt, ebit_to_interest,' \
                 ' longdebt_to_workingcapital, ebitda_to_debt, turn_days, roa_yearly, roa_dp, fixed_assets,' \
                 ' profit_prefin_exp, non_op_profit, op_to_ebt, nop_to_ebt, ocf_to_profit, cash_to_liqdebt,' \
                 ' cash_to_liqdebt_withinterest, op_to_liqdebt, op_to_debt, roic_yearly, total_fa_trun,' \
                 ' profit_to_op, q_opincome, q_investincome, q_dtprofit, q_eps, q_netprofit_margin,' \
                 ' q_gsprofit_margin, q_exp_to_sales, q_profit_to_gr, q_saleexp_to_gr, q_adminexp_to_gr,' \
                 ' q_finaexp_to_gr, q_impair_to_gr_ttm, q_gc_to_gr, q_op_to_gr, q_roe, q_dt_roe, q_npta,' \
                 ' q_opincome_to_ebt, q_investincome_to_ebt, q_dtprofit_to_profit, q_salescash_to_or, q_ocf_to_sales,' \
                 ' q_ocf_to_or, basic_eps_yoy, dt_eps_yoy, cfps_yoy, op_yoy, ebt_yoy, netprofit_yoy,' \
                 ' dt_netprofit_yoy, ocf_yoy, roe_yoy, bps_yoy, assets_yoy, eqt_yoy, tr_yoy, or_yoy, q_gr_yoy,' \
                 ' q_gr_qoq, q_sales_yoy, q_sales_qoq, q_op_yoy, q_op_qoq, q_profit_yoy, q_profit_qoq,' \
                 ' q_netprofit_yoy, q_netprofit_qoq, equity_yoy, rd_exp, update_flag'
    if isinstance(ts_code, list):
        ts_code = list_to_str_format(ts_code)
    if isinstance(fields, list):
        fields = list_to_str_format(fields)
    if start is not None:
        start = regulate_date_format(start)
    if end is not None:
        end = regulate_date_format(end)
    pro = ts.pro_api()
    try:
        res = guard('fina_indicator_vip', dict(ts_code=ts_code, ann_date=rpt_date, start=start, end=end, period=period),
                    lambda ts_code, ann_date, start, end, period:
                    pro.fina_indicator_vip(ts_code=ts_code, ann_date=ann_date, start_date=start, end_date=end,
                                           period=period, fields=fields))
    except Exception as e:
        logger_core.info(f'{e}, Access to tushare vip API(pro.fina_indicator_vip) denied, will fall back to '
                         f'normal API(pro.fina_indicator)')
        res = guard('fina_indicator', dict(ts_code=ts_code, ann_date=rpt_date, start=start, end=end, period=period),
                    lambda ts_code, ann_date, start, end, period:
                    pro.fina_indicator(ts_code=ts_code, ann_date=ann_date, start_date=start, end_date=end,
                                       period=period, fields=fields))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: indicators with ts_code={ts_code}, '
                     f'ann_date={rpt_date}, start_date={start}, end_date={end}, period={period}')
    return res


def disclosure_date(ts_code: str = None, start: str = None, end: str = None, **_) -> pd.DataFrame:
    """财报披露计划(disclosure_date)：每个报告期的预计披露日、实际披露日，改期时 ann_date 更新、modify_date 记录。

    接口的 start_date/end_date 不是区间(end_date 按报告期精确匹配，start_date 无效)，guard 没有可切的时间维度，
    两种模式都按 offset 翻到空页取全(翻页实测稳定，越界返回空页)，页大小由接口默认，偏移按实际返回行数推进。
    不传 ts_code、传 start/end 是全市场模式：按 ann_date(计划公告日)逐天请求；传 ts_code 是逐股：一只全部历史。
    """
    fields = 'ts_code,ann_date,end_date,pre_date,actual_date,modify_date'
    pro = ts.pro_api()
    if not ts_code and start and end:
        start, end = (regulate_date_format(d, force_format='%Y%m%d') for d in (start, end))
        pages = []
        for day in pd.date_range(pd.to_datetime(start), pd.to_datetime(end)).strftime('%Y%m%d'):
            offset = 0
            while True:
                page = guard('disclosure_date', dict(ann_date=day), lambda ann_date:
                             pro.disclosure_date(ann_date=ann_date, offset=offset, fields=fields))
                if page.empty:
                    break
                pages.append(page)
                offset += len(page)
        non_empty = [page.dropna(axis=1, how='all') for page in pages if not page.empty]
        return pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame()   # 空页不进 pages：整段都没有时为空
    pages, offset = [], 0
    while True:
        page = guard('disclosure_date', dict(ts_code=ts_code), lambda ts_code:
                     pro.disclosure_date(ts_code=ts_code, offset=offset, fields=fields))
        if page.empty:
            break
        pages.append(page)
        offset += len(page)
    return _concat_pages(pages, page)


def holder_number(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """A 股股东人数(stk_holdernumber)：每天一个数，那天已知的最新一次；start/end 按公告日。

    trade_date = 公告日；截止日比公告日还晚的(新股上市前一天公告上市日的户数)取截止日。同一天有几个的留截止日最新的
    (年报、一季报常同一天出)；截止日比之前已知的还早的是补发的旧数，不要；人数为空的不要。"""
    from qteasy import QT_DATA_SOURCE
    if start is not None:
        start = regulate_date_format(start, force_format='%Y%m%d')
    if end is not None:
        end = regulate_date_format(end, force_format='%Y%m%d')
    pro = ts.pro_api()
    res = guard('stk_holdernumber', dict(ts_code=ts_code, start=start, end=end), lambda ts_code, start, end:
                pro.stk_holdernumber(ts_code=ts_code, start_date=start, end_date=end,
                                     fields='ts_code,ann_date,end_date,holder_num'))
    res = res.dropna(subset=['holder_num'])
    if res.empty:
        return pd.DataFrame()
    dates = res[['ann_date', 'end_date']].apply(lambda col: pd.to_datetime(col.str.strip()))   # 源的日期偶尔带空格
    res = res.assign(end_date=dates['end_date'], trade_date=dates.max(axis=1))
    res = res.sort_values(['ts_code', 'trade_date', 'end_date']).drop_duplicates(['ts_code', 'trade_date'], keep='last')
    newest = res.groupby('ts_code')['end_date'].cummax()
    if not is_full():
        known = QT_DATA_SOURCE.read_security_data('holder_number', shares=sorted(set(res['ts_code'])),
                                                  end=f'{pd.Timestamp(start) - pd.Timedelta(days=1):%Y%m%d}',
                                                  primary_key_in_index=False)
        if not known.empty:
            before = pd.to_datetime(known['end_date']).groupby(known['ts_code']).max()
            newest = newest.combine(res['ts_code'].map(before), max)
    return res.loc[res['end_date'] >= newest, ['ts_code', 'trade_date', 'holder_num', 'end_date']]


def forecast(ts_code: str = None,
             ann_date: str = None,
             start: str = None,
             end: str = None,
             period: str = None,
             type: str = None,
             _vip: bool = False):
    """ 获取上市公司的业绩预报(普通接口)

    Parameters
    ----------
    ts_code:
    ann_date:
    start:
    end:
    period:
    type:

    Returns
    -------
    pd.DataFrame:
        column          type    description
        ts_code		    str	    TS股票代码
        ann_date	    str	    公告日期
        end_date	    str	    报告期
        type		    str	    业绩预告类型(预增/预减/扭亏/首亏/续亏/续盈/略增/略减)
        p_change_min	float	预告净利润变动幅度下限（%）
        p_change_max	float	预告净利润变动幅度上限（%）
        net_profit_min	float	预告净利润下限（万元）
        net_profit_max	float	预告净利润上限（万元）
        last_parent_net	float	上年同期归属母公司净利润
        first_ann_date	str	    首次公告日
        summary		    str	    业绩预告摘要
        change_reason	str	    业绩变动原因

    """
    fields = 'ts_code, ann_date, end_date, type, p_change_min, p_change_max, net_profit_min, net_profit_max,' \
             ' last_parent_net, first_ann_date, summary, change_reason'
    if start is not None:
        start = regulate_date_format(start, force_format="%Y%m%d")
    if end is not None:
        end = regulate_date_format(end, force_format="%Y%m%d")
    pro = ts.pro_api()
    api, name = (pro.forecast_vip, 'forecast_vip') if _vip else (pro.forecast, 'forecast')
    res = guard(name, dict(ts_code=ts_code, ann_date=ann_date, start=start, end=end, period=period),
                lambda ts_code, ann_date, start, end, period:
                api(ts_code=ts_code, ann_date=ann_date, start_date=start, end_date=end, period=period,
                    type=type, fields=fields))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: {name} with ts_code={ts_code}, '
                     f'ann_date={ann_date}, start_date={start}, end_date={end}, period={period}, '
                     f'type={type}')
    return res.assign(currency='CNY')


def forecast_vip(**kwargs) -> pd.DataFrame:
    """forecast 的 vip 接口，参数一致，可不传 ts_code 按公告日区间拉全市场。"""
    return forecast(_vip=True, **kwargs)


def express(ts_code: str = None,
            ann_date: str = None,
            start: str = None,
            end: str = None,
            period: str = None,
            _vip: bool = False):
    """ 获取上市公司的业绩快报(普通接口)

    Parameters
    ----------
    ts_code:
    ann_date:
    start:
    end:
    period:

    Returns
    -------
    pd.DataFrame
        column              type        description
        ts_code		        str	        TS股票代码
        ann_date	        str	        公告日期
        end_date	        str	        报告期
        revenue		        float	    营业收入(元)
        operate_profit	    float	    营业利润(元)
        total_profit	    float	    利润总额(元)
        n_income	        float	    净利润(元)
        total_assets	    float	    总资产(元)
        total_hldr_eqy_
        exc_min_int	        float	    股东权益合计(不含少数股东权益)(元)
        diluted_eps	        float	    每股收益(摊薄)(元)
        diluted_roe	        float	    净资产收益率(摊薄)(%)
        yoy_net_profit	    float	    去年同期修正后净利润
        bps		            float	    每股净资产
        yoy_sales	        float	    同比增长率:营业收入
        yoy_op		        float	    同比增长率:营业利润
        yoy_tp		        float	    同比增长率:利润总额
        yoy_dedu_np	        float	    同比增长率:归属母公司股东的净利润
        yoy_eps		        float	    同比增长率:基本每股收益
        yoy_roe		        float	    同比增减:加权平均净资产收益率
        growth_assets	    float	    比年初增长率:总资产
        yoy_equity	        float	    比年初增长率:归属母公司的股东权益
        growth_bps	        float	    比年初增长率:归属于母公司股东的每股净资产
        or_last_year	    float	    去年同期营业收入
        op_last_year	    float	    去年同期营业利润
        tp_last_year	    float	    去年同期利润总额
        np_last_year	    float	    去年同期净利润
        eps_last_year	    float	    去年同期每股收益
        open_net_assets	    float	    期初净资产
        open_bps	        float	    期初每股净资产
        perf_summary	    str	        业绩简要说明
        is_audit	        int	        是否审计： 1是 0否
        remark		        str	        备注
    """
    fields = 'ts_code, ann_date, end_date, revenue, operate_profit, total_profit, n_income, total_assets, ' \
             'total_hldr_eqy_exc_min_int, diluted_eps, diluted_roe, yoy_net_profit, bps, yoy_sales, yoy_op,' \
             ' yoy_tp, yoy_dedu_np, yoy_eps, yoy_roe, growth_assets, yoy_equity, growth_bps, or_last_year,' \
             ' op_last_year, tp_last_year, np_last_year, eps_last_year, open_net_assets, open_bps, perf_summary,' \
             ' is_audit, remark'
    if start is not None:
        start = regulate_date_format(start, force_format="%Y%m%d")
    if end is not None:
        end = regulate_date_format(end, force_format="%Y%m%d")
    pro = ts.pro_api()
    api, name = (pro.express_vip, 'express_vip') if _vip else (pro.express, 'express')
    res = guard(name, dict(ts_code=ts_code, ann_date=ann_date, start=start, end=end, period=period),
                lambda ts_code, ann_date, start, end, period:
                api(ts_code=ts_code, ann_date=ann_date, start_date=start, end_date=end, period=period, fields=fields))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: {name} with ts_code={ts_code}, '
                     f'ann_date={ann_date}, start_date={start}, end_date={end}, period={period}')
    return res.assign(currency='CNY')


def express_vip(**kwargs) -> pd.DataFrame:
    """express 的 vip 接口，参数一致，可不传 ts_code 按公告日区间拉全市场。"""
    return express(_vip=True, **kwargs)


# 'dividend':  # New, 分红送股!
def dividend(ts_code: str = None,
             ann_date: str = None,
             record_date: str = None,
             ex_date: str = None,
             imp_ann_date: str = None,
             start: str = None,
             end: str = None):
    """ 获取分红送股数据

    接口的日期参数都是单日时点，没有区间、没有发布日。不传 ts_code、传 start/end 是全市场模式：逐天各查一次
    ann_date(预案等公告日)和 imp_ann_date(实施公告日)，两者都 offset 翻到空页。"股东大会通过"行沿用预案的 ann_date
    且无 imp_ann_date，按日增量拿不到，该行无金额无日期。传 ts_code 是逐股：全部历史翻页取全。

    Parameters
    ----------
    ts_code: str
        股票代码
    ann_date: str
        公告日期
    record_date: str
        股权登记日期
    ex_date: str
        除权除息日
    imp_ann_date: str
        实施公告日

    Returns
    -------
    pd.DataFrame
        column          type    default description
        ts_code	        str	    Y	    TS代码
        end_date	    str	    Y	    分红年度
        ann_date	    str	    Y	    预案公告日
        div_proc	    str	    Y	    实施进度
        stk_div	        float	Y	    每股送转
        stk_bo_rate	    float	Y	    每股送股比例
        stk_co_rate	    float	Y	    每股转增比例
        cash_div	    float	Y	    每股分红（税后）
        cash_div_tax	float	Y	    每股分红（税前）
        record_date	    str	    Y	    股权登记日
        ex_date	        str	    Y	    除权除息日
        pay_date	    str	    Y	    派息日
        div_listdate	str	    Y	    红股上市日
        imp_ann_date	str	    Y	    实施公告日
        base_date	    str	    N	    基准日
        base_share	    float	N	    基准股本（万）
    """
    fields = 'ts_code, ann_date, end_date, div_proc, stk_div, stk_bo_rate, stk_co_rate, cash_div, cash_div_tax,' \
             ' record_date, ex_date, pay_date, div_listdate, imp_ann_date, base_date, base_share'
    pro = ts.pro_api()

    def pages_of(**kw):   # offset 翻到空页取全(翻页实测稳定，越界返回空页)，页大小由接口默认，偏移按实际返回行数推进
        pages, offset = [], 0
        while True:
            page = guard('dividend', dict(ts_code=kw.get('ts_code'), ann_date=kw.get('ann_date')),
                         lambda ts_code, ann_date: pro.dividend(**kw, offset=offset))
            if page.empty:
                return pages
            pages.append(page)
            offset += len(page)

    if not ts_code and ann_date is None and start and end:
        start, end = (regulate_date_format(d, force_format='%Y%m%d') for d in (start, end))
        pages = [p for day in pd.date_range(pd.to_datetime(start), pd.to_datetime(end)).strftime('%Y%m%d')
                 for p in pages_of(ann_date=day) + pages_of(imp_ann_date=day)]
    else:
        pages = pages_of(ts_code=ts_code, ann_date=ann_date, record_date=record_date, ex_date=ex_date,
                         imp_ann_date=imp_ann_date)
    res = _concat_pages(pages)
    res = res.drop_duplicates(['ts_code', 'end_date', 'div_proc']) if not res.empty else res
    logger_core.info(f'Downloaded {len(res)} rows from tushare: dividend with ts_code={ts_code}, '
                     f'ann_date={ann_date}, record_date={record_date}, ex_date={ex_date}, imp_ann_date={imp_ann_date}')
    return res


@cached_request('tushare')
def _dividend_pages(endpoint: str, **kw) -> list:
    """dividend 一次查询的全部页：offset 翻到空页取全(翻页实测稳定，越界返回空页)，偏移按实际返回行数推进。
    split、dividend 两张表的查询一模一样，开了请求缓存时只真发一次；缓存套在 guard 外面，命中不计节流。"""
    pro = ts.pro_api()
    fields = 'ts_code,end_date,ann_date,div_proc,stk_div,cash_div,cash_div_tax,record_date,ex_date,pay_date,div_listdate,' \
             'imp_ann_date,base_date,base_share,update_flag'
    pages, offset = [], 0
    while True:
        page = guard(endpoint, kw, lambda **_: pro.dividend(**kw, fields=fields, offset=offset))
        if page.empty:
            return pages
        pages.append(page)
        offset += len(page)


def _implemented(ts_code: str, start: str, end: str, column: str) -> pd.DataFrame:
    """dividend 实施行里 column > 0 的，一个除权除息日一行，同日多笔合计(split、cash_dividend 共用)；
    公告日取最早的实施公告日，预案公告日取最早的，税后分红相加，其余取第一笔；分红年度不写(同日两笔可分属两个年度)。
    全市场：[start, end] 逐天按除权除息日查，同一天的实施行一次取全；逐股：全部历史，留除权日在 [start, end] 内的。
    tushare 常把一次实施记成几行(200 只 2214 个除息日里 46 个，全是重复，没有同日金额不同的)：
    44 个是同一分红年度的新旧两行，新行 update_flag = 1(文档没写，实测)，只留新行；
    2 个分红年度不同、都是 0(000908 2026-03-11、603998 2026-01-16)，金额、登记日、派息日都相同的算一笔；然后合计。
    1500 只 14897 个除息日 flag 之后剩 20 个：金额相同 14 个，11 个复权因子只对得上一笔、3 个核不了；
    金额不同 6 个，4 个复权因子对得上合计，2 个是数据源的错(002352 2024-11-07、600733 1996-11-22)。"""
    if ts_code:
        pages = _dividend_pages('dividend', ts_code=ts_code)
    else:
        pages = [p for day in pd.date_range(pd.to_datetime(start), pd.to_datetime(end)).strftime('%Y%m%d')
                 for p in _dividend_pages('dividend', ex_date=day)]
    raw = _concat_pages(pages, pd.DataFrame())
    if raw.empty:
        return raw
    raw = raw[(raw['div_proc'] == '实施') & (raw[column] > 0) & raw['ex_date'].notna()]
    newer = raw['update_flag'].astype(str).eq('1')   # 同一分红年度有更新行(update_flag = 1)的，旧行不要
    raw = raw[newer | ~newer.groupby([raw['ts_code'], raw['end_date']]).transform('any')]
    raw = raw.assign(ex_date=pd.to_datetime(raw['ex_date']), plan_ann_date=pd.to_datetime(raw['ann_date']),
                     ann_date=pd.to_datetime(raw['imp_ann_date']), record_date=pd.to_datetime(raw['record_date']),
                     pay_date=pd.to_datetime(raw['pay_date']), div_listdate=pd.to_datetime(raw['div_listdate']),
                     base_date=pd.to_datetime(raw['base_date']), base_share=raw['base_share'] * 1e4)
    if start:
        raw = raw[raw['ex_date'] >= pd.Timestamp(start)]
    if end:
        raw = raw[raw['ex_date'] <= pd.Timestamp(end)]
    raw = raw.sort_values('ann_date').drop_duplicates(['ts_code', 'ex_date', column, 'record_date', 'pay_date'])
    return raw.groupby(['ts_code', 'ex_date'], as_index=False) \
        .agg(**{column: (column, 'sum')}, cash_div=('cash_div', lambda s: s.sum(min_count=1)), ann_date=('ann_date', 'min'),
             plan_ann_date=('plan_ann_date', 'min'), record_date=('record_date', 'first'), pay_date=('pay_date', 'first'),
             div_listdate=('div_listdate', 'first'), base_date=('base_date', 'first'), base_share=('base_share', 'first'))


def split(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """A 事件表(us_split 的列 + 红股上市日、预案公告日、基准日、基准股本)：送股、转增，即 dividend 实施行的 stk_div(每股送转)，
    拆后:拆前 = 1 + stk_div : 1。请求、合计见 _implemented。"""
    raw = _implemented(ts_code, start, end, 'stk_div')
    if raw.empty:
        return pd.DataFrame()
    res = pd.DataFrame({'ts_code': raw['ts_code'], 'ex_date': raw['ex_date'], 'numerator': 1 + raw['stk_div'],
                        'denominator': 1.0, 'ann_date': raw['ann_date'], 'div_listdate': raw['div_listdate'],
                        'plan_ann_date': raw['plan_ann_date'], 'base_date': raw['base_date'], 'base_share': raw['base_share']})
    logger_core.info(f'Downloaded {len(res)} rows from tushare: split with ts_code={ts_code}, start={start}, end={end}')
    return res


def cash_dividend(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """B 事件表(us_dividend 的列 + 税后分红、预案公告日、基准日、基准股本)：dividend 实施行的 cash_div_tax(每股税前，人民币)，
    一个除权除息日一行。税后是 tushare 按当时的代扣税率算的，2016 年起与税前相同。请求、合计见 _implemented。"""
    raw = _implemented(ts_code, start, end, 'cash_div_tax')
    if raw.empty:
        return pd.DataFrame()
    res = pd.DataFrame({'ts_code': raw['ts_code'], 'ex_date': raw['ex_date'], 'cash_div_tax': raw['cash_div_tax'],
                        'currency': 'CNY', 'ann_date': raw['ann_date'], 'record_date': raw['record_date'],
                        'pay_date': raw['pay_date'], 'cash_div': raw['cash_div'], 'plan_ann_date': raw['plan_ann_date'],
                        'base_date': raw['base_date'], 'base_share': raw['base_share']})
    logger_core.info(f'Downloaded {len(res)} rows from tushare: cash_dividend with ts_code={ts_code}, start={start}, end={end}')
    return res


def equity_change(ts_code: str = None, start: str = None, end: str = None) -> pd.DataFrame:
    """D 事件表(与 us_equity_change 同一张表的形式)：每行是本地 stock_indicator 总股本的一次变动，原因按死规则从别的表认，认不出的记校准：
        拆合股：本地 split 的除权日，上一行 × (比例 − 1)
        增发：stk_seasoned 实施的记录，深市 new_share_list_dt；沪市 plan_chg_ann_dt 当天或之后的第一个交易日(股本在发行结果公告日变)；
              那天总股本有变动才认，股数 = fo_vol_act(同日多笔相加；有一笔缺股数则取当天的股本差)；北交所未核实，不认
        校准：当天其余的变动(回购注销、激励、行权、转股、吸收合并的注销等，tushare 没有对应的事件表)
    逐股：从本地这只股票 stock_indicator 的第一天推起，返回变动日在 [start, end] 内的行。
    全市场：[start, end] 内本地总股本有变动、或本地 split 有除权的股票逐股算；区间超过 30 天报错，整张清单退到逐股行(全量走逐股行)。"""
    max_days = 30                # 日更专用的区间上限
    from qteasy import QT_DATA_SOURCE
    if ts_code:
        return _equity_rows(ts_code, start, end)
    if not (start and end) or pd.Timestamp(end) - pd.Timestamp(start) > pd.Timedelta(days=max_days):
        raise RuntimeError(f'equity_change for the whole market is for daily updates, [{start}, {end}] exceeds {max_days} days')
    basic = QT_DATA_SOURCE.read_table_data('stock_basic', primary_key_in_index=False)
    live = sorted(basic.loc[basic['end_date'].isna(), 'ts_code'])   # 按证券读：旧代码归到现在的代码
    ind = QT_DATA_SOURCE.read_security_data('stock_indicator', shares=live,
                                            start=prev_market_trade_day(start).strftime('%Y-%m-%d'), end=end,
                                            primary_key_in_index=False, relabel=True)
    codes = set()
    if not ind.empty:
        ind = ind.assign(trade_date=pd.to_datetime(ind['trade_date'])).sort_values(['ts_code', 'trade_date'])
        moved = ind.groupby('ts_code')['total_share'].diff() != 0
        codes |= set(ind.loc[moved & (ind['trade_date'] >= pd.Timestamp(start)), 'ts_code'])
    spl = QT_DATA_SOURCE.read_security_data('split', shares=live, start=start, end=end, primary_key_in_index=False,
                                            relabel=True)
    if not spl.empty:
        codes |= set(spl['ts_code'])
    res = [_equity_rows(code, start, end) for code in sorted(codes)]
    res = [df for df in res if not df.empty]
    return pd.concat(res, ignore_index=True) if res else pd.DataFrame()


def _equity_rows(ts_code: str, start: str, end: str) -> pd.DataFrame:
    """一只股票的 equity_change 行(见 equity_change)"""
    from qteasy import QT_DATA_SOURCE
    ind = QT_DATA_SOURCE.read_security_data('stock_indicator', shares=ts_code, end=end, primary_key_in_index=False)
    if ind.empty:
        return pd.DataFrame()
    total = (ind.set_index(pd.to_datetime(ind['trade_date']))['total_share'].dropna().sort_index() * 1e4).round()
    filing = total[total.diff() != 0]
    spl = QT_DATA_SOURCE.read_security_data('split', shares=ts_code, end=end, primary_key_in_index=False)
    ratio = ((spl['numerator'] / spl['denominator']).groupby(pd.to_datetime(spl['ex_date'])).prod()
             if not spl.empty else pd.Series(dtype='float64', index=pd.DatetimeIndex([])))
    issue = _issue_shares(ts_code)
    rows, cur = [], float('nan')
    for day in sorted(set(filing.index) | set(ratio.index)):
        today = []
        if day in ratio.index:   # 送转按股取整，零碎股的差额进校准
            today.append(('拆合股', round(cur * (ratio[day] - 1)) if cur == cur else cur))
            cur = cur + today[-1][1]
        if day in filing.index:
            if day in issue.index:   # 缺股数：当天的股本差都算增发
                today.append(('增发', issue[day] if issue[day] == issue[day] else filing[day] - cur))
                cur = cur + today[-1][1]
            rest = filing[day] - cur
            if not abs(rest) < 0.5:   # 没有上一行时为空，照写
                today.append(('校准', rest))
            cur = filing[day]
        rows += [(ts_code, day, kind, shares, cur) for kind, shares in today]
    res = pd.DataFrame(rows, columns=['ts_code', 'change_date', 'change_type', 'change_shares', 'total_share'])
    res = res.dropna(subset=['total_share'])
    if start:
        res = res[res['change_date'] >= pd.Timestamp(start)]
    if end:
        res = res[res['change_date'] <= pd.Timestamp(end)]
    return res.reset_index(drop=True)


def _issue_shares(ts_code: str) -> pd.Series:
    """stk_seasoned 实施的增发 → 按增发日(见 equity_change)合计的实际发行股数；缺日期的是数据源的脏记录，丢弃并警告；缺股数的那天为空。
    接口按公告日过滤，公告日可晚于增发日，一律查到今天。"""
    if not ts_code.endswith(('.SZ', '.SH')):
        return pd.Series(dtype='float64', index=pd.DatetimeIndex([]))
    pro = ts.pro_api()
    end = pd.Timestamp.today().strftime('%Y%m%d')
    raw = guard('stk_seasoned', dict(ts_code=ts_code, start='19900101', end=end),
                lambda ts_code, start, end: pro.stk_seasoned(ts_code=ts_code, start_date=start, end_date=end))
    if raw.empty:
        return pd.Series(dtype='float64', index=pd.DatetimeIndex([]))
    raw = raw[raw['cur_stage'] == '实施'].drop_duplicates()
    field = 'new_share_list_dt' if ts_code.endswith('.SZ') else 'plan_chg_ann_dt'
    dirty = raw[field].isna()
    if dirty.any():
        warnings.warn(f'tushare stk_seasoned {ts_code}: dropped {int(dirty.sum())} implemented records without {field}')
    vol = pd.to_numeric(raw.loc[~dirty, 'fo_vol_act'], errors='coerce')
    day = pd.to_datetime(raw.loc[~dirty, field])
    if ts_code.endswith('.SH'):
        day = day.map(next_market_trade_day)
    return vol.groupby(day).sum().where(~vol.isna().groupby(day).any())   # 当天有一笔缺股数：整天为空，由股本差定


# 'top_inst':  # New, 龙虎榜机构交易明细!
def top_inst(trade_date: str = None,
             ts_code: str = None):
    """ 龙虎榜机构交易明细，2005年至今全部历史数据，单次获取数量不超过10000

    Parameters
    ----------
    trade_date: str
        交易日期
    ts_code: str
        股票代码

    Returns
    -------
    pd.DataFrame
        column          type    default description
        trade_date	    str	    Y	    交易日期
        ts_code	        str	    Y	    TS代码
        exalter	        str	    Y	    营业部名称
        side	        str	    Y	    买卖类型0：买入金额最大的前5名， 1：卖出金额最大的前5名
        buy	            float	Y	    买入额（元）
        buy_rate	    float	Y	    买入占总成交比例
        sell	        float	Y	    卖出额（元）
        sell_rate	    float	Y	    卖出占总成交比例
        net_buy	        float	Y	    净成交额（元）
        reason	        str	    Y	    上榜理由
    """
    pro = ts.pro_api()
    res = guard('top_inst', dict(trade_date=trade_date, ts_code=ts_code),
                lambda trade_date, ts_code:
                pro.top_inst(trade_date=trade_date, ts_code=ts_code))
    logger_core.info(
        f'Downloaded {len(res)} rows from tushare: top_inst with ts_code={ts_code}, trade_date={trade_date}')
    return res


# New, 申万行业分类明细(成分股)!
def index_member_all(l1_code: str = None,
                     l2_code: str = None,
                     l3_code: str = None,
                     ts_code: str = None,
                     is_new: str = None, **_):   # C 行附带 start/end，用不上
    """ 获取申万行业分类明细(成分股)

    Parameters
    ---------
    l1_code: str
        一级行业代码
    l2_code: str
        二级行业代码
    l3_code: str
        三级行业代码
    ts_code: str
        股票代码
    is_new: str
        Y 现在的，N 以前的

    Returns
    -------
    pd.DataFrame
        column          type    default description
        l1_code	        str	    Y	一级行业代码
        l1_name	        str	    Y	一级行业名称
        l2_code	        str	    Y	二级行业代码
        l2_name	        str	    Y	二级行业名称
        l3_code	        str	    Y	三级行业代码
        l3_name	        str	    Y	三级行业名称
        ts_code	        str	    Y	成分股票代码
        name	        str	    Y	成分股票名称
        in_date	        str	    Y	纳入日期
        out_date	    str	    Y	剔除日期
        is_new	        str	    Y	是否最新Y是N否
    """
    pro = ts.pro_api()
    pages, offset = [], 0   # 不传任何码一次返回全部分类明细；offset 翻到空页取全(翻页实测稳定，越界返回空页)
    while True:
        page = guard('index_member_all', dict(ts_code=ts_code), lambda ts_code:
                     pro.index_member_all(l1_code=l1_code, l2_code=l2_code, l3_code=l3_code, ts_code=ts_code,
                                          is_new=is_new, offset=offset))
        if page.empty:
            break
        pages.append(page)
        offset += len(page)
    res = _concat_pages(pages, page)
    logger_core.info(f'Downloaded {len(res)} rows from tushare: sw_industry_detail with l1_code={l1_code}, '
                     f'l2_code={l2_code}, l3_code={l3_code}, ts_code={ts_code}')
    return res


# 'block_trade':  # New, 大宗交易!
def block_trade(ts_code: str = None,
                trade_date: str = None,
                start: str = None,
                end: str = None):
    """ 获取大宗交易数据

    Parameters
    ----------
    ts_code: str
        股票代码
    trade_date: str
        交易日期
    start: str
        开始日期
    end: str
        结束日期

    Returns
    -------
    pd.DataFrame
        column          type    default description
        ts_code	        str	    Y	    TS代码
        trade_date	    str	    Y	    交易日历
        price	        float	Y	    成交价
        vol	            float	Y	    成交量（万股）
        amount	        float	Y	    成交金额
        buyer	        str	    Y	    买方营业部
        seller	        str	    Y	    卖方营业部
    """
    pro = ts.pro_api()
    res = guard('block_trade', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.block_trade(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: block_trade with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


# New, 股东交易（股东增减持）!
def stk_holdertrade(ts_code: str = None,
                    ann_date: str = None,
                    start: str = None,
                    end: str = None,
                    trade_type: str = None,
                    holder_type: str = None):
    """ 获取股东交易（股东增减持）数据

    Parameters
    ----------
    ts_code: str
        股票代码
    ann_date: str
        公告日期
    start: str
        开始日期
    end: str
        结束日期
    trade_type: str
        交易类型
    holder_type: str
        股东类型

    Returns
    -------
    pd.DataFrame
        column          type    default description
        ts_code	        str	    Y	    TS代码
        ann_date	    str     Y	    公告日期
        holder_name	    str     Y	    股东名称
        holder_type	    str     Y	    股东类型G高管P个人C公司
        in_de	        str     Y	    类型IN增持DE减持
        change_vol	    float	Y	    变动数量
        change_ratio	float	Y	    占流通比例（%）
        after_share	    float	Y	    变动后持股
        after_ratio	    float	Y	    变动后占流通比例（%）
        avg_price	    float	Y	    平均价格
        total_share	    float	Y	    持股总数
        begin_date	    str	    N	    增减持开始日期
        close_date	    str	    N	    增减持结束日期

    """
    pro = ts.pro_api()
    res = guard('stk_holdertrade', dict(ts_code=ts_code, ann_date=ann_date, start=start, end=end),
                lambda ts_code, ann_date, start, end:
                pro.stk_holdertrade(ts_code=ts_code, ann_date=ann_date, start_date=start, end_date=end,
                                    trade_type=trade_type, holder_type=holder_type))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: stk_holdertrade with ts_code={ts_code}, '
                     f'ann_date={ann_date}, start_date={start}, end_date={end}, trade_type={trade_type}, '
                     f'holder_type={holder_type}')
    return res


# 'margin':  # New, 融资融券交易概况!
def margin(trade_date: str = None,
           exchange_id: str = None,
           start: str = None,
           end: str = None):
    """ 获取融资融券交易概况

    Parameters
    ----------
    trade_date: str
        交易日期
    exchange_id: str
        交易所代码
    start: str
        开始日期
    end: str
        结束日期

    Returns
    -------
    pd.DataFrame
        column          type    description
        trade_date	    str	    交易日期
        exchange_id	    str	    交易所代码（SSE上交所SZSE深交所BSE北交所）
        rzye	        float	融资余额(元)
        rzmre	        float	融资买入额(元)
        rzche	        float	融资偿还额(元)
        rqye	        float	融券余额(元)
        rqmcl	        float	融券卖出量(股,份,手)
        rzrqye	        float	融资融券余额(元)
        rqyl	        float	融券余量(股,份,手)
    """
    pro = ts.pro_api()
    res = guard('margin', dict(trade_date=trade_date, start=start, end=end),
                lambda trade_date, start, end:
                pro.margin(exchange_id=exchange_id, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: margin with trade_date={trade_date}, '
                     f'exchange_id={exchange_id}, start_date={start}, end_date={end}')
    return res


# 'margin_detail':  # New, 融资融券交易明！
def margin_detail(trade_date: str = None,
                  ts_code: str = None,
                  start: str = None,
                  end: str = None):
    """ 获取融资融券交易明细

    Parameters
    ----------
    trade_date: str
        交易日期
    ts_code: str
        股票代码
    start: str
        开始日期
    end: str
        结束日期

    Returns
    -------
    pd.DataFrame
        column          type    description
        trade_date	    str	    交易日期
        ts_code	        str	    TS股票代码
        name	        str	    股票名称 （20190910后有数据）
        rzye	        float	融资余额(元)
        rqye	        float	融券余额(元)
        rzmre	        float	融资买入额(元)
        rqyl	        float	融券余量（股）
        rzche	        float	融资偿还额(元)
        rqchl	        float	融券偿还量(股)
        rqmcl	        float	融券卖出量(股,份,手)
        rzrqye	        float	融资融券余额(元)
    """
    pro = ts.pro_api()
    res = guard('margin_detail', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.margin_detail(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: margin_detail with trade_date={trade_date}, '
                     f'ts_code={ts_code}, start_date={start}, end_date={end}')
    return res


# Market Data
# =================

def top_list(trade_date: str = None,
             shares: str = None,
             fields: str = None) -> pd.DataFrame:
    """ 龙虎榜每日交易明细，2005年至今全部历史数据，单次获取数量不超过10000

    Parameters
    ----------
    trade_date: str, 交易日期
    shares: str, 股票代码
    fields: str, 输出数据字段，结果DataFrame的数据列名，用逗号分隔

    Returns
    -------
    pd.DataFrame
        column                      type    default description
        trade_date	                str	    Y	    交易日期
        ts_code		                str	    Y	    TS代码
        name		                str	    Y	    名称
        close		                float	Y	    收盘价
        pct_change	                float	Y	    涨跌幅
        turnover_rate	            float	Y	    换手率
        amount		                float	Y	    总成交额
        l_sell		                float	Y	    龙虎榜卖出额
        l_buy		                float	Y	    龙虎榜买入额
        l_amount	                float	Y	    龙虎榜成交额
        net_amount	                float	Y	    龙虎榜净买入额
        net_rate	                float	Y	    龙虎榜净买额占比
        amount_rate	                float	Y	    龙虎榜成交额占比
        float_values	            float	Y	    当日流通市值
        reason		                str	    Y	    上榜理由

    Examples
    --------
    >>> top_list(trade_date='20180928', fields='trade_date,ts_code,name,close')
    output:
           trade_date    ts_code  name   close
        0    20180928  000007.SZ   全新好   7.830
        1    20180928  000017.SZ  深中华A   4.660
        2    20180928  000505.SZ  京粮控股   5.750
        3    20180928  000566.SZ  海南海药   6.120
        4    20180928  000593.SZ  大通燃气   7.990
        ...
    """
    if fields is None:
        fields = 'trade_date,ts_code,name,close,pct_change,turnover_rate,amount,' \
                 'l_sell,l_buy,l_amount,net_amount,net_rate,amount_rate,float_values,reason'
    pro = ts.pro_api()
    res = guard('top_list', dict(trade_date=trade_date, ts_code=shares),
                lambda trade_date, ts_code:
                pro.top_list(trade_date=trade_date, ts_code=ts_code, fields=fields))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: top_list with ts_code={shares}, '
                     f'trade_date={trade_date}, fields={fields}')
    return res


# Index Data
# ==================

def index_basic(ts_code: str = None,
                name: str = None,
                market: str = None,
                publisher: str = None,
                category: str = None,
                **_) -> pd.DataFrame:  # C 行附带 start/end，用不上
    """ 获取大盘指数的基本信息如名称代码等

    单次上限 8000 行(文档)。CSI 一个市场就超过 8000，按 category 分次拉(实测各类最多 3478)；
    任一次返回达到 8000 即报错，不静默截断。其他市场一次装下(SSE 208 / SZSE 485 / SW 950)。

    Parameters
    ----------
    ts_code: str
        指数代码
    name: str
        指数简称
    market: str, {'MSCI', 'CSI', 'SSE', 'SZSE', 'CICC', 'SW', 'OTH'}
        交易所或服务商(默认SSE)，包括：
        MSCI:    MSCI指数
        CSI:     中证指数
        SSE:     上交所指数
        SZSE:    深交所指数
        CICC:    中金指数
        SW:      申万指数
        OTH:     其他指数
    publisher: str, {'SW', 'SZSE', 'SSE', 'OTH'}
        发布商
    category: str
        指数类别

    Returns
    -------
    pd.DataFrame
        column          type    description
        ts_code	        str	    TS代码
        name	        str	    简称
        fullname	    str	    指数全称
        market	        str	    市场
        publisher	    str	    发布方
        index_type	    str	    指数风格
        category	    str	    指数类别
        base_date	    str	    基期
        base_point	    float	基点
        list_date	    str	    发布日期
        weight_rule	    str	    加权方式
        desc	        str	    描述
        exp_date	    str	    终止日期

    Examples
    --------
    >>> index_basic(market='SW')
    ts_code    name         market     publisher   category     base_date  base_point  \
     5         801010.SI    农林牧渔        SW申万       一级行业指数      19991230      1000.0
     6         801011.SI    林业Ⅱ          SW申万         二级行业指数  19991230      1000.0
     7         801012.SI    农产品加工      SW申万      二级行业指数  19991230      1000.0
     8         801013.SI    农业综合Ⅱ       SW申万      二级行业指数  19991230      1000.0
     9         801014.SI    饲料Ⅱ          SW申万       二级行业指数  19991230      1000.0
     10        801015.SI    渔业           SW申万       二级行业指数  19991230      1000.0
     11        801016.SI    种植业         SW申万      二级行业指数  19991230      1000.0
     12        801017.SI    畜禽养殖Ⅱ       SW申万       二级行业指数  20111010      1000.0
     13        801018.SI    动物保健Ⅱ       SW申万研     二级行业指数  19991230      1000.0
     14        801020.SI    采掘           SW申万     一级行业指数  19991230      1000.0
     15        801021.SI    煤炭开采Ⅱ       SW申万      二级行业指数  19991230      1000.0
     16        801022.SI    其他采掘Ⅱ       SW申万      二级行业指数  19991230      1000.0
     17        801023.SI    石油开采Ⅱ       SW申万      二级行业指数  19991230      1000.0
     18        801024.SI    采掘服务Ⅱ       SW申万      二级行业指数  19991230      1000.0
    """
    fields = 'ts_code, name, fullname, market, publisher, index_type, category, ' \
             'base_date, base_point, list_date, weight_rule, desc, exp_date'
    pro = ts.pro_api()
    pages, offset = [], 0   # offset 翻到空页取全(翻页实测稳定，越界返回空页)，页大小由接口默认，偏移按实际返回行数推进
    while True:
        page = guard('index_basic', dict(ts_code=ts_code, market=market), lambda ts_code, market:
                     pro.index_basic(ts_code=ts_code, name=name, market=market, publisher=publisher,
                                     category=category, fields=fields, offset=offset))
        if page.empty:
            break
        pages.append(page)
        offset += len(page)
    res = _concat_pages(pages, page)
    logger_core.info(f'Downloaded {len(res)} rows from tushare: index_basic with ts_code={ts_code}, '
                     f'name={name}, market={market}, publisher={publisher}, category={category}, fields={fields}')
    return res


# 'ths_index_basic':  # New, 同花顺概念和指数基本信息
def ths_index(ts_code: str = None,
              exchange: str = None,
              idx_type: str = None) -> pd.DataFrame:
    """ 获取同花顺概念和指数基本信息"""
    pro = ts.pro_api()
    res = guard('ths_index', dict(ts_code=ts_code, exchange=exchange),
                lambda ts_code, exchange:
                pro.ths_index(ts_code=ts_code, exchange=exchange, type=idx_type))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: ths_index with ts_code={ts_code}, '
                     f'exchange={exchange}, type={type}')
    return res


# 'sw_industry_basic':  # New, 申万行业分类
def index_classify(index_code: str = None,
                   level: str = None,
                   parent_code: str = None,
                   src: str = None, **_) -> pd.DataFrame:   # C 行附带 start/end，用不上
    """ 获取申万行业分类"""
    pro = ts.pro_api()
    pages, offset = [], 0   # offset 翻到空页取全(翻页实测稳定，越界返回空页)，页大小由接口默认
    while True:
        page = guard('index_classify', dict(ts_code=index_code), lambda ts_code:
                     pro.index_classify(index_code=ts_code, level=level, parent_code=parent_code, src=src,
                                        offset=offset))
        if page.empty:
            break
        pages.append(page)
        offset += len(page)
    res = _concat_pages(pages, page)
    logger_core.info(f'Downloaded {len(res)} rows from tushare: sw_industry with index_code={index_code}, '
                     f'level={level}, parent_code={parent_code}, src={src}')
    return res


def index_indicators(trade_date: str = None,
                     ts_code: str = None,
                     start: str = None,
                     end: str = None,
                     fields: str = None) -> pd.DataFrame:
    """ 大盘指数每日指标如市盈率等, 目前只提供上证综指，深证成指，上证50，中证500，中小板指，创业板指的每日指标数据
        支持两三种数据获取方式：
            1，给定特定的trade_date和index，获取当天的指定index的数据
            2，给定特定的trade_date，获取当天所有index的数据
            3，给定特定的index，并指定start和end，获取指定指数在历史区间中的每天的数据

    Parameters
    ----------
    trade_date: str, 交易日期 （格式：YYYYMMDD，比如20181018，下同）
    ts_code: str, TS代码
    start: str, 开始日期
    end: str, 结束日期
    fields: str, 输出数据字段，结果DataFrame的数据列名，用逗号分隔

    Returns
    -------
    DataFrame
        column          type    default description
        ts_code		    str	    Y	    TS代码
        trade_date	    str	    Y	    交易日期
        total_mv	    float	Y	    当日总市值（元）
        float_mv	        float	Y	    当日流通市值（元）
        total_share     float	Y	    当日总股本（股）
        float_share	    float	Y	    当日流通股本（股）
        free_share	    float	Y	    当日自由流通股本（股）
        turnover_rate	float	Y	    换手率
        turnover_rate_f	float	Y	    换手率(基于自由流通股本)
        pe		        float	Y	    市盈率
        pe_ttm		    float	Y	    市盈率TTM
        pb		        float	Y	    市净率

    Examples
    --------
    >>> index_indicators(trade_date='20181018', fields='ts_code,trade_date,turnover_rate,pe')
        ts_code  trade_date  turnover_rate     pe
    0  000001.SH   20181018           0.38  11.92
    1  000300.SH   20181018           0.27  11.17
    2  000905.SH   20181018           0.82  18.03
    3  399001.SZ   20181018           0.88  17.48
    4  399005.SZ   20181018           0.85  21.43
    5  399006.SZ   20181018           1.50  29.56
    6  399016.SZ   20181018           1.06  18.86
    7  399300.SZ   20181018           0.27  11.17
    """
    if fields is None:
        fields = 'ts_code,trade_date,turnover_rate,pe,pe_ttm,pb'
    pro = ts.pro_api()
    res = guard('index_dailybasic', dict(trade_date=trade_date, ts_code=ts_code, start=start, end=end),
                lambda trade_date, ts_code, start, end:
                pro.index_dailybasic(trade_date=trade_date, ts_code=ts_code, start_date=start, end_date=end,
                                     fields=fields))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: index_indicators with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}, fields={fields}')
    return res


# 'ths_index_daily':  # New, 同花顺行业指数日线行情!
def ths_daily(ts_code: str = None,
              trade_date: str = None,
              start: str = None,
              end: str = None) -> pd.DataFrame:
    """ 获取同花顺行业指数日线行情

    Parameters
    ----------
    ts_code: str, TS代码
    trade_date: str, 交易日期
    start: str, 开始日期
    end: str, 结束日期

    Returns
    -------
    pd.DataFrame
        column          type    default description
        ts_code	        str	    Y	    TS指数代码
        trade_date	    str	    Y	    交易日
        close	        float	Y	    收盘点位
        open	        float	Y	    开盘点位
        high	        float	Y	    最高点位
        low	            float	Y	    最低点位
        pre_close	    float	Y	    昨日收盘点
        avg_price	    float	Y	    平均价
        change	        float	Y	    涨跌点位
        pct_change	    float	Y	    涨跌幅
        vol	            float	Y	    成交量
        turnover_rate	float	Y	    换手率
        total_mv	    float	N	    总市值
        float_mv	    float	N	    流通市值
    """
    pro = ts.pro_api()
    res = guard('ths_daily', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.ths_daily(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: ths_daily with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


# 'ths_index_weight':  # New, 同花顺行业指数成分股权重!
def ths_member(ts_code: str = None,
               code: str = None) -> pd.DataFrame:
    """ 获取同花顺行业指数成分股权重

    Parameters
    ----------
    ts_code: str, TS代码
    code: str, 指数代码

    Returns
    -------
    pd.DataFrame
        column          type    default description
        ts_code	        str	    Y	    指数代码
        con_code	    str	    Y	    股票代码
        con_name	    str	    Y	    股票名称
        weight	        float	N	    权重(暂无)
        in_date	        str	    N	    纳入日期(暂无)
        out_date	    str	    N	    剔除日期(暂无)
        is_new	        str	    N	    是否最新Y是N否
    """
    pro = ts.pro_api()
    res = guard('ths_member', dict(ts_code=ts_code),
                lambda ts_code:
                pro.ths_member(ts_code=ts_code, con_code=code))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: ths_member with ts_code={ts_code}, code={code}')
    return res


# 'ci_index_daily':  # New, 中信指数日线行情!
def ci_daily(ts_code: str = None,
             trade_date: str = None,
             start: str = None,
             end: str = None) -> pd.DataFrame:
    """ 获取中信指数日线行情

    Parameters
    ----------
    ts_code: str, TS代码
    trade_date: str, 交易日期
    start: str, 开始日期
    end: str, 结束日期

    Returns
    -------
    pd.DataFrame
        column          type    default description
        ts_code	        str	    Y	    指数代码
        trade_date	    str	    Y	    交易日期
        open	        float	Y	    开盘点位
        low	            float	Y	    最低点位
        high	        float	Y	    最高点位
        close	        float	Y	    收盘点位
        pre_close	    float	Y	    昨日收盘点位
        change	        float	Y	    涨跌点位
        pct_change	    float	Y	    涨跌幅
        vol	            float	Y	    成交量（万股）
        amount	        float	Y	    成交额（万元）
    """
    pro = ts.pro_api()
    res = guard('ci_daily', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.ci_daily(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: ci_daily with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


# 'sw_index_daily':  # New, 申万指数日线行情!
def sw_daily(ts_code: str = None,
             trade_date: str = None,
             start: str = None,
             end: str = None) -> pd.DataFrame:
    """ 获取申万指数日线行情

    Parameters
    ----------
    ts_code: str, TS代码
    trade_date: str, 交易日期
    start: str, 开始日期
    end: str, 结束日期

    Returns
    -------
    pd.DataFrame
        column          type    default description
        ts_code	        str	    Y	    指数代码
        trade_date	    str	    Y	    交易日期
        name	        str	    Y	    指数名称
        open	        float	Y	    开盘点位
        low	            float	Y	    最低点位
        high	        float	Y	    最高点位
        close	        float	Y	    收盘点位
        change	        float	Y	    涨跌点位
        pct_change	    float	Y	    涨跌幅
        vol	            float	Y	    成交量（万股）
        amount	        float	Y	    成交额（万元）
        pe	            float	Y	    市盈率
        pb	            float	Y	    市净率
        float_mv	    float	Y	    流通市值（万元）
        total_mv	    float	Y	    总市值（万元）
    """
    pro = ts.pro_api()
    res = guard('sw_daily', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.sw_daily(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: sw_daily with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


# New, 全球指数日线行情!
def global_index_basic(ts_code: str = None, **_) -> pd.DataFrame:  # C 行附带 start/end，用不上
    """全球指数清单：不调接口，清单在 map 里，一次一只(tushare 的 index_basic 没有这几个)"""
    names = {'N225': '日经225', 'HKTECH': '恒生科技', 'SPX': '标普500', 'DJI': '道琼斯工业'}
    return pd.DataFrame({'ts_code': [ts_code], 'name': [names.get(ts_code)]}) if ts_code else pd.DataFrame()


def index_global(ts_code: str = None,
                 trade_date: str = None,
                 start: str = None,
                 end: str = None) -> pd.DataFrame:
    """ 获取全球指数日线行情

    Parameters
    ----------
    ts_code: str, TS代码
    trade_date: str, 交易日期
    start: str, 开始日期
    end: str, 结束日期

    Returns
    -------
    pd.DataFrame
        column          type    default description
        ts_code	        str	    Y	    TS指数代码
        trade_date	    str	    Y	    交易日
        open	        float	Y	    开盘点位
        close	        float	Y	    收盘点位
        high	        float	Y	    最高点位
        low	            float	Y	    最低点位
        pre_close	    float	Y	    昨日收盘点
        change	        float	Y	    涨跌点位
        pct_chg	        float	Y	    涨跌幅
        swing	        float	Y	    振幅
        vol	            float	Y	    成交量 （大部分无此项数据）单位万股(实测，与 FMP 同数)
        amount	        float	N	    成交额 （大部分无此项数据）
    """
    fields = 'ts_code,trade_date,open,close,high,low,pre_close,change,pct_chg,swing,vol,amount'   # amount 不请求就不返回
    pro = ts.pro_api()
    res = guard('index_global', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.index_global(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end, fields=fields))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: index_global with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


def composite(index: str = None,
              trade_date: str = None,
              start: str = None,
              end: str = None) -> pd.DataFrame:
    """ 获取各类指数成分和权重，月度数据 ，如需日度指数成分和权重，请联系 waditu@163.com

    Parameters
    ----------
    index: str, 指数代码 (二选一)
    trade_date: str, 交易日期 （二选一）
    start: str, 开始日期
    end: str, 结束日期

    Returns
    -------
    pd.DataFrame
        column      type    description
        index_code	str	    指数代码
        con_code	str	    成分代码
        trade_date	str	    交易日期
        weight	 	float	权重

    Examples
    --------
    >>> composite(index='399300.SZ', start='20180901', end='20180930')
    output:
            index_code   con_code trade_date  weight
        0    399300.SZ  000001.SZ   20180903  0.8656
        1    399300.SZ  000002.SZ   20180903  1.1330
        2    399300.SZ  000060.SZ   20180903  0.1125
        3    399300.SZ  000063.SZ   20180903  0.4273
        4    399300.SZ  000069.SZ   20180903  0.2010
        5    399300.SZ  000157.SZ   20180903  0.1699
        6    399300.SZ  000402.SZ   20180903  0.0816
    """
    pro = ts.pro_api()
    pages, offset = [], 0   # 一月一批，区间里可能只有一天，guard 证不了(DOWNLOAD_DESIGN #11)：offset 翻到空页取全(翻页实测稳定，越界返回空页)，偏移按实际返回行数推进
    while True:
        page = guard('index_weight', dict(ts_code=index), lambda ts_code:
                     pro.index_weight(index_code=ts_code, trade_date=trade_date, start_date=start, end_date=end, offset=offset))
        if page.empty:
            break
        pages.append(page)
        offset += len(page)
    res = _concat_pages(pages, page)
    logger_core.info(f'Downloaded {len(res)} rows from tushare: composite with index_code={index}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


# Funds Data
# =============


_FUND_BASIC_PAGE_SIZE = 15000


def fund_basic(market: str = None,
               status: str = None) -> pd.DataFrame:
    """ 获取基金列表

    Parameters
    ----------
    market: str, 交易市场: E场内 O场外（默认E）
    status: str, 存续状态 D摘牌 I发行 L上市中

    Returns
    -------
    pd.DataFrame
        column          type    default     description
        ts_code		    str	      Y	        基金代码
        name		    str	      Y	        简称
        management	    str	      Y	        管理人
        custodian	    str	      Y	        托管人
        fund_type	    str	      Y	        投资类型
        found_date	    str	      Y	        成立日期
        due_date	    str	      Y	        到期日期
        list_date	    str	      Y	        上市时间
        issue_date	    str	      Y	        发行日期
        delist_date	    str	      Y	        退市日期
        issue_amount	float	  Y	        发行份额(亿)
        m_fee		    float	  Y	        管理费
        c_fee		    float	  Y	        托管费
        duration_year	float	  Y	        存续期
        p_value		    float	  Y	        面值
        min_amount	    float	  Y	        起点金额(万元)
        exp_return	    float	  Y	        预期收益率
        benchmark	    str	      Y	        业绩比较基准
        status		    str	      Y	        存续状态D摘牌 I发行 L已上市
        invest_type	    str	      Y	        投资风格
        type		    str	      Y	        基金类型
        trustee		    str	      Y	        受托人
        purc_startdate	str	      Y	        日常申购起始日
        redm_startdate	str	      Y	        日常赎回起始日
        market		    str	      Y	        E场内O场外


    Examples
    --------
    >>> fund_basic(market='E')
    output:
            ts_code        	name         		management	custodian      fund_type 	found_date
        1     512850.SH    	中信建投北京50ETF     中信建投基金   招商银行       	股票型   	20180927
        2     168601.SZ    	汇安裕阳三年定期开放    汇安基金    	中国光大银行   	混合型   	20180927
        3     512860.SH    	华安中国A股ETF       	华安基金    	中国农业银行  	股票型   	20180927
        4     159960.SZ    	恒生国企     		    平安大华基金  中国银行       	股票型   	20180921
        5     501062.SH    	南方瑞合三年       	南方基金    	中国建设银行   	混合型   	20180906
        6     510600.SH    	沪50ETF     		申万菱信基金  中国工商银行    	股票型   	20180903
        7     501061.SH    	金选300C       		中金基金    	中国建设银行    	股票型   	20180830
        8     501060.SH    	金选300A       		中金基金    	中国建设银行 	    股票型   	20180830
        9     166802.SZ     浙商300       		浙商基金      华夏银行    	    股票型   	20180820
        ...                                     ...                                     ...
    """
    if market is None:
        market = 'E'
    pro = ts.pro_api()
    pages = []
    offset = 0
    while True:
        page = guard('fund_basic', dict(market=market),
                     lambda market:
                     pro.fund_basic(market=market, status=status, limit=_FUND_BASIC_PAGE_SIZE, offset=offset))
        pages.append(page)
        row_count = len(page)
        if row_count < _FUND_BASIC_PAGE_SIZE:
            break
        offset += row_count

    non_empty = [page for page in pages if not page.empty]
    if len(non_empty) > 1:
        res = pd.concat(non_empty, ignore_index=True)
    elif non_empty:
        res = non_empty[0].reset_index(drop=True)
    else:
        res = pages[0]

    logger_core.info(f'Downloaded {len(res)} rows from tushare: fund_basic with market={market}, '
                     f'status={status}')
    return res


def fund_net_value(ts_code: str = None,
                   nav_date: str = None,
                   market: str = None) -> pd.DataFrame:
    """ 获取公募基金净值数据

    Parameters
    ----------
    ts_code: str, TS基金代码 （二选一）如果可用，给出该基金的历史净值记录
    nav_date: str, 净值日期 （二选一）如果可用，给出该日期所有基金的净值记录
    market: str, 交易市场类型: E场内 O场外

    Returns
    -------
    pd.DataFrame
        column          type  default   description
        ts_code		    str	    Y	    TS代码
        nav_date	    str	    Y	    净值日期
        ann_date	    str	    Y      	公告日期
        unit_nav	    float	Y	    单位净值
        accum_nav	    float	Y	    累计净值
        accum_div	    float	Y   	累计分红
        net_asset	    float	Y   	资产净值
        total_netasset	float	Y   	合计资产净值
        adj_nav		    float	Y   	复权单位净值

    Examples
    --------
    >>> fund_net_value(ts_code='165509.SZ', fields='ts_code, adj_nav')
    output:
        ts_code   adj_nav
        0     165509.SZ  1.827306
        1     165509.SZ  1.811019
        2     165509.SZ  1.815905
        3     165509.SZ  1.801248
        4     165509.SZ  1.835449
        ...         ...       ...
    """
    pro = ts.pro_api()
    res = guard('fund_nav', dict(ts_code=ts_code, trade_date=nav_date, market=market),
                lambda ts_code, trade_date, market:
                pro.fund_nav(ts_code=ts_code, nav_date=trade_date, market=market))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: fund_net_value with ts_code={ts_code}, '
                     f'nav_date={nav_date}, market={market}')
    return res


# Futures & Options Data
# ===============


def future_basic(exchange: str = None,
                 future_type: str = None) -> pd.DataFrame:
    """ 获取期货合约列表数据

    Parameters
    ----------
    exchange: str, 交易所代码 CFFEX-中金所 DCE-大商所 CZCE-郑商所 SHFE-上期所 INE-上海国际能源交易中心
    future_type: str, 合约类型 (1 普通合约 2主力与连续合约 默认取全部)

    Returns
    -------
    pd.DataFrame
        column          type    default description
        ts_code		    str	    Y	    合约代码
        symbol		    str	    Y	    交易标识
        exchange	    str	    Y	    交易市场
        name		    str	    Y	    中文简称
        fut_code	    str	    Y	    合约产品代码
        multiplier	    float	Y	    合约乘数
        trade_unit	    str	    Y	    交易计量单位
        per_unit	    float	Y	    交易单位(每手)
        quote_unit	    str	    Y	    报价单位
        quote_unit_desc	str	    Y	    最小报价单位说明
        d_mode_desc	    str	    Y	    交割方式说明
        list_date	    str	    Y	    上市日期
        delist_date	    str	    Y	    最后交易日期
        d_month		    str	    Y	    交割月份
        last_ddate	    str	    Y	    最后交割日
        trade_time_desc	str	    N	    交易时间说明

    Examples
    --------
    >>> future_basic(exchange='DCE', fut_type='1')
    output:
                ts_code  symbol      name   list_date    delist_date
        0      P0805.DCE   P0805   棕榈油0805  20071029    20080516
        1      P0806.DCE   P0806   棕榈油0806  20071029    20080616
        2      P0807.DCE   P0807   棕榈油0807  20071029    20080714
        3      P0808.DCE   P0808   棕榈油0808  20071029    20080814
        4      P0811.DCE   P0811   棕榈油0811  20071115    20081114
        5      P0812.DCE   P0812   棕榈油0812  20071217    20081212
        ...
    """
    if exchange is None:
        exchange = 'CFFEX'
    fields = 'ts_code,symbol,name,fut_code,multiplier,trade_unit,per_unit,quote_unit,quote_unit_desc,d_mode_desc,' \
             'list_date,delist_date,d_month,last_ddate,trade_time_desc'
    pro = ts.pro_api()
    res = guard('fut_basic', dict(exchange=exchange),
                lambda exchange:
                pro.fut_basic(exchange=exchange, fut_type=future_type, fields=fields))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: future_basic with exchange={exchange}, '
                     f'fut_type={future_type}, fields={fields}')
    return res


# New, 期货合约映射表!
def fut_mapping(ts_code: str = None,
                trade_date: str = None,
                start: str = None,
                end: str = None) -> pd.DataFrame:
    """ 获取期货合约映射表

    Parameters
    ----------
    ts_code: str, 合约代码
    trade_date: str, 交易日期
    start: str, 开始日期
    end: str, 结束日期

    Returns
    -------
    pd.DataFrame
        column          type    default description
        ts_code	        str	    Y	    连续合约代码
        trade_date	    str	    Y	    起始日期
        mapping_ts_code	str	    Y	    期货合约代码
    """
    pro = ts.pro_api()
    res = guard('fut_mapping', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.fut_mapping(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: fut_mapping with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}')
    return res


def options_basic(exchange: str = None,
                  call_put: str = None) -> pd.DataFrame:
    """ 获取期权合约信息

    Parameters
    ----------
    exchange: str, 交易所代码 CFFEX-中金所 DCE-大商所 CZCE-郑商所 SHFE-上期所 INE-上海国际能源交易中心
    call_put: str, 期权类型

    Returns
    -------
    pd.DataFrame
        column          type    default description
        ts_code		    str	    Y   	TS代码
        exchange	    str 	Y   	交易市场
        name		    str 	Y   	合约名称
        per_unit	    str 	Y   	合约单位
        opt_code    	str 	Y   	标准合约代码
        opt_type    	str 	Y   	合约类型
        call_put    	str 	Y   	期权类型
        exercise_type	str 	Y   	行权方式
        exercise_price	float	Y   	行权价格
        s_month	    	str	    Y   	结算月
        maturity_date	str 	Y   	到期日
        list_price  	float	Y   	挂牌基准价
        list_date   	str 	Y   	开始交易日期
        delist_date 	str 	Y   	最后交易日期
        last_edate  	str 	Y   	最后行权日期
        last_ddate  	str 	Y   	最后交割日期
        quote_unit  	str 	Y   	报价单位
        min_price_chg	str 	Y   	最小价格波幅

    Examples
    --------
    >>> options_basic(exchange='DCE', fields='ts_code,name,exercise_type,list_date,delist_date')
    output:
                    ts_code                  name             exercise_type list_date delist_date
        0    M1707-C-2400.DCE  豆粕期权1707认购2400            美式  20170605    20170607
        1    M1707-P-2400.DCE  豆粕期权1707认沽2400            美式  20170605    20170607
        2    M1803-P-2550.DCE  豆粕期权1803认沽2550            美式  20170407    20180207
        3    M1707-C-2500.DCE  豆粕期权1707认购2500            美式  20170410    20170607
        4    M1707-P-2500.DCE  豆粕期权1707认沽2500            美式  20170410    20170607
        5    M1803-C-2550.DCE  豆粕期权1803认购2550            美式  20170407    20180207
    """
    fields = 'ts_code,exchange,name,per_unit,opt_code,opt_type,call_put,exercise_type,exercise_price,s_month,' \
             'maturity_date,list_price,list_date,delist_date,last_edate,last_ddate,quote_unit,min_price_chg'
    pro = ts.pro_api()
    res = guard('opt_basic', dict(exchange=exchange),
                lambda exchange:
                pro.opt_basic(exchange=exchange, call_put=call_put, fields=fields))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: options_basic with exchange={exchange}, '
                     f'call_put={call_put}, fields={fields}')
    return res


def future_daily(trade_date: str = None,
                 future: str = None,
                 exchange: str = None,
                 start: str = None,
                 end: str = None) -> pd.DataFrame:
    """ 期货日线行情数据

    trade_date: str, 交易日期
    future: str, 合约代码
    exchange: str, 交易所代码
    start: str, 开始日期
    end: str, 结束日期

    Returns
    -------
    pd.DataFrame
        column      type    default description
        ts_code		str	    Y	    TS合约代码
        trade_date	str	    Y	    交易日期
        pre_close	float	Y	    昨收盘价
        pre_settle	float	Y   	昨结算价
        open		loat	Y	    开盘价
        high		float	Y   	最高价
        low		    float	Y	    最低价
        close		float	Y	    收盘价
        settle		float	Y	    结算价
        change1		float	Y   	涨跌1 收盘价-昨结算价
        change2		float	Y   	涨跌2 结算价-昨结算价
        vol		    float	Y   	成交量(手)
        amount		float	Y   	成交金额(万元)
        oi		    float	Y   	持仓量(手)
        oi_chg		float	Y   	持仓量变化
        delv_settle	float	N   	交割结算价

    Examples
    --------
    >>> future_daily(ts_code='CU1811.SHF', start_date='20180101', end_date='20181113')
    output:
                ts_code trade_date  pre_close  pre_settle     open   ...  change2      vol     amount       oi  oi_chg
        0    CU1811.SHF   20181113    48900.0     49030.0  48910.0   ...   -200.0  17270.0  421721.70  16110.0 -6830.0
        1    CU1811.SHF   20181112    49270.0     49340.0  49130.0   ...   -310.0  27710.0  679447.85  22940.0 -7160.0
        2    CU1811.SHF   20181109    49440.0     49500.0  49340.0   ...   -160.0  22530.0  555910.15  30100.0 -4700.0
        3    CU1811.SHF   20181108    49470.0     49460.0  49600.0   ...     40.0  22290.0  551708.00  34800.0 -3530.0
        4    CU1811.SHF   20181107    49670.0     49630.0  49640.0   ...   -170.0  26850.0  664040.10  38330.0 -4560.0
        ..          ...        ...        ...         ...      ...   ...      ...      ...        ...      ...     ...
    """
    if (future is None) and (trade_date is None):
        raise ValueError(f'future code and trade date can not be both None, should provide at least one of them!')
    fields = 'ts_code,trade_date,pre_close,pre_settle,open,high,low,close,' \
             'settle,change1,change2,vol,amount,oi,oi_chg,delv_settle'
    pro = ts.pro_api()
    res = guard('fut_daily', dict(ts_code=future, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.fut_daily(ts_code=ts_code, exchange=exchange, trade_date=trade_date, start_date=start,
                              end_date=end, fields=fields))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: future_daily with trade_date={trade_date}, '
                     f'ts_code={future}, exchange={exchange}, start_date={start}, end_date={end}, fields={fields}')
    return res


# 'future_weekly':  # New, 期货周线行情!
def fut_weekly(ts_code: str = None,
               trade_date: str = None,
               start: str = None,
               end: str = None,
               exchange: str = None) -> pd.DataFrame:
    """ 获取期货周线行情

    Parameters
    ----------
    ts_code: str, TS代码
    trade_date: str, 交易日期
    start: str, 开始日期
    end: str, 结束日期
    exchange: str, 交易所代码

    Returns
    -------
    pd.DataFrame
        column      type    default description
        ts_code	    str	    Y	    期货代码
        trade_date	str	    Y	    交易日期
        freq	    str	    Y	    频率(周week,月month)
        open	    float	Y	    (周/月)开盘价
        high	    float	Y	    (周/月)最高价
        low	        float	Y	    (周/月)最低价
        close	    float	Y	    (周/月)收盘价
        pre_close	float	Y	    前一(周/月)收盘价
        settle	    float	Y	    (周/月)结算价
        pre_settle	float	Y	    前一(周/月)结算价
        vol	        float	Y	    (周/月)成交量(手)
        amount	    float	Y	    (周/月)成交金额(万元)
        oi	        float	Y	    (周/月)持仓量(手)
        oi_chg	    float	Y	    (周/月)持仓量变化
        exchange	str	    Y	    交易所
        change1	    float	Y	    (周/月)涨跌1 收盘价-昨结算价
        change2	    float	Y	    (周/月)涨跌2 结算价-昨结算价
    """
    pro = ts.pro_api()
    res = guard('fut_weekly_monthly', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.fut_weekly_monthly(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end,
                                       freq='week', exchange=exchange))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: fut_weekly with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}, exchange={exchange}')
    return res


# 'future_monthly':  # New, 期货月线行情!
def fut_monthly(ts_code: str = None,
                trade_date: str = None,
                start: str = None,
                end: str = None,
                exchange: str = None) -> pd.DataFrame:
    """ 获取期货周线行情

    Parameters
    ----------
    ts_code: str, TS代码
    trade_date: str, 交易日期
    start: str, 开始日期
    end: str, 结束日期
    exchange: str, 交易所代码

    Returns
    -------
    pd.DataFrame
        column      type    default description
        ts_code	    str	    Y	    期货代码
        trade_date	str	    Y	    交易日期
        freq	    str	    Y	    频率(周week,月month)
        open	    float	Y	    (周/月)开盘价
        high	    float	Y	    (周/月)最高价
        low	        float	Y	    (周/月)最低价
        close	    float	Y	    (周/月)收盘价
        pre_close	float	Y	    前一(周/月)收盘价
        settle	    float	Y	    (周/月)结算价
        pre_settle	float	Y	    前一(周/月)结算价
        vol	        float	Y	    (周/月)成交量(手)
        amount	    float	Y	    (周/月)成交金额(万元)
        oi	        float	Y	    (周/月)持仓量(手)
        oi_chg	    float	Y	    (周/月)持仓量变化
        exchange	str	    Y	    交易所
        change1	    float	Y	    (周/月)涨跌1 收盘价-昨结算价
        change2	    float	Y	    (周/月)涨跌2 结算价-昨结算价
    """
    pro = ts.pro_api()
    res = guard('fut_weekly_monthly', dict(ts_code=ts_code, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.fut_weekly_monthly(ts_code=ts_code, trade_date=trade_date, start_date=start, end_date=end,
                                       freq='month', exchange=exchange))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: fut_monthly with ts_code={ts_code}, '
                     f'trade_date={trade_date}, start_date={start}, end_date={end}, exchange={exchange}')
    return res


def options_daily(trade_date: str = None,
                  option: str = None,
                  exchange: str = None,
                  start: str = None,
                  end: str = None) -> pd.DataFrame:
    """ 获取期权日线行情

    Parameters
    ----------
    trade_date: str, 交易日期
    option: str, 合约代码
    exchange: str, 交易所代码
    start: str, 开始日期
    end: str, 结束日期

    Returns
    -------
    pd.DataFrame
        column      type    default description
        ts_code		str	    Y   	TS代码
        trade_date	str	    Y   	交易日期
        exchange	str	    Y   	交易市场
        pre_settle	float	Y   	昨结算价
        pre_close	float	Y   	前收盘价
        open		float	Y   	开盘价
        high		float	Y   	最高价
        low		    float	Y   	最低价
        close		float	Y   	收盘价
        settle		float	Y   	结算价
        vol		    float	Y   	成交量(手)
        amount		float	Y   	成交金额(万元)
        oi		    float	Y   	持仓量(手)

    Examples
    --------
    >>> options_daily(trade_date='20181212')
                  ts_code      trade_date exchange  pre_settle  pre_close     open  \
        0         10001313.SH   20181212      SSE      0.0311     0.0312    0.0355
        1         10001314.SH   20181212      SSE      0.0156     0.0157    0.0170
        2         10001315.SH   20181212      SSE      0.0073     0.0073    0.0076
        3         10001316.SH   20181212      SSE      0.0028     0.0028    0.0029
        4         10001317.SH   20181212      SSE      0.0015     0.0015    0.0015
        5         10001318.SH   20181212      SSE      0.0009     0.0009    0.0009

                 high       low     close    settle     vol       amount       oi
        0      0.0368    0.0293    0.0309    0.0307  3.8354  12614354.72  98882.0
        1      0.0190    0.0142    0.0150    0.0150  1.4472   2349332.88  79980.0
        2      0.0085    0.0060    0.0062    0.0062  1.0092    693117.76  72370.0
        3      0.0042    0.0024    0.0027    0.0027  0.5434    161072.24  55117.0
        4      0.0018    0.0012    0.0013    0.0013  0.4240     57989.19  61746.0
        5      0.0012    0.0008    0.0008    0.0008  0.2067     20700.88  37674.0
    """
    if option is None and trade_date is None:
        raise ValueError(f'one of future and trade_date should be given!')
    fields = 'ts_code,trade_date,pre_close,pre_settle,open,high,low,close,settle,vol,amount,oi'
    pro = ts.pro_api()
    res = guard('opt_daily', dict(ts_code=option, trade_date=trade_date, start=start, end=end),
                lambda ts_code, trade_date, start, end:
                pro.opt_daily(ts_code=ts_code, exchange=exchange, trade_date=trade_date, start_date=start,
                              end_date=end, fields=fields))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: options_daily with '
                     f'trade_date={trade_date}, ts_code={option}, exchange={exchange}, start_date={start}, '
                     f'end_date={end}, fields={fields}')
    return res


def shibor(date=None, start=None, end=None):
    """ 获取上海银行间同业拆借利率SHIBOR利率

    Parameters
    ----------
    date: str 利率日期
    start: str 开始日期
    end: str 结束日期

    Returns
    -------
    pd.DataFrame
        column  type    default     description
        date	str	    Y	        日期
        on	    float	Y	        隔夜
        1w	    float	Y	        1周
        2w	    float	Y	        2周
        1m	    float	Y	        1个月
        3m	    float	Y	        3个月
        6m	    float	Y	        6个月
        9m	    float	Y	        9个月
        1y	    float	Y	        1年

    Examples
    --------
    >>> df = shibor(start='20180101', end='20181101')
                 date      on      1w      2w      1m      3m      6m      9m      1y
        0    20181101  2.5470  2.6730  2.6910  2.6960  2.9760  3.2970  3.5040  3.5500
        1    20181031  2.3700  2.7150  2.7300  2.6890  2.9630  3.2980  3.5040  3.5500
        2    20181030  1.5660  2.5980  2.6400  2.6630  2.9570  3.2950  3.5010  3.5500
        3    20181029  1.8520  2.6090  2.6510  2.6720  2.9580  3.2970  3.5020  3.5500
        4    20181026  2.0670  2.6180  2.6500  2.6730  2.9520  3.2970  3.5020  3.5500
        5    20181025  2.2150  2.6300  2.6510  2.6750  2.9480  3.2970  3.5050  3.5520
        6    20181024  2.3930  2.6310  2.6530  2.6750  2.9240  3.2960  3.4980  3.5440
        7    20181023  2.4510  2.6350  2.6530  2.6720  2.9030  3.2890  3.4880  3.5320
        8    20181022  2.4750  2.6320  2.6500  2.6630  2.8710  3.2770  3.4710  3.5160
        9    20181019  2.4450  2.6220  2.6480  2.6550  2.8420  3.2670  3.4560  3.5070
        10   20181018  2.4270  2.6110  2.6370  2.6510  2.8320  3.2600  3.4530  3.5040
        11   20181017  2.3530  2.6040  2.6320  2.6510  2.8180  3.2540  3.4500  3.5050
        12   20181016  2.3730  2.6030  2.6330  2.6580  2.8000  3.2530  3.4500  3.5050
        13   20181015  2.3770  2.6120  2.6370  2.6680  2.8010  3.2530  3.4510  3.5050
        14   20181012  2.4390  2.6150  2.6440  2.6820  2.8000  3.2500  3.4530  3.5050
        15   20181011  2.3600  2.6110  2.6500  2.6920  2.8010  3.2510  3.4550  3.5060
        16   20181010  2.3980  2.6180  2.6730  2.7050  2.8100  3.2530  3.4590  3.5020
        17   20181009  2.5020  2.6330  2.7030  2.7340  2.8160  3.2580  3.4640  3.5040
        18   20181008  2.5360  2.6570  2.7660  2.7810  2.8360  3.2690  3.4760  3.5120
        19   20180930  2.6530  2.7660  3.4730  2.8020  2.8470  3.2870  3.4890  3.5210
        20   20180929  2.0730  2.7830  3.3100  2.8020  2.8460  3.2850  3.4890  3.5210
    """
    pro = ts.pro_api()
    res = guard('shibor', dict(trade_date=date, start=start, end=end),
                lambda trade_date, start, end:
                pro.shibor(date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: shibor with date={date}, '
                     f'start_date={start}, end_date={end}')
    return res


def hibor(date=None, start=None, end=None):
    """ 获取HIBOR (Hongkong InterBank Offered Rate)，香港银行同行业拆借利率

    Parameters
    ----------
    date: str 利率日期
    start: str 开始日期
    end: str 结束日期

    Returns
    -------
    pd.DataFrame
        column  type    default     description
        date	str	    Y	        日期
        on	    float	Y	        隔夜
        1w	    float	Y	        1周
        2w	    float	Y	        2周
        1m	    float	Y	        1个月
        2m	    float	Y	        2个月
        3m	    float	Y	        3个月
        6m	    float	Y	        6个月
        12m	    float	Y	        12个月

    Examples
    --------
    >>> df = hibor(start='20180101', end='20181101')
             date       on       1w       2w       1m       2m       3m       6m      12m
    0    20181130  1.52500  1.10125  1.08000  1.20286  1.83030  2.03786  2.32821  2.65929
    1    20181129  0.76143  0.95643  1.01036  1.12357  1.80493  2.01018  2.31643  2.65500
    2    20181128  0.66786  0.95607  0.99929  1.10964  1.77104  1.97643  2.30143  2.65643
    3    20181127  0.71357  0.95536  0.99786  1.09321  1.76321  1.98351  2.30374  2.65571
    4    20181126  0.68821  0.92821  0.99107  1.08214  1.75161  1.97742  2.29957  2.65446
    5    20181123  0.68571  0.84000  0.91036  1.08214  1.75304  1.97591  2.30088  2.65375
    6    20181122  0.47161  0.59750  0.76750  1.01214  1.73125  1.96500  2.29250  2.64750
    7    20181121  0.36893  0.56571  0.74429  0.98929  1.71071  1.96569  2.29286  2.64618
    8    20181120  0.38964  0.58214  0.75464  1.01107  1.70839  1.96571  2.28893  2.63946
    9    20181119  0.39672  0.59893  0.77464  1.04143  1.71143  1.96643  2.28643  2.63960
    10   20181116  0.44429  0.60321  0.75214  1.04429  1.71500  1.96750  2.28893  2.64321
    11   20181115  0.39179  0.63571  0.77857  1.04627  1.71722  1.97607  2.28697  2.64286
    12   20181114  0.34571  0.64026  0.78821  1.06393  1.72875  2.00000  2.29554  2.64857
    13   20181113  0.59232  0.82643  0.91643  1.09286  1.77786  2.06920  2.30982  2.66286
    14   20181112  0.53571  0.75419  0.83321  1.03536  1.75734  2.08286  2.29929  2.65607
    15   20181109  0.51571  0.75393  0.83321  1.03464  1.76018  2.08179  2.30283  2.65857
    16   20181108  0.60536  0.75293  0.85179  1.03357  1.75866  2.08107  2.29907  2.65357
    17   20181107  0.58071  0.72679  0.83107  1.04714  1.74804  2.08467  2.30446  2.65596
    18   20181106  0.48714  0.67750  0.78786  1.02536  1.72821  2.08071  2.30589  2.65464
    19   20181105  0.44929  0.68500  0.80214  1.04321  1.72500  2.08179  2.31941  2.65857
    20   20181102  0.45571  0.73542  0.87679  1.10536  1.73732  2.10018  2.33276  2.65857
    """
    pro = ts.pro_api()
    res = guard('hibor', dict(trade_date=date, start=start, end=end),
                lambda trade_date, start, end:
                pro.hibor(date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: hibor with date={date}, '
                     f'start_date={start}, end_date={end}')
    return res


def libor(date=None, start=None, end=None, currency=None):
    """ 获取上海银行间同业拆借利率SHIBOR利率

    Parameters
    ----------
    date: str 利率日期
    start: str 开始日期
    end: str 结束日期
    currency: str 货币种类，包含：USD美元 EUR欧元 JPY日元 GBP英镑 CHF瑞郎，默认USD

    Returns
    -------
    pd.DataFrame
        column  type    default     description
        date	str	    Y	        日期
        curr    str     Y           货币
        on	    float	Y	        隔夜
        1w	    float	Y	        1周
        1m	    float	Y	        1个月
        2m	    float	Y	        2个月
        3m	    float	Y	        3个月
        6m	    float	Y	        6个月
        12m	    float	Y	        1年

    Examples
    --------
    >>> df = libor(start='20180101', end='20181101')
         date     curr_type       on       1w       1m       2m       3m       6m       12m
    0    20181130       USD  2.17750  2.22131  2.34694  2.51006  2.73613  2.89463   3.12025
    1    20181129       USD  2.18275  2.22881  2.34925  2.51125  2.73813  2.88519   3.11869
    2    20181128       USD  2.18250  2.22450  2.34463  2.49500  2.70663  2.88663   3.13413
    3    20181127       USD  2.17850  2.23494  2.34931  2.49900  2.70600  2.88444   3.13075
    4    20181126       USD  2.18300  2.21900  2.33675  2.49525  2.70681  2.89275   3.12838
    5    20181123       USD  2.17700  2.22188  2.32188  2.49538  2.69119  2.88625   3.12075
    6    20181122       USD      NaN  2.22213  2.31488  2.48013  2.68925  2.88725   3.10950
    7    20181121       USD  2.18050  2.22100  2.31513  2.47313  2.67694  2.88588   3.11038
    8    20181120       USD  2.17288  2.21638  2.30550  2.45850  2.65313  2.86325   3.09713
    9    20181119       USD  2.18075  2.21725  2.30025  2.45769  2.64581  2.86575   3.10738
    10   20181116       USD  2.17538  2.21225  2.30088  2.45213  2.64450  2.86263   3.12363
    11   20181115       USD  2.17938  2.21125  2.30250  2.44913  2.64000  2.86019   3.11838
    12   20181114       USD  2.17575  2.20963  2.31038  2.44531  2.62900  2.86344   3.12963
    13   20181113       USD  2.17788  2.21613  2.30650  2.44413  2.61613  2.85500   3.13206
    14   20181112       USD      NaN  2.21550  2.30663  2.44525  2.61413  2.85538   3.13475
    15   20181109       USD  2.17500  2.21913  2.31438  2.45513  2.61813  2.85800   3.14413
    16   20181108       USD  2.17988  2.21619  2.31844  2.45863  2.61463  2.85763   3.14075
    17   20181107       USD  2.17725  2.21588  2.31531  2.44550  2.60113  2.84350   3.12513
    18   20181106       USD  2.17663  2.21138  2.31688  2.42863  2.59125  2.84150   3.11638
    19   20181105       USD  2.17525  2.21425  2.31600  2.42950  2.58925  2.83575   3.11688
    20   20181102       USD  2.17463  2.21400  2.31788  2.42625  2.59238  2.82888   3.10488

    """
    pro = ts.pro_api()
    res = guard('libor', dict(trade_date=date, start=start, end=end),
                lambda trade_date, start, end:
                pro.libor(date=trade_date, start_date=start, end_date=end, currency=currency))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: libor with date={date}, '
                     f'start_date={start}, end_date={end}, currency={currency}')
    return res


def wz_index(date=None, start=None, end=None):
    """ 获取温州民间借贷利率指数"""
    pro = ts.pro_api()
    res = guard('wz_index', dict(trade_date=date, start=start, end=end),
                lambda trade_date, start, end:
                pro.wz_index(date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: wz_index with date={date}, '
                     f'start_date={start}, end_date={end}')
    return res


def gz_index(date=None, start=None, end=None):
    """ 获取广州民间借贷利率指数"""
    pro = ts.pro_api()
    res = guard('gz_index', dict(trade_date=date, start=start, end=end),
                lambda trade_date, start, end:
                pro.gz_index(date=trade_date, start_date=start, end_date=end))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: gz_index with date={date}, '
                     f'start_date={start}, end_date={end}')
    return res


def cn_gdp(quarter=None, start=None, end=None):
    """ 获取中国国内生产总值"""
    fields = 'quarter,gdp,gdp_yoy,pi,pi_yoy,si,si_yoy,ti,ti_yoy'
    pro = ts.pro_api()
    res = guard('cn_gdp', dict(quarter=quarter, start=start, end=end),
                lambda quarter, start, end:
                pro.cn_gdp(q=quarter, start_q=start, end_q=end, fields=fields))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: cn_gdp with quarter={quarter}')
    return res


def cn_cpi(month=None, start=None, end=None):
    """ 获取中国居民消费价格指数"""
    fields = "month, nt_val, nt_yoy, nt_mom, nt_accu, town_val, town_yoy, " \
             "town_mom, town_accu, cnt_val, cnt_yoy, cnt_mom, cnt_accu"
    pro = ts.pro_api()
    res = guard('cn_cpi', dict(month=month, start=start, end=end),
                lambda month, start, end:
                pro.cn_cpi(m=month, start_m=start, end_m=end, fields=fields))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: cn_cpi with start_m={start}, end_m={end}')
    return res


def cn_ppi(month=None, start=None, end=None):
    """ 获取中国工业品出厂价格指数"""
    fields = "month, ppi_yoy, ppi_mp_yoy, ppi_mp_qm_yoy, ppi_mp_rm_yoy, ppi_mp_p_yoy, ppi_cg_yoy, ppi_cg_f_yoy, " \
             "ppi_cg_c_yoy, ppi_cg_adu_yoy, ppi_cg_dcg_yoy, ppi_mom, ppi_mp_mom, ppi_mp_qm_mom, ppi_mp_rm_mom, " \
             "ppi_mp_p_mom, ppi_cg_mom, ppi_cg_f_mom, ppi_cg_c_mom, ppi_cg_adu_mom, ppi_cg_dcg_mom, ppi_accu, " \
             "ppi_mp_accu, ppi_mp_qm_accu, ppi_mp_rm_accu, ppi_mp_p_accu, ppi_cg_accu, ppi_cg_f_accu, ppi_cg_c_accu, " \
             "ppi_cg_adu_accu, ppi_cg_dcg_accu"
    pro = ts.pro_api()
    res = guard('cn_ppi', dict(month=month, start=start, end=end),
                lambda month, start, end:
                pro.cn_ppi(m=month, start_m=start, end_m=end, fields=fields))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: cn_ppi with start_m={start}, end_m={end}')
    return res


def cn_money(month=None, start=None, end=None):
    """ 获取中国货币供应量"""
    fields = "month, m0, m0_yoy, m0_mom, m1, m1_yoy, m1_mom, m2, m2_yoy, m2_mom"
    pro = ts.pro_api()
    res = guard('cn_m', dict(month=month, start=start, end=end),
                lambda month, start, end:
                pro.cn_m(m=month, start_m=start, end_m=end, fields=fields))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: cn_money_supply with start_m={start}, end_m={end}')
    return res


def cn_sf(month=None, start=None, end=None):
    """ 获取中国社会融资规模"""
    fields = "month, inc_month, inc_cumval, stk_endval"
    pro = ts.pro_api()
    res = guard('sf_month', dict(month=month, start=start, end=end),
                lambda month, start, end:
                pro.sf_month(m=month, start_m=start, end_m=end, fields=fields))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: cn_social_fin with start_m={start}, end_m={end}')
    return res


def cn_pmi(month=None, start=None, end=None):
    """ 获取中国采购经理指数"""
    fields = "month, pmi010000, pmi010100, pmi010200, pmi010300, pmi010400, pmi010401, pmi010402, pmi010403, " \
             "pmi010500, pmi010501, pmi010502, pmi010503, pmi010600, pmi010601, pmi010602, pmi010603, pmi010700, " \
             "pmi010701, pmi010702, pmi010703, pmi010800, pmi010801, pmi010802, pmi010803, pmi010900, pmi011000, " \
             "pmi011100, pmi011200, pmi011300, pmi011400, pmi011500, pmi011600, pmi011700, pmi011800, pmi011900, " \
             "pmi012000, pmi020100, pmi020101, pmi020102, pmi020200, pmi020201, pmi020202, pmi020300, pmi020301, " \
             "pmi020302, pmi020400, pmi020401, pmi020402, pmi020500, pmi020501, pmi020502, pmi020600, pmi020601, " \
             "pmi020602, pmi020700, pmi020800, pmi020900, pmi021000, pmi030000"
    pro = ts.pro_api()
    res = guard('cn_pmi', dict(month=month, start=start, end=end),
                lambda month, start, end:
                pro.cn_pmi(m=month, start_m=start, end_m=end, fields=fields))
    logger_core.info(f'Downloaded {len(res)} rows from tushare: cn_pmi with start_m={start}, end_m={end}')
    return res


def report_rc(ts_code: str = None,
              report_date: str = None,
              start: str = None,
              end: str = None,
              fields: [str, list] = None) -> pd.DataFrame:
    """ 获取券商(卖方)每日研报盈利预测数据(report_rc)，数据从2010年开始。

    ts_code: 股票代码，一次只读一只；不传则按 report_date 区间拉全市场
    report_date: optional 研报发布日 YYYYMMDD
    start: optional 研报发布开始日期 YYYYMMDD(按 report_date 过滤)
    end: optional 研报发布结束日期 YYYYMMDD
    """
    if fields is None:
        fields = ('ts_code,report_date,org_name,quarter,name,report_title,report_type,'
                  'classify,author_name,op_rt,op_pr,tp,np,eps,pe,rd,roe,ev_ebitda,'
                  'rating,max_price,min_price')
    pro = ts.pro_api()
    if not ts_code and report_date is None and start and end:
        # 全市场(C 行)：逐天按 report_date 时点请求，offset 翻到空页取全(翻页实测稳定，越界返回空页)，页大小由接口默认，
        # 偏移按实际返回行数推进；单天可超过单次上限(2023-08-29 共 5172 行)，按区间交给 guard 切不开
        start, end = (regulate_date_format(d, force_format='%Y%m%d') for d in (start, end))
        pages = []
        for day in pd.date_range(pd.to_datetime(start), pd.to_datetime(end)).strftime('%Y%m%d'):
            offset = 0
            while True:
                page = guard('report_rc', dict(trade_date=day), lambda trade_date:
                             pro.report_rc(report_date=trade_date, offset=offset, fields=fields))
                if page.empty:
                    break
                pages.append(page)
                offset += len(page)
        non_empty = [page.dropna(axis=1, how='all') for page in pages]   # 全空列不参与 concat(FutureWarning)
        res = pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame(columns=fields.split(','))
    else:
        res = guard('report_rc', dict(ts_code=ts_code, trade_date=report_date, start=start, end=end),
                    lambda ts_code, trade_date, start, end:
                    pro.report_rc(ts_code=ts_code, report_date=trade_date, start_date=start, end_date=end, fields=fields))
    # 主键 (ts_code, report_date, org_name, quarter) 任一为空则无法入库(MySQL 主键非空);
    # 这类行多为未标预测报告期的研报，对一致预期无用，直接丢弃
    res = res.dropna(subset=['ts_code', 'report_date', 'org_name', 'quarter'])
    # 2026-08 起 tushare 把年度预测标成最新财报的季度(中报后 Q2、三季报后 Q3)：同一份研报某年没有 Q4、只有一条 Q1~Q3 的
    # 是年度预测，改标 Q4；有 Q4 的那一年 Q1~Q3 是真的季度(累计)预测，照存
    year = res['quarter'].str[:4]
    group = res.groupby(['ts_code', 'report_date', 'org_name', year])['quarter']
    no_q4 = ~group.transform(lambda s: s.str.endswith('Q4').any())
    single = group.transform('size') == 1
    if (no_q4 & ~single).any():
        warnings.warn(f'tushare report_rc: {int((no_q4 & ~single).sum())} rows in report-years with several quarters '
                      f'but no Q4, labels kept')
    res.loc[no_q4 & single, 'quarter'] = year[no_q4 & single] + 'Q4'
    # 财年、期别和累计标记：季度照原样，Q4 是年度预测记 Y；预测值同财报一样是年初累计
    res = res.assign(fiscal_year=year, period=res['quarter'].str[4:].map({'Q1': 'Q1', 'Q2': 'Q2', 'Q3': 'Q3', 'Q4': 'Y'}),
                     cumulative=1, currency='CNY')
    dirty = res['period'].isna()
    if dirty.any():
        warnings.warn(f'tushare report_rc: dropped {int(dirty.sum())} rows with unknown quarter '
                      f'({sorted(set(res.loc[dirty, "quarter"]))[:5]})')
        res = res[~dirty]
    logger_core.info(f'downloaded {len(res)} rows of data from tushare'
                     f' table report_rc with ts_code={ts_code}, start_date={start}, end_date={end}')
    return res


def estimates(ts_code=None, start=None, end=None, **_):
    """A股券商一致预期(tushare 源): report_rc → estimates 稀疏时点 change-log。
    返回该股去重后的 change-log df,交 channel 走正常管线写库(进度条按标的可见)。
    依赖本地 report_rc(请先单独 refill report_rc)。"""
    if ts_code is None:
        return pd.DataFrame()
    from .us_estimates_db import AEstimateDatabase
    return AEstimateDatabase().build(ts_code, start_date=start, end_date=end)
