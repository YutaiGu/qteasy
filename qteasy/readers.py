"""读取函数(API_DESIGN.md 的 L4)：qteasy 对外给数，本机脚本和 API 调同一个。数据规则只在这里一处：
按 basic 拼代码(read_security_data)、按表定义的列种类(datatables.get_table_kinds)换单位、口径、币种。"""
import re

import pandas as pd

from qteasy.datatables import get_built_in_table_schema, get_table_kinds
from qteasy.utilfuncs import later_factor, to_currency

FIRST, LAST = '19000101', '21001231'
MARKET_CURRENCY = {'cn': 'CNY', 'hk': 'HKD', 'us': 'USD', 'us_fund': 'USD'}
EVENT_TABLES = ['stock_indicator', 'hk_stock_indicator', 'us_stock_indicator',
                'split', 'dividend', 'allotment', 'equity_change',
                'hk_split', 'hk_dividend', 'hk_allotment', 'hk_spinoff', 'hk_equity_change',
                'us_split', 'us_dividend', 'us_spinoff', 'us_allotment', 'us_equity_change',
                'us_fund_dividend', 'us_fund_split',
                'stock_adj_factor', 'hk_stock_adj_factor', 'us_stock_adj_factor', 'us_fund_adj_factor']
DROP = ['split_factor']   # 入库换算用的记账列，读出来已是原始值


def events(symbols, table, start=None, end=None, adjust='original', currency=None) -> pd.DataFrame:
    """事件和每日指标：一张表、几只证券、一段日期。
    symbols：代码或代码列表；start/end：YYYYMMDD，两端包含，按表的日期主键(ex_date / change_date / trade_date)，可只给一头。
    adjust：'original' 当天的值；'latest' 股数 × F、每股 ÷ F，按之后的拆股、配股换到今天(基金只有拆股)。
    currency：None 不换(各行按自己的币种，没有币种列的是市场币种)；传了就把每股金额、金额换成它(utilfuncs.to_currency)，
    currency 列改成它；没有汇率的置空。单位：股数为股，金额为元，百分比为小数。返回表定义的列(去掉 split_factor)，
    ts_code 标成请求的代码。"""
    if table not in EVENT_TABLES:
        raise ValueError(f'events 的表可选 {EVENT_TABLES}：{table}')
    if adjust not in ('original', 'latest'):
        raise ValueError(f"adjust 只能是 'original' 或 'latest'：{adjust}")
    if currency is not None and not re.fullmatch(r'[A-Z]{3}', currency):
        raise ValueError(f'currency 是三个大写字母的币种代码：{currency}')
    from qteasy import QT_DATA_SOURCE as ds
    columns, _, primary_key, pk_dtypes = get_built_in_table_schema(table)
    date = next(k for k, t in zip(primary_key, pk_dtypes) if t == 'date')
    frame = ds.read_security_data(table, shares=symbols, start=_day(start or FIRST), end=_day(end or LAST),
                                  primary_key_in_index=False, relabel=True)
    columns = [c for c in columns if c not in DROP]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame = frame[[c for c in columns if c in frame.columns]].reset_index(drop=True)
    kinds = {c: v for c, v in get_table_kinds(table).items() if c in frame.columns}
    for column, (kind, unit) in kinds.items():
        frame[column] = pd.to_numeric(frame[column], errors='coerce') * (0.01 if kind == 'pct' else unit)
    frame[date] = pd.to_datetime(frame[date])
    market = _market(table)
    if adjust == 'latest':
        factor = later_factor(frame['ts_code'], frame[date], market, 'A' if market == 'us_fund' else 'AE')
        for column, (kind, _) in kinds.items():
            if kind == 'share':
                frame[column] = frame[column] * factor
            elif kind in ('per_share', 'per_share_qty'):
                frame[column] = frame[column] / factor
    if currency is not None:
        source = frame['currency'] if 'currency' in frame.columns else MARKET_CURRENCY[market]
        for column, (kind, _) in kinds.items():
            if kind in ('per_share', 'money'):
                frame[column] = to_currency(frame[column], source, frame[date], currency)
        frame['currency'] = currency
    return frame


def _market(table: str) -> str:
    """表 → 市场(later_factor 的 market、没有币种列时的币种)"""
    if table.startswith('us_fund_'):
        return 'us_fund'
    return 'hk' if table.startswith('hk_') else 'us' if table.startswith('us_') else 'cn'


def _day(value) -> str:
    return pd.Timestamp(value).strftime('%Y%m%d')
