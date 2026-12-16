"""取值器：qteasy 对外取数的接口。只把时间参数换算成 read_table_data 的取数范围，原样返回；设计见 docs/FETCH_DESIGN.md"""
import re

import pandas as pd

from qteasy.datatables import TABLE_MASTERS, get_built_in_table_schema
from qteasy.utilfuncs import annual_end_of, calendar_quarter

FIRST, LAST = '19000101', '21001231'   # 只给一头时补另一头：read_table_data 两头都有才按日期筛
SPAN = 15   # 财报按季取时前后各多读的月数：该季的行最晚在季末后 2.5 个月，所属年报再晚 11 个月或早 12 个月(annual_end_of)


def fetch(table, symbols, start=None, end=None, period=None) -> pd.DataFrame:
    """读一张表：symbols 为代码或代码列表(None 为全部)；时间用 start/end('YYYYMMDD'，可只给一头)或 period 二选一。

    period 按表：财报(主键含 end_date、period)只收日历季度 '2025Q3'，按 calendar_quarter 归季；
    月度表(主键含 month)只收 '202501'；其他表只用 start/end。
    返回 read_table_data 的原样结果。
    """
    if table not in TABLE_MASTERS:
        raise KeyError(f'fetch: unknown table {table}')
    if period is not None and (start is not None or end is not None):
        raise ValueError('fetch: give start/end or period, not both')
    from qteasy import QT_DATA_SOURCE as ds
    _, _, pk, pk_dtypes = get_built_in_table_schema(table)

    if period is None:
        if start is None and end is None:
            return ds.read_table_data(table, shares=symbols)
        start, end = start or FIRST, end or LAST
        if 'datetime' in pk_dtypes:   # 分钟线：end 当天整天
            end = f'{pd.to_datetime(end):%Y-%m-%d} 23:59:59'
        return ds.read_table_data(table, shares=symbols, start=start, end=end)

    if 'month' in pk:
        if not re.fullmatch(r'\d{4}(0[1-9]|1[0-2])', period):
            raise ValueError(f"fetch: {table} takes period like '202501', got {period!r}")
        return ds.read_table_data(table, shares=symbols, start=period + '01', end=period + '01')

    if not {'end_date', 'period'} <= set(pk):
        raise ValueError(f'fetch: {table} takes start/end only, not period')
    if not re.fullmatch(r'\d{4}Q[1-4]', period):
        raise ValueError(f"fetch: {table} takes period like '2025Q3', got {period!r}")
    first = pd.Timestamp(int(period[:4]), 3 * int(period[5]) - 2, 1)
    df = ds.read_table_data(table, shares=symbols,
                            start=f'{first - pd.DateOffset(months=SPAN):%Y%m%d}',
                            end=f'{first + pd.DateOffset(months=3 + SPAN):%Y%m%d}')
    if df.empty:
        return df
    rows = df.index.to_frame(index=False)
    quarters = calendar_quarter(rows['end_date'], annual_end_of(rows, rows))
    return df[(quarters == period).to_numpy()]
