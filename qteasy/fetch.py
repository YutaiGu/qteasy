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


def fetch_page(table, symbols=None, start=None, end=None, after=None, limit=50_000) -> pd.DataFrame:
    """按主键顺序读一页(游标分页)：主键 > after 的前 limit 行，数据库只返回这一页。fetch 不变，这是另加的。

    symbols 筛代码列(主键里第一个文字列)，代码或代码列表；start/end 筛日期列(主键里第一个日期列，两端包含，可只给一头，
    'YYYYMMDD'；分钟表的 end 只给日期时取到当天 23:59:59，给到时刻时按时刻)。after 是上一页最后一行的主键值(按主键
    列的顺序)，None 为第一页。主键唯一且按主键排序，所以各页不重不漏不乱；返回行数 < limit 说明到底了。
    返回同 read_table_data：主键为索引。
    """
    from qteasy import QT_DATA_SOURCE as ds
    from qteasy.database import set_primary_key_index

    if not isinstance(limit, int) or limit <= 0:
        raise ValueError(f'fetch_page: limit must be a positive int, got {limit!r}')
    pk, pk_dtypes, where, data = _page_filter(table, symbols, start, end)
    if after is not None:
        after = [_sql_value(v) for v in after]
        if len(after) != len(pk):
            raise ValueError(f'fetch_page: after needs {len(pk)} values {pk}, got {len(after)}')
        # (k1, k2, ...) > (v1, v2, ...) 展开成 OR：MySQL 对展开式走主键范围扫描，行比较写法不走
        ors = [' AND '.join([f'`{k}` = %s' for k in pk[:i]] + [f'`{pk[i]}` > %s']) for i in range(len(pk))]
        where.append('(' + ' OR '.join(f'({o})' for o in ors) + ')')
        data += [v for i in range(len(pk)) for v in after[:i + 1]]
    order = ', '.join(f'`{k}`' for k in pk)
    sql = f'SELECT * FROM `{table}`' + (f' WHERE {" AND ".join(where)}' if where else '') + f' ORDER BY {order} LIMIT {limit}'
    res, cursor = ds._db_execute_one(sql, tuple(data), return_cursor=True)
    df = pd.DataFrame(res, columns=[c[0] for c in cursor.description])
    if df.empty:
        return df
    set_primary_key_index(df, pk, pk_dtypes)
    return df


def fetch_bounds(table, symbols=None, start=None, end=None) -> tuple:
    """fetch_page 同样筛选条件下的 (总行数, 最后一行的主键值)；没有行时为 (0, None)。分页前定范围、翻完核对行数用。"""
    from qteasy import QT_DATA_SOURCE as ds

    pk, _, where, data = _page_filter(table, symbols, start, end)
    clause = f' WHERE {" AND ".join(where)}' if where else ''
    rows = ds._db_execute_one(f'SELECT COUNT(*) FROM `{table}`{clause}', tuple(data))[0][0]
    if not rows:
        return 0, None
    order = ', '.join(f'`{k}` DESC' for k in pk)
    last = ds._db_execute_one(f'SELECT {", ".join(f"`{k}`" for k in pk)} FROM `{table}`{clause} ORDER BY {order} LIMIT 1',
                              tuple(data))[0]
    return rows, tuple(last)


def _page_filter(table, symbols, start, end):
    """fetch_page / fetch_bounds 共用：主键、WHERE 条件和参数(值一律走参数，不拼进 SQL)"""
    from qteasy.utilfuncs import str_to_list

    if table not in TABLE_MASTERS:
        raise KeyError(f'fetch_page: unknown table {table}')
    _, _, pk, pk_dtypes = get_built_in_table_schema(table)
    where, data = [], []
    if symbols is not None:
        codes = [c.strip() for c in (str_to_list(symbols) if isinstance(symbols, str) else symbols) if c.strip()]
        column = next((k for k, t in zip(pk, pk_dtypes) if t.startswith('varchar')), None)
        if column is None:
            raise ValueError(f'fetch_page: {table} has no code column in its primary key')
        if not codes:
            raise ValueError('fetch_page: symbols is empty')
        where.append(f'`{column}` IN ({", ".join(["%s"] * len(codes))})')
        data += codes
    if start is not None or end is not None:
        column, dtype = next(((k, t) for k, t in zip(pk, pk_dtypes) if t in ('date', 'datetime')), (None, None))
        if column is None:
            raise ValueError(f'fetch_page: {table} has no date column in its primary key')
        if start is not None:
            where.append(f'`{column}` >= %s')
            data.append(f'{pd.to_datetime(start):%Y-%m-%d %H:%M:%S}')
        if end is not None:
            stamp = pd.to_datetime(end)
            whole_day = dtype == 'datetime' and len(str(end).strip()) <= 10   # 只给日期：分钟表取到当天最后一刻
            where.append(f'`{column}` <= %s')
            data.append(f'{stamp:%Y-%m-%d} 23:59:59' if whole_day else f'{stamp:%Y-%m-%d %H:%M:%S}')
    return pk, pk_dtypes, where, data


def _sql_value(value):
    """游标里的主键值转成数据库驱动认得的类型：numpy 数值转 Python 数，时间转字符串"""
    if hasattr(value, 'item'):
        value = value.item()
    if isinstance(value, pd.Timestamp):
        return f'{value:%Y-%m-%d %H:%M:%S}'
    return value
