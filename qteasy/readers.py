"""读取函数(API_DESIGN.md 的 L4)：qteasy 对外给数，本机脚本和 API 调同一个。数据规则只在这里一处：
按 basic 拼代码(read_security_data)、按表定义的列种类(datatables.get_table_kinds)换单位、口径、币种。"""
import re

import numpy as np
import pandas as pd

from qteasy.datatables import get_built_in_table_schema, get_table_kinds
from qteasy.us_estimates_db import fill_currency
from qteasy.utilfuncs import annual_end_of, calendar_quarter, forecast_annual_end, later_factor, to_currency

FIRST, LAST = '19000101', '21001231'
MARKET_CURRENCY = {'cn': 'CNY', 'hk': 'HKD', 'us': 'USD', 'us_fund': 'USD'}
EVENT_TABLES = ['stock_indicator', 'hk_stock_indicator', 'us_stock_indicator',
                'split', 'dividend', 'allotment', 'equity_change',
                'hk_split', 'hk_dividend', 'hk_allotment', 'hk_spinoff', 'hk_equity_change',
                'us_split', 'us_dividend', 'us_spinoff', 'us_allotment', 'us_equity_change',
                'us_fund_dividend', 'us_fund_split',
                'stock_adj_factor', 'hk_stock_adj_factor', 'us_stock_adj_factor', 'us_fund_adj_factor']
STATEMENT_TABLES = ['income', 'balance', 'cashflow', 'hk_income', 'hk_balance', 'hk_cashflow',
                    'us_income', 'us_balance', 'us_cashflow']
ESTIMATE_TABLES = ['estimates', 'estimates_fmp', 'hk_estimates', 'us_estimates', 'report_rc']
PERIOD_END = {'Q1': '0331', 'Q2': '0630', 'Q3': '0930', 'Y': '1231'}   # report_rc 只给财年和期别


def events(symbols, table, start=None, end=None, adjust='original', currency=None) -> pd.DataFrame:
    """事件和每日指标：一张表、几只证券、一段日期。
    symbols：代码或代码列表；start/end：YYYYMMDD，两端包含，按表的日期主键(ex_date / change_date / trade_date)，可只给一头。
    adjust：'original' 当天的值；'latest' 股数 × F、每股 ÷ F，按之后的拆股、配股换到今天(基金只有拆股)。
    currency：None 不换(各行按自己的币种，没有币种列的是市场币种)；传了就把每股金额、金额换成它(utilfuncs.to_currency)，
    currency 列改成它；没有汇率的置空。单位：股数为股，金额为元，百分比为小数。返回表定义的列(去掉 split_factor)，
    ts_code 标成请求的代码。"""
    _check(table, EVENT_TABLES, adjust, currency)
    from qteasy import QT_DATA_SOURCE as ds
    columns = _columns(table)
    frame = ds.read_security_data(table, shares=symbols, start=_day(start or FIRST), end=_day(end or LAST),
                                  primary_key_in_index=False, relabel=True)
    if frame.empty:
        return pd.DataFrame(columns=columns)
    return _standardise(frame[[c for c in columns if c in frame.columns]].reset_index(drop=True), table, adjust, currency)


def estimates(symbols, table, start=None, end=None, adjust='original', currency=None) -> pd.DataFrame:
    """盈利预测：一张表、几只证券、一段观测日。
    symbols：代码或代码列表；start/end：YYYYMMDD，两端包含，可只给一头，按观测日(trade_date；report_rc 是 report_date)。
    adjust、currency、单位同 events：每股按观测日到今天的拆股、配股换，汇率按观测日。美港的 FMP 行来源不给币种，按财报的补。

    quarter 是预测目标期截止的日历季度(Compustat 规则，见 calendar_quarter)；cumulative 1 = 财年初累计到这一季(美港都是全年)，
    0 = 单期。一期 = (quarter, cumulative)，不按 target_date 认：来源会改它(苹果 2027-09-30 → 2027-09-26)。
    period 是标识，原样返回，不是财季：美港 Q 一季、H 半年、Y 全年，空 = 定不了；A 股 Q1–Q3 是来源给的，前几季累计。
    除 report_rc(逐篇研报)外，表里只记变化：某天的预期 = 那天及之前每一期最后一条；已披露的期留着披露前最后一版。
    返回表定义的列加 quarter，去掉 split_factor 和来源的财年。"""
    _check(table, ESTIMATE_TABLES, adjust, currency)
    from qteasy import QT_DATA_SOURCE as ds
    schema = get_built_in_table_schema(table)[0]
    date = _date_key(table)
    label = _of_kind(table, 'label')[0]
    columns = [c for c in _columns(table) if c != label]
    at = columns.index(date) + 1
    columns[at:at] = ['quarter', label]
    frame = ds.read_security_data(table, shares=symbols, primary_key_in_index=False, relabel=True)
    if frame.empty:
        return pd.DataFrame(columns=columns).rename(columns={label: 'period'})
    frame = frame.reset_index(drop=True)
    market = _market(table)
    if market == 'cn':   # A 股都是 12 月结账
        target = pd.to_datetime(frame['target_date'] if 'target_date' in schema else
                                frame['fiscal_year'].astype(str) + frame['period'].map(PERIOD_END))
        annual = target + pd.offsets.YearEnd(0)
    else:                # 年报 = 财报的年报，加上全年预测的目标期(还没出年报的财年靠它定)
        income = ds.read_security_data(f'{market}_income', shares=symbols, primary_key_in_index=False, relabel=True)
        frame = fill_currency(frame, income)
        target = pd.to_datetime(frame['target_date'])
        full = pd.to_numeric(frame['cumulative']).eq(1)
        rows = pd.DataFrame({'ts_code': frame['ts_code'], 'end_date': target})
        years = [rows[full]]
        if not income.empty:
            reported = income['period'].eq('Y') | (income['period'].eq('Q4') & income['cumulative'].eq(1))
            years.append(income.loc[reported, ['ts_code', 'end_date']].assign(
                end_date=lambda d: pd.to_datetime(d['end_date'])))
        annual = forecast_annual_end(rows, pd.concat(years, ignore_index=True))
    frame['quarter'] = calendar_quarter(target, annual)
    frame = frame[pd.to_datetime(frame[date]).between(pd.Timestamp(start or FIRST), pd.Timestamp(end or LAST))]
    return _standardise(frame[columns].reset_index(drop=True), table, adjust, currency).rename(columns={label: 'period'})


def _of_kind(table, kind) -> list:
    return [c for c, (k, _) in get_table_kinds(table).items() if k == kind]


def _columns(table) -> list:
    """表定义的列，去掉只在库里用的(internal)"""
    internal = _of_kind(table, 'internal')
    return [c for c in get_built_in_table_schema(table)[0] if c not in internal]


def _standardise(frame, table, adjust, currency):
    """按列种类换单位、口径、币种；口径和汇率都按每行的日期主键"""
    kinds = {c: v for c, v in get_table_kinds(table).items() if c in frame.columns}
    date, market = _date_key(table), _market(table)
    _to_base_unit(frame, kinds)
    frame[date] = pd.to_datetime(frame[date])
    if adjust == 'latest':
        _to_latest(frame, kinds, later_factor(frame['ts_code'], frame[date], market, 'A' if market == 'us_fund' else 'AE'))
    if currency is not None:
        source = frame['currency'] if 'currency' in frame.columns else MARKET_CURRENCY[market]
        for column, (kind, _) in kinds.items():
            if kind in ('per_share', 'money'):
                frame[column] = to_currency(frame[column], source, frame[date], currency)
        frame['currency'] = currency
    return frame


def statements(symbols, table, start=None, end=None, form='q', adjust='original', currency=None) -> pd.DataFrame:
    """三大报表：一张表、几只证券，每家公司每个财季一行，来源已合并。
    symbols：代码或代码列表；start/end：日历季度 'YYYYQn'(Compustat 规则，见 calendar_quarter)，两端包含，可只给一头；整段历史都读出来算好，最后才按它截。
    form：'q' 单期(这一季；只出半年报的公司是这半年)；'ytd' 财年初累计到这一季。资产负债表是期末数，不分。
    adjust：'original' 披露时的值；'latest' 股数 × F、每股 ÷ F，按之后的拆股、配股换到今天。
    currency：不传为市场币种(CNY / HKD / USD)。金额、每股按期间日均汇率换，期末、期初余额按当天汇率；没有汇率的置空。

    财季只由 annual_end_of → calendar_quarter 定，不看期别标签。一季的多行(来源、币种、单期 / 累计各不同)按列取值：
    1. 每列取第一个有值的行；A 股同一期只用最新修订的那一版。
    2. 金额没有正好这段的，用累计相减，再没有用各段相加；缺一段就留空。每股、股数、比率不能加减，没有就留空。
    年就是 quarter 的前 4 位；不给公司财年，来源写的年份各说各的(理杏仁统一平移过，FMP 有的公司标错)。
    返回 quarter(日历季度)、period(标识，公司财年里的哪一段，和 cumulative 一起看：Q3 + 0 单独一季，Q3 + 1 前三季，Q4 + 1 全年；不是财季)、
    filing_date(披露日，A 股为 f_ann_date)、currency，加表里的数值列。"""
    _check(table, STATEMENT_TABLES, adjust, currency)
    if form not in ('q', 'ytd'):
        raise ValueError(f"form 只能是 'q' 或 'ytd'：{form}")
    first, last = _quarter_number(start or '1900Q1'), _quarter_number(end or '2100Q4')
    from qteasy import QT_DATA_SOURCE as ds
    market, point = _market(table), table.endswith('balance')
    target = currency or MARKET_CURRENCY[market]
    kinds = get_table_kinds(table)
    keys = {'ts_code', 'end_date', 'f_ann_date', 'filing_date', 'cumulative', 'currency', *_of_kind(table, 'label')}
    values = [c for c in _columns(table) if c not in keys]
    head = ['ts_code', 'quarter', 'end_date', *([] if point else ['period', 'cumulative']), 'filing_date', 'currency']

    rows = ds.read_security_data(table, shares=symbols, primary_key_in_index=False, relabel=True)
    if rows.empty:
        return pd.DataFrame(columns=head + values)
    if market == 'cn':
        rows = rows.rename(columns={'f_ann_date': 'filing_date'})
        version = ['filing_date', 'ann_date', 'update_flag']
        rows = rows.sort_values(version, na_position='first').drop_duplicates(['ts_code', 'end_date'], keep='last')
    rows = rows.assign(**{c: pd.to_datetime(rows[c]) for c in ('end_date', 'filing_date')}, cumulative=pd.to_numeric(rows['cumulative']))
    rows = _locate(rows.reset_index(drop=True))
    _to_base_unit(rows, kinds)
    rows = _span(rows, [c for c in values if kinds.get(c, ('',))[0] == 'money'], market, point)
    filed = rows.groupby(['ts_code', 'q'])['filing_date'].first()
    if adjust == 'latest':   # 期末股本是结账日的，其余股数、每股按披露时的口径
        day = rows['end_date'] if point else \
            rows['filing_date'].fillna(filed.reindex(pd.MultiIndex.from_frame(rows[['ts_code', 'q']])).set_axis(rows.index))
        _to_latest(rows, kinds, later_factor(rows['ts_code'], day, market, 'AE'))

    out = rows.sort_values('filled', ascending=False, kind='stable').drop_duplicates(['ts_code', 'q'])
    out = out.assign(a=out['q'] if point else out['q'] - (out['step'] - 1 if form == 'q' else out['slot']))
    out = out[['ts_code', 'a', 'q', 'end_date', 'slot', 'step']].sort_values(['ts_code', 'q'], ignore_index=True)
    out['filing_date'] = filed.reindex(pd.MultiIndex.from_frame(out[['ts_code', 'q']])).to_numpy()

    parts = [_convert(_pick(out, rows[rows['currency'] == c], values, kinds, point), out, kinds, c, target, point)
             for c in rows['currency'].unique()]
    merged = pd.concat(parts).groupby(level=0).first()   # 各币种已换成同一种，合成一行
    out['quarter'] = [f'{q // 4}Q{q % 4 + 1}' for q in out['q']]
    half = out['step'].eq(2) & (form == 'q')
    out['period'] = np.where(half, 'H' + (out['slot'] // 2 + 1).astype(str), 'Q' + (out['slot'] + 1).astype(str))
    out['cumulative'], out['currency'] = int(form == 'ytd'), target
    keep = out['q'].between(first, last)
    return pd.concat([out[head], merged[values]], axis=1)[keep].reset_index(drop=True)


def _locate(rows):
    """每行的财季：q 日历季度序号(年 × 4 + 0–3)、slot 财年内第几季(0–3)。
    刚上市还没有年报的公司，财年哪月结束由这一行自己的期别推出。"""
    annual = annual_end_of(rows, rows)
    left = rows['period'].map({'Q1': 3, 'Q2': 2, 'H1': 2, 'Q3': 1, 'Q4': 0, 'H2': 0, 'Y': 0})   # 离财年结束还有几季
    for n, ends in rows.loc[annual.isna(), 'end_date'].groupby(left):
        annual[ends.index] = ends + pd.DateOffset(months=3 * n)
    q, closing = (calendar_quarter(day, annual).map(_quarter_number) for day in (rows['end_date'], annual))
    return rows.assign(q=q, slot=(3 - closing + q) % 4)


def _span(rows, money, market, point):
    """每行覆盖的季度段 [a, q]：累计从财年第一季起；H1 / H2 两季；单季是"上一份报告到这份"：季报公司一季，
    只出半年报的两季(FMP 把半年记成 Q2 / Q4 单季)。财年里只有第二、四季的是半年报公司；只有一份报告的(上市当年、今年刚开始)
    看后一财年，没有再看前一财年，都没有按上市地的规定：港股半年，其他一季。
    各来源分开判断：只出半年报的港股，FMP 会把半年对半拆成两季；只有调整后 EPS 的行也算单独一个来源。"""
    rows['filled'] = rows[money].notna().sum(axis=1)   # 这一行有几个金额：一季以填得最全的那行为准
    year = [rows['ts_code'], rows['source'] + np.where(rows['filled'] > 0, '', '_eps'), (rows['q'] - rows['slot']).rename('year')]
    step = rows.groupby(year)['slot'].agg(lambda x: 1 if set(x) & {0, 2} else 2 if set(x) == {1, 3} else np.nan)
    step = step.groupby(level=[0, 1]).bfill().groupby(level=[0, 1]).ffill().fillna(2 if market == 'hk' else 1)
    rows['step'] = step.reindex(pd.MultiIndex.from_arrays(year)).to_numpy(dtype=int)
    span = np.select([rows['cumulative'].eq(1), rows['period'].isin(['H1', 'H2'])], [rows['slot'] + 1, 2], rows['step'])
    rows['a'] = rows['q'] if point else rows['q'] - span + 1
    return rows


def _pick(out, rows, values, kinds, point):
    """out 每行 [a, q] 这段的各列：每列取第一个有值的行"""
    def first(columns, keys):
        return rows.groupby(keys)[columns].first().reindex(pd.MultiIndex.from_frame(out[keys])).set_axis(out.index)

    got = first(values, ['ts_code', 'a', 'q'])
    if point:
        return got
    kind = {c: kinds.get(c, (None,))[0] for c in values}
    closing = [c for c in values if kind[c] == 'money_end' or kind[c] is None and not pd.api.types.is_numeric_dtype(rows[c])]
    opening = [c for c in values if kind[c] == 'money_begin']
    money = [c for c in values if kind[c] == 'money']
    got[closing] = first(closing, ['ts_code', 'q'])    # 期末余额、文字：截止到这一季的任一行
    got[opening] = first(opening, ['ts_code', 'a'])    # 期初余额：从同一季起的任一行
    got[money] = _derive(rows, money).reindex(pd.MultiIndex.from_frame(out[['ts_code', 'a', 'q']])).set_axis(out.index)
    return got


def _convert(got, out, kinds, source, target, point):
    """报告币种 source → target：金额、每股按这一段的日均汇率，期末数按结账日，期初余额按期初前一天"""
    if source == target:
        return got
    one, end = pd.Series(1.0, index=out.index), out['end_date']
    since = pd.concat([days + pd.Timedelta(days=1) - pd.DateOffset(months=3 * n) for n, days in end.groupby(out['q'] - out['a'] + 1)])
    since = since.reindex(out.index)
    closing = to_currency(one, source, end, target)
    average = closing if point else to_currency(one, source, end, target, since)
    rate = {'money': average, 'per_share': average, 'money_end': closing,
            'money_begin': to_currency(one, source, since - pd.Timedelta(days=1), target)}
    for column in got.columns.intersection(list(kinds)):
        if kinds[column][0] in rate:
            got[column] = got[column] * rate[kinds[column][0]]
    return got


def _derive(rows, money):
    """金额列补齐财年内各段 [a, q]：有正好这段的直接用；否则 [a−n, q] − [a−n, a−1]；否则 [a, m] + [m+1, q]。
    算出来的段还能再拿来算(三季累计 = 三个单季相加)，财年最多四季，三轮以内补完。"""
    exact = rows.groupby(['ts_code', 'a', 'q'])[money].first()
    seen = rows[['ts_code', 'q', 'slot']].drop_duplicates(['ts_code', 'q'])
    seen = seen.loc[seen.index.repeat(seen['slot'] + 1)]
    seen['a'] = seen['q'] - seen.groupby(level=0).cumcount()
    code, a, q = (seen[c].to_numpy() for c in ('ts_code', 'a', 'q'))
    got = exact.reindex(pd.MultiIndex.from_arrays([code, a, q]))

    def part(x, y):
        return got.reindex(pd.MultiIndex.from_arrays([code, x, y])).to_numpy(dtype='float64')

    for _ in range(3):
        found = got.to_numpy(dtype='float64')
        for n in (1, 2, 3):
            found = np.where(np.isnan(found), part(a - n, q) - part(a - n, a - 1), found)
        for n in (0, 1, 2):
            found = np.where(np.isnan(found), part(a, a + n) + part(a + n + 1, q), found)
        got = pd.DataFrame(found, index=got.index, columns=got.columns)
    return got


def _to_base_unit(frame, kinds):
    """按表定义的倍数换成基本单位：股、元、小数"""
    for column, (kind, unit) in kinds.items():
        if kind in ('internal', 'label'):
            continue
        frame[column] = pd.to_numeric(frame[column], errors='coerce') * (0.01 if kind == 'pct' else unit)


def _to_latest(frame, kinds, factor):
    """原始口径 → 今天的股本口径：股数 × F，每股 ÷ F"""
    for column, (kind, _) in kinds.items():
        if kind == 'share':
            frame[column] = frame[column] * factor
        elif kind in ('per_share', 'per_share_qty'):
            frame[column] = frame[column] / factor


def _quarter_number(quarter: str) -> int:
    """'YYYYQn' → 年 × 4 + n − 1"""
    if not re.fullmatch(r'\d{4}Q[1-4]', str(quarter)):
        raise ValueError(f"季度写成 '2025Q3'：{quarter}")
    return int(quarter[:4]) * 4 + int(quarter[5]) - 1


def _market(table: str) -> str:
    """表 → 市场(later_factor 的 market、没有币种列时的币种)"""
    if table.startswith('us_fund_'):
        return 'us_fund'
    return 'hk' if table.startswith('hk_') else 'us' if table.startswith('us_') else 'cn'


def _date_key(table: str) -> str:
    """表的日期主键"""
    _, _, primary_key, dtypes = get_built_in_table_schema(table)
    return next(k for k, t in zip(primary_key, dtypes) if t == 'date')


def _check(table, tables, adjust, currency):
    """各读取函数共有的参数"""
    if table not in tables:
        raise ValueError(f'表可选 {tables}：{table}')
    if adjust not in ('original', 'latest'):
        raise ValueError(f"adjust 只能是 'original' 或 'latest'：{adjust}")
    if currency is not None and not re.fullmatch(r'[A-Z]{3}', currency):
        raise ValueError(f'currency 是三个大写字母的币种代码：{currency}')


def _day(value) -> str:
    return pd.Timestamp(value).strftime('%Y%m%d')
