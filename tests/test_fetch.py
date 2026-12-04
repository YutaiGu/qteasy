# coding=utf-8
"""fetch：时间参数换算成 read_table_data 的范围；财报按日历季度筛行。数据源用假的，只记调用。"""
import unittest
from unittest import mock

import pandas as pd

import qteasy
from qteasy.datatables import get_built_in_table_schema
from qteasy.fetch import fetch


class FakeSource:
    def __init__(self, frame=None):
        self.frame, self.calls = frame, []

    def read_table_data(self, table, shares=None, start=None, end=None):
        self.calls.append(dict(table=table, shares=shares, start=start, end=end))
        if self.frame is None:
            return pd.DataFrame()
        pk = get_built_in_table_schema(table)[2]
        return self.frame.set_index(pk)


def statements(rows):
    df = pd.DataFrame(rows, columns=['ts_code', 'end_date', 'period', 'cumulative'])
    return df.assign(end_date=pd.to_datetime(df['end_date']), currency='USD', source='fmp', revenue=range(len(df)))


class TestFetch(unittest.TestCase):

    def run_fetch(self, *args, frame=None, **kwargs):
        ds = FakeSource(frame)
        with mock.patch.object(qteasy, 'QT_DATA_SOURCE', ds):
            return fetch(*args, **kwargs), ds.calls

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            self.run_fetch('us_income', 'AAPL', start='20250101', period='2025Q3')
        with self.assertRaises(ValueError):
            self.run_fetch('us_stock_daily', 'AAPL', period='2025')       # 日频表只收 start/end
        with self.assertRaises(ValueError):
            self.run_fetch('us_income', 'AAPL', period='2025')            # 财报只收季度
        with self.assertRaises(ValueError):
            self.run_fetch('cn_cpi', None, period='2025Q1')               # 月度表只收月份
        with self.assertRaises(KeyError):
            self.run_fetch('no_such_table', 'AAPL')

    def test_start_end(self):
        _, calls = self.run_fetch('us_stock_daily', 'AAPL')
        self.assertEqual(calls[-1], dict(table='us_stock_daily', shares='AAPL', start=None, end=None))
        _, calls = self.run_fetch('us_stock_daily', ['AAPL', 'MSFT'], start='20250101')
        self.assertEqual((calls[-1]['start'], calls[-1]['end']), ('20250101', '21001231'))
        _, calls = self.run_fetch('us_stock_daily', 'AAPL', end='20251231')
        self.assertEqual((calls[-1]['start'], calls[-1]['end']), ('19000101', '20251231'))

    def test_minutes_take_whole_end_day(self):
        _, calls = self.run_fetch('us_fund_1min', 'QQQ', start='20251101', end='20251130')
        self.assertEqual((calls[-1]['start'], calls[-1]['end']), ('20251101', '2025-11-30 23:59:59'))

    def test_month_table(self):
        _, calls = self.run_fetch('cn_cpi', None, period='202501')
        self.assertEqual((calls[-1]['start'], calls[-1]['end']), ('20250101', '20250101'))

    def test_statement_calendar_quarter(self):
        frame = statements([
            ('AAPL', '2024-09-28', 'Y', 1), ('AAPL', '2024-12-28', 'Q1', 0), ('AAPL', '2025-03-29', 'Q2', 0),
            ('AAPL', '2025-06-28', 'Q3', 0), ('AAPL', '2025-09-27', 'Q4', 0), ('AAPL', '2025-09-27', 'Y', 1),
            ('WMT', '2025-01-31', 'Y', 1), ('WMT', '2025-07-31', 'Q2', 0), ('WMT', '2025-10-31', 'Q3', 0),
            ('WMT', '2026-01-31', 'Y', 1),
            ('NOANN', '2025-09-30', 'Q3', 0),   # 没有年报可对，归不了季
        ])
        res, calls = self.run_fetch('us_income', ['AAPL', 'WMT', 'NOANN'], period='2025Q3', frame=frame)
        self.assertEqual((calls[-1]['start'], calls[-1]['end']), ('20240401', '20270101'))
        got = sorted((c, f'{d:%Y-%m-%d}', p) for c, d, p, *_ in res.index)
        self.assertEqual(got, [('AAPL', '2025-09-27', 'Q4'), ('AAPL', '2025-09-27', 'Y'), ('WMT', '2025-10-31', 'Q3')])
        self.assertEqual(list(res.columns), list(frame.set_index(get_built_in_table_schema('us_income')[2]).columns))

    def test_statement_empty(self):
        res, _ = self.run_fetch('us_income', 'AAPL', period='2025Q3')
        self.assertTrue(res.empty)


if __name__ == '__main__':
    unittest.main()
