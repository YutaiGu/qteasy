# coding=utf-8
"""utilfuncs.calendar_quarter / annual_end_of：用真实公司的结账日写死预期。"""
import unittest

import pandas as pd

from qteasy.utilfuncs import calendar_quarter, annual_end_of


class TestCalendarQuarter(unittest.TestCase):

    def check(self, annual_end, cases):
        for end_date, expected in cases:
            self.assertEqual(calendar_quarter(end_date, annual_end), expected, f'{end_date} / {annual_end}')

    def test_unequal_quarters(self):
        # KR：16-12-12-12 周，Q3、Q4 都在 11–1 月这一格，按月份直接归季会撞
        self.check('2026-01-31', [('2025-05-24', '2025Q1'), ('2025-08-16', '2025Q2'),
                                  ('2025-11-08', '2025Q3'), ('2026-01-31', '2025Q4')])
        # AZO：12-12-12-16 周，8 月结年
        self.check('2025-08-30', [('2024-11-23', '2024Q4'), ('2025-02-15', '2025Q1'),
                                  ('2025-05-10', '2025Q2'), ('2025-08-30', '2025Q3')])
        # COST
        self.check('2025-08-31', [('2024-11-24', '2024Q4'), ('2025-02-16', '2025Q1'), ('2025-05-11', '2025Q2')])

    def test_week_based_quarter_ends(self):
        # TGT：季末落在下个月初，按月份直接归季会错一季
        self.check('2026-01-31', [('2025-05-03', '2025Q1'), ('2025-08-02', '2025Q2'), ('2025-11-01', '2025Q3')])
        # AAPL：9 月最后一个周六结年
        self.check('2025-09-27', [('2024-12-28', '2024Q4'), ('2025-03-29', '2025Q1'),
                                  ('2025-06-28', '2025Q2'), ('2025-09-27', '2025Q3')])

    def test_year_end_early_january(self):
        # 离 12-31 最近的周六结年，年报落在 1 月初，算 12 月结年
        self.check('2021-01-02', [('2021-01-02', '2020Q4'), ('2020-10-03', '2020Q3')])

    def test_day_15_boundary(self):
        self.check('2025-12-31', [('2025-02-15', '2024Q4'), ('2025-02-16', '2025Q1')])
        self.check('2025-01-15', [('2025-01-15', '2024Q4')])   # 年报 1-15 归 12 月

    def test_january_is_prior_year(self):
        # NVDA：1 月结年，年报那一期算上一年 Q4
        self.check('2026-01-25', [('2026-01-25', '2025Q4'), ('2025-10-26', '2025Q3')])

    def test_series_and_missing(self):
        ends = pd.Series(pd.to_datetime(['2025-05-24', None, '2025-11-08']), index=[7, 8, 9])
        res = calendar_quarter(ends, '2026-01-31')
        self.assertEqual(list(res.index), [7, 8, 9])
        self.assertEqual(list(res), ['2025Q1', None, '2025Q3'])
        self.assertIsNone(calendar_quarter('2025-05-24', None))


class TestAnnualEndOf(unittest.TestCase):

    def test_pick_annual(self):
        statements = pd.DataFrame({
            'ts_code':    ['KR', 'KR', 'KR', '0700.HK', '0700.HK'],
            'end_date':   ['2025-02-01', '2025-05-24', '2026-01-31', '2024-12-31', '2025-12-31'],
            'period':     ['Y', 'Q1', 'Y', 'Q4', 'Q4'],
            'cumulative': [1, 0, 1, 1, 0],   # 港股理杏仁年报 = Q4 年初累计；FMP 的 Q4 单季不是年报
        })
        rows = pd.DataFrame({
            'ts_code':  ['KR', 'KR', 'KR', '0700.HK', 'NONE'],
            'end_date': ['2025-05-24', '2026-01-31', '2026-05-23', '2024-09-30', '2025-03-31'],
        }, index=list('abcde'))
        res = annual_end_of(rows, statements)
        self.assertEqual(list(res.index), list('abcde'))
        self.assertEqual(res['a'], pd.Timestamp('2026-01-31'))   # 之后第一份
        self.assertEqual(res['b'], pd.Timestamp('2026-01-31'))   # 年报自己
        self.assertEqual(res['c'], pd.Timestamp('2026-01-31'))   # 年报还没出，用之前最近一份
        self.assertEqual(res['d'], pd.Timestamp('2024-12-31'))
        self.assertTrue(pd.isna(res['e']))                       # 没有年报

    def test_only_this_and_last_year(self):
        # AAPL 9 月结年，缺 2024 年报
        statements = pd.DataFrame({'ts_code': ['AAPL'] * 3, 'end_date': ['2022-09-24', '2023-09-30', '2025-09-27'],
                                   'period': ['Y'] * 3, 'cumulative': [1] * 3})
        rows = pd.DataFrame({'ts_code': ['AAPL'] * 3, 'end_date': ['2024-09-28', '2024-03-30', '2025-03-29']})
        res = annual_end_of(rows, statements)
        self.assertEqual(res[0], pd.Timestamp('2023-09-30'))   # 今年的缺了，不取 12 个月后明年的，用去年的
        self.assertEqual(res[1], pd.Timestamp('2023-09-30'))   # 同上
        self.assertEqual(res[2], pd.Timestamp('2025-09-27'))
        rows = pd.DataFrame({'ts_code': ['AAPL'], 'end_date': ['2024-12-28']})
        statements = statements[statements['end_date'] != '2025-09-27']
        self.assertTrue(pd.isna(annual_end_of(rows, statements)[0]))   # 今年、去年都缺，更早的 2023 不用


if __name__ == '__main__':
    unittest.main()
