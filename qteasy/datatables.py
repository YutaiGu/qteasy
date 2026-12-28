# coding=utf-8
# ======================================
# File:     datatable.py
# Author:   Jackie PENG
# Contact:  jackie.pengzhao@gmail.com
# Created:  2024-09-06
# Desc:
#   Definition of data related variables
# all data tables, table masters,
# connection APIs and mapping from data
# types to data tables.
# ======================================

import warnings
import pandas as pd

from functools import lru_cache
from typing import Optional

from .utilfuncs import (
    str_to_list,
)


AVAILABLE_DATA_FILE_TYPES = ['csv', 'hdf', 'hdf5', 'feather', 'fth']
AVAILABLE_CHANNELS = ['df', 'csv', 'excel', 'tushare', 'akshare', 'eastmoney', 'sina']
ADJUSTABLE_PRICE_TYPES = ['open', 'high', 'low', 'close']
TABLE_USAGES = [
    'sys',   # 系统数据表，用于存储系统数据
    'cal',   # 交易日历，用于存储交易状态
    'basics',   # 基本信息表，用于存储与个股有关的，但与时间无关的基本特征信息
    'data',   # 数据表，用于存储与个股有关的，且随时间连续变化的变量，连续变化的频率可以有多种
    'mins',   # 使用方法等同于data，用于存储分钟线数据
    'adj',   # 使用方法等同于data，复权系数，用于存储复权因子等数据，
    'events',  # 事件表，用于存储与个股有关，但是不定期发生的事件数据，数据是稀疏的，且这些数据对个股的影响是瞬时的
    'status',  # 状态变化表，用于存储与个股有关，不定期发生的状态的改变，数据也是稀疏的，但状态可以持续一段时间，该表中存储状态的起止时间
    'comp',  # 成分表，用于存储指数、基金、期货等金融产品的成分以及比例数据
    'report',   # 相当于事件表，用于存储公司财务报表数据
    'reference',  # 参考数据表，用于存储与任何特定资产都无关的参考数据，如宏观经济数据等，使用方法同data
]

"""
量化投资研究所需用到各种金融数据，Qteasy通过DataTypes和DataSource两个类提供了管理金融数据的方式，同时又通过
不同的DataChannel来提供不同的数据获取渠道，其运转方式如下：

-----------------------------------数据获取-----------------------------------
1, 从tushare或akshare等数据渠道获取数据
2, 所有数据进行统一清洗、去重、整理为统一的数据格式，修改为统一的数据表结构
---------------------------------数据存储及管理--------------------------------
3, 将统一的数据表存储在本地，以csv、hdf5等多种文件形式存储
4, 提供统一的数据访问接口，不同格式的数据文件以统一的方式访问，支持数据的增删改查
5, 用户可以自定义数据表，自定义数据表的结构和操作方式与内置数据表一致
-----------------------------------数据使用-----------------------------------
6, 用户通过引用数据的类型名称（htype）来获取数据，不同的数据类型对应不同的数据表或获取方式
7, 简单的数据类型直接引用某个数据表中的一列数据
8, 复杂的数据类型，需要通过表内查询获取，或者多表关联获取
9, 每种数据类型的获取方式内置在DataType类中，数据的获取接口和返回值都是统一的
10, 用户可以自定义数据类型，自定义数据类型的获取方式由用户定义，接口和返回值必须与内置数据类型一致

DataTypes：定义了所有的金融数据类型，包括历史数据、基本面数据、事件数据等，每种数据类型都有一个唯一的ID
DataSource：定义了所有的数据表，每种数据类型都存储在一个数据表中，数据表的结构由 TABLE_MASTERS 与 TABLE_SCHEMA 定义

数据表是金融数据在本地存储的逻辑结构，本地的金融数据包含若干张数据表，每张表内保存一类数据
数据表可以在本地以csv等文件形式，也可以以MySQL数据库的形式存储，不论存储方式如何，操作接口都是一致的，只是性能有区别

这里定义了qteasy内置的数据表，数据表的结构由两个字典（表）来定义：

完整的数据结构由两个字典来定义：
TABLE_MASTERS:          定义数据表的基本属性和下载 API 来源（目前仅包括 tushare，未来会添加其他 API）
TABLE_SCHEMA:           定义各表结构名称对应的列名、数据类型、主键与列说明（与 TABLE_MASTERS 首列 schema 键对应）


1, TABLE_MASTERS

table source mapping 定义了一张数据表的基本属性以及数据来源：
table_name(key):            数据表的名称（主键）自定义表名称不能与内置表名称重复
---------------------------------------------------------------------------------------------------------
1, schema:                  数据表的结构名称，根据该名称在 TABLE_SCHEMA 中可以查到表格包含的所有列、主键、数据类
                            型和详情描述
                            数据表的数据结构存储在不同的结构定义中，许多表可共享同一套结构名称

2, desc:                    数据表的中文描述

3, table_usage:             数据表的用途，用于筛选不同的数据表:
                            -  sys: 系统数据表，包含系统运行所需的数据
                            -  cal: 交易日历表，包含交易日历数据
                            -  basics: 基本面数据表，包含资产基本信息
                            -  data: 历史数据表，包含历史价格、成交量等数据，仅限频率低于或等于日线的数据
                            -  adj: 复权数据表，包含复权价格因子等数据
                            -  events: 事件数据表，包含与资产相关的不定期事件数据，如公司更名、分红停牌等
                            -  comp: 成分数据表，包含指数、基金、期货等金融产品的成分数据
                            -  report: 财务报表数据表，包含公司财务报表数据
                            -  mins: 分钟数据表，包含分钟线数据
                            -  reference: 参考数据表，包含各种与任何特定资产都无关的参考数据，如宏观经济数据等

4, asset_type:              表内数据对应的资产类型，none表示不对应任何特定资产类型；E / E-US / E-HK / E-GL 为 A 股 / 美股 / 港股 / 全球(美港 A 以外)股票

5, freq:                    表内数据的频率，如分钟、日、周等
                            设置为'D'、'W'等，用于筛选不同的数据表
    
6, index_column:            数据表的索引列，除了数据表的Primary Key以外需要额外创建的索引列, 使用mysql数据库存储
                            数据时设置索引可以大大提高查询性能，对于文件存储形式无效
7, partition_column:        数据表的分区列，使用mysql数据库存储时，使用KEY(column)分区方式，对于文件存储形式无效
8, partitions:              数据表的分区数量，使用mysql数据库存储时，使用KEY(column)分区方式，对于文件存储形式无效
---------------------------------------------------------------------------------------------------------

2, TABLE_SCHEMA:
Table schema 字典定义了各结构名称对应的数据表列布局：
table_schema_name:          数据结构名称（主键，与 TABLE_MASTERS[*][schema] 一致）
---------------------------------------------------------------------------------------------------------
columns:                    数据列名称

dtypes:                     数据列的数据类型，包括：
                            varchar(N) - 长度不超过N的字符串类型
                            float:
                            double:
                            date:
                            int:

remarks:                    数据列含义说明

prime_keys:                 一个列表，包含一个或多个整数，它们代表的列是这个表的数据主键
---------------------------------------------------------------------------------------------------------
"""

# Table_masters，用于存储表的基本信息
TABLE_MASTER_COLUMNS = [
    'schema',  # 1, 数据表schema
    'desc',  # 2, 数据表描述
    'table_usage',  # 3, 数据表用途
    'asset_type',  # 4, 资产类型
    'freq',  # 5, 数据频率
    'index_column',  # 6, 数据表index column信息，除了数据表的Primary Key以外需要额外创建的索引列
    'partition_column',  # 7, 数据表分区列名
    'partitions',  # 8, 数据表分区数量
]
TABLE_MASTERS = {

    'sys_op_live_accounts':
        ['sys_op_live_accounts', '实盘运行基本信息主记录表', 'sys', '', '', '', '', ''],

    'sys_op_positions':
        ['sys_op_positions', '实盘运行持仓记录', 'sys', '', '', '', '', ''],

    'sys_op_trade_orders':
        ['sys_op_trade_orders', '实盘运行交易订单记录表', 'sys', '', '', '', '', ''],

    'sys_op_trade_results':
        ['sys_op_trade_results', '实盘运行交易结果记录表', 'sys', '', '', '', '', ''],

    'trade_calendar':
        ['trade_calendar', '交易日历', 'cal', 'none', 'none', '', '', ''],

    'hk_trade_calendar':
        ['trade_calendar', '港股交易日历', 'cal', 'none', 'none', '', '', ''],

    'us_trade_calendar':
        ['trade_calendar', '美股交易日历', 'cal', 'none', 'none', '', '', ''],

    'stock_basic':
        ['stock_basic', '股票基本信息', 'basics', 'E', 'none', '', '', ''],

    'delisted_stock_basic':
        ['delisted_stock_basic', '退市股票基本信息', 'basics', 'E', 'none', '', '', ''],

    'hk_stock_basic':
        ['hk_stock_basic', '港股基本信息', 'basics', 'E-HK', 'none', '', '', ''],

    'us_stock_basic':
        ['us_stock_basic', '美股基本信息', 'basics', 'E-US', 'none', '', '', ''],

    'global_stock_basic':
        ['global_stock_basic', '全球股票基本信息(美港 A 以外)', 'basics', 'E-GL', 'none', '', '', ''],


    'stock_names':  # Complete, 股票名称变更
        ['name_changes', '股票名称变更', 'events', 'E', 'none', '', '', ''],

    'stock_company':
        ['stock_company', '上市公司基本信息', 'basics', 'E', 'none', '', '', ''],

    'stk_managers':
        ['stk_managers', '上市公司管理层', 'events', 'E', 'd', '', '', ''],

    'new_share':
        ['new_share', 'IPO新股列表', 'basics', 'E', 'd', '', '', ''],

    'money_flow':  # New, 个股资金流向!
        ['money_flow', '资金流向', 'data', 'E', 'd', '', '', ''],

    'stock_limit':  # New, 涨跌停价格!
        ['stock_limit', '涨跌停价格', 'data', 'E', 'd', '', '', ''],

    'stock_suspend':  # New, 停复牌信息!
        ['stock_suspend', '停复牌信息', 'events', 'E', 'd', '', '', ''],

    'hs_money_flow':  # New, 沪深股通资金流向!
        ['hs_money_flow', '沪深股通资金流向', 'reference', 'none', 'd', '', '', ''],

    'hs_top10_stock':  # New, 沪深股通十大成交股!
        ['hs_top10_stock', '沪深股通十大成交股', 'events', 'E', 'd', '', '', ''],

    'hk_top10_stock':  # New, 港股通十大成交股!
        ['hk_top10_stock', '港股通十大成交股', 'events', 'E', 'd', '', '', ''],

    'index_basic':
        ['index_basic', '指数基本信息', 'basics', 'IDX', 'none', '', '', ''],

    'fund_basic':
        ['fund_basic', '基金基本信息', 'basics', 'FD', 'none', '', '', ''],

    'future_basic':
        ['future_basic', '期货基本信息', 'basics', 'FT', 'none', '', '', ''],

    'opt_basic':
        ['opt_basic', '期权基本信息', 'basics', 'OPT', 'none', '', '', ''],

    'ths_index_basic':  # New, 同花顺指数基本信息
        ['ths_index_basic', '同花顺指数基本信息', 'basics', 'THS', 'none', '', '', ''],

    'sw_industry_basic':  # New, 申万行业分类
        ['sw_industry_basic', '申万行业分类', 'basics', 'IDX', 'none', '', '', ''],

    'stock_1min':
        ['min_bars', '股票分钟K线行情', 'mins', 'E', '1min', '', 'ts_code', '30'],  # 10

    'stock_5min':
        ['min_bars', '股票5分钟K线行情', 'mins', 'E', '5min', '', 'ts_code', '10'],

    'stock_15min':
        ['min_bars', '股票15分钟K线行情', 'mins', 'E', '15min', '', 'ts_code', '10'],  # 5

    'stock_30min':
        ['min_bars', '股票30分钟K线行情', 'mins', 'E', '30min', '', 'ts_code', '5'],  # 5

    'stock_hourly':
        ['min_bars', '股票60分钟K线行情', 'mins', 'E', 'h', '', 'ts_code', '5'],  # 5

    'stock_daily':
        ['bars', '股票日线行情', 'data', 'E', 'd', '', '', ''],

    'stock_weekly':
        ['bars', '股票周线行情', 'data', 'E', 'w', '', '', ''],

    'stock_monthly':
        ['bars', '股票月线行情', 'data', 'E', 'm', '', '', ''],

    'hk_stock_daily':
        ['hk_daily', '港股日线行情(不复权)', 'data', 'E-HK', 'd', '', '', ''],

    'us_stock_daily':
        ['us_daily', '美股日线行情(不复权)', 'data', 'E-US', 'd', '', '', ''],

    'us_stock_daily_adj':
        ['us_daily_adj', '美股日线行情(前复权)', 'data', 'E-US', 'd', '', '', ''],

    'us_fund_basic':
        ['us_fund_basic', '美股ETF基本信息', 'basics', 'FD-US', 'none', '', '', ''],

    'us_fund_5min':
        ['min_bars', '美股ETF5分钟K线行情', 'mins', 'FD-US', '5min', '', 'ts_code', '10'],

    'us_fund_1min_basic':
        ['crypto_basic', '美股ETF 1 分钟线清单', 'basics', 'FD-US', 'none', '', '', ''],

    'us_fund_1min':
        ['min_bars', '美股ETF分钟K线行情', 'mins', 'FD-US', '1min', '', 'ts_code', '30'],

    'us_index_basic':
        ['us_index_basic', '美股指数基本信息', 'basics', 'IDX-US', 'none', '', '', ''],

    'us_index_5min':
        ['min_bars', '美股指数5分钟K线行情', 'mins', 'IDX-US', '5min', '', 'ts_code', '10'],

    'fx_basic':
        ['fx_basic', '外汇货币对基本信息', 'basics', 'FX', 'none', '', '', ''],

    'fx_daily':
        ['fx_daily', '外汇日线行情', 'data', 'FX', 'd', '', '', ''],

    'crypto_basic':
        ['crypto_basic', '加密货币基本信息', 'basics', 'CRYPTO', 'none', '', '', ''],

    'crypto_1min_basic':
        ['crypto_basic', '加密货币 1 分钟线清单', 'basics', 'CRYPTO', 'none', '', '', ''],

    'crypto_1min':
        ['min_bars', '加密货币分钟K线行情', 'mins', 'CRYPTO', '1min', '', 'ts_code', '30'],

    'crypto_daily':
        ['crypto_daily', '加密货币日线行情', 'data', 'CRYPTO', 'd', '', '', ''],

    'us_fund_daily':
        ['us_daily', '美股ETF日线行情(不复权)', 'data', 'FD-US', 'd', '', '', ''],

    'us_fund_daily_adj':
        ['us_daily_adj', '美股ETF日线行情(前复权)', 'data', 'FD-US', 'd', '', '', ''],

    'us_treasury':
        ['us_treasury', '美国国债收益率', 'reference', 'none', 'd', '', '', ''],

    'us_estimates':
        ['us_estimates', '美股盈利预测快照', 'report', 'E-US', 'q', '', '', ''],

    'hk_estimates':
        ['us_estimates', '港股盈利预测快照', 'report', 'E-HK', 'q', '', '', ''],

    'estimates_fmp':
        ['us_estimates', 'A股盈利预测快照(FMP, 只有季度)', 'report', 'E', 'q', '', '', ''],

    'global_estimates':
        ['global_estimates', '全球股票盈利预测快照(美港 A 以外)', 'report', 'E-GL', 'q', '', '', ''],

    'us_income':
        ['us_income', '美股利润表', 'report', 'E-US', 'q', '', '', ''],

    'us_balance':
        ['us_balance', '美股资产负债表', 'report', 'E-US', 'q', '', '', ''],

    'us_cashflow':
        ['us_cashflow', '美股现金流量表', 'report', 'E-US', 'q', '', '', ''],

    'us_mainbz':
        ['us_mainbz', '美股营收构成', 'report', 'E-US', 'q', '', '', ''],

    'hk_income':
        ['hk_income', '港股利润表', 'report', 'E-HK', 'q', '', '', ''],

    'hk_balance':
        ['hk_balance', '港股资产负债表', 'report', 'E-HK', 'q', '', '', ''],

    'hk_cashflow':
        ['us_cashflow', '港股现金流量表', 'report', 'E-HK', 'q', '', '', ''],

    'us_dividend':
        ['us_dividend', '美股现金分红', 'events', 'E-US', 'd', '', '', ''],

    'hk_dividend':
        ['us_dividend', '港股现金分红', 'events', 'E-HK', 'd', '', '', ''],

    'us_split':
        ['us_split', '美股拆股合股', 'events', 'E-US', 'd', '', '', ''],

    'us_spinoff':
        ['us_spinoff', '美股分拆上市', 'events', 'E-US', 'd', '', '', ''],

    'us_equity_change':
        ['us_equity_change', '美股股本变动', 'events', 'E-US', 'd', '', '', ''],

    'us_allotment':
        ['us_allotment', '美股供股(配股)', 'events', 'E-US', 'd', '', '', ''],

    'hk_allotment':
        ['us_allotment', '港股供股(配股)', 'events', 'E-HK', 'd', '', '', ''],

    'hk_split':
        ['us_split', '港股拆股合股', 'events', 'E-HK', 'd', '', '', ''],

    'hk_spinoff':
        ['hk_spinoff', '港股分拆(实物分派)', 'events', 'E-HK', 'd', '', '', ''],

    'hk_equity_change':
        ['hk_equity_change', '港股股本变动', 'events', 'E-HK', 'd', '', '', ''],

    'hk_mainbz':
        ['hk_mainbz', '港股营收构成', 'report', 'E-HK', 'q', '', '', ''],

    'us_stock_adj_factor':
        ['adj_ratios', '美股除权比率', 'adj', 'E-US', 'd', '', '', ''],

    'us_stock_conv_factor':
        ['conv_factors', '美股转换因子', 'adj', 'E-US', 'd', '', '', ''],

    'hk_stock_adj_factor':
        ['adj_ratios', '港股除权比率', 'adj', 'E-HK', 'd', '', '', ''],

    'hk_stock_conv_factor':
        ['conv_factors', '港股转换因子', 'adj', 'E-HK', 'd', '', '', ''],

    'us_fund_dividend':
        ['us_dividend', '美股ETF现金分红', 'events', 'FD-US', 'd', '', '', ''],

    'us_fund_split':
        ['us_split', '美股ETF拆股合股', 'events', 'FD-US', 'd', '', '', ''],

    'us_fund_adj_factor':
        ['adj_ratios', '美股ETF除权比率', 'adj', 'FD-US', 'd', '', '', ''],

    'us_fund_conv_factor':
        ['conv_factors', '美股ETF转换因子', 'adj', 'FD-US', 'd', '', '', ''],

    'us_earnings':
        ['us_earnings', '美股财报日历', 'events', 'E-US', 'd', '', '', ''],

    'hk_earnings':
        ['us_earnings', '港股财报日历', 'events', 'E-HK', 'd', '', '', ''],

    'index_1min_basic':
        ['crypto_basic', '指数 1 分钟线清单', 'basics', 'IDX', 'none', '', '', ''],

    'index_1min':
        ['min_bars', '指数分钟K线行情', 'mins', 'IDX', '1min', '', 'ts_code', '30'],  # 30

    'index_5min':
        ['min_bars', '指数5分钟K线行情', 'mins', 'IDX', '5min', '', 'ts_code', '10'],  # 10

    'index_15min':
        ['min_bars', '指数15分钟K线行情', 'mins', 'IDX', '15min', '', 'ts_code', '10'],  # 10

    'index_30min':
        ['min_bars', '指数30分钟K线行情', 'mins', 'IDX', '30min', '', 'ts_code', '5'],  # 5

    'index_hourly':
        ['min_bars', '指数60分钟K线行情', 'mins', 'IDX', 'h', '', 'ts_code', '5'],  # 5

    'index_daily':
        ['bars', '指数日线行情', 'data', 'IDX', 'd', '', '', ''],

    'index_weekly':
        ['bars', '指数周线行情', 'data', 'IDX', 'w', '', '', ''],

    'index_monthly':
        ['bars', '指数月度行情', 'data', 'IDX', 'm', '', '', ''],

    'ths_index_daily':  # New, 同花顺行业指数日线行情!
        ['ths_index_daily', '同花顺行业指数日线行情', 'data', 'THS', 'd', '', '', ''],

    'ths_index_weight':  # New, 同花顺行业指数成分股权重!
        ['ths_index_weight', '同花顺行业指数成分股权重', 'comp', 'THS', 'd', '', '', ''],

    'ci_index_daily':  # New, 中信指数日线行情!
        ['ci_index_daily', '中证指数日线行情', 'reference', 'none', 'd', '', '', ''],

    'sw_index_daily':  # New, 申万指数日线行情!
        ['sw_index_daily', '申万指数日线行情', 'reference', 'none', 'd', '', '', ''],

    'global_index_basic':
        ['crypto_basic', '全球指数清单', 'basics', 'none', 'none', '', '', ''],

    'global_index_daily':  # New, 全球指数日线行情!
        ['global_index_daily', '全球指数日线行情', 'reference', 'none', 'd', '', '', ''],

    'fund_1min':
        ['min_bars', '场内基金分钟K线行情', 'mins', 'FD', '1min', '', 'ts_code', '30'],

    'fund_5min':
        ['min_bars', '场内基金5分钟K线行情', 'mins', 'FD', '5min', '', 'ts_code', '10'],

    'fund_15min':
        ['min_bars', '场内基金15分钟K线行情', 'mins', 'FD', '15min', '', 'ts_code', '10'],

    'fund_30min':
        ['min_bars', '场内基金30分钟K线行情', 'mins', 'FD', '30min', '', 'ts_code', '5'],

    'fund_hourly':
        ['min_bars', '场内基金60分钟K线行情', 'mins', 'FD', 'h', '', 'ts_code', '5'],

    'fund_daily':
        ['bars', '场内基金每日K线行情', 'data', 'FD', 'd', '', '', ''],

    'fund_weekly':
        ['bars', '场内基金周K线行情', 'data', 'FD', 'w', '', '', ''],

    'fund_monthly':
        ['bars', '场内基金月K线行情', 'data', 'FD', 'm', '', '', ''],

    'fund_nav':
        ['fund_nav', '场外基金每日净值', 'data', 'FD', 'd', '', '', ''],

    'fund_share':
        ['fund_share', '基金份额', 'data', 'FD', 'none', '', '', ''],

    'fund_manager':
        ['fund_manager', '基金经理', 'events', 'FD', 'none', '', '', ''],

    'fund_portfolio':
        ['fund_portfolio', '公募基金持仓', 'comp', 'FD', 'd', '', '', ''],

    'future_mapping':  # New, 期货合约映射表!
        ['future_mapping', '期货合约映射表', 'data', 'FT', 'd', '', '', ''],

    'future_1min':  # future_xmin 表应该通过trade_time(start/end)来切表索引，而不是通过table_index
        ['future_mins', '期货分钟K线行情', 'mins', 'FT', '1min', '', 'ts_code', '30'],

    'future_5min':
        ['future_mins', '期货5分钟K线行情', 'mins', 'FT', '5min', '', 'ts_code', '10'],

    'future_15min':
        ['future_mins', '期货15分钟K线行情', 'mins', 'FT', '15min', '', 'ts_code', '10'],

    'future_30min':
        ['future_mins', '期货30分钟K线行情', 'mins', 'FT', '30min', '', 'ts_code', '5'],

    'future_hourly':
        ['future_mins', '期货60分钟K线行情', 'mins', 'FT', 'h', '', 'ts_code', '5'],

    'future_daily':
        ['future_daily', '期货每日行情', 'data', 'FT', 'd', '', '', ''],

    'future_weekly':  # New, 期货周线行情!
        ['future_daily', '期货周线行情', 'data', 'FT', 'w', '', '', ''],

    'future_monthly':  # New, 期货月线行情!
        ['future_daily', '期货月线行情', 'data', 'FT', 'm', '', '', ''],

    'options_1min':  # options_xmin 表应该通过trade_time(start/end)来切表索引，而不是通过table_index
        ['min_bars', '期权分钟K线行情', 'mins', 'OPT', '1min', '', 'ts_code', '30'],

    'options_5min':
        ['min_bars', '期权5分钟K线行情', 'mins', 'OPT', '5min', '', 'ts_code', '10'],

    'options_15min':
        ['min_bars', '期权15分钟K线行情', 'mins', 'OPT', '15min', '', 'ts_code', '10'],

    'options_30min':
        ['min_bars', '期权30分钟K线行情', 'mins', 'OPT', '30min', '', 'ts_code', '5'],

    'options_hourly':
        ['min_bars', '期权60分钟K线行情', 'mins', 'OPT', 'h', '', 'ts_code', '5'],

    'options_daily':
        ['options_daily', '期权每日行情', 'data', 'OPT', 'd', '', '', ''],

    'stock_adj_factor':
        ['adj_ratios', '股票除权比率', 'adj', 'E', 'd', '', '', ''],

    'stock_conv_factor':
        ['conv_factors', '股票转换因子', 'adj', 'E', 'd', '', '', ''],

    'fund_adj_factor':
        ['adj_ratios', '基金除权比率', 'adj', 'FD', 'd', '', '', ''],

    'stock_indicator':
        ['stock_indicator', '股票技术指标', 'data', 'E', 'd', '', '', ''],

    'holder_number':
        ['holder_number', 'A股股东人数', 'data', 'E', 'd', '', '', ''],

    'stock_indicator2':
        ['stock_indicator2', '股票技术指标备用表', 'data', 'E', 'd', '', '', ''],

    'hk_stock_indicator':
        ['hk_indicators', '港股技术指标', 'data', 'E-HK', 'd', '', '', ''],

    'us_stock_indicator':
        ['hk_us_indicators', '美股技术指标', 'data', 'E-US', 'd', '', '', ''],

    'index_indicator':
        ['index_indicator', '指数关键指标', 'data', 'IDX', 'd', '', '', ''],

    'index_weight':
        ['index_weight', '指数成分', 'comp', 'IDX', 'm', '', '', ''],

    'income':
        ['income', '上市公司利润表', 'report', 'E', 'q', '', '', ''],

    'balance':
        ['balance', '上市公司资产负债表', 'report', 'E', 'q', '', '', ''],

    'cashflow':
        ['cashflow', '上市公司现金流量表', 'report', 'E', 'q', '', '', ''],

    'financial':
        ['financial', '上市公司财务指标', 'report', 'E', 'q', '', '', ''],

    'forecast':
        ['forecast', '上市公司财报预测', 'report', 'E', 'q', '', '', ''],

    'fina_mainbz':
        ['fina_mainbz', '主营构成', 'report', 'E', 'q', '', '', ''],

    'report_rc':
        ['report_rc', '券商卖方盈利预测', 'report', 'E', 'd', '', '', ''],

    'estimates':
        ['estimates', '盈利预测/实际值快照', 'report', 'E', 'q', '', '', ''],

    'express':
        ['express', '上市公司财报快报', 'report', 'E', 'q', '', '', ''],

    'disclosure_date':
        ['disclosure_date', '上市公司财报披露计划', 'report', 'E', 'q', '', '', ''],

    # 'dividend':  # New, 分红送股!
    #     ['dividend', '分红送股', 'events', 'E', 'd', '', '', ''],

    'dividend':
        ['dividend', 'A股现金分红', 'events', 'E', 'd', '', '', ''],

    'spinoff':  # A 股没有实物分派子公司股票的分拆，只建表
        ['us_spinoff', 'A股分拆上市', 'events', 'E', 'd', '', '', ''],

    'split':
        ['split', 'A股拆股合股(送股、转增)', 'events', 'E', 'd', '', '', ''],

    'equity_change':
        ['us_equity_change', 'A股股本变动', 'events', 'E', 'd', '', '', ''],

    'allotment':
        ['us_allotment', 'A股配股', 'events', 'E', 'd', '', '', ''],

    'top_list':  # New, 龙虎榜交易明细!
        ['top_list', '龙虎榜交易明细', 'events', 'E', 'd', '', '', ''],

    'top_inst':  # New, 龙虎榜机构交易明细!
        ['top_inst', '龙虎榜机构交易明细', 'events', 'E', 'd', '', '', ''],

    'sw_industry_detail':  # New, 申万行业分类明细(成分股)!
        ['sw_industry_detail', '申万行业分类明细', 'comp', 'IDX', 'none', '', '', ''],

    'block_trade':  # New, 大宗交易!
        ['block_trade', '大宗交易', 'events', 'E', 'd', '', '', ''],

    'stock_holder_trade':  # New, 股东交易（股东增减持）!
        ['stock_holder_trade', '股东交易', 'events', 'E', 'd', '', '', ''],

    'margin':  # New, 融资融券交易概况!
        ['margin', '融资融券交易概况', 'reference', 'none', 'd', '', '', ''],

    'margin_detail':  # New, 融资融券交易明！
        ['margin_detail', '融资融券交易明细', 'events', 'E', 'd', '', '', ''],

    'shibor':
        ['shibor', '上海银行间行业拆放利率(SHIBOR)', 'reference', 'none', 'd', '', '', ''],

    'libor':
        ['libor', '伦敦银行间行业拆放利率(LIBOR)', 'reference', 'none', 'd', '', '', ''],

    'hibor':
        ['hibor', '香港银行间行业拆放利率(HIBOR)', 'reference', 'none', 'd', '', '', ''],

    'wz_index':  # New, 温州民间借贷指数!
        ['wz_index', '温州民间借贷指数', 'reference', 'none', 'd', '', '', ''],

    'gz_index':  # New, 广州民间借贷指数!
        ['gz_index', '广州民间借贷指数', 'reference', 'none', 'd', '', '', ''],

    'cn_gdp':  # New, 国内生产总值季度数据!
        ['cn_gdp', '国内生产总值年度数据', 'reference', 'none', 'q', '', '', ''],

    'cn_cpi':  # New, 居民消费价格指数月度数据!
        ['cn_cpi', '居民消费价格指数月度数据', 'reference', 'none', 'm', '', '', ''],

    'cn_ppi':  # New, 工业品出厂价格指数月度数据!
        ['cn_ppi', '工业品出厂价格指数月度数据', 'reference', 'none', 'm', '', '', ''],

    'cn_money':  # New, 中国货币供应量!
        ['cn_money', '中国货币供应量', 'reference', 'none', 'm', '', '', ''],

    'cn_sf':  # New, 中国社会融资规模月度数据!
        ['cn_sf', '中国社会融资规模月度数据', 'reference', 'none', 'm', '', '', ''],

    'cn_pmi':  # New, 采购经理人指数月度数据!
        ['cn_pmi', '采购经理人指数月度数据', 'reference', 'none', 'm', '', '', ''],

}
# Table schema，定义所有数据表的列名、数据类型、限制、主键以及注释，用于定义数据表的结构
TABLE_SCHEMA = {

    # TODO: for v1.5:
    #  在live_account_master表中增加运行基本设置的字段如交易柜台连接设置、log设置、交易时间段设置、用户权限设置等，动态修改
    'sys_op_live_accounts':  # 实盘交易账户表
        {'columns':    ['account_id', 'user_name', 'created_time', 'cash_amount', 'available_cash', 'total_invest'],
         'dtypes':     ['int', 'varchar(20)', 'datetime', 'double', 'double', 'double'],
         'remarks':    ['运行账号ID', '用户名', '创建时间', '现金总额', '可用现金总额', '总投资额'],
         'prime_keys': [0],
         },

    'sys_op_positions':  # 实盘持仓表
        {'columns':    ['pos_id', 'account_id', 'symbol', 'position', 'qty', 'available_qty', 'cost'],
         'dtypes':     ['int', 'int', 'varchar(20)', 'varchar(5)', 'double', 'double', 'double'],
         'remarks':    ['持仓ID', '运行账号ID', '资产代码', '持仓类型(多long/空short)', '持仓数量', '可用数量',
                        '持仓成本'],
         'prime_keys': [0],
         },

    'sys_op_trade_orders':  # 实盘交易订单表
        {'columns':    ['order_id', 'pos_id', 'direction', 'order_type', 'qty', 'price',
                        'submitted_time', 'status', 'broker_order_id', 'broker_name'],
         'dtypes':     ['int', 'int', 'varchar(10)', 'varchar(8)', 'double', 'double',
                        'datetime', 'varchar(15)', 'varchar(64)', 'varchar(64)'],
         'remarks':    ['交易订单ID', '持仓ID', '交易方向(买Buy/卖Sell)', '委托类型(市价单/限价单)', '委托数量',
                        '委托报价',
                        '委托时间', '状态(提交submitted/部分成交partial-filled/全部成交filled/取消canceled/拒单rejected)',
                        '券商委托号（受理成功后写入）', '券商名称（可选，用于多柜台排障）'],
         'prime_keys': [0]
         },

    'sys_op_trade_results':  # 实盘交易结果表
        {'columns':    ['result_id', 'order_id', 'filled_qty', 'price', 'transaction_fee', 'execution_time',
                        'canceled_qty', 'delivery_amount', 'delivery_status', 'broker_result_id'],
         'dtypes':     ['int', 'int', 'double', 'double', 'double', 'datetime',
                        'double', 'double', 'varchar(2)', 'varchar(64)'],
         'remarks':    ['交易结果ID', '交易订单ID', '成交数量', '成交价格', '交易费用', '成交时间',
                        '取消交易数量', '交割数量(现金或证券)', '交割状态{ND, DL}', '回报幂等键（券商成交回报ID）'],
         'prime_keys': [0],
         },

    'trade_calendar':  # 交易日历表
        {'columns':    ['cal_date', 'exchange', 'is_open', 'pretrade_date'],
         'dtypes':     ['date', 'varchar(9)', 'tinyint', 'date'],
         'remarks':    ['日期', '交易所', '是否交易', '上一交易日'],
         'prime_keys': [0, 1]
         },

    'foreign_trade_cal':  # 国外股市交易日历表
        {'columns':    ['cal_date', 'is_open', 'pretrade_date'],
         'dtypes':     ['date', 'tinyint', 'date'],
         'remarks':    ['日期', '是否交易', '上一交易日'],
         'prime_keys': [0]
         },

    'stock_basic':  # A 股基本信息表：us_stock_basic 的结构(一行 = 一只证券用某个代码的一段时间，tsfuncs.stock_basic) + tushare 的字段
        {'columns':    ['ts_code', 'start_date', 'end_date', 'symbol', 'name', 'area', 'industry', 'fullname',
                        'enname', 'cnspell', 'market', 'exchange', 'curr_type', 'is_hs', 'list_date', 'cur_code', 'src_error',
                        'in_pool', 'stock_daily', 'stock_adj_factor', 'stock_indicator', 'income', 'balance', 'cashflow',
                        'forecast', 'express', 'disclosure_date', 'report_rc', 'dividend', 'split', 'equity_change', 'fina_mainbz',
                        'stock_conv_factor', 'holder_number'],
         'dtypes':     ['varchar(20)', 'date', 'date', 'varchar(6)', 'varchar(20)', 'varchar(10)', 'varchar(10)', 'text',
                        'text', 'varchar(40)', 'varchar(6)', 'varchar(6)', 'varchar(6)', 'varchar(2)', 'date', 'varchar(20)',
                        'varchar(1)'] + ['varchar(1)'] * 17,
         'remarks':    ['证券代码', '起始日', '截止日(空为现在的行；退市的为退市日)', '股票代码', '股票名称', '地域', '所属行业',
                        '股票全称', '英文全称', '拼音缩写', '市场类型', '交易所代码', '交易货币', '是否沪深港通',
                        '上市日期(改代码后 tushare 沿用旧代码的)', '现代码(同一只证券各行相同)',
                        '源错(Y：手动查实数据源记错，这个代码没真用过，只是数据存在它下面)',
                        '在股票池(Y：下载；N：锁住，DOWNLOAD_DESIGN #10)'] + ['全量标记(Y：这一行的代码全量下过，列名 = 表名)'] * 16,
         'kinds':      dict.fromkeys(['end_date', 'cur_code', 'src_error', 'in_pool', 'stock_daily', 'stock_adj_factor', 'stock_indicator',
                                      'income', 'balance', 'cashflow', 'forecast', 'express', 'disclosure_date', 'report_rc',
                                      'dividend', 'split', 'equity_change', 'fina_mainbz', 'stock_conv_factor', 'holder_number'], ('internal', 1)),
         'prime_keys': [0, 1]
         },

    'hk_stock_basic':  # 港股基本信息表：us_stock_basic 的结构(一行 = 一只证券用某个代码的一段时间) + cnname + 理杏仁 hk/company 的字段
        {'columns':    ['ts_code', 'start_date', 'end_date', 'name', 'cnname', 'exchange', 'sector', 'industry', 'sub_industry', 'industry_code',
                        'country', 'isin', 'cusip', 'list_date', 'shares_per_lot', 'fs_type', 'mutual_markets', 'a_code', 'cur_code', 'src_error',
                        'in_pool', 'hk_stock_daily', 'hk_stock_adj_factor', 'hk_stock_indicator', 'hk_split', 'hk_allotment',
                        'hk_dividend', 'hk_spinoff', 'hk_equity_change', 'hk_income', 'hk_income_fmp', 'hk_balance',
                        'hk_balance_fmp', 'hk_cashflow', 'hk_mainbz', 'hk_stock_conv_factor'],
         'dtypes':     ['varchar(20)', 'date', 'date', 'varchar(255)', 'varchar(80)', 'varchar(10)',
                        'varchar(40)', 'varchar(80)', 'varchar(80)', 'varchar(12)', 'varchar(4)', 'varchar(12)', 'varchar(9)',
                        'date', 'int', 'varchar(20)', 'varchar(20)', 'varchar(20)', 'varchar(20)', 'varchar(1)'] + ['varchar(1)'] * 16,
         'remarks':    ['股票代码', '起始日', '截止日(空为现在的行；退市的为退市日)', '公司名称(英文)', '公司名称(简体中文)', '交易所',
                        '恒生行业分类一级', '恒生行业分类二级', '恒生行业分类三级', '三级行业代码(如 H702015，前缀即一二级)', '国家', 'ISIN', 'CUSIP',
                        '上市日(理杏仁 ipoDate)', '每手股数', '财报类型(non_financial/bank/security/insurance/reit/other_financial)',
                        '互联互通(ah 等，逗号分隔)', 'A+H 对应的 A 股代码', '现代码(同一只证券各行相同)',
                        '源错(Y：手动查实数据源记错，这个代码没真用过，只是数据存在它下面)',
                        '在股票池(Y：下载；N：锁住，DOWNLOAD_DESIGN #10)'] +
                       ['全量标记(Y：这一行的代码全量下过，列名 = 表名；两个通道各写一部分列的表，第二个通道用 表名_通道)'] * 15,
         'kinds':      dict.fromkeys(['end_date', 'cur_code', 'src_error', 'in_pool', 'hk_stock_daily', 'hk_stock_adj_factor', 'hk_stock_indicator',
                                      'hk_split', 'hk_allotment', 'hk_dividend', 'hk_spinoff', 'hk_equity_change', 'hk_income',
                                      'hk_income_fmp', 'hk_balance', 'hk_balance_fmp', 'hk_cashflow', 'hk_mainbz',
                                      'hk_stock_conv_factor'], ('internal', 1)),
         'prime_keys': [0, 1]
         },

    'us_fund_basic':  # 美股ETF基本信息表(FMP etf/info)，只存不随时间变的字段
        {'columns':    ['ts_code', 'name', 'fund_type', 'management', 'found_date', 'expense_ratio',
                        'nav_currency', 'domicile', 'isin', 'cusip', 'website', 'description'],
         'dtypes':     ['varchar(20)', 'varchar(255)', 'varchar(40)', 'varchar(100)', 'date', 'double',
                        'varchar(4)', 'varchar(10)', 'varchar(12)', 'varchar(9)', 'varchar(255)', 'text'],
         'remarks':    ['基金代码', '名称', '资产类别', '管理人', '成立日期', '费率(%)',
                        '净值币种', '注册地', 'ISIN', 'CUSIP', '官网', '简介'],
         'kinds':      {'expense_ratio': ('pct', 1)},
         'prime_keys': [0]},

    'us_index_basic':  # 美股指数基本信息(FMP index-list)，只留 USD 计价的指数
        {'columns':    ['ts_code', 'name', 'exchange', 'currency'],
         'dtypes':     ['varchar(20)', 'varchar(120)', 'varchar(10)', 'varchar(3)'],
         'remarks':    ['指数代码(如 ^NDX)', '指数名称', '交易所', '币种'],
         'prime_keys': [0]},

    'fx_basic':  # 外汇货币对基本信息(FMP forex-list)，只留对 USD 报价的货币对
        {'columns':    ['ts_code', 'from_currency', 'to_currency', 'from_name', 'to_name'],
         'dtypes':     ['varchar(10)', 'varchar(3)', 'varchar(3)', 'varchar(60)', 'varchar(60)'],
         'remarks':    ['货币对代码(如 EURUSD)', '基础货币', '报价货币', '基础货币名称', '报价货币名称'],
         'prime_keys': [0]},

    'crypto_basic':  # 加密货币基本信息，不调接口，清单在 map 里；几张 1 分钟线、全球指数的清单表共用
        {'columns':    ['ts_code', 'name'],
         'dtypes':     ['varchar(10)', 'varchar(60)'],
         'remarks':    ['代码(FMP 写法，对 USD 报价，如 BTCUSD)', '名称'],
         'prime_keys': [0]},

    'crypto_daily':  # 加密货币日线行情：us_daily 的列，FMP 的 volume 是美元额，放成交额
        {'columns':    ['ts_code', 'trade_date', 'open', 'high', 'low', 'close', 'amount'],
         'dtypes':     ['varchar(20)', 'date', 'float', 'float', 'float', 'float', 'double'],
         'remarks':    ['代码', '交易日期', '开盘价', '最高价', '最低价', '收盘价', '成交额(美元)'],
         'kinds':      {'amount': ('money', 1)},
         'prime_keys': [0, 1]},

    'fx_daily':  # 外汇日线行情(FMP historical-price-eod/full)，列名同 us_daily
        {'columns':    ['ts_code', 'trade_date', 'open', 'high', 'low', 'close', 'vol'],
         'dtypes':     ['varchar(10)', 'date', 'double', 'double', 'double', 'double', 'double'],
         'remarks':    ['货币对代码', '交易日期', '开盘价', '最高价', '最低价', '收盘价', '成交量(不明)'],   # FMP 没说外汇的 vol 是什么
         'kinds':      {'vol': ('internal', 1)},   # 单位不明，不返回
         'prime_keys': [0, 1]},

    'us_treasury':  # 美国国债收益率(FMP treasury-rates)，期限列名同 shibor
        {'columns':    ['date', '1m', '2m', '3m', '6m', '1y', '2y', '3y', '5y', '7y', '10y', '20y', '30y'],
         'dtypes':     ['date'] + ['float'] * 12,
         'remarks':    ['日期', '1个月', '2个月', '3个月', '6个月', '1年', '2年', '3年', '5年', '7年', '10年', '20年',
                        '30年'],
         'kinds':      dict.fromkeys(['1m', '2m', '3m', '6m', '1y', '2y', '3y', '5y', '7y', '10y', '20y', '30y'], ('pct', 1)),
         'prime_keys': [0]},

    'us_stock_basic':  # 美股基本信息表：一行 = 一只证券用某个代码的一段时间，只记此刻的状态(sharadarfuncs._diff_rows)
        {'columns':    ['ts_code', 'start_date', 'end_date', 'name', 'exchange', 'sector', 'industry', 'country', 'isin', 'cusip',
                        'list_date', 'cur_code', 'src_error',
                        'in_pool', 'us_stock_daily', 'us_stock_adj_factor', 'us_stock_indicator', 'us_split', 'us_dividend',
                        'us_spinoff', 'us_equity_change', 'us_income', 'us_balance', 'us_cashflow', 'us_mainbz',
                        'us_stock_conv_factor'],
         'dtypes':     ['varchar(20)', 'date', 'date', 'varchar(255)', 'varchar(10)',
                        'varchar(40)', 'varchar(80)', 'varchar(4)', 'varchar(12)', 'varchar(9)',
                        'date', 'varchar(20)', 'varchar(1)'] + ['varchar(1)'] * 13,
         'remarks':    ['股票代码', '起始日', '截止日(空为现在的行；退市的为最后交易日)', '公司名称', '交易所(NASDAQ/NYSE/AMEX/CBOE)',
                        '板块', '行业', '国家', 'ISIN(仅指数成分部分)', 'CUSIP(仅指数成分部分)',
                        '上市日(Sharadar 最早价格日，1998 年前上市的约为 1997-12-31)', '现代码(同一只证券各行相同)',
                        '源错(Y：手动查实数据源记错，这个代码没真用过，只是数据存在它下面)',
                        '在股票池(Y：下载；N：锁住，DOWNLOAD_DESIGN #10)'] + ['全量标记(Y：这一行的代码全量下过，列名 = 表名)'] * 12,
         'kinds':      dict.fromkeys(['end_date', 'cur_code', 'src_error', 'in_pool', 'us_stock_daily', 'us_stock_adj_factor', 'us_stock_indicator',
                                      'us_split', 'us_dividend', 'us_spinoff', 'us_equity_change', 'us_income', 'us_balance',
                                      'us_cashflow', 'us_mainbz', 'us_stock_conv_factor'], ('internal', 1)),
         'prime_keys': [0, 1]
        },

    'global_stock_basic':  # 全球(美港 A 以外)股票基本信息表：us_stock_basic 的结构；只有快照表，没有全量标记列
        {'columns':    ['ts_code', 'start_date', 'end_date', 'name', 'exchange', 'sector', 'industry', 'country', 'currency',
                        'isin', 'list_date', 'cur_code', 'src_error', 'in_pool'],
         'dtypes':     ['varchar(20)', 'date', 'date', 'varchar(255)', 'varchar(10)', 'varchar(40)', 'varchar(80)',
                        'varchar(4)', 'varchar(3)', 'varchar(12)', 'date', 'varchar(20)', 'varchar(1)', 'varchar(1)'],
         'remarks':    ['股票代码(FMP 写法，带交易所后缀，如 7203.T)', '起始日', '截止日(空为现在的行)', '公司名称', '交易所(FMP 简称，如 JPX)',
                        '板块', '行业', '国家', '交易币种(FMP 原样，如 JPY、GBp)', 'ISIN',
                        '上市日(FMP ipoDate；早于 FMP 数据起点的为数据起点，如 2000-01-03)', '现代码(同一只证券各行相同)',
                        '源错(Y：手动查实数据源记错，这个代码没真用过，只是数据存在它下面)',
                        '在股票池(Y：下载；N：锁住，DOWNLOAD_DESIGN #10)'],
         'prime_keys': [0, 1]
        },

    'delisted_stock_basic':  # A 股退市股票基本信息表：全部退市的，结构同 stock_basic 里退市的行；只在全量时下载。stock_basic 的退市是不再维护的状态
        {'columns':    ['ts_code', 'start_date', 'end_date', 'name', 'market', 'exchange', 'list_date', 'cur_code'],
         'dtypes':     ['varchar(20)', 'date', 'date', 'varchar(20)', 'varchar(6)', 'varchar(6)', 'date', 'varchar(20)'],
         'remarks':    ['证券代码', '起始日(上市日)', '退市日', '股票名称', '市场类型', '交易所代码', '上市日期', '现代码(同证券代码)'],
         'kinds':      dict.fromkeys(['start_date', 'cur_code'], ('internal', 1)),
         'prime_keys': [0, 1]
         },

    'name_changes':  # 股票名称变更表
        {'columns':    ['ts_code', 'start_date', 'name', 'end_date', 'ann_date', 'change_reason'],
         'dtypes':     ['varchar(20)', 'date', 'varchar(20)', 'date', 'date', 'text'],
         'remarks':    ['证券代码', '开始日期', '证券名称', '结束日期', '公告日期', '变更原因'],
         'prime_keys': [0, 1]
         },

    'stock_company':  # 上市公司基本信息表
        {'columns':    ['ts_code', 'exchange', 'chairman', 'manager', 'secretary',
                        'reg_capital', 'setup_date', 'province', 'city', 'introduction',
                        'website', 'email', 'office', 'employees', 'main_business', 'business_scope'],
         'dtypes':     ['varchar(10)', 'varchar(10)', 'varchar(48)', 'varchar(48)', 'varchar(48)',
                        'float', 'date', 'varchar(20)', 'varchar(20)', 'text',
                        'text', 'text', 'text', 'int', 'text', 'text'],
        'remarks':    ['股票代码', '交易所代码', '法人代表', '总经理', '董秘',
                        '注册资本', '注册日期', '所在省份', '所在城市', '公司介绍',
                        '公司主页', '电子邮件', '办公室地址', '员工人数', '主要业务及产品', '经营范围'],
         'prime_keys': [0]
         },

    'stk_managers':  # 上市公司管理层表 -- REFINE!
        {'columns':    ['ts_code', 'ann_date', 'name', 'gender', 'lev',
                        'title', 'edu', 'national', 'birthday', 'begin_date',
                        'end_date', 'resume'],
         'dtypes':     ['varchar(10)', 'date', 'varchar(48)', 'varchar(10)', 'varchar(48)',
                        'varchar(48)', 'varchar(30)', 'varchar(30)', 'varchar(10)', 'varchar(10)',
                        'varchar(10)', 'text'],
         'remarks':    ['TS股票代码', '公告日期', '姓名', '性别', '岗位类别',
                        '岗位', '学历', '国籍', '出生年月', '上任日期',
                        '离任日期', '个人简历'],
         'prime_keys': [0, 1, 2]
         },

    'new_share':  # IPO新股列表
        {'columns':     ['ts_code', 'sub_code', 'name', 'ipo_date', 'issue_date',
                         'amount', 'market_amount', 'price', 'pe', 'limit_amount',
                         'funds', 'ballot'],
         'dtypes':      ['varchar(20)', 'varchar(20)', 'varchar(50)', 'date', 'date',
                         'float', 'float', 'float', 'float', 'float',
                         'float', 'float'],
         'remarks':     ['TS股票代码', '申购代码', '名称', '上网发行日期', '上市日期',
                         '发行总量（万股）', '上网发行总量（万股）', '发行价格', '市盈率', '个人申购上限（万股）',
                         '募集资金（亿元）', '中签率'],
         'prime_keys':  [0]
         },

    'money_flow':  # 个股资金流向：按每笔成交额分档，小单 5 万元以下、中单 5–20 万、大单 20–100 万、特大单 100 万以上
        {'columns':     ["ts_code", "trade_date", "buy_sm_vol", "buy_sm_amount", "sell_sm_vol", "sell_sm_amount",
                         "buy_md_vol", "buy_md_amount", "sell_md_vol", "sell_md_amount", "buy_lg_vol", "buy_lg_amount",
                         "sell_lg_vol", "sell_lg_amount", "buy_elg_vol", "buy_elg_amount", "sell_elg_vol",
                         "sell_elg_amount", "net_mf_vol", "net_mf_amount"],
         'dtypes':      ["varchar(20)", "date", "int", "double", "int", "double",
                         "int", "double", "int", "double", "int", "double",
                         "int", "double", "int", "double", "int",
                         "double", "int", "double"],
         'remarks':     ["证券代码", "交易日期", "小单买入量（手）", "小单买入金额（万元）", "小单卖出量（手）", "小单卖出金额（万元）",
                         "中单买入量（手）", "中单买入金额（万元）", "中单卖出量（手）", "中单卖出金额（万元）", "大单买入量（手）", "大单买入金额（万元）",
                         "大单卖出量（手）", "大单卖出金额（万元）", "特大单买入量（手）", "特大单买入金额（万元）", "特大单卖出量（手）",
                         "特大单卖出金额（万元）", "净流入量（手）", "净流入额（万元）"],
         'kinds':       {f'{side}_{size}_{what}': kind for side in ('buy', 'sell') for size in ('sm', 'md', 'lg', 'elg')
                         for what, kind in (('vol', ('share', 100)), ('amount', ('money', 1e4)))}
                        | {'net_mf_vol': ('share', 100), 'net_mf_amount': ('money', 1e4)},
         'prime_keys':  [0, 1]
         },

    'stock_limit':  # 涨跌停价格：停牌的也有；不设涨跌停的日子(新股头几天、退市整理首日)数据源给 99999 以上和 0.01
        {'columns':     ["ts_code", "trade_date", "up_limit", "down_limit"],
         'dtypes':      ["varchar(20)", "date", "double", "double"],
         'remarks':     ["TS股票代码", "交易日期", "涨停价", "跌停价"],
         'prime_keys':  [0, 1]
         },

    'stock_suspend':  # New, 停复牌信息!
        {'columns':     ["ts_code", "trade_date", "suspend_timing", "suspend_type"],
         'dtypes':      ["varchar(10)", "date", "varchar(40)", "varchar(2)"],
         'remarks':     ["证券代码", "停复牌日期", "日内停牌时间段", "停复牌类型：S-停牌，R-复牌"],
         'prime_keys':  [0, 1]
         },

    'hs_money_flow':  # New, 沪深股通资金流向!
        {'columns':     ["trade_date", "ggt_ss", "ggt_sz", "hgt", "sgt", "north_money",
                         "south_money"],
         'dtypes':      ["date", "float", "float", "float", "float", "float",
                         "float"],
         'remarks':     ["交易日期", "港股通（上海）", "港股通（深圳）", "沪股通（百万元）", "深股通（百万元）", "北向资金（百万元）",
                         "南向资金（百万元）"],
         'prime_keys':  [0]
         },

    'hs_top10_stock':  # New, 沪深股通十大成交股!
        {'columns':     ["ts_code", "trade_date", "name", "close", "change", "rank", "market_type", "amount",
                         "net_amount", "buy", "sell"],
         'dtypes':      ["varchar(10)", "date", "varchar(10)", "float", "float", "int", "varchar(3)", "float",
                         "float", "float", "float"],
         'remarks':     ["证券代码", "交易日期", "股票名称", "收盘价", "涨跌额", "资金排名", "市场类型（1：沪市 3：深市）", "成交金额（元）",
                         "净成交金额（元）", "买入金额（元）", "卖出金额（元）"],
         'prime_keys':  [0, 1]
         },

    'hk_top10_stock':  # New, 港股通十大成交股!
        {'columns':     ["ts_code", "trade_date", "name", "close", "p_change", "rank", "market_type",
                         "amount", "net_amount", "sh_amount", "sh_net_amount", "sh_buy", "sh_sell",
                         "sz_amount", "sz_net_amount", "sz_buy", "sz_sell"],
         'dtypes':      ["varchar(10)", "date", "varchar(10)", "float", "float", "varchar(10)", "varchar(4)",
                         "float", "float", "float", "float", "float", "float",
                         "float", "float", "float", "float"],
         'remarks':     ["证券代码", "交易日期", "股票名称", "收盘价", "涨跌幅", "资金排名", "市场类型 2：港股通（沪） 4：港股通（深）",
                         "累计成交金额（元）", "净买入金额（元）", "沪市成交金额（元）", "沪市净买入金额（元）", "沪市买入金额（元）", "沪市卖出金额",
                         "深市成交金额（元）", "深市净买入金额（元）", "深市买入金额（元）", "深市卖出金额（元）"],
         'prime_keys':  [0, 1]
         },

    'index_basic':  # 指数基本信息表
        {'columns':    ['ts_code', 'name', 'fullname', 'market', 'publisher',
                        'index_type', 'category', 'base_date', 'base_point', 'list_date', 'weight_rule',
                        'desc', 'exp_date'],
         'dtypes':     ['varchar(24)', 'text', 'text', 'varchar(8)', 'varchar(30)',
                        'varchar(30)', 'varchar(6)', 'date', 'float', 'date', 'text',
                        'text', 'date'],
        'remarks':    ['证券代码', '简称', '指数全称', '市场', '发布方',
                        '指数风格', '指数类别', '基期', '基点', '发布日期', '加权方式',
                        '描述', '终止日期'],
         'prime_keys': [0]
         },

    'fund_basic':  # 基金基本信息表
        {'columns':    ['ts_code', 'name', 'management', 'custodian', 'fund_type', 'found_date',
                        'due_date', 'list_date', 'issue_date', 'delist_date', 'issue_amount', 'm_fee',
                        'c_fee', 'duration_year', 'p_value', 'min_amount', 'exp_return', 'benchmark',
                        'status', 'invest_type', 'type', 'trustee', 'purc_startdate', 'redm_startdate',
                        'market'],
         'dtypes':     ['varchar(24)', 'varchar(48)', 'varchar(20)', 'varchar(20)', 'varchar(8)',
                        'date', 'date', 'date', 'date', 'date', 'float', 'float', 'float', 'float',
                        'float', 'float', 'float', 'text', 'varchar(2)', 'varchar(10)', 'varchar(10)',
                        'varchar(10)', 'date', 'date', 'varchar(2)'],
         'remarks':    ['证券代码', '简称', '管理人', '托管人', '投资类型', '成立日期', '到期日期', '上市时间',
                        '发行日期', '退市日期', '发行份额(亿)', '管理费', '托管费', '存续期', '面值',
                        '起点金额(万元)', '预期收益率', '业绩比较基准', '存续状态D摘牌 I发行 L已上市',
                        '投资风格', '基金类型', '受托人', '日常申购起始日', '日常赎回起始日', 'E场内O场外'],
         'prime_keys': [0]
         },

    'future_basic':  # 期货基本信息表
        {'columns':    ['ts_code', 'symbol', 'exchange', 'name', 'fut_code', 'multiplier', 'trade_unit',
                        'per_unit', 'quote_unit', 'quote_unit_desc', 'd_mode_desc', 'list_date',
                        'delist_date', 'd_month', 'last_ddate', 'trade_time_desc'],
         'dtypes':     ['varchar(24)', 'varchar(12)', 'varchar(8)', 'varchar(40)', 'varchar(12)',
                        'float', 'varchar(4)', 'float', 'text', 'text', 'text',
                        'date', 'date', 'varchar(6)', 'date', 'text'],
        'remarks':    ['证券代码', '交易标识', '交易市场', '中文简称', '合约产品代码', '合约乘数',
                        '交易计量单位', '交易单位(每手)', '报价单位', '最小报价单位说明', '交割方式说明',
                        '上市日期', '最后交易日期', '交割月份', '最后交割日', '交易时间说明'],
         'prime_keys': [0]
         },

    'opt_basic':  # 期权基本信息表
        {'columns':    ['ts_code', 'exchange', 'name', 'per_unit', 'opt_code', 'opt_type', 'call_put',
                        'exercise_type', 'exercise_price', 's_month', 'maturity_date', 'list_price',
                        'list_date', 'delist_date', 'last_edate', 'last_ddate', 'quote_unit',
                        'min_price_chg'],
         'dtypes':     ['varchar(24)', 'varchar(6)', 'varchar(50)', 'varchar(10)', 'varchar(12)',
                        'varchar(6)', 'varchar(6)', 'varchar(6)', 'float', 'varchar(8)', 'date',
                        'float', 'date', 'date', 'date', 'date', 'varchar(12)', 'varchar(6)'],
         'remarks':    ['证券代码', '交易市场', '合约名称', '合约单位', '标准合约代码', '合约类型', '期权类型',
                        '行权方式', '行权价格', '结算月', '到期日', '挂牌基准价', '开始交易日期',
                        '最后交易日期', '最后行权日期', '最后交割日期', '报价单位', '最小价格波幅'],
         'prime_keys': [0]
         },

    'ths_index_basic':  # New, 同花顺指数基本信息
        {'columns':     ["ts_code", "name", "count", "exchange", "list_date", "type"],
         'dtypes':      ["varchar(14)", "text", "int", "varchar(4)", "date", "varchar(4)"],
         'remarks':     ["代码", "名称", "成分个数", "交易所", "上市日期", "N概念指数S特色指数"],
         'prime_keys':  [0]
         },

    'sw_industry_basic':  # New, 申万行业分类
        {'columns':     ["index_code", "industry_name", "parent_code", "level", "industry_code",
                         "is_pub", "src"],
         'dtypes':      ["varchar(14)", "varchar(40)", "varchar(6)", "varchar(6)", "varchar(10)",
                         "varchar(4)", "varchar(8)"],
         'remarks':     ["指数代码", "行业名称", "父级代码", "行业名称", "行业代码",
                         "是否发布了指数", "行业分类（SW申万）"],
         'prime_keys':  [0]
         },

    'bars':  # 日线行情表
        {'columns':    ['ts_code', 'trade_date', 'open', 'high', 'low', 'close', 'pre_close', 'change',
                        'pct_chg', 'vol', 'amount'],
         'dtypes':     ['varchar(20)', 'date', 'float', 'float', 'float', 'float', 'float', 'float',
                        'float', 'double', 'double'],
         'remarks':    ['证券代码', '交易日期', '开盘价', '最高价', '最低价', '收盘价', '昨收价', '涨跌额',
                        '涨跌幅', '成交量(手)', '成交额(千元)'],
         'kinds':      {'vol': ('share', 100), 'amount': ('money', 1e3)},
         'prime_keys': [0, 1]
         },

    'min_bars':  # 分钟K线行情表
        {'columns':    ['ts_code', 'trade_time', 'open', 'high', 'low', 'close', 'vol', 'amount'],
         'dtypes':     ['varchar(20)', 'datetime', 'float', 'float', 'float', 'float', 'double',
                        'double'],
         'remarks':    ['证券代码', '交易日期时间', '开盘价', '最高价', '最低价', '收盘价', '成交量(股)',
                        '成交额(元)'],
         'kinds':      {'vol': ('share', 1), 'amount': ('money', 1)},
         'prime_keys': [0, 1]
         },

    'hk_daily': # 港股日线行情表
        {'columns':    ['ts_code', 'trade_date', 'open', 'high', 'low', 'close', 'pre_close', 'change', 'pct_chg', 'vol', 'amount'],
         'dtypes':     ['varchar(20)', 'datetime', 'float', 'float', 'float', 'float', 'float', 'float',
                        'float', 'float', 'float'],
         'remarks':    ['股票代码', '交易日期', '开盘价', '最高价', '最低价', '收盘价', '昨收价', '涨跌额',
                        '涨跌幅(%)', '成交量(股)', '成交额(元)'],
         'prime_keys': [0, 1]
         },

    'us_daily': # 美股日线行情表(不复权，交易所原始价格)
        {'columns':    ['ts_code', 'trade_date', 'open', 'high', 'low', 'close', 'vol', 'split_factor'],
         'dtypes':     ['varchar(20)', 'date', 'float', 'float', 'float', 'float', 'double', 'double'],
         'remarks':    ['股票代码', '交易日期', '开盘价', '最高价', '最低价', '收盘价', '成交量(股)',
                        '拆股因子(源给拆股调整后的值时入库乘回用的 F：接口原值 = 开高低 ÷ F、成交量 × F；源给原始值为空)'],
         'kinds':      {'vol': ('share', 1), 'split_factor': ('internal', 1)},
         'prime_keys': [0, 1]
         },

    'hk_daily': # 港股日线行情表(不复权)：us_daily 的列 + 成交额
        {'columns':    ['ts_code', 'trade_date', 'open', 'high', 'low', 'close', 'vol', 'amount'],
         'dtypes':     ['varchar(20)', 'date', 'float', 'float', 'float', 'float', 'double', 'double'],
         'remarks':    ['股票代码', '交易日期', '开盘价', '最高价', '最低价', '收盘价', '成交量(股)', '成交额(港元)'],
         'kinds':      {'vol': ('share', 1), 'amount': ('money', 1)},
         'prime_keys': [0, 1]
         },

    'us_daily_adj': # 美股日线行情表（前复权）
        {'columns':    ['ts_code', 'trade_date', 'open', 'high', 'low', 'close', 'pre_close', 'change',
                        'pct_chg', 'vol', 'amount'],
         'dtypes':     ['varchar(20)', 'date', 'float', 'float', 'float', 'float', 'float', 'float',
                        'float', 'double', 'double'],
         'remarks':    ['股票代码', '交易日期', '开盘价(复权)', '最高价(复权)', '最低价(复权)', '收盘价(复权)', '昨收价(复权)', '涨跌额',
                        '涨跌幅', '成交量(股)', '成交额'],
         'prime_keys': [0, 1]
         },

    'us_estimates':  # 美股盈利预测快照(稀疏时点 change-log)：FMP 只给目标期截止日，一期由 (target_date, cumulative) 确定，不存我们算的财年、期别
        {'columns':    ['ts_code', 'trade_date', 'target_date', 'cumulative', 'period', 'currency',
                        'eps', 'eps_high', 'eps_low',
                        'revenue', 'revenue_high', 'revenue_low',
                        'net_profit', 'net_profit_high', 'net_profit_low',
                        'ebitda', 'ebitda_high', 'ebitda_low',
                        'ebit', 'ebit_high', 'ebit_low',
                        'sga_expense', 'sga_expense_high', 'sga_expense_low',
                        'target_price', 'dividend',
                        'num_analysts_eps', 'num_analysts_revenue', 'gps', 'split_factor'],
         'dtypes':     ['varchar(20)', 'date', 'date', 'tinyint', 'varchar(1)', 'varchar(3)',
                        'double', 'double', 'double',
                        'double', 'double', 'double',
                        'double', 'double', 'double',
                        'double', 'double', 'double',
                        'double', 'double', 'double',
                        'double', 'double', 'double',
                        'double', 'double',
                        'int', 'int', 'double', 'double'],
         'remarks':    ['股票代码', '快照日期(NYSE时区)', '预测目标期截止日(FMP 的 date，原样)', '累计(FMP period=quarter 记 0，annual 记 1)', '长短(Q 一季，H 半年，Y 全年；定不了为空)，不含第几季', '币种(IBES 行为 IBES 给的 CURCODE；FMP 不给：美港 FMP 行为空，读取时按财报申报币种补，A 股的 FMP 行按 FMP 财报的币种存)',
                        'EPS均值', 'EPS高', 'EPS低',
                        '营业收入均值', '营业收入高', '营业收入低',
                        '净利润均值', '净利润高', '净利润低',
                        'EBITDA均值', 'EBITDA高', 'EBITDA低',
                        'EBIT均值', 'EBIT高', 'EBIT低',
                        'SG&A均值', 'SG&A高', 'SG&A低',
                        '目标价', '股息率(%)',
                        'EPS预测师数', '营收预测师数',
                        'GAAP EPS均值(IBES GPS；FMP 不提供)',
                        '拆股因子(IBES 行 = later_factor 的 F(快照日, 版本日]，A、E：eps/gps 已乘回当时的原始值，接口原值 = 每股值 ÷ 本列；FMP 行为空)'],
         'kinds':      {'period': ('label', 1), 'split_factor': ('internal', 1),
                        'eps': ('per_share', 1), 'eps_high': ('per_share', 1), 'eps_low': ('per_share', 1), 'revenue': ('money', 1),
                        'revenue_high': ('money', 1), 'revenue_low': ('money', 1), 'net_profit': ('money', 1),
                        'net_profit_high': ('money', 1), 'net_profit_low': ('money', 1), 'ebitda': ('money', 1),
                        'ebitda_high': ('money', 1), 'ebitda_low': ('money', 1), 'ebit': ('money', 1), 'ebit_high': ('money', 1),
                        'ebit_low': ('money', 1), 'sga_expense': ('money', 1), 'sga_expense_high': ('money', 1),
                        'sga_expense_low': ('money', 1), 'target_price': ('per_share', 1), 'dividend': ('pct', 1),
                        'gps': ('per_share', 1)},
         'prime_keys': [0, 1, 2, 3]
         },

    'global_estimates':  # 全球(美港 A 以外)盈利预测快照：us_estimates 中 FMP 给的列，接口原样；不存币种(FMP 不给，只能推算)
        {'columns':    ['ts_code', 'trade_date', 'target_date', 'cumulative',
                        'eps', 'eps_high', 'eps_low',
                        'revenue', 'revenue_high', 'revenue_low',
                        'net_profit', 'net_profit_high', 'net_profit_low',
                        'ebitda', 'ebitda_high', 'ebitda_low',
                        'ebit', 'ebit_high', 'ebit_low',
                        'sga_expense', 'sga_expense_high', 'sga_expense_low',
                        'num_analysts_eps', 'num_analysts_revenue'],
         'dtypes':     ['varchar(20)', 'date', 'date', 'tinyint'] + ['double'] * 18 + ['int', 'int'],
         'remarks':    ['股票代码', '快照日期(NYSE时区，随美股日更)', '预测目标期截止日(FMP 的 date，原样)', '累计(FMP period=quarter 记 0，annual 记 1)',
                        'EPS均值', 'EPS高', 'EPS低',
                        '营业收入均值', '营业收入高', '营业收入低',
                        '净利润均值', '净利润高', '净利润低',
                        'EBITDA均值', 'EBITDA高', 'EBITDA低',
                        'EBIT均值', 'EBIT高', 'EBIT低',
                        'SG&A均值', 'SG&A高', 'SG&A低',
                        'EPS预测师数', '营收预测师数'],
         'prime_keys': [0, 1, 2, 3]
         },

    'us_income':
        {'columns':    ['ts_code', 'end_date', 'period', 'cumulative', 'currency', 'source', 'filing_date', 'fiscal_year',
                        'revenue', 'oper_cost', 'gross_profit',
                        'rd_exp', 'sga_expense', 'operating_expense', 'cost_and_expense',
                        'interest_income', 'interest_expense', 'da', 'ebitda', 'ebit',
                        'operating_income', 'other_income', 'total_profit', 'income_tax',
                        'continued_net_profit', 'n_income_attr_p',
                        'basic_eps', 'diluted_eps', 'eps_adjusted', 'shares_out', 'shares_out_dil',
                        'admin_exp', 'sell_exp', 'other_expenses', 'net_interest_income', 'non_oper_income_ex_int',
                        'discontinued_net_profit', 'other_adj_net_income', 'net_income_deductions',
                        'bottom_line_net_income', 'split_factor'],
         'dtypes':     ['varchar(20)', 'date', 'varchar(2)', 'tinyint', 'varchar(4)', 'varchar(10)', 'date', 'varchar(4)',
                        'double', 'double', 'double',
                        'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double',
                        'double', 'double',
                        'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double',
                        'double', 'double'],
         'remarks':    ['股票代码', '报告期(实际截止日)', '期别(FMP 的 period：Q1–Q4，FY 记 Y；半年报公司只有 Q2 / Q4，是半年值)', '累计(1 年初累计 / 0 只含本期；季度 0，年度 1)', '币种(财报金额是报告币种；eps_adjusted 是上市地货币，和报告币种不同时单独成行)', '来源(fmp)', '提交日期', '财年(公司自报，FMP 的 fiscalYear 原样)',
                        '营业收入', '营业成本', '毛利润',
                        '研发费用', '销售管理费用', '运营费用', '总成本费用',
                        '利息收入', '利息支出', '折旧摊销', 'EBITDA', 'EBIT',
                        '营业利润', '其他非营业净收益', '税前利润', '所得税',
                        '持续经营净利润', '净利润',
                        'EPS', '稀释EPS', '调整后EPS(FMP earnings 的 epsActual：公司口径，上市地货币；美股按 ADR 计；原始值，接口原值 = 本列 ÷ split_factor)', '加权股数', '稀释加权股数',
                        '管理费用(G&A)', '销售费用(S&M)', '其他营业费用', '净利息收入', '非营业收益(不含利息)',
                        '终止经营净利润', '净利润其他调整', '净利润扣减项', '最终净利润(bottom line)',
                        '拆股因子(EPS、加权股数、eps_adjusted 的 F(提交日, 下载日]，A、E；Q4 取年报的，只有 eps_adjusted 的行按发布日：最新值 = 每股 ÷ F、股数 × F；这几列都空的行为空)'],
         'kinds':      {'period': ('label', 1), 'source': ('internal', 1), 'fiscal_year': ('internal', 1), 'split_factor': ('internal', 1),
                        'revenue': ('money', 1), 'oper_cost': ('money', 1), 'gross_profit': ('money', 1), 'rd_exp': ('money', 1),
                        'sga_expense': ('money', 1), 'operating_expense': ('money', 1), 'cost_and_expense': ('money', 1),
                        'interest_income': ('money', 1), 'interest_expense': ('money', 1), 'da': ('money', 1),
                        'ebitda': ('money', 1), 'ebit': ('money', 1), 'operating_income': ('money', 1), 'other_income': ('money', 1),
                        'total_profit': ('money', 1), 'income_tax': ('money', 1), 'continued_net_profit': ('money', 1),
                        'n_income_attr_p': ('money', 1), 'basic_eps': ('per_share', 1), 'diluted_eps': ('per_share', 1),
                        'eps_adjusted': ('per_share', 1), 'shares_out': ('share', 1), 'shares_out_dil': ('share', 1),
                        'admin_exp': ('money', 1), 'sell_exp': ('money', 1), 'other_expenses': ('money', 1),
                        'net_interest_income': ('money', 1), 'non_oper_income_ex_int': ('money', 1),
                        'discontinued_net_profit': ('money', 1), 'other_adj_net_income': ('money', 1),
                        'net_income_deductions': ('money', 1), 'bottom_line_net_income': ('money', 1)},
         'prime_keys': [0, 1, 2, 3, 4, 5]},

    'us_dividend':
        {'columns':    ['ts_code', 'ex_date', 'cash_div_tax', 'currency', 'ann_date', 'record_date', 'pay_date', 'split_factor'],
         'dtypes':     ['varchar(20)', 'date', 'double', 'varchar(6)', 'date', 'date', 'date', 'double'],
         'remarks':    ['股票代码', '除权除息日', '每股分红（税前，同日多笔合计）', '币种', '公告日', '股权登记日', '派息日',
                        '拆股因子(源给拆股调整后的值时入库乘回用的 F：接口原值 = 每股分红 ÷ F；源给原始值为空)'],
         'kinds':      {'split_factor': ('internal', 1),
                        'cash_div_tax': ('per_share', 1)},
         'prime_keys': [0, 1]},

    'us_equity_change':  # 股本变动：一天一类变动一行；每日股本 = 不晚于当天的最新一行的 total_share
        {'columns':    ['ts_code', 'change_date', 'change_type', 'change_shares', 'total_share', 'split_factor'],
         'dtypes':     ['varchar(20)', 'date', 'varchar(10)', 'double', 'double', 'double'],
         'remarks':    ['股票代码', '变动日期', '变动类型(拆合股/回购注销/增发/激励/转股/校准/其他；校准 = 数据源只给总股本，变动股数是期间净额)',
                        '这一类变动的股数(增为正，减为负；没有上一行时为空)', '当天全部变动之后的总股本(与总市值同口径：多类股合计、ADR 按 ADS 份数)',
                        '拆股因子(源给拆股调整后的股数时入库除回用的 F：校准行接口原值 = 总股本 × F；源给原始值为空)'],
         'kinds':      {'split_factor': ('internal', 1),
                        'change_shares': ('share', 1), 'total_share': ('share', 1)},
         'prime_keys': [0, 1, 2]},

    'us_split':  # 拆股/合股：numerator:denominator = 拆后:拆前股数，合股时分子小于分母
        {'columns':    ['ts_code', 'ex_date', 'numerator', 'denominator', 'ann_date'],
         'dtypes':     ['varchar(20)', 'date', 'double', 'double', 'date'],
         'remarks':    ['股票代码', '除权日', '拆后股数', '拆前股数', '公告日'],
         'prime_keys': [0, 1]},

    'us_spinoff':  # 分拆上市：股数不变，价格跌掉分出去的价值；同日可分出多家子公司
        {'columns':    ['ts_code', 'ex_date', 'spin_code', 'ratio', 'value', 'currency', 'ann_date', 'split_factor'],
         'dtypes':     ['varchar(20)', 'date', 'varchar(20)', 'double', 'double', 'varchar(6)', 'date', 'double'],
         'remarks':    ['股票代码', '除权日', '子公司代码', '每股配发子公司股数', '每股分出价值', '币种', '公告日',
                        '拆股因子(源给拆股调整后的值时入库乘回用的 F：接口原值 = 股数、价值 ÷ F；源给原始值为空)'],
         'kinds':      {'split_factor': ('internal', 1),
                        'ratio': ('per_share_qty', 1), 'value': ('per_share', 1)},
         'prime_keys': [0, 1, 2]},

    'us_allotment':  # 供股(配股)：低于市价向老股东配售新股；复权乘 前收 ÷ 理论除权价，理论除权价 = (前收 + ratio × price) ÷ (1 + ratio)
        {'columns':    ['ts_code', 'ex_date', 'ratio', 'price', 'currency', 'ann_date', 'shares'],
         'dtypes':     ['varchar(20)', 'date', 'double', 'double', 'varchar(6)', 'date', 'double'],
         'remarks':    ['股票代码', '除权日', '每股配售新股数', '配股价', '币种', '公告日', '配售总股数'],
         'kinds':      {'price': ('per_share', 1), 'shares': ('share', 1)},
         'prime_keys': [0, 1]},

    'hk_spinoff':  # 列同 us_spinoff；理杏仁只在公告文字里写子公司，代码不知道，不进主键
        {'columns':    ['ts_code', 'ex_date', 'spin_code', 'ratio', 'value', 'currency', 'ann_date'],
         'dtypes':     ['varchar(20)', 'date', 'varchar(20)', 'double', 'double', 'varchar(6)', 'date'],
         'remarks':    ['股票代码', '除权日', '子公司代码', '每股配发子公司股数', '每股分出价值', '币种', '公告日'],
         'kinds':      {'ratio': ('per_share_qty', 1), 'value': ('per_share', 1)},
         'prime_keys': [0, 1]},

    'hk_equity_change':  # 与 us_equity_change 相同，多一列 H 股股本
        {'columns':    ['ts_code', 'change_date', 'change_type', 'change_shares', 'total_share', 'h_share'],
         'dtypes':     ['varchar(20)', 'date', 'varchar(10)', 'double', 'double', 'double'],
         'remarks':    ['股票代码', '变动日期', '变动类型(同 us_equity_change)', '这一类变动的股数(增为正，减为负；没有上一行时为空)',
                        '当天全部变动之后的总股本', '当天全部变动之后的 H 股股本'],
         'kinds':      {'change_shares': ('share', 1), 'total_share': ('share', 1), 'h_share': ('share', 1)},
         'prime_keys': [0, 1, 2]},

    'dividend':  # 与 us_dividend 相同，多 tushare 的四列
        {'columns':    ['ts_code', 'ex_date', 'cash_div_tax', 'currency', 'ann_date', 'record_date', 'pay_date',
                        'cash_div', 'plan_ann_date', 'base_date', 'base_share'],
         'dtypes':     ['varchar(20)', 'date', 'double', 'varchar(6)', 'date', 'date', 'date',
                        'double', 'date', 'date', 'double'],
         'remarks':    ['股票代码', '除权除息日', '每股分红（税前，同日多笔合计）', '币种', '公告日(实施公告日)', '股权登记日', '派息日',
                        '每股分红（税后，同日多笔合计）', '预案公告日', '基准日', '基准股本（股）'],
         'kinds':      {'cash_div_tax': ('per_share', 1), 'cash_div': ('per_share', 1), 'base_share': ('share', 1)},
         'prime_keys': [0, 1]},

    'split':  # 与 us_split 相同，多 tushare 的四列
        {'columns':    ['ts_code', 'ex_date', 'numerator', 'denominator', 'ann_date',
                        'div_listdate', 'plan_ann_date', 'base_date', 'base_share'],
         'dtypes':     ['varchar(20)', 'date', 'double', 'double', 'date',
                        'date', 'date', 'date', 'double'],
         'remarks':    ['股票代码', '除权日', '拆后股数', '拆前股数', '公告日(实施公告日)',
                        '红股上市日', '预案公告日', '基准日', '基准股本（股）'],
         'kinds':      {'base_share': ('share', 1)},
         'prime_keys': [0, 1]},

    'hk_income':  # 港股：us_income 的列(理杏仁能对上的科目填进去) + 理杏仁 ps.* 其余科目(列名 ps_代码)
        {'columns':    ["ts_code", "end_date", "period", "cumulative", "currency", "source", "filing_date", "fiscal_year", "revenue", "oper_cost", "gross_profit", "rd_exp", "sga_expense", "operating_expense", "cost_and_expense", "interest_income", "interest_expense", "da", "ebitda", "ebit", "operating_income", "other_income", "total_profit", "income_tax", "continued_net_profit", "n_income_attr_p", "basic_eps", "diluted_eps", "shares_out", "shares_out_dil", "admin_exp", "sell_exp", "other_expenses", "net_interest_income", "non_oper_income_ex_int", "discontinued_net_profit", "other_adj_net_income", "net_income_deductions", "bottom_line_net_income", "audit_opinion", "ps_oi", "ps_ii", "ps_faci", "ps_or", "ps_ie", "ps_face", "ps_gp_m", "ps_fe", "ps_nfceg", "ps_sbcc", "ps_se_r", "ps_ae_r", "ps_oe_r", "ps_fe_r", "ps_rade_r", "ps_foe_r", "ps_ivi", "ps_iifaajv", "ps_iftdofamaac", "ps_ciofv", "ps_fvcoip", "ps_ailor", "ps_cilor", "ps_ooi", "ps_ooe", "ps_rade_tp_r", "ps_ite_tp_r", "ps_np_s_r", "ps_npatshaoehopc", "ps_npatmsh", "ps_adddicwrornci", "ps_nonifrs_op", "ps_nonifrs_opatoehopc", "ps_natooci", "ps_tci", "ps_tciatshaoehopc", "ps_tciatoshopc", "ps_tciatmsh", "ps_tciatrnci", "ps_da", "ps_da_om", "ps_d_np_r", "ps_ra", "ps_spc_a", "ps_nfaci", "ps_ep", "ps_tas", "ps_oail", "ps_nfifb", "ps_nfifib", "ps_nfifam", "ps_oic", "ps_ei", "ps_adi", "ps_ir", "ps_iifb", "ps_nifaci", "ps_s", "ps_ce", "ps_crcfri", "ps_iiicr", "ps_irrcfri", "ps_phdrfpip", "ps_rie", "ps_ise", "ps_aoripp", "ps_arfri", "ps_iifefici", "ps_nrifefrich", "ps_wdopr", "ps_ercfri", "ps_niface", "ps_poe", "ps_mpf", "ps_npi", "ps_twuh", "ps_tda", "ps_dtuh", "ps_dtuh_tda_r"],
         'dtypes':     ["varchar(20)", "date", "varchar(2)", "tinyint", "varchar(4)", "varchar(10)", "date", "varchar(4)", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "varchar(60)", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double"],
         'remarks':    ["股票代码", "报告期(实际截止日)", "期别(理杏仁按 reportType：Q1–Q4，半年 H1 / H2；FMP：Q1–Q4 / Y)", "累计(1 年初累计 / 0 只含本期)", "币种(报告币种)", "来源(lixingren / fmp，各占一行)", "提交日期", "财年(FMP 行：公司自报，FMP 的 fiscalYear 原样；理杏仁行：理杏仁不给公司自称的年份，取 standardDate 的年份，它是理杏仁的标准财年，1-1 至 6-30 结账的年报记上一年，季报、中报同样平移)", "营业收入", "营业成本", "毛利润", "研发费用", "销售管理费用", "运营费用", "总成本费用", "利息收入", "利息支出", "折旧摊销", "EBITDA", "EBIT", "营业利润", "其他非营业净收益", "税前利润", "所得税", "持续经营净利润", "净利润", "EPS", "稀释EPS", "加权股数", "稀释加权股数", "管理费用(G&A)", "销售费用(S&M)", "其他营业费用", "净利息收入", "非营业收益(不含利息)", "终止经营净利润", "净利润其他调整", "净利润扣减项", "最终净利润(bottom line)", "审计意见(理杏仁 auditOpinionType)", "理杏仁 ps.oi：营业收入", "理杏仁 ps.ii：利息收入", "理杏仁 ps.faci：手续费及佣金收入(非金融)；手续费及佣金净收入中的手续费及佣金收入(银行)", "理杏仁 ps.or：其他收入", "理杏仁 ps.ie：利息支出", "理杏仁 ps.face：手续费及佣金支出(非金融、保险)；手续费及佣金净收入中的手续费及佣金支出(银行)", "理杏仁 ps.gp_m：毛利率(GM)", "理杏仁 ps.fe：财务费用", "理杏仁 ps.nfceg：财务费用中的外币兑换净收益", "理杏仁 ps.sbcc：股份酬金成本", "理杏仁 ps.se_r：销售费用率", "理杏仁 ps.ae_r：管理费用率", "理杏仁 ps.oe_r：营业费用率", "理杏仁 ps.fe_r：财务费用率", "理杏仁 ps.rade_r：研发费用率", "理杏仁 ps.foe_r：四项费用率", "理杏仁 ps.ivi：投资收益", "理杏仁 ps.iifaajv：投资收益中的对联营企业及合营企业的投资收益", "理杏仁 ps.iftdofamaac：投资收益中的以摊余成本计量的金融资产终止确认产生的投资收益", "理杏仁 ps.ciofv：公允价值变动收益", "理杏仁 ps.fvcoip：投资物业公允值变动", "理杏仁 ps.ailor：资产减值损失", "理杏仁 ps.cilor：信用减值损失", "理杏仁 ps.ooi：其他业务收入", "理杏仁 ps.ooe：其他业务支出", "理杏仁 ps.rade_tp_r：研发费占利润总额比值", "理杏仁 ps.ite_tp_r：有效税率", "理杏仁 ps.np_s_r：净利润率", "理杏仁 ps.npatshaoehopc：归属于母公司股东及其他权益持有者的净利润", "理杏仁 ps.npatmsh：少数股东损益", "理杏仁 ps.adddicwrornci：可赎回少数股东权益利息及回购视同股利分配", "理杏仁 ps.nonifrs_op：非国际公认会计准则净利润", "理杏仁 ps.nonifrs_opatoehopc：非国际公认会计准则归属于母公司股东净利润", "理杏仁 ps.natooci：其他综合收益的税后净额", "理杏仁 ps.tci：综合收益总额", "理杏仁 ps.tciatshaoehopc：归属于母公司股东及其他权益持有者的综合收益总额", "理杏仁 ps.tciatoshopc：归属于母公司普通股股东的综合收益总额", "理杏仁 ps.tciatmsh：归属于少数股东的综合收益总额", "理杏仁 ps.tciatrnci：可赎回少数股东权益的综合收益", "理杏仁 ps.da：分红金额", "理杏仁 ps.da_om：H股分红金额", "理杏仁 ps.d_np_r：分红率", "理杏仁 ps.ra：回购金额", "理杏仁 ps.spc_a：年度涨跌幅", "理杏仁 ps.nfaci：手续费及佣金净收入", "理杏仁 ps.ep：已赚保费", "理杏仁 ps.tas：税金及附加", "理杏仁 ps.oail：其他资产减值损失", "理杏仁 ps.nfifb：手续费及佣金净收入中的经纪业务净收入", "理杏仁 ps.nfifib：手续费及佣金净收入中的投资银行业务净收入", "理杏仁 ps.nfifam：手续费及佣金净收入中的资产管理业务净收入", "理杏仁 ps.oic：其他收益", "理杏仁 ps.ei：汇兑收益", "理杏仁 ps.adi：资产处置收益", "理杏仁 ps.ir：保险服务收入", "理杏仁 ps.iifb：银行业务利息收入", "理杏仁 ps.nifaci：非保险业务手续费及佣金收入", "理杏仁 ps.s：退保金", "理杏仁 ps.ce：保险合同赔付支出", "理杏仁 ps.crcfri：(减)摊回保险合同赔付支出", "理杏仁 ps.iiicr：提取保险责任准备金净额", "理杏仁 ps.irrcfri：(减)摊回保险责任准备金", "理杏仁 ps.phdrfpip：保单红利支出", "理杏仁 ps.rie：分保费用", "理杏仁 ps.ise：保险服务费用", "理杏仁 ps.aoripp：分出保费的分摊", "理杏仁 ps.arfri：(减)摊回保险服务费用", "理杏仁 ps.iifefici：承保财务损失", "理杏仁 ps.nrifefrich：(减)分出再保险财务收益", "理杏仁 ps.wdopr：提取保费准备金", "理杏仁 ps.ercfri：(减)摊回分保费用", "理杏仁 ps.niface：非保险业务手续费及佣金支出", "理杏仁 ps.poe：物业经营开支", "理杏仁 ps.mpf：管理人费用", "理杏仁 ps.npi：物业收入净额", "理杏仁 ps.twuh：与基金单位持有人交易", "理杏仁 ps.tda：可供分派总金额(调整后)", "理杏仁 ps.dtuh：分配给基金持有人", "理杏仁 ps.dtuh_tda_r：向基金单位持有人分派比例"],
         'kinds':      {'period': ('label', 1), 'source': ('internal', 1), 'fiscal_year': ('internal', 1),
                        'revenue': ('money', 1), 'oper_cost': ('money', 1), 'gross_profit': ('money', 1), 'rd_exp': ('money', 1),
                        'sga_expense': ('money', 1), 'operating_expense': ('money', 1), 'cost_and_expense': ('money', 1),
                        'interest_income': ('money', 1), 'interest_expense': ('money', 1), 'da': ('money', 1),
                        'ebitda': ('money', 1), 'ebit': ('money', 1), 'operating_income': ('money', 1), 'other_income': ('money', 1),
                        'total_profit': ('money', 1), 'income_tax': ('money', 1), 'continued_net_profit': ('money', 1),
                        'n_income_attr_p': ('money', 1), 'basic_eps': ('per_share', 1), 'diluted_eps': ('per_share', 1),
                        'shares_out': ('share', 1), 'shares_out_dil': ('share', 1), 'admin_exp': ('money', 1),
                        'sell_exp': ('money', 1), 'other_expenses': ('money', 1), 'net_interest_income': ('money', 1),
                        'non_oper_income_ex_int': ('money', 1), 'discontinued_net_profit': ('money', 1),
                        'other_adj_net_income': ('money', 1), 'net_income_deductions': ('money', 1),
                        'bottom_line_net_income': ('money', 1), 'ps_oi': ('money', 1), 'ps_ii': ('money', 1),
                        'ps_faci': ('money', 1), 'ps_or': ('money', 1), 'ps_ie': ('money', 1), 'ps_face': ('money', 1),
                        'ps_fe': ('money', 1), 'ps_nfceg': ('money', 1), 'ps_sbcc': ('money', 1), 'ps_ivi': ('money', 1),
                        'ps_iifaajv': ('money', 1), 'ps_iftdofamaac': ('money', 1), 'ps_ciofv': ('money', 1),
                        'ps_fvcoip': ('money', 1), 'ps_ailor': ('money', 1), 'ps_cilor': ('money', 1), 'ps_ooi': ('money', 1),
                        'ps_ooe': ('money', 1), 'ps_npatshaoehopc': ('money', 1), 'ps_npatmsh': ('money', 1),
                        'ps_adddicwrornci': ('money', 1), 'ps_nonifrs_op': ('money', 1), 'ps_nonifrs_opatoehopc': ('money', 1),
                        'ps_natooci': ('money', 1), 'ps_tci': ('money', 1), 'ps_tciatshaoehopc': ('money', 1),
                        'ps_tciatoshopc': ('money', 1), 'ps_tciatmsh': ('money', 1), 'ps_tciatrnci': ('money', 1),
                        'ps_da': ('money', 1), 'ps_da_om': ('money', 1), 'ps_ra': ('money', 1), 'ps_nfaci': ('money', 1),
                        'ps_ep': ('money', 1), 'ps_tas': ('money', 1), 'ps_oail': ('money', 1), 'ps_nfifb': ('money', 1),
                        'ps_nfifib': ('money', 1), 'ps_nfifam': ('money', 1), 'ps_oic': ('money', 1), 'ps_ei': ('money', 1),
                        'ps_adi': ('money', 1), 'ps_ir': ('money', 1), 'ps_iifb': ('money', 1), 'ps_nifaci': ('money', 1),
                        'ps_s': ('money', 1), 'ps_ce': ('money', 1), 'ps_crcfri': ('money', 1), 'ps_iiicr': ('money', 1),
                        'ps_irrcfri': ('money', 1), 'ps_phdrfpip': ('money', 1), 'ps_rie': ('money', 1), 'ps_ise': ('money', 1),
                        'ps_aoripp': ('money', 1), 'ps_arfri': ('money', 1), 'ps_iifefici': ('money', 1),
                        'ps_nrifefrich': ('money', 1), 'ps_wdopr': ('money', 1), 'ps_ercfri': ('money', 1),
                        'ps_niface': ('money', 1), 'ps_poe': ('money', 1), 'ps_mpf': ('money', 1), 'ps_npi': ('money', 1),
                        'ps_twuh': ('money', 1), 'ps_tda': ('money', 1), 'ps_dtuh': ('money', 1)},
         'prime_keys': [0, 1, 2, 3, 4, 5]
         },

    'hk_balance':  # 港股：us_balance 的列(理杏仁能对上的科目填进去) + 理杏仁 bs.* 其余科目(列名 bs_代码)
        {'columns':    ["ts_code", "end_date", "period", "cumulative", "currency", "source", "filing_date", "fiscal_year", "cash", "st_investments", "cash_and_st_inv", "net_receivables", "inventories", "oth_cur_assets", "total_cur_assets", "ppe_net", "goodwill", "intan_assets", "lt_investments", "defer_tax_assets", "oth_nca", "total_nca", "total_assets", "acct_payable", "st_debt", "deferred_revenue", "oth_cur_liab", "total_cur_liab", "lt_debt", "oth_ncl", "total_ncl", "total_liab", "common_stock", "retained_earnings", "oth_comp_income", "total_hldr_eqy_exc_min_int", "minority_int", "total_liab_hldr_eqy", "total_debt", "net_debt", "accounts_receiv", "oth_receiv", "prepayment", "goodwill_intang", "total_invest", "oth_assets", "accrued_exp", "oth_payable", "total_payable", "taxes_payable", "lease_liab_cur", "lease_liab_ncur", "lease_liab", "defer_rev_ncur", "defer_tax_liab_ncur", "oth_liab", "preferred_stock", "cap_rese", "treasury_stock", "oth_eqt_tools", "total_equity", "bs_tca_ta_r", "bs_cabb_ta_r", "bs_lcabb", "bs_std", "bs_laatc", "bs_nr", "bs_rf", "bs_lr", "bs_tr", "bs_ca", "bs_osti", "bs_dfa", "bs_fiafvtpol", "bs_fiaac", "bs_fiafvtoci", "bs_afsfa", "bs_ahfs", "bs_cpdoraoa", "bs_tnca_ta_r", "bs_td", "bs_nclcabb", "bs_nclaatc", "bs_ncca", "bs_nclr", "bs_ppe_ta_r", "bs_lur", "bs_roua", "bs_ba", "bs_oaga", "bs_cip", "bs_rei", "bs_ltei", "bs_iiaajv", "bs_iia", "bs_iijv", "bs_ncdfa", "bs_ncfiafvtpol", "bs_ncfiaac", "bs_ncfiafvtoci", "bs_ncafsfa", "bs_htmi", "bs_ncahfs", "bs_ltar", "bs_ncpdoraoa", "bs_tl_ta_r", "bs_tcl_tl_r", "bs_stpl", "bs_stbp", "bs_cbistbp", "bs_snistbp", "bs_ostbp", "bs_otp", "bs_np", "bs_didwioy", "bs_al", "bs_dfl", "bs_flafvtpol", "bs_stafcrdaoraol", "bs_tncl_tl_r", "bs_ltpl", "bs_bp", "bs_psibp", "bs_cpsibp", "bs_pcsibp", "bs_cbibp", "bs_snibp", "bs_obp", "bs_ltdi", "bs_ncal", "bs_ltdfl", "bs_ltflafvtpol", "bs_ltafcrdaoraol", "bs_toe_ta_r", "bs_spa", "bs_pcsioei", "bs_cbioei", "bs_r", "bs_rr", "bs_ors", "bs_surr", "bs_shfsas", "bs_tetoshopc", "bs_rnci", "bs_ep_stn", "bs_pm", "bs_bwbaofi", "bs_pwbaofi", "bs_fahursa", "bs_hkgcoi", "bs_fi", "bs_diafvtoci", "bs_deiafvtoci", "bs_oa", "bs_bfcb", "bs_dfbaofi", "bs_pfbaofi", "bs_fasurpa", "bs_cd", "bs_hkcnic", "bs_sawp", "bs_cl", "bs_ll", "bs_intp", "bs_ol", "bs_choboc", "bs_sr", "bs_dhoboc", "bs_ma", "bs_rfd", "bs_ir", "bs_stfip", "bs_stoa", "bs_ssoa", "bs_rica", "bs_pr", "bs_rir", "bs_uprrfri", "bs_crrfri", "bs_lirrfri", "bs_lthirrfri", "bs_ica", "bs_crorir", "bs_phpl", "bs_sd", "bs_saa", "bs_icl", "bs_ricl", "bs_afc", "bs_pria", "bs_facp", "bs_rip", "bs_cp", "bs_phdp", "bs_phd", "bs_icr", "bs_uepr", "bs_cr", "bs_lir", "bs_lthir", "bs_sal", "bs_ev", "bs_evolahib", "bs_evolib", "bs_evohib", "bs_uii"],
         'dtypes':     ["varchar(20)", "date", "varchar(2)", "tinyint", "varchar(4)", "varchar(10)", "date", "varchar(4)", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double", "double"],
         'remarks':    ["股票代码", "报告期(实际截止日)", "期别(理杏仁按 reportType：Q1–Q4，半年 H1 / H2；FMP：Q1–Q4 / Y)", "累计(1 年初累计 / 0 只含本期)", "报告币种(金额均为原币)", "来源(lixingren / fmp，各占一行)", "提交日期", "财年(FMP 行：公司自报，FMP 的 fiscalYear 原样；理杏仁行：理杏仁不给公司自称的年份，取 standardDate 的年份，它是理杏仁的标准财年，1-1 至 6-30 结账的年报记上一年，季报、中报同样平移)", "现金及等价物", "短期投资", "现金及短期投资", "净应收款", "存货", "其他流动资产", "流动资产合计", "固定资产净值", "商誉", "无形资产", "长期投资", "递延税资产", "其他非流动资产", "非流动资产合计", "总资产", "应付账款", "短期借款", "递延收入", "其他流动负债", "流动负债合计", "长期借款", "其他非流动负债", "非流动负债合计", "负债合计", "普通股", "留存收益", "累计其他综合收益", "股东权益", "少数股东权益", "负债及股东权益合计", "总债务", "净债务", "应收账款", "其他应收款", "预付款", "商誉及无形资产", "投资合计", "其他资产", "应计费用", "其他应付款", "应付款合计", "应交税费", "租赁负债(流动)", "租赁负债(非流动)", "租赁负债合计", "递延收入(非流动)", "递延所得税负债(非流动)", "其他负债", "优先股", "资本公积", "库存股", "其他股东权益", "权益合计(含少数股东)", "理杏仁 bs.tca_ta_r：流动资产占比", "理杏仁 bs.cabb_ta_r：货币资金占比", "理杏仁 bs.lcabb：受限制货币资金(流动)(非金融)；受限制货币资金(REIT)", "理杏仁 bs.std：结构性银行存款", "理杏仁 bs.laatc：发放贷款及垫款(流动)(非金融)；发放贷款及垫款(银行、保险、其他金融)", "理杏仁 bs.nr：应收票据及应收账款中的应收票据", "理杏仁 bs.rf：应收款项融资", "理杏仁 bs.lr：应收租赁款(流动)", "理杏仁 bs.tr：可收回之稅项", "理杏仁 bs.ca：合同资产(流动)", "理杏仁 bs.osti：其他短期投资", "理杏仁 bs.dfa：衍生金融资产(流动)(非金融、REIT)；衍生金融资产(银行、证券、保险、其他金融)", "理杏仁 bs.fiafvtpol：以公允价值计量且其变动计入当期损益的金融资产(流动)(非金融)；金融投资中的以公允价值计量且其变动计入当期损益的金融资产(银行、证券、保险)；以公允价值计量且其变动计入当期损益的金融资产(其他金融)", "理杏仁 bs.fiaac：以摊余成本计量的债务工具投资(流动)(非金融)；金融投资中的以摊余成本计量的债务工具投资(银行、证券、保险)", "理杏仁 bs.fiafvtoci：以公允价值计量且其变动计入其他综合收益的金融投资(流动)(非金融)；以公允价值计量且其变动计入其他综合收益的金融投资(其他金融)", "理杏仁 bs.afsfa：可供出售的金融资产(流动)(非金融)；金融投资中的可供出售的金融资产(银行、证券、保险)", "理杏仁 bs.ahfs：持有待售资产(流动)(非金融)；持有待售资产(证券)", "理杏仁 bs.cpdoraoa：预付款项、按金、其他应收款及其他资产(流动)", "理杏仁 bs.tnca_ta_r：非流动资产占比", "理杏仁 bs.td：定期存款", "理杏仁 bs.nclcabb：受限制货币资金(非流动)", "理杏仁 bs.nclaatc：发放贷款及垫款(非流动)", "理杏仁 bs.ncca：合同资产(非流动)", "理杏仁 bs.nclr：应收租赁款(非流动)", "理杏仁 bs.ppe_ta_r：不动产、厂房及设备占总资产比率", "理杏仁 bs.lur：土地使用权", "理杏仁 bs.roua：使用权资产", "理杏仁 bs.ba：生物资产", "理杏仁 bs.oaga：油气资产", "理杏仁 bs.cip：在建工程", "理杏仁 bs.rei：投资性房地产", "理杏仁 bs.ltei：长期股权投资", "理杏仁 bs.iiaajv：于联营及合资公司之权益", "理杏仁 bs.iia：于联营及合资公司之权益中的联营公司投资", "理杏仁 bs.iijv：于联营及合资公司之权益中的合营公司投资", "理杏仁 bs.ncdfa：衍生金融资产(非流动)", "理杏仁 bs.ncfiafvtpol：以公允价值计量且其变动计入当期损益的金融资产(非流动)", "理杏仁 bs.ncfiaac：以摊余成本计量的债务工具投资(非流动)", "理杏仁 bs.ncfiafvtoci：以公允价值计量且其变动计入其他综合收益的金融投资(非流动)", "理杏仁 bs.ncafsfa：可供出售的金融资产(非流动)", "理杏仁 bs.htmi：持有至到期投资(非金融)；金融投资中的持有至到期投资(银行、证券、保险)", "理杏仁 bs.ncahfs：持有待售资产(非流动)", "理杏仁 bs.ltar：长期应收款", "理杏仁 bs.ncpdoraoa：预付款项、按金、其他应收款及其他资产(非流动)", "理杏仁 bs.tl_ta_r：资产负债率", "理杏仁 bs.tcl_tl_r：流动负债占比", "理杏仁 bs.stpl：有抵押银行借款(流动)", "理杏仁 bs.stbp：短期应付债券", "理杏仁 bs.cbistbp：短期应付债券中的可换股债券", "理杏仁 bs.snistbp：短期应付债券中的优先票据", "理杏仁 bs.ostbp：短期应付债券中的其他短期应付债券", "理杏仁 bs.otp：其他税项负债", "理杏仁 bs.np：应付票据及应付账款中的应付票据", "理杏仁 bs.didwioy：一年内到期的递延收益", "理杏仁 bs.al：预计负债(流动)(非金融)；预计负债(银行、证券、保险)", "理杏仁 bs.dfl：衍生金融负债(流动)(非金融、REIT)；衍生金融负债(银行、证券、保险、其他金融)", "理杏仁 bs.flafvtpol：以公允价值计量且其变动计入当期损益的金融负债(流动)(非金融)；以公允价值计量且其变动计入当期损益的金融负债(银行、证券、保险、其他金融)", "理杏仁 bs.stafcrdaoraol：预收款项、已收按金、应计费用、其他应付款及其他负债(流动)", "理杏仁 bs.tncl_tl_r：非流动负债占比", "理杏仁 bs.ltpl：有抵押银行借款(非流动)", "理杏仁 bs.bp：应付债券", "理杏仁 bs.psibp：应付债券中的优先股", "理杏仁 bs.cpsibp：应付债券中的可换股优先股", "理杏仁 bs.pcsibp：应付债券中的永续债", "理杏仁 bs.cbibp：应付债券中的可换股债券", "理杏仁 bs.snibp：应付债券中的优先票据", "理杏仁 bs.obp：应付债券中的其他应付债券", "理杏仁 bs.ltdi：递延收益", "理杏仁 bs.ncal：预计负债(非流动)", "理杏仁 bs.ltdfl：衍生金融负债(非流动)", "理杏仁 bs.ltflafvtpol：以公允价值计量且其变动计入当期损益的金融负债(非流动)", "理杏仁 bs.ltafcrdaoraol：预收款项、已收按金、应计费用、其他应付款及其他负债(非流动)", "理杏仁 bs.toe_ta_r：股东权益占比", "理杏仁 bs.spa：股本溢价", "理杏仁 bs.pcsioei：其他权益工具中的永续债", "理杏仁 bs.cbioei：其他权益工具中的可换股债券", "理杏仁 bs.r：储备", "理杏仁 bs.rr：专项储备", "理杏仁 bs.ors：其他储备", "理杏仁 bs.surr：盈余公积", "理杏仁 bs.shfsas：股份奖励计划所持股份", "理杏仁 bs.tetoshopc：归属于母公司普通股股东权益合计", "理杏仁 bs.rnci：可赎回少数股东权益", "理杏仁 bs.ep_stn：员工人数", "理杏仁 bs.pm：贵金属", "理杏仁 bs.bwbaofi：存放同业及其他金融机构款项", "理杏仁 bs.pwbaofi：拆出资金", "理杏仁 bs.fahursa：买入返售金融资产", "理杏仁 bs.hkgcoi：香港政府负债证明书", "理杏仁 bs.fi：金融投资", "理杏仁 bs.diafvtoci：金融投资中的以公允价值计量且其变动计入其他综合收益的债务工具投资", "理杏仁 bs.deiafvtoci：金融投资中的指定为以公允价值计量且其变动计入其他综合收益的权益工具投资", "理杏仁 bs.oa：其他资产", "理杏仁 bs.bfcb：向中央银行借款", "理杏仁 bs.dfbaofi：同业及其他金融机构存放款项", "理杏仁 bs.pfbaofi：拆入资金", "理杏仁 bs.fasurpa：卖出回购金融资产", "理杏仁 bs.cd：客户存款", "理杏仁 bs.hkcnic：香港纸币流通额", "理杏仁 bs.sawp：应付职工薪酬", "理杏仁 bs.cl：合同负债", "理杏仁 bs.ll：租赁负债", "理杏仁 bs.intp：应付利息", "理杏仁 bs.ol：其他负债", "理杏仁 bs.choboc：货币资金中的客户存款", "理杏仁 bs.sr：结算备付金", "理杏仁 bs.dhoboc：结算备付金中的客户备付金", "理杏仁 bs.ma：融出资金", "理杏仁 bs.rfd：存出保证金", "理杏仁 bs.ir：应收利息", "理杏仁 bs.stfip：应付短期融资款", "理杏仁 bs.stoa：代理买卖证券款", "理杏仁 bs.ssoa：代理承销证券款", "理杏仁 bs.rica：分出再保险合同资产", "理杏仁 bs.pr：应收保费", "理杏仁 bs.rir：应收分保账款", "理杏仁 bs.uprrfri：应收分保未到期责任准备金", "理杏仁 bs.crrfri：应收分保未决赔款准备金", "理杏仁 bs.lirrfri：应收分保寿险责任准备金", "理杏仁 bs.lthirrfri：应收分保长期健康险责任准备金", "理杏仁 bs.ica：保险合同资产", "理杏仁 bs.crorir：应收分保合同准备金", "理杏仁 bs.phpl：保户质押贷款", "理杏仁 bs.sd：存出资本保证金", "理杏仁 bs.saa：独立账户资产", "理杏仁 bs.icl：保险合同负债", "理杏仁 bs.ricl：分出再保险合同负债", "理杏仁 bs.afc：预收账款", "理杏仁 bs.pria：预收保费", "理杏仁 bs.facp：应付手续费及佣金", "理杏仁 bs.rip：应付分保账款", "理杏仁 bs.cp：应付赔付款", "理杏仁 bs.phdp：应付保单红利", "理杏仁 bs.phd：保户储金及投资款", "理杏仁 bs.icr：保险合同准备金", "理杏仁 bs.uepr：未到期责任准备金", "理杏仁 bs.cr：未决赔款准备金", "理杏仁 bs.lir：寿险责任准备金", "理杏仁 bs.lthir：长期健康险责任准备金", "理杏仁 bs.sal：独立账户负债", "理杏仁 bs.ev：内含价值", "理杏仁 bs.evolahib：内含价值中的寿险及健康险业务内含价值", "理杏仁 bs.evolib：内含价值中的寿险业务内含价值", "理杏仁 bs.evohib：内含价值中的健康险业务内含价值", "理杏仁 bs.uii：已发行基金单位"],
         'kinds':      {'period': ('internal', 1), 'source': ('internal', 1), 'fiscal_year': ('internal', 1),
                        'cash': ('money', 1), 'st_investments': ('money', 1), 'cash_and_st_inv': ('money', 1),
                        'net_receivables': ('money', 1), 'inventories': ('money', 1), 'oth_cur_assets': ('money', 1),
                        'total_cur_assets': ('money', 1), 'ppe_net': ('money', 1), 'goodwill': ('money', 1),
                        'intan_assets': ('money', 1), 'lt_investments': ('money', 1), 'defer_tax_assets': ('money', 1),
                        'oth_nca': ('money', 1), 'total_nca': ('money', 1), 'total_assets': ('money', 1),
                        'acct_payable': ('money', 1), 'st_debt': ('money', 1), 'deferred_revenue': ('money', 1),
                        'oth_cur_liab': ('money', 1), 'total_cur_liab': ('money', 1), 'lt_debt': ('money', 1),
                        'oth_ncl': ('money', 1), 'total_ncl': ('money', 1), 'total_liab': ('money', 1), 'common_stock': ('money', 1),
                        'retained_earnings': ('money', 1), 'oth_comp_income': ('money', 1),
                        'total_hldr_eqy_exc_min_int': ('money', 1), 'minority_int': ('money', 1),
                        'total_liab_hldr_eqy': ('money', 1), 'total_debt': ('money', 1), 'net_debt': ('money', 1),
                        'accounts_receiv': ('money', 1), 'oth_receiv': ('money', 1), 'prepayment': ('money', 1),
                        'goodwill_intang': ('money', 1), 'total_invest': ('money', 1), 'oth_assets': ('money', 1),
                        'accrued_exp': ('money', 1), 'oth_payable': ('money', 1), 'total_payable': ('money', 1),
                        'taxes_payable': ('money', 1), 'lease_liab_cur': ('money', 1), 'lease_liab_ncur': ('money', 1),
                        'lease_liab': ('money', 1), 'defer_rev_ncur': ('money', 1), 'defer_tax_liab_ncur': ('money', 1),
                        'oth_liab': ('money', 1), 'preferred_stock': ('money', 1), 'cap_rese': ('money', 1),
                        'treasury_stock': ('money', 1), 'oth_eqt_tools': ('money', 1), 'total_equity': ('money', 1),
                        'bs_lcabb': ('money', 1), 'bs_std': ('money', 1), 'bs_laatc': ('money', 1), 'bs_nr': ('money', 1),
                        'bs_rf': ('money', 1), 'bs_lr': ('money', 1), 'bs_tr': ('money', 1), 'bs_ca': ('money', 1),
                        'bs_osti': ('money', 1), 'bs_dfa': ('money', 1), 'bs_fiafvtpol': ('money', 1), 'bs_fiaac': ('money', 1),
                        'bs_fiafvtoci': ('money', 1), 'bs_afsfa': ('money', 1), 'bs_ahfs': ('money', 1), 'bs_cpdoraoa': ('money', 1),
                        'bs_td': ('money', 1), 'bs_nclcabb': ('money', 1), 'bs_nclaatc': ('money', 1), 'bs_ncca': ('money', 1),
                        'bs_nclr': ('money', 1), 'bs_lur': ('money', 1), 'bs_roua': ('money', 1), 'bs_ba': ('money', 1),
                        'bs_oaga': ('money', 1), 'bs_cip': ('money', 1), 'bs_rei': ('money', 1), 'bs_ltei': ('money', 1),
                        'bs_iiaajv': ('money', 1), 'bs_iia': ('money', 1), 'bs_iijv': ('money', 1), 'bs_ncdfa': ('money', 1),
                        'bs_ncfiafvtpol': ('money', 1), 'bs_ncfiaac': ('money', 1), 'bs_ncfiafvtoci': ('money', 1),
                        'bs_ncafsfa': ('money', 1), 'bs_htmi': ('money', 1), 'bs_ncahfs': ('money', 1), 'bs_ltar': ('money', 1),
                        'bs_ncpdoraoa': ('money', 1), 'bs_stpl': ('money', 1), 'bs_stbp': ('money', 1), 'bs_cbistbp': ('money', 1),
                        'bs_snistbp': ('money', 1), 'bs_ostbp': ('money', 1), 'bs_otp': ('money', 1), 'bs_np': ('money', 1),
                        'bs_didwioy': ('money', 1), 'bs_al': ('money', 1), 'bs_dfl': ('money', 1), 'bs_flafvtpol': ('money', 1),
                        'bs_stafcrdaoraol': ('money', 1), 'bs_ltpl': ('money', 1), 'bs_bp': ('money', 1), 'bs_psibp': ('money', 1),
                        'bs_cpsibp': ('money', 1), 'bs_pcsibp': ('money', 1), 'bs_cbibp': ('money', 1), 'bs_snibp': ('money', 1),
                        'bs_obp': ('money', 1), 'bs_ltdi': ('money', 1), 'bs_ncal': ('money', 1), 'bs_ltdfl': ('money', 1),
                        'bs_ltflafvtpol': ('money', 1), 'bs_ltafcrdaoraol': ('money', 1), 'bs_spa': ('money', 1),
                        'bs_pcsioei': ('money', 1), 'bs_cbioei': ('money', 1), 'bs_r': ('money', 1), 'bs_rr': ('money', 1),
                        'bs_ors': ('money', 1), 'bs_surr': ('money', 1), 'bs_shfsas': ('money', 1), 'bs_tetoshopc': ('money', 1),
                        'bs_rnci': ('money', 1), 'bs_pm': ('money', 1), 'bs_bwbaofi': ('money', 1), 'bs_pwbaofi': ('money', 1),
                        'bs_fahursa': ('money', 1), 'bs_hkgcoi': ('money', 1), 'bs_fi': ('money', 1), 'bs_diafvtoci': ('money', 1),
                        'bs_deiafvtoci': ('money', 1), 'bs_oa': ('money', 1), 'bs_bfcb': ('money', 1), 'bs_dfbaofi': ('money', 1),
                        'bs_pfbaofi': ('money', 1), 'bs_fasurpa': ('money', 1), 'bs_cd': ('money', 1), 'bs_hkcnic': ('money', 1),
                        'bs_sawp': ('money', 1), 'bs_cl': ('money', 1), 'bs_ll': ('money', 1), 'bs_intp': ('money', 1),
                        'bs_ol': ('money', 1), 'bs_choboc': ('money', 1), 'bs_sr': ('money', 1), 'bs_dhoboc': ('money', 1),
                        'bs_ma': ('money', 1), 'bs_rfd': ('money', 1), 'bs_ir': ('money', 1), 'bs_stfip': ('money', 1),
                        'bs_stoa': ('money', 1), 'bs_ssoa': ('money', 1), 'bs_rica': ('money', 1), 'bs_pr': ('money', 1),
                        'bs_rir': ('money', 1), 'bs_uprrfri': ('money', 1), 'bs_crrfri': ('money', 1), 'bs_lirrfri': ('money', 1),
                        'bs_lthirrfri': ('money', 1), 'bs_ica': ('money', 1), 'bs_crorir': ('money', 1), 'bs_phpl': ('money', 1),
                        'bs_sd': ('money', 1), 'bs_saa': ('money', 1), 'bs_icl': ('money', 1), 'bs_ricl': ('money', 1),
                        'bs_afc': ('money', 1), 'bs_pria': ('money', 1), 'bs_facp': ('money', 1), 'bs_rip': ('money', 1),
                        'bs_cp': ('money', 1), 'bs_phdp': ('money', 1), 'bs_phd': ('money', 1), 'bs_icr': ('money', 1),
                        'bs_uepr': ('money', 1), 'bs_cr': ('money', 1), 'bs_lir': ('money', 1), 'bs_lthir': ('money', 1),
                        'bs_sal': ('money', 1), 'bs_ev': ('money', 1), 'bs_evolahib': ('money', 1), 'bs_evolib': ('money', 1),
                        'bs_evohib': ('money', 1), 'bs_uii': ('share', 1)},
         'prime_keys': [0, 1, 2, 3, 4, 5]
         },

    'hk_mainbz':  # 港股营收构成(理杏仁 operation-revenue-constitution)：按业务 / 按地区两棵树，列名对齐 A 股 fina_mainbz
        {'columns':    ['ts_code', 'end_date', 'bz_parent', 'bz_item', 'period', 'cumulative', 'fiscal_year', 'ann_date',
                        'bz_sales', 'bz_cost', 'gross_margin', 'curr_type'],
         'dtypes':     ['varchar(20)', 'date', 'varchar(100)', 'varchar(100)', 'varchar(2)', 'tinyint', 'varchar(4)', 'date',
                        'double', 'double', 'float', 'varchar(6)'],
         'remarks':    ['股票代码', '报告期(实际截止日，接口的 date)', '父项(按業務類型分 / 按地區分；合計行记它自己)',
                        '项目名称(繁体，接口原文)', '期别(同 hk_income 同一截止日)', '累计(全为 1，年初累计)', '财年(同 hk_income)', '公告日期',
                        '收入', '成本', '毛利率', '货币'],
         'kinds':      {'period': ('label', 1), 'fiscal_year': ('internal', 1), 'bz_sales': ('money', 1), 'bz_cost': ('money', 1)},
         'prime_keys': [0, 1, 2, 3]},

    'us_mainbz':  # 美股营收构成(FMP revenue-product-segmentation / revenue-geographic-segmentation)：每个项目一行，期别、财年、累计同 us_income
        {'columns':    ['ts_code', 'end_date', 'period', 'cumulative', 'currency', 'source', 'bz_code', 'bz_item',
                        'fiscal_year', 'bz_sales'],
         'dtypes':     ['varchar(20)', 'date', 'varchar(2)', 'tinyint', 'varchar(4)', 'varchar(10)', 'varchar(1)', 'varchar(200)',
                        'varchar(4)', 'double'],
         'remarks':    ['股票代码', '报告期(实际截止日，FMP 的 date)', '期别(同 us_income：Q1–Q4，FY 记 Y)',
                        '累计(季度 0 / 年度 1)', '币种(FMP 的 reportedCurrency)', '来源(fmp)',
                        '拆分方式(P 按产品 / D 按地区，同 fina_mainbz；取自哪个接口)', '项目名称(接口原文)', '财年(FMP 的 fiscalYear)', '收入'],
         'kinds':      {'period': ('label', 1), 'source': ('internal', 1), 'fiscal_year': ('internal', 1), 'bz_sales': ('money', 1)},
         'prime_keys': [0, 1, 2, 3, 4, 5, 6, 7]
         },

    'us_earnings':  # 即将发布的财报(FMP earnings-calendar)：每个报告期一行，只存未来；report_date 可能是预估(confirmed=0)，改期后覆盖
        {'columns':    ['ts_code', 'end_date', 'report_date', 'report_time', 'fiscal_period', 'fiscal_year', 'confirmed',
                        'eps_estimate', 'revenue_estimate', 'updated'],
         'dtypes':     ['varchar(20)', 'date', 'date', 'varchar(3)', 'varchar(2)', 'int', 'tinyint',
                        'double', 'double', 'date'],
         'remarks':    ['股票代码', '报告期', '财报发布日', 'bmo 盘前 / amc 盘后', 'FMP 财季标签 Q1–Q4', 'FMP 财年',
                        '发布日是否已确认(0 为 FMP 预估)', '预期 EPS', '预期营收', 'FMP 更新日'],
         'kinds':      {'fiscal_period': ('label', 1), 'fiscal_year': ('internal', 1),
                        'eps_estimate': ('per_share', 1), 'revenue_estimate': ('money', 1)},   # 交易币种：ADR 是美元，港股是港元
         'prime_keys': [0, 1]},

    'us_balance':
        {'columns':    ['ts_code', 'end_date', 'period', 'cumulative', 'currency', 'source', 'filing_date', 'fiscal_year',
                        'cash', 'st_investments', 'cash_and_st_inv',
                        'net_receivables', 'inventories', 'oth_cur_assets', 'total_cur_assets',
                        'ppe_net', 'goodwill', 'intan_assets', 'lt_investments',
                        'defer_tax_assets', 'oth_nca', 'total_nca',
                        'total_assets',
                        'acct_payable', 'st_debt', 'deferred_revenue',
                        'oth_cur_liab', 'total_cur_liab',
                        'lt_debt', 'oth_ncl', 'total_ncl',
                        'total_liab',
                        'common_stock', 'retained_earnings', 'oth_comp_income', 'total_hldr_eqy_exc_min_int',
                        'minority_int', 'total_liab_hldr_eqy',
                        'total_debt', 'net_debt',
                        'accounts_receiv', 'oth_receiv', 'prepayment', 'goodwill_intang', 'total_invest', 'oth_assets',
                        'accrued_exp', 'oth_payable', 'total_payable', 'taxes_payable',
                        'lease_liab_cur', 'lease_liab_ncur', 'lease_liab', 'defer_rev_ncur', 'defer_tax_liab_ncur',
                        'oth_liab', 'preferred_stock', 'cap_rese', 'treasury_stock', 'oth_eqt_tools', 'total_equity'],
         'dtypes':     ['varchar(20)', 'date', 'varchar(2)', 'tinyint', 'varchar(4)', 'varchar(10)', 'date', 'varchar(4)',
                        'double', 'double', 'double',
                        'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double',
                        'double', 'double', 'double',
                        'double',
                        'double', 'double', 'double',
                        'double', 'double',
                        'double', 'double', 'double',
                        'double',
                        'double', 'double', 'double', 'double',
                        'double', 'double',
                        'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double'],
         'remarks':    ['股票代码', '报告期(实际截止日)', '期别(FMP 的 period：Q1–Q4，FY 记 Y；半年报公司只有 Q2 / Q4，是半年值)', '累计(1 年初累计 / 0 只含本期；季度 0，年度 1)', '报告币种(金额均为原币)', '来源(fmp)', '提交日期', '财年(公司自报，FMP 的 fiscalYear 原样)',
                        '现金及等价物', '短期投资', '现金及短期投资',
                        '净应收款', '存货', '其他流动资产', '流动资产合计',
                        '固定资产净值', '商誉', '无形资产', '长期投资',
                        '递延税资产', '其他非流动资产', '非流动资产合计',
                        '总资产',
                        '应付账款', '短期借款', '递延收入',
                        '其他流动负债', '流动负债合计',
                        '长期借款', '其他非流动负债', '非流动负债合计',
                        '负债合计',
                        '普通股', '留存收益', '累计其他综合收益', '股东权益',
                        '少数股东权益', '负债及股东权益合计',
                        '总债务', '净债务',
                        '应收账款', '其他应收款', '预付款', '商誉及无形资产', '投资合计', '其他资产',
                        '应计费用', '其他应付款', '应付款合计', '应交税费',
                        '租赁负债(流动)', '租赁负债(非流动)', '租赁负债合计', '递延收入(非流动)', '递延所得税负债(非流动)',
                        '其他负债', '优先股', '资本公积', '库存股', '其他股东权益', '权益合计(含少数股东)'],
         'kinds':      {'period': ('internal', 1), 'source': ('internal', 1), 'fiscal_year': ('internal', 1),
                        'cash': ('money', 1), 'st_investments': ('money', 1), 'cash_and_st_inv': ('money', 1),
                        'net_receivables': ('money', 1), 'inventories': ('money', 1), 'oth_cur_assets': ('money', 1),
                        'total_cur_assets': ('money', 1), 'ppe_net': ('money', 1), 'goodwill': ('money', 1),
                        'intan_assets': ('money', 1), 'lt_investments': ('money', 1), 'defer_tax_assets': ('money', 1),
                        'oth_nca': ('money', 1), 'total_nca': ('money', 1), 'total_assets': ('money', 1),
                        'acct_payable': ('money', 1), 'st_debt': ('money', 1), 'deferred_revenue': ('money', 1),
                        'oth_cur_liab': ('money', 1), 'total_cur_liab': ('money', 1), 'lt_debt': ('money', 1),
                        'oth_ncl': ('money', 1), 'total_ncl': ('money', 1), 'total_liab': ('money', 1), 'common_stock': ('money', 1),
                        'retained_earnings': ('money', 1), 'oth_comp_income': ('money', 1),
                        'total_hldr_eqy_exc_min_int': ('money', 1), 'minority_int': ('money', 1),
                        'total_liab_hldr_eqy': ('money', 1), 'total_debt': ('money', 1), 'net_debt': ('money', 1),
                        'accounts_receiv': ('money', 1), 'oth_receiv': ('money', 1), 'prepayment': ('money', 1),
                        'goodwill_intang': ('money', 1), 'total_invest': ('money', 1), 'oth_assets': ('money', 1),
                        'accrued_exp': ('money', 1), 'oth_payable': ('money', 1), 'total_payable': ('money', 1),
                        'taxes_payable': ('money', 1), 'lease_liab_cur': ('money', 1), 'lease_liab_ncur': ('money', 1),
                        'lease_liab': ('money', 1), 'defer_rev_ncur': ('money', 1), 'defer_tax_liab_ncur': ('money', 1),
                        'oth_liab': ('money', 1), 'preferred_stock': ('money', 1), 'cap_rese': ('money', 1),
                        'treasury_stock': ('money', 1), 'oth_eqt_tools': ('money', 1), 'total_equity': ('money', 1)},
         'prime_keys': [0, 1, 2, 3, 4, 5]},

    'us_cashflow':
        {'columns':    ['ts_code', 'end_date', 'period', 'cumulative', 'currency', 'source', 'filing_date', 'fiscal_year',
                        'net_income', 'da', 'deferred_tax', 'sbc',
                        'chg_working_capital', 'other_non_cash', 'n_cashflow_act',
                        'capex', 'acquisitions', 'purchases_inv', 'c_disp_withdrwl_invest',
                        'other_investing', 'n_cashflow_inv_act',
                        'net_debt_issuance', 'net_stock_issuance', 'dividends_paid',
                        'other_financing', 'n_cash_flows_fnc_act',
                        'eff_fx_flu_cash', 'n_incr_cash_cash_equ', 'c_cash_equ_end_period',
                        'ocf', 'fcf', 'income_tax_paid', 'interest_paid',
                        'chg_receiv', 'chg_inventory', 'chg_payable', 'chg_oth_working_cap', 'capex_total',
                        'st_debt_issuance_net', 'lt_debt_issuance_net', 'stock_issuance', 'stock_repurchase',
                        'stock_issuance_net', 'pref_stock_issuance_net', 'div_paid_common', 'div_paid_pref',
                        'cash_begin'],
         'dtypes':     ['varchar(20)', 'date', 'varchar(2)', 'tinyint', 'varchar(4)', 'varchar(10)', 'date', 'varchar(4)',
                        'double', 'double', 'double', 'double',
                        'double', 'double', 'double',
                        'double', 'double', 'double', 'double',
                        'double', 'double',
                        'double', 'double', 'double',
                        'double', 'double',
                        'double', 'double', 'double',
                        'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double',
                        'double'],
         'remarks':    ['股票代码', '报告期(实际截止日)', '期别(FMP 的 period：Q1–Q4，FY 记 Y；半年报公司只有 Q2 / Q4，是半年值)', '累计(1 年初累计 / 0 只含本期；季度 0，年度 1)', '报告币种(金额均为原币)', '来源(fmp)', '提交日期', '财年(公司自报，FMP 的 fiscalYear 原样)',
                        '净利润', '折旧摊销', '递延所得税', '股权激励',
                        '营运资本变动', '其他非现金项目', '经营活动现金流',
                        '资本支出(购建固定资产)', '并购净支出', '购入投资', '出售/到期投资',
                        '其他投资活动', '投资活动现金流',
                        '净债务融资', '净股权融资', '已付股息',
                        '其他融资活动', '融资活动现金流',
                        '汇率变动影响', '现金净变动', '期末现金',
                        '经营现金流', '自由现金流', '已付所得税', '已付利息',
                        '应收款变动', '存货变动', '应付款变动', '其他营运资本变动', '资本支出合计',
                        '短期债务净发行', '长期债务净发行', '普通股发行', '普通股回购',
                        '普通股净发行', '优先股净发行', '普通股股息', '优先股股息',
                        '期初现金'],
         'kinds':      {'period': ('label', 1), 'source': ('internal', 1), 'fiscal_year': ('internal', 1),
                        'net_income': ('money', 1), 'da': ('money', 1), 'deferred_tax': ('money', 1), 'sbc': ('money', 1),
                        'chg_working_capital': ('money', 1), 'other_non_cash': ('money', 1), 'n_cashflow_act': ('money', 1),
                        'capex': ('money', 1), 'acquisitions': ('money', 1), 'purchases_inv': ('money', 1),
                        'c_disp_withdrwl_invest': ('money', 1), 'other_investing': ('money', 1), 'n_cashflow_inv_act': ('money', 1),
                        'net_debt_issuance': ('money', 1), 'net_stock_issuance': ('money', 1), 'dividends_paid': ('money', 1),
                        'other_financing': ('money', 1), 'n_cash_flows_fnc_act': ('money', 1), 'eff_fx_flu_cash': ('money', 1),
                        'n_incr_cash_cash_equ': ('money', 1), 'c_cash_equ_end_period': ('money_end', 1), 'ocf': ('money', 1),
                        'fcf': ('money', 1), 'income_tax_paid': ('money', 1), 'interest_paid': ('money', 1),
                        'chg_receiv': ('money', 1), 'chg_inventory': ('money', 1), 'chg_payable': ('money', 1),
                        'chg_oth_working_cap': ('money', 1), 'capex_total': ('money', 1), 'st_debt_issuance_net': ('money', 1),
                        'lt_debt_issuance_net': ('money', 1), 'stock_issuance': ('money', 1), 'stock_repurchase': ('money', 1),
                        'stock_issuance_net': ('money', 1), 'pref_stock_issuance_net': ('money', 1), 'div_paid_common': ('money', 1),
                        'div_paid_pref': ('money', 1), 'cash_begin': ('money_begin', 1)},
         'prime_keys': [0, 1, 2, 3, 4, 5]},

    'hk_us_indicators':  # 行情列在日线表里、复权因子在 us_stock_adj_factor、每日股本在 us_equity_change(不晚于当天的最新一行)，不重复存。Sharadar(daily)填 total_mv 及之后的估值列，FMP 只填 total_mv；流通、换手等 tushare
        {'columns':    ['ts_code', 'trade_date', 'turnover_ratio', 'free_share', 'free_mv', 'total_mv',
                        'ev', 'pe_ttm', 'pb', 'ps_ttm', 'ev_ebit', 'ev_ebitda'],
         'dtypes':     ['varchar(20)', 'date', 'float', 'double', 'double', 'double',
                        'double', 'float', 'float', 'float', 'float', 'float'],
         'remarks':    ['股票代码', '交易日期', '换手率', '流通股本', '流通市值', '总市值',
                        '企业价值(总市值 + 债务 − 现金)', '市盈率(TTM)', '市净率', '市销率(TTM)', 'EV/EBIT', 'EV/EBITDA'],
         'kinds':      {'free_share': ('share', 1), 'free_mv': ('money', 1), 'total_mv': ('money', 1), 'ev': ('money', 1)},
         'prime_keys': [0, 1]},

    'hk_indicators':  # 港股每日估值指标(理杏仁 fundamental/<fs_type>)：行情列在日线表里，不重复存；列名对齐 A 股 stock_indicator
        {'columns':    ['ts_code', 'trade_date', 'turnover_rate', 'pe_ttm', 'pb', 'ps_ttm', 'pcf_ttm', 'dv_ratio',
                        'total_mv', 'h_mv', 'sc_hold', 'sc_hold_mv', 'sc_net_buy'],
         'dtypes':     ['varchar(20)', 'date', 'float', 'float', 'float', 'float', 'float', 'float',
                        'double', 'double', 'double', 'double', 'double'],
         'remarks':    ['股票代码', '交易日期', '换手率(小数)', 'PE-TTM', 'PB', 'PS-TTM', 'PCF-TTM', '股息率(小数)',
                        '总市值(港元)', 'H 股市值', '港股通持仓股数', '港股通持仓金额', '港股通净买入金额'],
         'kinds':      {'total_mv': ('money', 1), 'h_mv': ('money', 1), 'sc_hold': ('share', 1), 'sc_hold_mv': ('money', 1), 'sc_net_buy': ('money', 1)},
         'prime_keys': [0, 1]
         },

    'adj_factors':  # 复权因子表
        {'columns':    ['ts_code', 'trade_date', 'adj_factor'],
         'dtypes':     ['varchar(24)', 'date', 'double'],
         'remarks':    ['证券代码', '交易日期', '复权因子'],
         'prime_keys': [0, 1]
         },

    'conv_factors':  # 转换因子表(utilfuncs.conv_factor 写，later_factor 读)：只有除权日有行；F(D, T] = (D, T] 内比率之积，读时现乘(累积因子可由比率算出，不存)
        {'columns':    ['ts_code', 'ex_date', 'ratio_a', 'ratio_e'],
         'dtypes':     ['varchar(20)', 'date', 'double', 'double'],
         'remarks':    ['证券代码(照事件表存的；改过代码的证券按基本信息表拼起来读)', '除权日',
                        '当日拆合股比率(numerator ÷ denominator；当天没有为 1)',
                        '当日配股比率(P(1+r) ÷ (P + r·S)，P 除权日前最后一个原始收盘价；S ≥ P 为 1；当天没有为 1)'],
         'prime_keys': [0, 1]
         },

    'adj_ratios':  # 除权比率表：只有除权日有行，复权因子 = 比率从起点往后累乘(起点处为 1)，不需要规定基准日
        {'columns':    ['ts_code', 'trade_date', 'adj_ratio'],
         'dtypes':     ['varchar(24)', 'date', 'double'],
         'remarks':    ['证券代码', '除权日', '当日除权比率(后复权价 = 前一日价 × 比率；拆股 1 拆 5 为 5，分红为 1/(1-分红/前收))'],
         'prime_keys': [0, 1]
         },

    'ths_index_daily':  # New, 同花顺行业指数日线行情!
        {'columns':     ["ts_code", "trade_date", "close", "open", "high", "low", "pre_close", "avg_price",
                         "change", "pct_change", "vol", "turnover_rate", "total_mv", "float_mv"],
         'dtypes':      ["varchar(14)", "date", "float", "float", "float", "float", "float", "float",
                         "float", "float", "float", "float", "float", "float"],
         'remarks':     ["TS指数代码", "交易日", "收盘点位", "开盘点位", "最高点位", "最低点位", "昨日收盘点", "平均价",
                         "涨跌点位", "涨跌幅", "成交量", "换手率", "总市值", "流通市值"],
         'prime_keys':  [0, 1]
         },

    'ths_index_weight':  # New, 同花顺行业指数成分股权重!
        {'columns':     ["ts_code", "con_code", "con_name", "weight", "in_date", "out_date", "is_new"],
         'dtypes':      ["varchar(10)", "varchar(10)", "varchar(80)", "float", "varchar(10)", "varchar(10)", "varchar(2)"],
         'remarks':     ["指数代码", "股票代码", "股票名称", "权重(暂无)", "纳入日期(暂无)", "剔除日期(暂无)", "是否最新Y是N否"],
         'prime_keys':  [0, 1]
         },

    'ci_index_daily':  # New, 中信行业指数日线行情!
        {'columns':     ["ts_code", "trade_date", "open", "low", "high", "close", "pre_close", "change",
                         "pct_change", "vol", "amount"],
         'dtypes':      ["varchar(14)", "date", "float", "float", "float", "float", "float", "float",
                         "float", "float", "float"],
         'remarks':     ["指数代码", "交易日期", "开盘点位", "最低点位", "最高点位", "收盘点位", "昨日收盘点位", "涨跌点位",
                         "涨跌幅", "成交量（万股）", "成交额（万元）"],
         'prime_keys':  [0, 1]
         },

    'sw_index_daily':  # New, 申万指数日线行情!
        {'columns':     ["ts_code", "trade_date", "name", "open", "low", "high", "close", "change",
                         "pct_change", "vol", "amount", "pe", "pb", "float_mv", "total_mv"],
         'dtypes':      ["varchar(14)", "date", "varchar(24)", "float", "float", "float", "float",
                         "float", "float", "float", "float", "float", "float", "float", "float"],
         'remarks':     ["指数代码", "交易日期", "指数名称", "开盘点位", "最低点位", "最高点位", "收盘点位", "涨跌点位",
                         "涨跌幅", "成交量（万股）", "成交额（万元）", "市盈率", "市净率", "流通市值（万元）", "总市值（万元）"],
         'prime_keys':  [0, 1]
         },

    'global_index_daily':  # New, 全球指数日线行情!
        {'columns':     ["ts_code", "trade_date", "open", "close", "high", "low", "pre_close", "change",
                         "pct_chg", "swing", "vol", "amount"],
         'dtypes':      ["varchar(14)", "date", "float", "float", "float", "float", "float", "float",
                         "float", "float", "float", "float"],
         'remarks':     ["TS指数代码", "交易日", "开盘点位", "收盘点位", "最高点位", "最低点位", "昨日收盘点", "涨跌点位",
                         "涨跌幅", "振幅", "成交量(万股)", "成交额(万元)"],
         'kinds':       {'vol': ('share', 1e4), 'amount': ('money', 1e4)},
         'prime_keys':  [0, 1]
         },

    'fund_nav':  # 基金净值表
        {'columns':    ['ts_code', 'nav_date', 'ann_date', 'unit_nav', 'accum_nav', 'accum_div',
                        'net_asset', 'total_netasset', 'adj_nav', 'update_flag'],
         'dtypes':     ['varchar(24)', 'date', 'date', 'float', 'float', 'float', 'double', 'double',
                        'float', 'varchar(2)'],
         'remarks':    ['证券代码', '净值日期', '公告日期', '单位净值', '累计净值', '累计分红', '资产净值',
                        '合计资产净值', '复权单位净值', '更新标记'],
         'prime_keys': [0, 1]
         },

    'fund_share':  # 基金份额表
        {'columns':    ['ts_code', 'trade_date', 'fd_share'],
         'dtypes':     ['varchar(24)', 'date', 'float'],
         'remarks':    ['证券代码', '变动日期，格式YYYYMMDD', '基金份额(万)'],
         'prime_keys': [0, 1]
         },

    'fund_manager':  # 基金经理表 -- REFINE
        {'columns':    ['ts_code', 'ann_date', 'name', 'gender', 'birth_year', 'edu', 'nationality',
                        'begin_date', 'end_date', 'resume'],
         'dtypes':     ['varchar(24)', 'date', 'varchar(20)', 'varchar(2)', 'varchar(12)',
                        'varchar(30)', 'varchar(4)', 'date', 'date', 'text'],
         'remarks':    ['证券代码', '公告日期', '基金经理姓名', '性别', '出生年份', '学历', '国籍', '任职日期',
                        '离任日期', '简历'],
         'prime_keys': [0, 1, 2]
         },

    'fund_portfolio':  # 公募基金持仓表
        {'columns':    ['ts_code', 'ann_date', 'end_date', 'symbol', 'mkv', 'amount',
                        'stk_mkv_ratio', 'stk_float_ratio'],
         'dtypes':     ['varchar(24)', 'date', 'date', 'varchar(14)', 'double', 'double',
                        'float', 'float'],
         'remarks':    ['基金代码', '公告日期', '报告期截止日期', '股票代码', '持有股票市值（元）',
                        '持有股票数量（股）', '占基金股票市值比例', '占股票流通股本比例'],
         'prime_keys': [0, 1, 2, 3]
         },

    'future_mapping':  # New, 期货合约映射表!
        {'columns':    ["ts_code", "trade_date", "mapping_ts_code"],
         'dtypes':     ["varchar(14)", "date", "varchar(18)"],
         'remarks':    ["连续合约代码", "起始日期", "期货合约代码"],
         'prime_keys': [0, 1]
         },

    'future_daily':  # 期货日线行情表
        {'columns':    ['ts_code', 'trade_date', 'pre_close', 'pre_settle', 'open', 'high', 'low',
                        'close', 'settle', 'change1', 'change2', 'vol', 'amount', 'oi', 'oi_chg',
                        'delv_settle'],
         'dtypes':     ['varchar(20)', 'date', 'float', 'float', 'float', 'float', 'float', 'float',
                        'float', 'float', 'float', 'double', 'double', 'double', 'double', 'float'],
         'remarks':    ['证券代码', '交易日期', '昨收盘价', '昨结算价', '开盘价', '最高价', '最低价',
                        '收盘价', '结算价', '涨跌1 收盘价-昨结算价', '涨跌2 结算价-昨结算价', '成交量(手)',
                        '成交金额(万元)', '持仓量(手)', '持仓量变化', '交割结算价'],
         'prime_keys': [0, 1]
         },

    'future_mins':  # 期货分钟K线行情表
        {'columns':    ['ts_code', 'trade_time', 'open', 'high', 'low', 'close', 'vol', 'amount', 'oi'],
         'dtypes':     ['varchar(20)', 'datetime', 'float', 'float', 'float', 'float', 'double',
                        'double', 'double'],
         'remarks':    ['证券代码', '交易日期时间', '开盘价', '最高价', '最低价', '收盘价', '成交量(手)',
                        '成交金额(元)', '持仓量(手)'],
         'prime_keys': [0, 1]
         },

    'options_daily':  # 期权日线行情表
        {'columns':    ['ts_code', 'trade_date', 'exchange', 'pre_settle', 'pre_close', 'open', 'high',
                        'low', 'close', 'settle', 'vol', 'amount', 'oi'],
         'dtypes':     ['varchar(20)', 'date', 'varchar(8)', 'float', 'float', 'float', 'float',
                        'float', 'float', 'float', 'double', 'double', 'double'],
         'remarks':    ['证券代码', '交易日期', '交易市场', '昨结算价', '昨收盘价', '开盘价', '最高价', '最低价',
                        '收盘价', '结算价', '成交量(手)', '成交金额(万元)', '持仓量(手)'],
         'prime_keys': [0, 1]
         },

    'stock_indicator':  # 股票技术指标表
        {'columns':    ['ts_code', 'trade_date', 'close', 'turnover_rate', 'turnover_rate_f',
                        'volume_ratio', 'pe', 'pe_ttm', 'pb', 'ps', 'ps_ttm', 'dv_ratio', 'dv_ttm',
                        'total_share', 'float_share', 'free_share', 'total_mv', 'circ_mv'],
         'dtypes':     ['varchar(9)', 'date', 'float', 'float', 'float', 'float', 'float', 'float',
                        'float', 'float', 'float', 'float', 'float', 'double', 'double', 'double',
                        'double', 'double'],
         'remarks':    ['证券代码', '交易日期', '当日收盘价', '换手率(%)', '换手率(自由流通股)', '量比',
                        '市盈率(总市值/净利润， 亏损的PE为空)', '市盈率(TTM，亏损的PE为空)',
                        '市净率(总市值/净资产)', '市销率', '市销率(TTM)', '股息率(%)',
                        '股息率(TTM)(%)', '总股本(万股)', '流通股本(万股)', '自由流通股本(万)',
                        '总市值(万元)', '流通市值(万元)'],
         'kinds':      {'close': ('per_share', 1), 'turnover_rate': ('pct', 1), 'turnover_rate_f': ('pct', 1), 'dv_ratio': ('pct', 1), 'dv_ttm': ('pct', 1), 'total_share': ('share', 10000), 'float_share': ('share', 10000), 'free_share': ('share', 10000), 'total_mv': ('money', 10000), 'circ_mv': ('money', 10000)},
         'prime_keys': [0, 1]
         },

    'holder_number':  # A 股股东人数：某天已知的最新一次，有新公布才有一行，某天的值 = 那天及之前最近一行
        {'columns':    ['ts_code', 'trade_date', 'holder_num', 'end_date'],
         'dtypes':     ['varchar(9)', 'date', 'int', 'date'],
         'remarks':    ['证券代码', '从哪天起知道(公告日，截止日更晚的为截止日)', '股东人数(户)', '人数的截止日'],
         'prime_keys': [0, 1]
         },

    'stock_indicator2':  # 股票技术指标备用表
        {'columns':    ['ts_code', 'trade_date', 'vol_ratio', 'turn_over', 'swing',
                        'selling', 'buying', 'total_share', 'float_share', 'pe',
                        'float_mv', 'total_mv', 'avg_price', 'strength', 'activity', 'avg_turnover',
                        'attack', 'interval_3', 'interval_6'],
         'dtypes':     ['varchar(9)', 'date', 'float', 'float', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'float', 'float'],
         'remarks':    ['证券代码', '交易日期', '量比', '换手率', '振幅', '内盘(主动卖，手)',
                        '外盘(主动买， 手)', '总股本(亿)', '流通股本(亿)', '市盈(动)',
                        '流通市值', '总市值', '平均价', '强弱度(%)', '活跃度(%)', '笔换手', '攻击波(%)',
                        '近3月涨幅', '近6月涨幅'],
         'prime_keys': [0, 1]
         },

    'index_indicator':  # 指数关键指标表
        {'columns':    ['ts_code', 'trade_date', 'total_mv', 'float_mv', 'total_share', 'float_share',
                        'free_share', 'turnover_rate', 'turnover_rate_f', 'pe', 'pe_ttm', 'pb'],
         'dtypes':     ['varchar(9)', 'date', 'double', 'double', 'double', 'double', 'double', 'float',
                        'float', 'float', 'float', 'float'],
         'remarks':    ['证券代码', '交易日期', '当日总市值(元)', '当日流通市值(元)', '当日总股本(股)',
                        '当日流通股本(股)', '当日自由流通股本(股)', '换手率', '换手率(基于自由流通股本)',
                        '市盈率', '市盈率TTM', '市净率'],
         'prime_keys': [0, 1]
         },

    'index_weight':  # 指数成分表
        {'columns':    ['index_code', 'trade_date', 'con_code', 'weight'],
         'dtypes':     ['varchar(24)', 'date', 'varchar(20)', 'float'],
         'remarks':    ['指数代码', '交易日期', '成分代码', '权重(%)'],
         'kinds':      {'weight': ('pct', 1)},
         'prime_keys': [0, 1, 2]
         },

    'income':  # 上市公司利润表
        {'columns':    ['ts_code', 'end_date', 'ann_date', 'f_ann_date', 'update_flag', 'period', 'cumulative', 'currency', 'source', 'report_type', 'comp_type',
                        'end_type', 'basic_eps', 'diluted_eps', 'total_revenue', 'revenue',
                        'int_income', 'prem_earned', 'comm_income', 'n_commis_income', 'n_oth_income',
                        'n_oth_b_income', 'prem_income', 'out_prem', 'une_prem_reser', 'reins_income',
                        'n_sec_tb_income', 'n_sec_uw_income', 'n_asset_mg_income', 'oth_b_income',
                        'fv_value_chg_gain', 'invest_income', 'ass_invest_income', 'forex_gain',
                        'total_cogs', 'oper_cost', 'int_exp', 'comm_exp', 'biz_tax_surchg', 'sell_exp',
                        'admin_exp', 'fin_exp', 'assets_impair_loss', 'prem_refund', 'compens_payout',
                        'reser_insur_liab', 'div_payt', 'reins_exp', 'oper_exp', 'compens_payout_refu',
                        'insur_reser_refu', 'reins_cost_refund', 'other_bus_cost', 'operate_profit',
                        'non_oper_income', 'non_oper_exp', 'nca_disploss', 'total_profit',
                        'income_tax', 'n_income', 'n_income_attr_p', 'minority_gain',
                        'oth_compr_income', 't_compr_income', 'compr_inc_attr_p', 'compr_inc_attr_m_s',
                        'ebit', 'ebitda', 'insurance_exp', 'undist_profit', 'distable_profit',
                        'rd_exp', 'fin_exp_int_exp', 'fin_exp_int_inc', 'transfer_surplus_rese',
                        'transfer_housing_imprest', 'transfer_oth', 'adj_lossgain',
                        'withdra_legal_surplus', 'withdra_legal_pubfund', 'withdra_biz_devfund',
                        'withdra_rese_fund', 'withdra_oth_ersu', 'workers_welfare',
                        'distr_profit_shrhder', 'prfshare_payable_dvd', 'comshare_payable_dvd',
                        'capit_comstock_div', 'net_after_nr_lp_correct', 'credit_impa_loss',
                        'net_expo_hedging_benefits', 'oth_impair_loss_assets', 'total_opcost',
                        'amodcost_fin_assets', 'oth_income', 'asset_disp_income',
                        'continued_net_profit', 'end_net_profit', 'fiscal_year'],
         'dtypes':     ['varchar(9)', 'date', 'date', 'date', 'varchar(4)',
                        'varchar(2)', 'tinyint', 'varchar(4)', 'varchar(10)',
                        'varchar(6)', 'varchar(6)', 'varchar(6)',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'varchar(4)'],
         'remarks':    ['证券代码', '报告期', '公告日期', '实际公告日期', '更新标识',
                        '期别(来自哪份报告：Q1 一季报 / H1 中报 / Q3 三季报 / Y 年报)', '累计(1 年初累计 / 0 只含本期；A 股全为 1)', '币种(CNY)', '来源(tushare)',
                        '报告类型 见底部表',
                        '公司类型(1一般工商业2银行3保险4证券)', '报告期类型', '基本每股收益', '稀释每股收益',
                        '营业总收入', '营业收入', '利息收入', '已赚保费', '手续费及佣金收入', '手续费及佣金净收入',
                        '其他经营净收益', '加:其他业务净收益', '保险业务收入', '减:分出保费',
                        '提取未到期责任准备金', '其中:分保费收入', '代理买卖证券业务净收入', '证券承销业务净收入',
                        '受托客户资产管理业务净收入', '其他业务收入', '加:公允价值变动净收益', '加:投资净收益',
                        '其中:对联营企业和合营企业的投资收益', '加:汇兑净收益', '营业总成本', '减:营业成本',
                        '减:利息支出', '减:手续费及佣金支出', '减:营业税金及附加', '减:销售费用', '减:管理费用',
                        '减:财务费用', '减:资产减值损失', '退保金', '赔付总支出', '提取保险责任准备金',
                        '保户红利支出', '分保费用', '营业支出', '减:摊回赔付支出', '减:摊回保险责任准备金',
                        '减:摊回分保费用', '其他业务成本', '营业利润', '加:营业外收入', '减:营业外支出',
                        '其中:减:非流动资产处置净损失', '利润总额', '所得税费用', '净利润(含少数股东损益)',
                        '净利润(不含少数股东损益)', '少数股东损益', '其他综合收益', '综合收益总额',
                        '归属于母公司(或股东)的综合收益总额', '归属于少数股东的综合收益总额', '息税前利润',
                        '息税折旧摊销前利润', '保险业务支出', '年初未分配利润', '可分配利润', '研发费用',
                        '财务费用:利息费用', '财务费用:利息收入', '盈余公积转入', '住房周转金转入', '其他转入',
                        '调整以前年度损益', '提取法定盈余公积', '提取法定公益金', '提取企业发展基金',
                        '提取储备基金', '提取任意盈余公积金', '职工奖金福利', '可供股东分配的利润',
                        '应付优先股股利', '应付普通股股利', '转作股本的普通股股利',
                        '扣除非经常性损益后的净利润(更正前)', '信用减值损失', '净敞口套期收益',
                        '其他资产减值损失', '营业总成本(二)', '以摊余成本计量的金融资产终止确认收益',
                        '其他收益', '资产处置收益', '持续经营净利润', '终止经营净利润', '财年'],
         'kinds':      {'period': ('label', 1), 'ann_date': ('internal', 1), 'update_flag': ('internal', 1), 'source': ('internal', 1), 'report_type': ('internal', 1), 'end_type': ('internal', 1), 'fiscal_year': ('internal', 1),
                        'basic_eps': ('per_share', 1), 'diluted_eps': ('per_share', 1), 'total_revenue': ('money', 1),
                        'revenue': ('money', 1), 'int_income': ('money', 1), 'prem_earned': ('money', 1),
                        'comm_income': ('money', 1), 'n_commis_income': ('money', 1), 'n_oth_income': ('money', 1),
                        'n_oth_b_income': ('money', 1), 'prem_income': ('money', 1), 'out_prem': ('money', 1),
                        'une_prem_reser': ('money', 1), 'reins_income': ('money', 1), 'n_sec_tb_income': ('money', 1),
                        'n_sec_uw_income': ('money', 1), 'n_asset_mg_income': ('money', 1), 'oth_b_income': ('money', 1),
                        'fv_value_chg_gain': ('money', 1), 'invest_income': ('money', 1), 'ass_invest_income': ('money', 1),
                        'forex_gain': ('money', 1), 'total_cogs': ('money', 1), 'oper_cost': ('money', 1), 'int_exp': ('money', 1),
                        'comm_exp': ('money', 1), 'biz_tax_surchg': ('money', 1), 'sell_exp': ('money', 1),
                        'admin_exp': ('money', 1), 'fin_exp': ('money', 1), 'assets_impair_loss': ('money', 1),
                        'prem_refund': ('money', 1), 'compens_payout': ('money', 1), 'reser_insur_liab': ('money', 1),
                        'div_payt': ('money', 1), 'reins_exp': ('money', 1), 'oper_exp': ('money', 1),
                        'compens_payout_refu': ('money', 1), 'insur_reser_refu': ('money', 1), 'reins_cost_refund': ('money', 1),
                        'other_bus_cost': ('money', 1), 'operate_profit': ('money', 1), 'non_oper_income': ('money', 1),
                        'non_oper_exp': ('money', 1), 'nca_disploss': ('money', 1), 'total_profit': ('money', 1),
                        'income_tax': ('money', 1), 'n_income': ('money', 1), 'n_income_attr_p': ('money', 1),
                        'minority_gain': ('money', 1), 'oth_compr_income': ('money', 1), 't_compr_income': ('money', 1),
                        'compr_inc_attr_p': ('money', 1), 'compr_inc_attr_m_s': ('money', 1), 'ebit': ('money', 1),
                        'ebitda': ('money', 1), 'insurance_exp': ('money', 1), 'undist_profit': ('money_begin', 1),
                        'distable_profit': ('money_end', 1), 'rd_exp': ('money', 1), 'fin_exp_int_exp': ('money', 1),
                        'fin_exp_int_inc': ('money', 1), 'transfer_surplus_rese': ('money', 1),
                        'transfer_housing_imprest': ('money', 1), 'transfer_oth': ('money', 1), 'adj_lossgain': ('money', 1),
                        'withdra_legal_surplus': ('money', 1), 'withdra_legal_pubfund': ('money', 1),
                        'withdra_biz_devfund': ('money', 1), 'withdra_rese_fund': ('money', 1), 'withdra_oth_ersu': ('money', 1),
                        'workers_welfare': ('money', 1), 'distr_profit_shrhder': ('money_end', 1),
                        'prfshare_payable_dvd': ('money', 1), 'comshare_payable_dvd': ('money', 1),
                        'capit_comstock_div': ('money', 1), 'net_after_nr_lp_correct': ('money', 1),
                        'credit_impa_loss': ('money', 1), 'net_expo_hedging_benefits': ('money', 1),
                        'oth_impair_loss_assets': ('money', 1), 'total_opcost': ('money', 1), 'amodcost_fin_assets': ('money', 1),
                        'oth_income': ('money', 1), 'asset_disp_income': ('money', 1), 'continued_net_profit': ('money', 1),
                        'end_net_profit': ('money', 1)},
         'prime_keys': [0, 1, 2, 3, 4, 5, 6, 7, 8]
         },

    'balance':  # 上市公司资产负债表
        {'columns':    ['ts_code', 'end_date', 'ann_date', 'f_ann_date', 'update_flag', 'period', 'cumulative', 'currency', 'source', 'report_type', 'comp_type',
                        'end_type', 'total_share', 'cap_rese', 'undistr_porfit', 'surplus_rese',
                        'special_rese', 'money_cap', 'trad_asset', 'notes_receiv', 'accounts_receiv',
                        'oth_receiv', 'prepayment', 'div_receiv', 'int_receiv', 'inventories',
                        'amor_exp', 'nca_within_1y', 'sett_rsrv', 'loanto_oth_bank_fi',
                        'premium_receiv', 'reinsur_receiv', 'reinsur_res_receiv', 'pur_resale_fa',
                        'oth_cur_assets', 'total_cur_assets', 'fa_avail_for_sale', 'htm_invest',
                        'lt_eqt_invest', 'invest_real_estate', 'time_deposits', 'oth_assets', 'lt_rec',
                        'fix_assets', 'cip', 'const_materials', 'fixed_assets_disp',
                        'produc_bio_assets', 'oil_and_gas_assets', 'intan_assets', 'r_and_d',
                        'goodwill', 'lt_amor_exp', 'defer_tax_assets', 'decr_in_disbur', 'oth_nca',
                        'total_nca', 'cash_reser_cb', 'depos_in_oth_bfi', 'prec_metals',
                        'deriv_assets', 'rr_reins_une_prem', 'rr_reins_outstd_cla',
                        'rr_reins_lins_liab', 'rr_reins_lthins_liab', 'refund_depos',
                        'ph_pledge_loans', 'refund_cap_depos', 'indep_acct_assets', 'client_depos',
                        'client_prov', 'transac_seat_fee', 'invest_as_receiv', 'total_assets',
                        'lt_borr', 'st_borr', 'cb_borr', 'depos_ib_deposits', 'loan_oth_bank',
                        'trading_fl', 'notes_payable', 'acct_payable', 'adv_receipts',
                        'sold_for_repur_fa', 'comm_payable', 'payroll_payable', 'taxes_payable',
                        'int_payable', 'div_payable', 'oth_payable', 'acc_exp', 'deferred_inc',
                        'st_bonds_payable', 'payable_to_reinsurer', 'rsrv_insur_cont',
                        'acting_trading_sec', 'acting_uw_sec', 'non_cur_liab_due_1y', 'oth_cur_liab',
                        'total_cur_liab', 'bond_payable', 'lt_payable', 'specific_payables',
                        'estimated_liab', 'defer_tax_liab', 'defer_inc_non_cur_liab', 'oth_ncl',
                        'total_ncl', 'depos_oth_bfi', 'deriv_liab', 'depos', 'agency_bus_liab',
                        'oth_liab', 'prem_receiv_adva', 'depos_received', 'ph_invest',
                        'reser_une_prem', 'reser_outstd_claims', 'reser_lins_liab',
                        'reser_lthins_liab', 'indept_acc_liab', 'pledge_borr', 'indem_payable',
                        'policy_div_payable', 'total_liab', 'treasury_share', 'ordin_risk_reser',
                        'forex_differ', 'invest_loss_unconf', 'minority_int',
                        'total_hldr_eqy_exc_min_int', 'total_hldr_eqy_inc_min_int',
                        'total_liab_hldr_eqy', 'lt_payroll_payable', 'oth_comp_income',
                        'oth_eqt_tools', 'oth_eqt_tools_p_shr', 'lending_funds', 'acc_receivable',
                        'st_fin_payable', 'payables', 'hfs_assets', 'hfs_sales', 'cost_fin_assets',
                        'fair_value_fin_assets', 'cip_total', 'oth_pay_total', 'long_pay_total',
                        'debt_invest', 'oth_debt_invest', 'oth_eq_invest', 'oth_illiq_fin_assets',
                        'oth_eq_ppbond', 'receiv_financing', 'use_right_assets', 'lease_liab',
                        'contract_assets', 'contract_liab', 'accounts_receiv_bill', 'accounts_pay',
                        'oth_rcv_total', 'fix_assets_total', 'fiscal_year'],
         'dtypes':     ['varchar(9)', 'date', 'date', 'date', 'varchar(2)',
                        'varchar(2)', 'tinyint', 'varchar(4)', 'varchar(10)',
                        'varchar(10)', 'varchar(10)',
                        'varchar(10)', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double', 'varchar(4)'],
         'remarks':    ['证券代码', '报告期', '公告日期', '实际公告日期', '更新标识',
                        '期别(来自哪份报告：Q1 一季报 / H1 中报 / Q3 三季报 / Y 年报，值为期末时点)', '累计(1 年初累计 / 0 只含本期；A 股全为 1)', '币种(CNY)', '来源(tushare)',
                        '报表类型', '公司类型', '报告期类型',
                        '期末总股本', '资本公积金', '未分配利润', '盈余公积金', '专项储备', '货币资金',
                        '交易性金融资产', '应收票据', '应收账款', '其他应收款', '预付款项', '应收股利',
                        '应收利息', '存货', '长期待摊费用', '一年内到期的非流动资产', '结算备付金', '拆出资金',
                        '应收保费', '应收分保账款', '应收分保合同准备金', '买入返售金融资产', '其他流动资产',
                        '流动资产合计', '可供出售金融资产', '持有至到期投资', '长期股权投资', '投资性房地产',
                        '定期存款', '其他资产', '长期应收款', '固定资产', '在建工程', '工程物资', '固定资产清理',
                        '生产性生物资产', '油气资产', '无形资产', '研发支出', '商誉', '长期待摊费用',
                        '递延所得税资产', '发放贷款及垫款', '其他非流动资产', '非流动资产合计',
                        '现金及存放中央银行款项', '存放同业和其它金融机构款项', '贵金属', '衍生金融资产',
                        '应收分保未到期责任准备金', '应收分保未决赔款准备金', '应收分保寿险责任准备金',
                        '应收分保长期健康险责任准备金', '存出保证金', '保户质押贷款', '存出资本保证金',
                        '独立账户资产', '其中：客户资金存款', '其中：客户备付金', '其中:交易席位费',
                        '应收款项类投资', '资产总计', '长期借款', '短期借款', '向中央银行借款',
                        '吸收存款及同业存放', '拆入资金', '交易性金融负债', '应付票据', '应付账款', '预收款项',
                        '卖出回购金融资产款', '应付手续费及佣金', '应付职工薪酬', '应交税费', '应付利息',
                        '应付股利', '其他应付款', '预提费用', '递延收益', '应付短期债券', '应付分保账款',
                        '保险合同准备金', '代理买卖证券款', '代理承销证券款', '一年内到期的非流动负债',
                        '其他流动负债', '流动负债合计', '应付债券', '长期应付款', '专项应付款', '预计负债',
                        '递延所得税负债', '递延收益-非流动负债', '其他非流动负债', '非流动负债合计',
                        '同业和其它金融机构存放款项', '衍生金融负债', '吸收存款', '代理业务负债', '其他负债',
                        '预收保费', '存入保证金', '保户储金及投资款', '未到期责任准备金', '未决赔款准备金',
                        '寿险责任准备金', '长期健康险责任准备金', '独立账户负债', '其中:质押借款', '应付赔付款',
                        '应付保单红利', '负债合计', '减:库存股', '一般风险准备', '外币报表折算差额',
                        '未确认的投资损失', '少数股东权益', '股东权益合计(不含少数股东权益)',
                        '股东权益合计(含少数股东权益)', '负债及股东权益总计', '长期应付职工薪酬', '其他综合收益',
                        '其他权益工具', '其他权益工具(优先股)', '融出资金', '应收款项', '应付短期融资款',
                        '应付款项', '持有待售的资产', '持有待售的负债', '以摊余成本计量的金融资产',
                        '以公允价值计量且其变动计入其他综合收益的金融资产', '在建工程(合计)(元)',
                        '其他应付款(合计)(元)', '长期应付款(合计)(元)', '债权投资(元)', '其他债权投资(元)',
                        '其他权益工具投资(元)', '其他非流动金融资产(元)', '其他权益工具:永续债(元)',
                        '应收款项融资', '使用权资产', '租赁负债', '合同资产', '合同负债', '应收票据及应收账款',
                        '应付票据及应付账款', '其他应收款(合计)(元)', '固定资产(合计)(元)', '财年'],
         'kinds':      {'period': ('internal', 1), 'ann_date': ('internal', 1), 'update_flag': ('internal', 1), 'source': ('internal', 1), 'report_type': ('internal', 1), 'end_type': ('internal', 1), 'fiscal_year': ('internal', 1),
                        'total_share': ('share', 1), 'cap_rese': ('money', 1), 'undistr_porfit': ('money', 1),
                        'surplus_rese': ('money', 1), 'special_rese': ('money', 1), 'money_cap': ('money', 1),
                        'trad_asset': ('money', 1), 'notes_receiv': ('money', 1), 'accounts_receiv': ('money', 1),
                        'oth_receiv': ('money', 1), 'prepayment': ('money', 1), 'div_receiv': ('money', 1),
                        'int_receiv': ('money', 1), 'inventories': ('money', 1), 'amor_exp': ('money', 1),
                        'nca_within_1y': ('money', 1), 'sett_rsrv': ('money', 1), 'loanto_oth_bank_fi': ('money', 1),
                        'premium_receiv': ('money', 1), 'reinsur_receiv': ('money', 1), 'reinsur_res_receiv': ('money', 1),
                        'pur_resale_fa': ('money', 1), 'oth_cur_assets': ('money', 1), 'total_cur_assets': ('money', 1),
                        'fa_avail_for_sale': ('money', 1), 'htm_invest': ('money', 1), 'lt_eqt_invest': ('money', 1),
                        'invest_real_estate': ('money', 1), 'time_deposits': ('money', 1), 'oth_assets': ('money', 1),
                        'lt_rec': ('money', 1), 'fix_assets': ('money', 1), 'cip': ('money', 1), 'const_materials': ('money', 1),
                        'fixed_assets_disp': ('money', 1), 'produc_bio_assets': ('money', 1), 'oil_and_gas_assets': ('money', 1),
                        'intan_assets': ('money', 1), 'r_and_d': ('money', 1), 'goodwill': ('money', 1), 'lt_amor_exp': ('money', 1),
                        'defer_tax_assets': ('money', 1), 'decr_in_disbur': ('money', 1), 'oth_nca': ('money', 1),
                        'total_nca': ('money', 1), 'cash_reser_cb': ('money', 1), 'depos_in_oth_bfi': ('money', 1),
                        'prec_metals': ('money', 1), 'deriv_assets': ('money', 1), 'rr_reins_une_prem': ('money', 1),
                        'rr_reins_outstd_cla': ('money', 1), 'rr_reins_lins_liab': ('money', 1),
                        'rr_reins_lthins_liab': ('money', 1), 'refund_depos': ('money', 1), 'ph_pledge_loans': ('money', 1),
                        'refund_cap_depos': ('money', 1), 'indep_acct_assets': ('money', 1), 'client_depos': ('money', 1),
                        'client_prov': ('money', 1), 'transac_seat_fee': ('money', 1), 'invest_as_receiv': ('money', 1),
                        'total_assets': ('money', 1), 'lt_borr': ('money', 1), 'st_borr': ('money', 1), 'cb_borr': ('money', 1),
                        'depos_ib_deposits': ('money', 1), 'loan_oth_bank': ('money', 1), 'trading_fl': ('money', 1),
                        'notes_payable': ('money', 1), 'acct_payable': ('money', 1), 'adv_receipts': ('money', 1),
                        'sold_for_repur_fa': ('money', 1), 'comm_payable': ('money', 1), 'payroll_payable': ('money', 1),
                        'taxes_payable': ('money', 1), 'int_payable': ('money', 1), 'div_payable': ('money', 1),
                        'oth_payable': ('money', 1), 'acc_exp': ('money', 1), 'deferred_inc': ('money', 1),
                        'st_bonds_payable': ('money', 1), 'payable_to_reinsurer': ('money', 1), 'rsrv_insur_cont': ('money', 1),
                        'acting_trading_sec': ('money', 1), 'acting_uw_sec': ('money', 1), 'non_cur_liab_due_1y': ('money', 1),
                        'oth_cur_liab': ('money', 1), 'total_cur_liab': ('money', 1), 'bond_payable': ('money', 1),
                        'lt_payable': ('money', 1), 'specific_payables': ('money', 1), 'estimated_liab': ('money', 1),
                        'defer_tax_liab': ('money', 1), 'defer_inc_non_cur_liab': ('money', 1), 'oth_ncl': ('money', 1),
                        'total_ncl': ('money', 1), 'depos_oth_bfi': ('money', 1), 'deriv_liab': ('money', 1), 'depos': ('money', 1),
                        'agency_bus_liab': ('money', 1), 'oth_liab': ('money', 1), 'prem_receiv_adva': ('money', 1),
                        'depos_received': ('money', 1), 'ph_invest': ('money', 1), 'reser_une_prem': ('money', 1),
                        'reser_outstd_claims': ('money', 1), 'reser_lins_liab': ('money', 1), 'reser_lthins_liab': ('money', 1),
                        'indept_acc_liab': ('money', 1), 'pledge_borr': ('money', 1), 'indem_payable': ('money', 1),
                        'policy_div_payable': ('money', 1), 'total_liab': ('money', 1), 'treasury_share': ('money', 1),
                        'ordin_risk_reser': ('money', 1), 'forex_differ': ('money', 1), 'invest_loss_unconf': ('money', 1),
                        'minority_int': ('money', 1), 'total_hldr_eqy_exc_min_int': ('money', 1),
                        'total_hldr_eqy_inc_min_int': ('money', 1), 'total_liab_hldr_eqy': ('money', 1),
                        'lt_payroll_payable': ('money', 1), 'oth_comp_income': ('money', 1), 'oth_eqt_tools': ('money', 1),
                        'oth_eqt_tools_p_shr': ('money', 1), 'lending_funds': ('money', 1), 'acc_receivable': ('money', 1),
                        'st_fin_payable': ('money', 1), 'payables': ('money', 1), 'hfs_assets': ('money', 1),
                        'hfs_sales': ('money', 1), 'cost_fin_assets': ('money', 1), 'fair_value_fin_assets': ('money', 1),
                        'cip_total': ('money', 1), 'oth_pay_total': ('money', 1), 'long_pay_total': ('money', 1),
                        'debt_invest': ('money', 1), 'oth_debt_invest': ('money', 1), 'oth_eq_invest': ('money', 1),
                        'oth_illiq_fin_assets': ('money', 1), 'oth_eq_ppbond': ('money', 1), 'receiv_financing': ('money', 1),
                        'use_right_assets': ('money', 1), 'lease_liab': ('money', 1), 'contract_assets': ('money', 1),
                        'contract_liab': ('money', 1), 'accounts_receiv_bill': ('money', 1), 'accounts_pay': ('money', 1),
                        'oth_rcv_total': ('money', 1), 'fix_assets_total': ('money', 1)},
         'prime_keys': [0, 1, 2, 3, 4, 5, 6, 7, 8]
         },

    'cashflow':  # 上市公司现金流量表
        {'columns':    ['ts_code', 'end_date', 'ann_date', 'f_ann_date', 'update_flag', 'period', 'cumulative', 'currency', 'source', 'comp_type', 'report_type',
                        'end_type', 'net_profit', 'finan_exp', 'c_fr_sale_sg', 'recp_tax_rends',
                        'n_depos_incr_fi', 'n_incr_loans_cb', 'n_inc_borr_oth_fi',
                        'prem_fr_orig_contr', 'n_incr_insured_dep', 'n_reinsur_prem',
                        'n_incr_disp_tfa', 'ifc_cash_incr', 'n_incr_disp_faas',
                        'n_incr_loans_oth_bank', 'n_cap_incr_repur', 'c_fr_oth_operate_a',
                        'c_inf_fr_operate_a', 'c_paid_goods_s', 'c_paid_to_for_empl',
                        'c_paid_for_taxes', 'n_incr_clt_loan_adv', 'n_incr_dep_cbob',
                        'c_pay_claims_orig_inco', 'pay_handling_chrg', 'pay_comm_insur_plcy',
                        'oth_cash_pay_oper_act', 'st_cash_out_act', 'n_cashflow_act',
                        'oth_recp_ral_inv_act', 'c_disp_withdrwl_invest', 'c_recp_return_invest',
                        'n_recp_disp_fiolta', 'n_recp_disp_sobu', 'stot_inflows_inv_act',
                        'c_pay_acq_const_fiolta', 'c_paid_invest', 'n_disp_subs_oth_biz',
                        'oth_pay_ral_inv_act', 'n_incr_pledge_loan', 'stot_out_inv_act',
                        'n_cashflow_inv_act', 'c_recp_borrow', 'proc_issue_bonds',
                        'oth_cash_recp_ral_fnc_act', 'stot_cash_in_fnc_act', 'free_cashflow',
                        'c_prepay_amt_borr', 'c_pay_dist_dpcp_int_exp', 'incl_dvd_profit_paid_sc_ms',
                        'oth_cashpay_ral_fnc_act', 'stot_cashout_fnc_act', 'n_cash_flows_fnc_act',
                        'eff_fx_flu_cash', 'n_incr_cash_cash_equ', 'c_cash_equ_beg_period',
                        'c_cash_equ_end_period', 'c_recp_cap_contrib', 'incl_cash_rec_saims',
                        'uncon_invest_loss', 'prov_depr_assets', 'depr_fa_coga_dpba',
                        'amort_intang_assets', 'lt_amort_deferred_exp', 'decr_deferred_exp',
                        'incr_acc_exp', 'loss_disp_fiolta', 'loss_scr_fa', 'loss_fv_chg',
                        'invest_loss', 'decr_def_inc_tax_assets', 'incr_def_inc_tax_liab',
                        'decr_inventories', 'decr_oper_payable', 'incr_oper_payable', 'others',
                        'im_net_cashflow_oper_act', 'conv_debt_into_cap',
                        'conv_copbonds_due_within_1y', 'fa_fnc_leases', 'im_n_incr_cash_equ',
                        'net_dism_capital_add', 'net_cash_rece_sec', 'credit_impa_loss',
                        'use_right_asset_dep', 'oth_loss_asset', 'end_bal_cash', 'beg_bal_cash',
                        'end_bal_cash_equ', 'beg_bal_cash_equ', 'fiscal_year'],
         'dtypes':     ['varchar(9)', 'date', 'date', 'date', 'varchar(2)',
                        'varchar(2)', 'tinyint', 'varchar(4)', 'varchar(10)',
                        'varchar(10)', 'varchar(10)',
                        'varchar(10)', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'varchar(4)'],
         'remarks':    ['证券代码', '报告期', '公告日期', '实际公告日期', '更新标志(1最新)',
                        '期别(来自哪份报告：Q1 一季报 / H1 中报 / Q3 三季报 / Y 年报)', '累计(1 年初累计 / 0 只含本期；A 股全为 1)', '币种(CNY)', '来源(tushare)',
                        '公司类型', '报表类型', '报告期类型',
                        '净利润', '财务费用', '销售商品、提供劳务收到的现金', '收到的税费返还',
                        '客户存款和同业存放款项净增加额', '向中央银行借款净增加额', '向其他金融机构拆入资金净增加额',
                        '收到原保险合同保费取得的现金', '保户储金净增加额', '收到再保业务现金净额',
                        '处置交易性金融资产净增加额', '收取利息和手续费净增加额', '处置可供出售金融资产净增加额',
                        '拆入资金净增加额', '回购业务资金净增加额', '收到其他与经营活动有关的现金',
                        '经营活动现金流入小计', '购买商品、接受劳务支付的现金', '支付给职工以及为职工支付的现金',
                        '支付的各项税费', '客户贷款及垫款净增加额', '存放央行和同业款项净增加额',
                        '支付原保险合同赔付款项的现金', '支付手续费的现金', '支付保单红利的现金',
                        '支付其他与经营活动有关的现金', '经营活动现金流出小计', '经营活动产生的现金流量净额',
                        '收到其他与投资活动有关的现金', '收回投资收到的现金', '取得投资收益收到的现金',
                        '处置固定资产、无形资产和其他长期资产收回的现金净额',
                        '处置子公司及其他营业单位收到的现金净额', '投资活动现金流入小计',
                        '购建固定资产、无形资产和其他长期资产支付的现金', '投资支付的现金',
                        '取得子公司及其他营业单位支付的现金净额', '支付其他与投资活动有关的现金',
                        '质押贷款净增加额', '投资活动现金流出小计', '投资活动产生的现金流量净额',
                        '取得借款收到的现金', '发行债券收到的现金', '收到其他与筹资活动有关的现金',
                        '筹资活动现金流入小计', '企业自由现金流量', '偿还债务支付的现金',
                        '分配股利、利润或偿付利息支付的现金', '其中:子公司支付给少数股东的股利、利润',
                        '支付其他与筹资活动有关的现金', '筹资活动现金流出小计', '筹资活动产生的现金流量净额',
                        '汇率变动对现金的影响', '现金及现金等价物净增加额', '期初现金及现金等价物余额',
                        '期末现金及现金等价物余额', '吸收投资收到的现金', '其中:子公司吸收少数股东投资收到的现金',
                        '未确认投资损失', '加:资产减值准备', '固定资产折旧、油气资产折耗、生产性生物资产折旧',
                        '无形资产摊销', '长期待摊费用摊销', '待摊费用减少', '预提费用增加',
                        '处置固定、无形资产和其他长期资产的损失', '固定资产报废损失', '公允价值变动损失',
                        '投资损失', '递延所得税资产减少', '递延所得税负债增加', '存货的减少',
                        '经营性应收项目的减少', '经营性应付项目的增加', '其他',
                        '经营活动产生的现金流量净额(间接法)', '债务转为资本', '一年内到期的可转换公司债券',
                        '融资租入固定资产', '现金及现金等价物净增加额(间接法)', '拆出资金净增加额',
                        '代理买卖证券收到的现金净额(元)', '信用减值损失', '使用权资产折旧', '其他资产减值损失',
                        '现金的期末余额', '减:现金的期初余额', '加:现金等价物的期末余额',
                        '减:现金等价物的期初余额', '财年'],
         'kinds':      {'period': ('label', 1), 'ann_date': ('internal', 1), 'update_flag': ('internal', 1), 'source': ('internal', 1), 'report_type': ('internal', 1), 'end_type': ('internal', 1), 'fiscal_year': ('internal', 1),
                        'net_profit': ('money', 1), 'finan_exp': ('money', 1), 'c_fr_sale_sg': ('money', 1),
                        'recp_tax_rends': ('money', 1), 'n_depos_incr_fi': ('money', 1), 'n_incr_loans_cb': ('money', 1),
                        'n_inc_borr_oth_fi': ('money', 1), 'prem_fr_orig_contr': ('money', 1), 'n_incr_insured_dep': ('money', 1),
                        'n_reinsur_prem': ('money', 1), 'n_incr_disp_tfa': ('money', 1), 'ifc_cash_incr': ('money', 1),
                        'n_incr_disp_faas': ('money', 1), 'n_incr_loans_oth_bank': ('money', 1), 'n_cap_incr_repur': ('money', 1),
                        'c_fr_oth_operate_a': ('money', 1), 'c_inf_fr_operate_a': ('money', 1), 'c_paid_goods_s': ('money', 1),
                        'c_paid_to_for_empl': ('money', 1), 'c_paid_for_taxes': ('money', 1), 'n_incr_clt_loan_adv': ('money', 1),
                        'n_incr_dep_cbob': ('money', 1), 'c_pay_claims_orig_inco': ('money', 1), 'pay_handling_chrg': ('money', 1),
                        'pay_comm_insur_plcy': ('money', 1), 'oth_cash_pay_oper_act': ('money', 1), 'st_cash_out_act': ('money', 1),
                        'n_cashflow_act': ('money', 1), 'oth_recp_ral_inv_act': ('money', 1), 'c_disp_withdrwl_invest': ('money', 1),
                        'c_recp_return_invest': ('money', 1), 'n_recp_disp_fiolta': ('money', 1), 'n_recp_disp_sobu': ('money', 1),
                        'stot_inflows_inv_act': ('money', 1), 'c_pay_acq_const_fiolta': ('money', 1), 'c_paid_invest': ('money', 1),
                        'n_disp_subs_oth_biz': ('money', 1), 'oth_pay_ral_inv_act': ('money', 1), 'n_incr_pledge_loan': ('money', 1),
                        'stot_out_inv_act': ('money', 1), 'n_cashflow_inv_act': ('money', 1), 'c_recp_borrow': ('money', 1),
                        'proc_issue_bonds': ('money', 1), 'oth_cash_recp_ral_fnc_act': ('money', 1),
                        'stot_cash_in_fnc_act': ('money', 1), 'free_cashflow': ('money', 1), 'c_prepay_amt_borr': ('money', 1),
                        'c_pay_dist_dpcp_int_exp': ('money', 1), 'incl_dvd_profit_paid_sc_ms': ('money', 1),
                        'oth_cashpay_ral_fnc_act': ('money', 1), 'stot_cashout_fnc_act': ('money', 1),
                        'n_cash_flows_fnc_act': ('money', 1), 'eff_fx_flu_cash': ('money', 1), 'n_incr_cash_cash_equ': ('money', 1),
                        'c_cash_equ_beg_period': ('money_begin', 1), 'c_cash_equ_end_period': ('money_end', 1),
                        'c_recp_cap_contrib': ('money', 1), 'incl_cash_rec_saims': ('money', 1), 'uncon_invest_loss': ('money', 1),
                        'prov_depr_assets': ('money', 1), 'depr_fa_coga_dpba': ('money', 1), 'amort_intang_assets': ('money', 1),
                        'lt_amort_deferred_exp': ('money', 1), 'decr_deferred_exp': ('money', 1), 'incr_acc_exp': ('money', 1),
                        'loss_disp_fiolta': ('money', 1), 'loss_scr_fa': ('money', 1), 'loss_fv_chg': ('money', 1),
                        'invest_loss': ('money', 1), 'decr_def_inc_tax_assets': ('money', 1), 'incr_def_inc_tax_liab': ('money', 1),
                        'decr_inventories': ('money', 1), 'decr_oper_payable': ('money', 1), 'incr_oper_payable': ('money', 1),
                        'others': ('money', 1), 'im_net_cashflow_oper_act': ('money', 1), 'conv_debt_into_cap': ('money', 1),
                        'conv_copbonds_due_within_1y': ('money', 1), 'fa_fnc_leases': ('money', 1),
                        'im_n_incr_cash_equ': ('money', 1), 'net_dism_capital_add': ('money', 1), 'net_cash_rece_sec': ('money', 1),
                        'credit_impa_loss': ('money', 1), 'use_right_asset_dep': ('money', 1), 'oth_loss_asset': ('money', 1),
                        'end_bal_cash': ('money_end', 1), 'beg_bal_cash': ('money_begin', 1), 'end_bal_cash_equ': ('money_end', 1),
                        'beg_bal_cash_equ': ('money_begin', 1)},
         'prime_keys': [0, 1, 2, 3, 4, 5, 6, 7, 8]
         },

    'financial':  # 上市公司财务指标数据
        {'columns':    ['ts_code', 'end_date', 'ann_date', 'eps', 'dt_eps', 'total_revenue_ps',
                        'revenue_ps', 'capital_rese_ps', 'surplus_rese_ps', 'undist_profit_ps',
                        'extra_item', 'profit_dedt', 'gross_margin', 'current_ratio', 'quick_ratio',
                        'cash_ratio', 'invturn_days', 'arturn_days', 'inv_turn', 'ar_turn', 'ca_turn',
                        'fa_turn', 'assets_turn', 'op_income', 'valuechange_income', 'interst_income',
                        'daa', 'ebit', 'ebitda', 'fcff', 'fcfe', 'current_exint', 'noncurrent_exint',
                        'interestdebt', 'netdebt', 'tangible_asset', 'working_capital',
                        'networking_capital', 'invest_capital', 'retained_earnings', 'diluted2_eps',
                        'bps', 'ocfps', 'retainedps', 'cfps', 'ebit_ps', 'fcff_ps', 'fcfe_ps',
                        'netprofit_margin', 'grossprofit_margin', 'cogs_of_sales', 'expense_of_sales',
                        'profit_to_gr', 'saleexp_to_gr', 'adminexp_of_gr', 'finaexp_of_gr',
                        'impai_ttm', 'gc_of_gr', 'op_of_gr', 'ebit_of_gr', 'roe', 'roe_waa', 'roe_dt',
                        'roa', 'npta', 'roic', 'roe_yearly', 'roa2_yearly', 'roe_avg',
                        'opincome_of_ebt', 'investincome_of_ebt', 'n_op_profit_of_ebt', 'tax_to_ebt',
                        'dtprofit_to_profit', 'salescash_to_or', 'ocf_to_or', 'ocf_to_opincome',
                        'capitalized_to_da', 'debt_to_assets', 'assets_to_eqt', 'dp_assets_to_eqt',
                        'ca_to_assets', 'nca_to_assets', 'tbassets_to_totalassets', 'int_to_talcap',
                        'eqt_to_talcapital', 'currentdebt_to_debt', 'longdeb_to_debt',
                        'ocf_to_shortdebt', 'debt_to_eqt', 'eqt_to_debt', 'eqt_to_interestdebt',
                        'tangibleasset_to_debt', 'tangasset_to_intdebt', 'tangibleasset_to_netdebt',
                        'ocf_to_debt', 'ocf_to_interestdebt', 'ocf_to_netdebt', 'ebit_to_interest',
                        'longdebt_to_workingcapital', 'ebitda_to_debt', 'turn_days', 'roa_yearly',
                        'roa_dp', 'fixed_assets', 'profit_prefin_exp', 'non_op_profit', 'op_to_ebt',
                        'nop_to_ebt', 'ocf_to_profit', 'cash_to_liqdebt',
                        'cash_to_liqdebt_withinterest', 'op_to_liqdebt', 'op_to_debt', 'roic_yearly',
                        'total_fa_trun', 'profit_to_op', 'q_opincome', 'q_investincome', 'q_dtprofit',
                        'q_eps', 'q_netprofit_margin', 'q_gsprofit_margin', 'q_exp_to_sales',
                        'q_profit_to_gr', 'q_saleexp_to_gr', 'q_adminexp_to_gr', 'q_finaexp_to_gr',
                        'q_impair_to_gr_ttm', 'q_gc_to_gr', 'q_op_to_gr', 'q_roe', 'q_dt_roe',
                        'q_npta', 'q_opincome_to_ebt', 'q_investincome_to_ebt', 'q_dtprofit_to_profit',
                        'q_salescash_to_or', 'q_ocf_to_sales', 'q_ocf_to_or', 'basic_eps_yoy',
                        'dt_eps_yoy', 'cfps_yoy', 'op_yoy', 'ebt_yoy', 'netprofit_yoy',
                        'dt_netprofit_yoy', 'ocf_yoy', 'roe_yoy', 'bps_yoy', 'assets_yoy', 'eqt_yoy',
                        'tr_yoy', 'or_yoy', 'q_gr_yoy', 'q_gr_qoq', 'q_sales_yoy', 'q_sales_qoq',
                        'q_op_yoy', 'q_op_qoq', 'q_profit_yoy', 'q_profit_qoq', 'q_netprofit_yoy',
                        'q_netprofit_qoq', 'equity_yoy', 'rd_exp', 'update_flag'],
         'dtypes':     ['varchar(9)', 'date', 'date', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'varchar(4)'],
         'remarks':    ['证券代码', '报告期', '公告日期', '基本每股收益', '稀释每股收益', '每股营业总收入',
                        '每股营业收入', '每股资本公积', '每股盈余公积', '每股未分配利润', '非经常性损益',
                        '扣除非经常性损益后的净利润(扣非净利润)', '毛利', '流动比率', '速动比率', '保守速动比率',
                        '存货周转天数', '应收账款周转天数', '存货周转率', '应收账款周转率', '流动资产周转率',
                        '固定资产周转率', '总资产周转率', '经营活动净收益', '价值变动净收益', '利息费用',
                        '折旧与摊销', '息税前利润', '息税折旧摊销前利润', '企业自由现金流量', '股权自由现金流量',
                        '无息流动负债', '无息非流动负债', '带息债务', '净债务', '有形资产', '营运资金',
                        '营运流动资本', '全部投入资本', '留存收益', '期末摊薄每股收益', '每股净资产',
                        '每股经营活动产生的现金流量净额', '每股留存收益', '每股现金流量净额', '每股息税前利润',
                        '每股企业自由现金流量', '每股股东自由现金流量', '销售净利率', '销售毛利率', '销售成本率',
                        '销售期间费用率', '净利润/营业总收入', '销售费用/营业总收入', '管理费用/营业总收入',
                        '财务费用/营业总收入', '资产减值损失/营业总收入', '营业总成本/营业总收入',
                        '营业利润/营业总收入', '息税前利润/营业总收入', '净资产收益率', '加权平均净资产收益率',
                        '净资产收益率(扣除非经常损益)', '总资产报酬率', '总资产净利润', '投入资本回报率',
                        '年化净资产收益率', '年化总资产报酬率', '平均净资产收益率(增发条件)',
                        '经营活动净收益/利润总额', '价值变动净收益/利润总额', '营业外收支净额/利润总额',
                        '所得税/利润总额', '扣除非经常损益后的净利润/净利润', '销售商品提供劳务收到的现金/营业收入',
                        '经营活动产生的现金流量净额/营业收入', '经营活动产生的现金流量净额/经营活动净收益',
                        '资本支出/折旧和摊销', '资产负债率', '权益乘数', '权益乘数(杜邦分析)', '流动资产/总资产',
                        '非流动资产/总资产', '有形资产/总资产', '带息债务/全部投入资本',
                        '归属于母公司的股东权益/全部投入资本', '流动负债/负债合计', '非流动负债/负债合计',
                        '经营活动产生的现金流量净额/流动负债', '产权比率', '归属于母公司的股东权益/负债合计',
                        '归属于母公司的股东权益/带息债务', '有形资产/负债合计', '有形资产/带息债务',
                        '有形资产/净债务', '经营活动产生的现金流量净额/负债合计',
                        '经营活动产生的现金流量净额/带息债务', '经营活动产生的现金流量净额/净债务',
                        '已获利息倍数(EBIT/利息费用)', '长期债务与营运资金比率', '息税折旧摊销前利润/负债合计',
                        '营业周期', '年化总资产净利率', '总资产净利率(杜邦分析)', '固定资产合计',
                        '扣除财务费用前营业利润', '非营业利润', '营业利润／利润总额', '非营业利润／利润总额',
                        '经营活动产生的现金流量净额／营业利润', '货币资金／流动负债', '货币资金／带息流动负债',
                        '营业利润／流动负债', '营业利润／负债合计', '年化投入资本回报率', '固定资产合计周转率',
                        '利润总额／营业收入', '经营活动单季度净收益', '价值变动单季度净收益',
                        '扣除非经常损益后的单季度净利润', '每股收益(单季度)', '销售净利率(单季度)',
                        '销售毛利率(单季度)', '销售期间费用率(单季度)', '净利润／营业总收入(单季度)',
                        '销售费用／营业总收入(单季度)', '管理费用／营业总收入(单季度)',
                        '财务费用／营业总收入(单季度)', '资产减值损失／营业总收入(单季度)',
                        '营业总成本／营业总收入(单季度)', '营业利润／营业总收入(单季度)', '净资产收益率(单季度)',
                        '净资产单季度收益率(扣除非经常损益)', '总资产净利润(单季度)',
                        '经营活动净收益／利润总额(单季度)', '价值变动净收益／利润总额(单季度)',
                        '扣除非经常损益后的净利润／净利润(单季度)', '销售商品提供劳务收到的现金／营业收入(单季度)',
                        '经营活动产生的现金流量净额／营业收入(单季度)',
                        '经营活动产生的现金流量净额／经营活动净收益(单季度)', '基本每股收益同比增长率(%)',
                        '稀释每股收益同比增长率(%)', '每股经营活动产生的现金流量净额同比增长率(%)',
                        '营业利润同比增长率(%)', '利润总额同比增长率(%)', '归属母公司股东的净利润同比增长率(%)',
                        '归属母公司股东的净利润-扣除非经常损益同比增长率(%)',
                        '经营活动产生的现金流量净额同比增长率(%)', '净资产收益率(摊薄)同比增长率(%)',
                        '每股净资产相对年初增长率(%)', '资产总计相对年初增长率(%)',
                        '归属母公司的股东权益相对年初增长率(%)', '营业总收入同比增长率(%)',
                        '营业收入同比增长率(%)', '营业总收入同比增长率(%)(单季度)',
                        '营业总收入环比增长率(%)(单季度)', '营业收入同比增长率(%)(单季度)',
                        '营业收入环比增长率(%)(单季度)', '营业利润同比增长率(%)(单季度)',
                        '营业利润环比增长率(%)(单季度)', '净利润同比增长率(%)(单季度)',
                        '净利润环比增长率(%)(单季度)', '归属母公司股东的净利润同比增长率(%)(单季度)',
                        '归属母公司股东的净利润环比增长率(%)(单季度)', '净资产同比增长率', '研发费用', '更新标识'],
         'prime_keys': [0, 1]
         },

    'forecast':  # 业绩预告
        {'columns':    ['ts_code', 'end_date', 'ann_date', 'type', 'p_change_min', 'p_change_max',
                        'net_profit_min', 'net_profit_max', 'last_parent_net', 'first_ann_date',
                        'summary', 'change_reason', 'currency'],
         'dtypes':     ['varchar(9)', 'date', 'date', 'varchar(9)', 'float', 'float', 'double',
                        'double', 'double', 'date', 'text', 'text', 'varchar(4)'],
         'remarks':    ['证券代码', '报告期', '公告日期', '业绩预告类型', '预告净利润变动幅度下限(%)',
                        '预告净利润变动幅度上限(%)', '预告净利润下限(万元)', '预告净利润上限(万元)',
                        '上年同期归属母公司净利润', '首次公告日', '业绩预告摘要', '业绩变动原因', '币种(CNY)'],
         # 业绩预告类型包括：预增/预减/扭亏/首亏/续亏/续盈/略增/略减
         'kinds':      {'p_change_min': ('pct', 1), 'p_change_max': ('pct', 1), 'net_profit_min': ('money', 1e4), 'net_profit_max': ('money', 1e4),
                        'last_parent_net': ('money', 1e4)},
         'prime_keys': [0, 1, 2]
         },

    'fina_mainbz':  # A 股主营构成(tushare fina_mainbz)：接口每行原样存，期别、财年、累计同 income
        {'columns':    ['ts_code', 'end_date', 'period', 'cumulative', 'currency', 'source', 'bz_code', 'bz_item',
                        'fiscal_year', 'update_flag', 'bz_sales', 'bz_profit', 'bz_cost'],
         'dtypes':     ['varchar(9)', 'date', 'varchar(2)', 'tinyint', 'varchar(4)', 'varchar(10)', 'varchar(1)', 'varchar(200)',
                        'varchar(4)', 'varchar(1)', 'double', 'double', 'double'],
         'remarks':    ['股票代码', '报告期', '期别(同 income：03 Q1 / 06 H1 / 09 Q3 / 12 Y)', '累计(全为 1，年初累计)',
                        '币种(接口的 curr_type)', '来源(tushare)', '拆分方式(P 按产品 / D 按地区 / I 按行业 / S 按销售模式)',
                        '项目名称(接口原文，含合计、抵销等行)', '财年(同 income，自然年)', '更新标识(0 未修改 / 1 更正过)',
                        '收入', '利润', '成本'],
         'kinds':      {'period': ('label', 1), 'source': ('internal', 1), 'fiscal_year': ('internal', 1), 'update_flag': ('internal', 1),
                        'bz_sales': ('money', 1), 'bz_profit': ('money', 1), 'bz_cost': ('money', 1)},
         'prime_keys': [0, 1, 2, 3, 4, 5, 6, 7]
         },

    'report_rc':  # 券商卖方盈利预测
        {'columns':    ['ts_code', 'report_date', 'org_name', 'quarter', 'name', 'report_title',
                        'report_type', 'classify', 'author_name',
                        'op_rt', 'op_pr', 'tp', 'np', 'eps', 'pe', 'rd', 'roe', 'ev_ebitda',
                        'score_np', 'score_op_rt',
                        'rating', 'max_price', 'min_price', 'fiscal_year', 'period', 'cumulative', 'currency'],
         'dtypes':     ['varchar(9)', 'date', 'varchar(50)', 'varchar(10)', 'varchar(20)', 'text',
                        'varchar(20)', 'varchar(20)', 'varchar(255)',
                        'double', 'double', 'double', 'double', 'float', 'float', 'float', 'float', 'float',
                        'double', 'double',
                        'varchar(20)', 'float', 'float', 'varchar(4)', 'varchar(2)', 'tinyint', 'varchar(4)'],
         'remarks':    ['证券代码', '研报日期', '机构名称', '预测报告期', '股票名称', '报告标题',
                        '报告类型', '报告分类', '作者',
                        '预测营业收入(万元)', '预测营业利润(万元)', '预测利润总额(万元)', '预测净利润(万元)',
                        '预测每股收益(元)', '预测市盈率', '预测股息率', '预测净资产收益率', '预测EV/EBITDA',
                        '净利润预测得分', '营收预测得分',
                        '卖方评级', '预测最高目标价', '预测最低目标价', '财年',
                        '期别(report_rc 的 quarter：Q1 / Q2 / Q3 照原样，Q4 年度预测记 Y)', '累计(1 年初累计；report_rc 全为 1)', '币种(CNY)'],
         'kinds':      {'period': ('label', 1), 'quarter': ('internal', 1), 'fiscal_year': ('internal', 1),
                        'op_rt': ('money', 1e4), 'op_pr': ('money', 1e4), 'tp': ('money', 1e4), 'np': ('money', 1e4),
                        'eps': ('per_share', 1), 'max_price': ('per_share', 1), 'min_price': ('per_share', 1)},
         'prime_keys': [0, 1, 2, 3]
         },

    'estimates':  # 券商一致预期(稀疏时点 change-log，结构对齐 us_estimates + dividend)
        {'columns':    ['ts_code', 'trade_date', 'fiscal_year', 'target_period', 'cumulative', 'target_date', 'currency',
                        'eps', 'eps_high', 'eps_low',
                        'revenue', 'revenue_high', 'revenue_low',
                        'net_profit', 'net_profit_high', 'net_profit_low',
                        'ebitda', 'ebitda_high', 'ebitda_low',
                        'ebit', 'ebit_high', 'ebit_low',
                        'sga_expense', 'sga_expense_high', 'sga_expense_low',
                        'target_price', 'dividend',
                        'num_analysts_eps', 'num_analysts_revenue'],
         'dtypes':     ['varchar(9)', 'date', 'varchar(4)', 'varchar(2)', 'tinyint', 'date', 'varchar(3)',
                        'double', 'double', 'double',
                        'double', 'double', 'double',
                        'double', 'double', 'double',
                        'double', 'double', 'double',
                        'double', 'double', 'double',
                        'double', 'double', 'double',
                        'double', 'double',
                        'int', 'int'],
         'remarks':    ['证券代码', '观测日(研报日)', '财年', '期别(同 report_rc.period：Q1 / Q2 / Q3 / Y)', '累计(全为 1，同 report_rc)', '预测目标期截止日', '币种(CNY)',
                        'EPS均值', 'EPS高', 'EPS低',
                        '营业收入均值(元)', '营业收入高', '营业收入低',
                        '净利润均值(元)', '净利润高', '净利润低',
                        'EBITDA均值', 'EBITDA高', 'EBITDA低',
                        'EBIT均值', 'EBIT高', 'EBIT低',
                        'SG&A均值', 'SG&A高', 'SG&A低',
                        '目标价(元)', '股息率(%)',
                        'EPS预测机构数', '营收预测机构数'],
         'kinds':      {'target_period': ('label', 1), 'fiscal_year': ('internal', 1),
                        'eps': ('per_share', 1), 'eps_high': ('per_share', 1), 'eps_low': ('per_share', 1), 'revenue': ('money', 1),
                        'revenue_high': ('money', 1), 'revenue_low': ('money', 1), 'net_profit': ('money', 1),
                        'net_profit_high': ('money', 1), 'net_profit_low': ('money', 1), 'ebitda': ('money', 1),
                        'ebitda_high': ('money', 1), 'ebitda_low': ('money', 1), 'ebit': ('money', 1), 'ebit_high': ('money', 1),
                        'ebit_low': ('money', 1), 'sga_expense': ('money', 1), 'sga_expense_high': ('money', 1),
                        'sga_expense_low': ('money', 1), 'target_price': ('per_share', 1), 'dividend': ('pct', 1)},
         'prime_keys': [0, 1, 2, 3, 4]
         },

    'disclosure_date':  # 财报披露计划：每期一行，改期时 ann_date/pre_date 更新、modify_date 记录；主键只到报告期，写库覆盖成最新一版
        {'columns':    ['ts_code', 'end_date', 'ann_date', 'pre_date', 'actual_date', 'modify_date'],
         'dtypes':     ['varchar(9)', 'date', 'date', 'date', 'date', 'varchar(255)'],
         'remarks':    ['证券代码', '报告期', '最新披露公告日', '预计披露日期', '实际披露日期', '披露日期修正记录'],
         'prime_keys': [0, 1]
         },

    'express':  # 业绩快报
        {'columns':    ['ts_code', 'end_date', 'ann_date', 'revenue', 'operate_profit', 'total_profit',
                        'n_income', 'total_assets', 'total_hldr_eqy_exc_min_int', 'diluted_eps',
                        'diluted_roe', 'yoy_net_profit', 'bps', 'yoy_sales', 'yoy_op', 'yoy_tp',
                        'yoy_dedu_np', 'yoy_eps', 'yoy_roe', 'growth_assets', 'yoy_equity',
                        'growth_bps', 'or_last_year', 'op_last_year', 'tp_last_year', 'np_last_year',
                        'eps_last_year', 'open_net_assets', 'open_bps', 'perf_summary', 'is_audit',
                        'remark', 'currency'],
         'dtypes':     ['varchar(9)', 'date', 'date', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'double', 'double', 'double',
                        'double', 'double', 'double', 'double', 'double', 'text', 'varchar(9)', 'text', 'varchar(4)'],
         'remarks':    ['证券代码', '报告期', '公告日期', '营业收入(元)', '营业利润(元)', '利润总额(元)',
                        '净利润(元)', '总资产(元)', '股东权益合计(不含少数股东权益)(元)', '每股收益(摊薄)(元)',
                        '净资产收益率(摊薄)(%)', '去年同期修正后净利润', '每股净资产', '同比增长率:营业收入',
                        '同比增长率:营业利润', '同比增长率:利润总额', '同比增长率:归属母公司股东的净利润',
                        '同比增长率:基本每股收益', '同比增减:加权平均净资产收益率', '比年初增长率:总资产',
                        '比年初增长率:归属母公司的股东权益', '比年初增长率:归属于母公司股东的每股净资产',
                        '去年同期营业收入', '去年同期营业利润', '去年同期利润总额', '去年同期净利润',
                        '去年同期每股收益', '期初净资产', '期初每股净资产', '业绩简要说明', '是否审计： 1是 0否',
                        '备注', '币种(CNY)'],
         'kinds':      {'revenue': ('money', 1), 'operate_profit': ('money', 1), 'total_profit': ('money', 1), 'n_income': ('money', 1),
                        'total_assets': ('money', 1), 'total_hldr_eqy_exc_min_int': ('money', 1), 'yoy_net_profit': ('money', 1),
                        'or_last_year': ('money', 1), 'op_last_year': ('money', 1), 'tp_last_year': ('money', 1), 'np_last_year': ('money', 1),
                        'open_net_assets': ('money', 1), 'diluted_eps': ('per_share', 1), 'eps_last_year': ('per_share', 1),
                        'bps': ('per_share', 1), 'open_bps': ('per_share', 1), 'diluted_roe': ('pct', 1)},
         'prime_keys': [0, 1]
         },

    # 'dividend':  # New, 分红送股!
    #     {'columns':     ["ts_code", "end_date", "div_proc", "ann_date", "stk_div", "stk_bo_rate", "stk_co_rate",
    #                      "cash_div", "cash_div_tax", "record_date", "ex_date", "pay_date", "div_listdate",
    #                      "imp_ann_date", "base_date", "base_share"],
    #      'dtypes':      ["varchar(14)", "date", "varchar(14)", "date", "float", "float", "float",
    #                      "float", "float", "date", "date", "date", "date",
    #                      "date", "date", "float"],
    #      'remarks':     ["证券代码", "分红年度", "实施进度", "预案公告日", "每股送转", "每股送股比例", "每股转增比例",
    #                      "每股分红（税后）", "每股分红（税前）", "股权登记日", "除权除息日", "派息日", "红股上市日",
    #                      "实施公告日", "基准日", "基准股本（万）"],
    #      'prime_keys':  [0, 1, 2]
    #      },

    'top_list':  # New, 龙虎榜交易明细!
        {'columns':     ["ts_code", "trade_date", "name", "close", "pct_change", "turnover_rate", "amount", "l_sell",
                         "l_buy", "l_amount", "net_amount", "net_rate", "amount_rate",
                         "float_values", "reason"],
         'dtypes':      ["varchar(14)", "date", "varchar(10)", "float", "float", "float", "float", "float",
                         "float", "float", "float", "float", "float",
                         "float", "text"],
         'remarks':     ["证券代码", "交易日期", "名称", "收盘价", "涨跌幅", "换手率", "总成交额", "龙虎榜卖出额",
                         "龙虎榜买入额", "龙虎榜成交额", "龙虎榜净买入额", "龙虎榜净买额占比", "龙虎榜成交额占比",
                         "当日流通市值", "上榜理由"],
         'prime_keys':  [0, 1]
         },

    'top_inst':  # New, 龙虎榜机构交易明细!
        {'columns':     ["ts_code", "trade_date", "exalter", "side", "buy",
                         "buy_rate", "sell", "sell_rate", "net_buy", "reason"],
         'dtypes':      ["varchar(14)", "date", "text", "varchar(2)", "float",
                         "float", "float", "float", "float", "text"],
         'remarks':     ["证券代码", "交易日期", "营业部名称", "买卖类型0：买入金额最大的前5名， 1：卖出金额最大的前5名",
                         "买入额（元）", "买入占总成交比例", "卖出额（元）", "卖出占总成交比例", "净成交额（元）", "上榜理由"],
         'prime_keys':  [0, 1]
         },

    'sw_industry_detail':  # New, 申万行业分类明细(成分股)!
        {'columns':     ["l1_code", "l2_code", "l3_code", "ts_code",
                         "l1_name", "l2_name", "l3_name", "name",
                         "in_date", "out_date", "is_new"],
         'dtypes':      ["varchar(14)", "varchar(14)", "varchar(14)", "varchar(14)",
                         "varchar(24)", "varchar(24)", "varchar(24)", "varchar(24)",
                         "date", "date", "varchar(2)"],
         'remarks':     ["一级行业代码", "二级行业代码", "三级行业代码", "成分股票代码",
                         "一级行业名称", "二级行业名称", "三级行业名称", "成分股票名称",
                         "纳入日期", "剔除日期(最后一天，空为现在的)", "是否最新Y是N否"],
         'prime_keys':  [3, 8]
         },

    'block_trade':  # New, 大宗交易!
        {'columns':     ["ts_code", "trade_date", "price", "vol", "amount", "buyer", "seller"],
         'dtypes':      ["varchar(14)", "date", "float", "float", "float", "text", "text"],
         'remarks':     ["证券代码", "交易日历", "成交价", "成交量（万股）", "成交金额", "买方营业部", "卖方营业部"],
         'prime_keys':  [0, 1]
         },

    'stock_holder_trade':  # New, 股东交易（股东增减持）!
        {'columns':     ["ts_code", "ann_date", "holder_name", "holder_type", "in_de", "change_vol",
                         "change_ratio", "after_share", "after_ratio", "avg_price", "total_share", "begin_date",
                         "close_date"],
         'dtypes':      ["varchar(14)", "date", "text", "varchar(2)", "varchar(4)", "float",
                         "float", "float", "float", "float", "float", "date",
                         "date"],
         'remarks':     ["证券代码", "公告日期", "股东名称", "股东类型G高管P个人C公司", "类型IN增持DE减持", "变动数量",
                         "占流通比例（%）", "变动后持股", "变动后占流通比例（%）", "平均价格", "持股总数", "增减持开始日期",
                         "增减持结束日期"],
         'prime_keys':  [0, 1]
         },

    'margin':  # New, 融资融券交易概况!
        {'columns':     ["trade_date", "exchange_id", "rzye", "rzmre", "rzche",
                         "rqye", "rqmcl", "rzrqye", "rqyl"],
         'dtypes':      ["date", "varchar(6)", "float", "float", "float",
                         "float", "float", "float", "float"],
         'remarks':     ["交易日期", "交易所代码（SSE上交所SZSE深交所BSE北交所）", "融资余额(元)", "融资买入额(元)", "融资偿还额(元)",
                         "融券余额(元)", "融券卖出量(股,份,手)", "融资融券余额(元)", "融券余量(股,份,手)"],
         'prime_keys':  [0, 1]
         },

    'margin_detail':  # New, 融资融券交易明！
        {'columns':     ["ts_code", "trade_date", "rzye", "rqye", "rzmre", "rqyl",
                         "rzche", "rqchl", "rqmcl", "rzrqye"],
         'dtypes':      ["varchar(14)", "date", "float", "float", "float", "float",
                         "float", "float", "float", "float"],
         'remarks':     ["证券代码", "交易日期", "融资余额(元)", "融券余额(元)", "融资买入额(元)", "融券余量（股）",
                         "融资偿还额(元)", "融券偿还量(股)", "融券卖出量(股,份,手)", "融资融券余额(元)"],
         'prime_keys':  [0, 1]
         },

    'shibor':  # 上海银行间同业拆放利率
        {'columns':    ['date', 'on', '1w', '2w', '1m', '3m', '6m', '9m', '1y'],
         'dtypes':     ['date', 'float', 'float', 'float', 'float', 'float', 'float', 'float', 'float'],
         'remarks':    ['日期', '隔夜', '1周', '2周', '1个月', '3个月', '6个月', '9个月', '1年'],
         'prime_keys': [0]
         },

    'libor':  # 伦敦银行间同业拆借利率
        {'columns':    ['date', 'curr_type', 'on', '1w', '1m', '2m', '3m', '6m', '12m'],
         'dtypes':     ['date', 'varchar(9)', 'float', 'float', 'float', 'float', 'float', 'float',
                        'float'],
         'remarks':    ['日期', '货币', '隔夜', '1周', '1个月', '2个月', '3个月', '6个月', '12个月'],
         'prime_keys': [0, 1]
         },

    'hibor':  # 香港银行间同业拆借利率
        {'columns':    ['date', 'on', '1w', '2w', '1m', '2m', '3m', '6m', '12m'],
         'dtypes':     ['date', 'float', 'float', 'float', 'float', 'float', 'float', 'float', 'float'],
         'remarks':    ['日期', '隔夜', '1周', '2周', '1个月', '2个月', '3个月', '6个月', '12个月'],
         'prime_keys': [0]
         },

    'wz_index':  # New, 温州民间借贷指数!
        {'columns':     ["date", "comp_rate", "center_rate", "micro_rate", "cm_rate", "sdb_rate", "om_rate", "aa_rate",
                         "m1_rate", "m3_rate", "m6_rate", "m12_rate", "long_rate"],
         'dtypes':      ["date", "float", "float", "float", "float", "float", "float", "float",
                         "float", "float", "float", "float", "float"],
         'remarks':     ["日期", "温州民间融资综合利率指数 (%，下同)", "民间借贷服务中心利率", "小额贷款公司放款利率", "民间资本管理公司融资价格",
                         "社会直接借贷利率", "其他市场主体利率", "农村互助会互助金费率", "温州地区民间借贷分期限利率（一月期）", "温州地区民间借贷分期限利率（三月期）",
                         "温州地区民间借贷分期限利率（六月期）", "温州地区民间借贷分期限利率（一年期）", "温州地区民间借贷分期限利率（长期）"],
         'prime_keys':  [0]
         },

    'gz_index':  # New, 广州民间借贷指数!
        {'columns':     ["date", "d10_rate", "m1_rate", "m3_rate", "m6_rate", "m12_rate", "long_rate"],
         'dtypes':      ["date", "float", "float", "float", "float", "float", "float"],
         'remarks':     ["日期", "小额贷市场平均利率（十天） （单位：%，下同）", "小额贷市场平均利率（一月期）", "小额贷市场平均利率（三月期）",
                         "小额贷市场平均利率（六月期）", "小额贷市场平均利率（一年期）", "小额贷市场平均利率（长期）"],
         'prime_keys':  [0]
         },

    'cn_gdp':  # New, 国内生产总值季度数据!
        {'columns':     ["quarter", "gdp", "gdp_yoy", "pi", "pi_yoy", "si", "si_yoy", "ti", "ti_yoy"],
         'dtypes':      ["varchar(8)", "float", "float", "float", "float", "float", "float", "float", "float"],
         'remarks':     ["季度", "GDP累计值（亿元）", "当季同比增速（%）", "第一产业累计值（亿元）", "第一产业同比增速（%）",
                         "第二产业累计值（亿元）", "第二产业同比增速（%）", "第三产业累计值（亿元）", "第三产业同比增速（%）"],
         'prime_keys':  [0]
         },

    'cn_cpi':  # New, 居民消费价格指数月度数据!
        {'columns':     ["month", "nt_val", "nt_yoy", "nt_mom", "nt_accu", "town_val", "town_yoy",
                         "town_mom", "town_accu", "cnt_val", "cnt_yoy", "cnt_mom", "cnt_accu"],
         'dtypes':      ["varchar(8)", "float", "float", "float", "float", "float", "float",
                         "float", "float", "float", "float", "float", "float"],
         'remarks':     ["月份YYYYMM", "全国当月值", "全国同比（%）", "全国环比（%）", "全国累计值", "城市当月值", "城市同比（%）",
                         "城市环比（%）", "城市累计值", "农村当月值", "农村同比（%）", "农村环比（%）", "农村累计值"],
         'prime_keys':  [0]
         },

    'cn_ppi':  # New, 工业品出厂价格指数月度数据!
        {'columns':     ["month", "ppi_yoy", "ppi_mp_yoy", "ppi_mp_qm_yoy", "ppi_mp_rm_yoy", "ppi_mp_p_yoy",
                         "ppi_cg_yoy", "ppi_cg_f_yoy", "ppi_cg_c_yoy", "ppi_cg_adu_yoy", "ppi_cg_dcg_yoy", "ppi_mom",
                         "ppi_mp_mom", "ppi_mp_qm_mom", "ppi_mp_rm_mom", "ppi_mp_p_mom", "ppi_cg_mom", "ppi_cg_f_mom",
                         "ppi_cg_c_mom", "ppi_cg_adu_mom", "ppi_cg_dcg_mom", "ppi_accu", "ppi_mp_accu",
                         "ppi_mp_qm_accu", "ppi_mp_rm_accu", "ppi_mp_p_accu", "ppi_cg_accu", "ppi_cg_f_accu",
                         "ppi_cg_c_accu", "ppi_cg_adu_accu", "ppi_cg_dcg_accu"],
         'dtypes':      ["varchar(8)", "float", "float", "float", "float", "float",
                         "float", "float", "float", "float", "float", "float",
                         "float", "float", "float", "float", "float", "float",
                         "float", "float", "float", "float", "float",
                         "float", "float", "float", "float", "float",
                         "float", "float", "float"],
         'remarks':     ["月份YYYYMM", "PPI：全部工业品：当月同比", "PPI：生产资料：当月同比", "PPI：生产资料：采掘业：当月同比",
                         "PPI：生产资料：原料业：当月同比", "PPI：生产资料：加工业：当月同比", "PPI：生活资料：当月同比",
                         "PPI：生活资料：食品类：当月同比", "PPI：生活资料：衣着类：当月同比", "PPI：生活资料：一般日用品类：当月同比",
                         "PPI：生活资料：耐用消费品类：当月同比", "PPI：全部工业品：环比", "PPI：生产资料：环比",
                         "PPI：生产资料：采掘业：环比", "PPI：生产资料：原料业：环比", "PPI：生产资料：加工业：环比",
                         "PPI：生活资料：环比", "PPI：生活资料：食品类：环比", "PPI：生活资料：衣着类：环比",
                         "PPI：生活资料：一般日用品类：环比", "PPI：生活资料：耐用消费品类：环比", "PPI：全部工业品：累计同比",
                         "PPI：生产资料：累计同比", "PPI：生产资料：采掘业：累计同比", "PPI：生产资料：原料业：累计同比",
                         "PPI：生产资料：加工业：累计同比", "PPI：生活资料：累计同比", "PPI：生活资料：食品类：累计同比",
                         "PPI：生活资料：衣着类：累计同比", "PPI：生活资料：一般日用品类：累计同比", "PPI：生活资料：耐用消费品类：累计同比"],
         'prime_keys':  [0]
         },

    'cn_money':  # New, 中国货币供应量!
        {'columns':     ["month", "m0", "m0_yoy", "m0_mom", "m1", "m1_yoy", "m1_mom", "m2", "m2_yoy", "m2_mom"],
         'dtypes':      ["varchar(8)", "float", "float", "float", "float", "float", "float", "float", "float", "float"],
         'remarks':     ["月份YYYYMM", "M0（亿元）", "M0同比（%）", "M0环比（%）", "M1（亿元）", "M1同比（%）", "M1环比（%）",
                         "M2（亿元）", "M2同比（%）", "M2环比（%）"],
         'prime_keys':  [0]
         },

    'cn_sf':  # New, 中国社会融资规模月度数据!
        {'columns':     ["month", "inc_month", "inc_cumval", "stk_endval"],
         'dtypes':      ["varchar(8)", "float", "float", "float"],
         'remarks':     ["月度", "社融增量当月值（亿元）", "社融增量累计值（亿元）", "社融存量期末值（万亿元）"],
         'prime_keys':  [0]
         },

    'cn_pmi':  # New, 采购经理人指数月度数据!
        {'columns':     ["month", "pmi010000", "pmi010100", "pmi010200", "pmi010300", "pmi010400", "pmi010401",
                         "pmi010402", "pmi010403", "pmi010500", "pmi010501", "pmi010502", "pmi010503", "pmi010600",
                         "pmi010601", "pmi010602", "pmi010603", "pmi010700", "pmi010701", "pmi010702", "pmi010703",
                         "pmi010800", "pmi010801", "pmi010802", "pmi010803", "pmi010900", "pmi011000", "pmi011100",
                         "pmi011200", "pmi011300", "pmi011400", "pmi011500", "pmi011600", "pmi011700", "pmi011800",
                         "pmi011900", "pmi012000", "pmi020100", "pmi020101", "pmi020102", "pmi020200", "pmi020201",
                         "pmi020202", "pmi020300", "pmi020301", "pmi020302", "pmi020400", "pmi020401", "pmi020402",
                         "pmi020500", "pmi020501", "pmi020502", "pmi020600", "pmi020601", "pmi020602", "pmi020700",
                         "pmi020800", "pmi020900", "pmi021000", "pmi030000"],
         'dtypes':      ["varchar(8)", "float", "float", "float", "float", "float", "float", "float", "float", "float",
                         "float", "float", "float", "float", "float", "float", "float", "float", "float", "float",
                         "float", "float", "float", "float", "float", "float", "float", "float", "float", "float",
                         "float", "float", "float", "float", "float", "float", "float", "float", "float", "float",
                         "float", "float", "float", "float", "float", "float", "float", "float", "float", "float",
                         "float", "float", "float", "float", "float", "float", "float", "float", "float", "float"],
         'remarks':     ["月份YYYYMM", "制造业PMI", "制造业PMI:企业规模/大型企业", "制造业PMI:企业规模/中型企业",
                         "制造业PMI:企业规模/小型企业", "制造业PMI:构成指数/生产指数", "制造业PMI:构成指数/生产指数:企业规模/大型企业",
                         "制造业PMI:构成指数/生产指数:企业规模/中型企业", "制造业PMI:构成指数/生产指数:企业规模/小型企业",
                         "制造业PMI:构成指数/新订单指数", "制造业PMI:构成指数/新订单指数:企业规模/大型企业",
                         "制造业PMI:构成指数/新订单指数:企业规模/中型企业", "制造业PMI:构成指数/新订单指数:企业规模/小型企业",
                         "制造业PMI:构成指数/供应商配送时间指数", "制造业PMI:构成指数/供应商配送时间指数:企业规模/大型企业",
                         "制造业PMI:构成指数/供应商配送时间指数:企业规模/中型企业", "制造业PMI:构成指数/供应商配送时间指数:企业规模/小型企业",
                         "制造业PMI:构成指数/原材料库存指数", "制造业PMI:构成指数/原材料库存指数:企业规模/大型企业",
                         "制造业PMI:构成指数/原材料库存指数:企业规模/中型企业", "制造业PMI:构成指数/原材料库存指数:企业规模/小型企业",
                         "制造业PMI:构成指数/从业人员指数", "制造业PMI:构成指数/从业人员指数:企业规模/大型企业",
                         "制造业PMI:构成指数/从业人员指数:企业规模/中型企业", "制造业PMI:构成指数/从业人员指数:企业规模/小型企业",
                         "制造业PMI:其他/新出口订单", "制造业PMI:其他/进口", "制造业PMI:其他/采购量", "制造业PMI:其他/主要原材料购进价格",
                         "制造业PMI:其他/出厂价格", "制造业PMI:其他/产成品库存", "制造业PMI:其他/在手订单", "制造业PMI:其他/生产经营活动预期",
                         "制造业PMI:分行业/装备制造业", "制造业PMI:分行业/高技术制造业", "制造业PMI:分行业/基础原材料制造业",
                         "制造业PMI:分行业/消费品制造业", "非制造业PMI:商务活动", "非制造业PMI:商务活动:分行业/建筑业", "非制造业PMI:商务活动:分行业/服务业业",
                         "非制造业PMI:新订单指数", "非制造业PMI:新订单指数:分行业/建筑业", "非制造业PMI:新订单指数:分行业/服务业", "非制造业PMI:投入品价格指数",
                         "非制造业PMI:投入品价格指数:分行业/建筑业", "非制造业PMI:投入品价格指数:分行业/服务业", "非制造业PMI:销售价格指数",
                         "非制造业PMI:销售价格指数:分行业/建筑业", "非制造业PMI:销售价格指数:分行业/服务业", "非制造业PMI:从业人员指数",
                         "非制造业PMI:从业人员指数:分行业/建筑业", "非制造业PMI:从业人员指数:分行业/服务业", "非制造业PMI:业务活动预期指数",
                         "非制造业PMI:业务活动预期指数:分行业/建筑业", "非制造业PMI:业务活动预期指数:分行业/服务业", "非制造业PMI:新出口订单",
                         "非制造业PMI:在手订单", "非制造业PMI:存货", "非制造业PMI:供应商配送时间", "中国综合PMI:产出指数"],
         'prime_keys':  [0]
         },

}


def get_table_map() -> pd.DataFrame:  # deprecated
    """ 获取所有内置数据表的清单，to be deprecated

    Returns
    -------
    pd.DataFrame
    数据表清单
    """
    warnings.warn(
        'get_table_map() is deprecated and will be removed in qteasy 2.0. Use get_table_master() instead.',
        FutureWarning,
        stacklevel=2,
    )
    return get_table_master()


@lru_cache(maxsize=1)
def get_table_master() -> pd.DataFrame:
    """ 获取所有内置数据表的清单

    Returns
    -------
    table_masters: pd.DataFrame
    数据表清单, 包含以下字段:
    """
    table_master = pd.DataFrame(TABLE_MASTERS).T
    table_master.columns = TABLE_MASTER_COLUMNS
    return table_master


def ensure_sys_table(table: str) -> None:
    """ 检察table是不是sys表

    Parameters
    ----------
    table: str
        表名称

    Returns
    -------
    None

    Raises
    ------
    KeyError: 当输入的表名称不正确时，或筛选条件字段名不存在时
    TypeError: 当输入的表名称类型不正确，或表使用方式不是sys类型时
    """

    # 检察输入的table名称，以及是否属于sys表
    if not isinstance(table, str):
        err = TypeError(f'table name should be a string, got {type(table)} instead.')
        raise err
    try:
        table_usage = TABLE_MASTERS[table][2]
        if not table_usage == 'sys':
            err = TypeError(f'Table {table}<{table_usage}> is not subjected to sys use')
            raise err
    except KeyError as e:
        raise KeyError(f'"{e}" is not a valid table name')
    except Exception as e:
        err = RuntimeError(f'{e}: An error occurred when checking table usage')
        raise err


def get_tables_by_name_or_usage(tables: str or [str],
                                include_sys_tables=False) -> set:
    """ 根据输入的参数，生成需要下载的数据表清单

    Parameters
    ----------
    tables: str or list of str
        数据表名称或用途
    include_sys_tables: bool
        是否包含系统表

    Returns
    -------
    set:
        需要下载的数据表清单
    """

    if isinstance(tables, str):
        tables = str_to_list(tables)

    table_master = get_table_master()

    if include_sys_tables:
        all_tables = table_master.index.to_list()
    else:
        all_tables = table_master.loc[table_master.table_usage != 'sys'].index.to_list()

    table_usages = table_master.table_usage.unique()
    tables_to_refill = set()

    if isinstance(tables, str):
        tables = str_to_list(tables)
    tables = [item.lower() for item in tables]

    if 'all' in tables:
        # add all tables from TABLE_MASTERS
        tables_to_refill.update(all_tables)

    for item in tables:
        if item in all_tables:
            tables_to_refill.add(item)
        elif item in table_usages:
            tables_to_refill.update(
                    table_master.loc[table_master.table_usage == item.lower()].index.to_list()
            )

    return tables_to_refill


# 以下是通用dataframe操作函数
def set_primary_key_index(df, primary_key, pk_dtypes):
    """ df是一个DataFrame，primary key是df的某一列或多列的列名，将primary key所指的
    列设置为df的行标签，设置正确的时间日期格式，并删除primary key列后返回新的df

    Parameters
    ----------
    df: pd.DataFrame
        需要操作的DataFrame
    primary_key: list of str
        需要设置为行标签的列名，所有列名必须出现在df的列名中
    pk_dtypes: list of str
        需要设置为行标签的列的数据类型，日期数据需要小心处理

    Returns
    -------
    None
    """
    if not isinstance(df, pd.DataFrame):
        err = TypeError(f'df should be a pandas DataFrame, got {type(df)} instead')
        raise err
    if df.empty:
        return df
    if not isinstance(primary_key, list):
        err = TypeError(f'primary key should be a list, got {type(primary_key)} instead')
        raise err
    all_columns = df.columns
    if not all(item in all_columns for item in primary_key):
        err = KeyError(f'primary key contains invalid value: '
                       f'{[item for item in primary_key if item not in all_columns]}')
        raise err

    # 设置正确的时间日期格式(找到pk_dtype中是否有"date"或"TimeStamp"类型，将相应的列设置为TimeStamp
    set_datetime_format_frame(df, primary_key, pk_dtypes)

    # 设置正确的Index或MultiIndex
    pk_count = len(primary_key)
    if pk_count == 1:
        # 当primary key只包含一列时，创建single index
        df.index = df[primary_key[0]]
    elif pk_count > 1:
        # 当primary key包含多列时，创建MultiIndex
        m_index = pd.MultiIndex.from_frame(df[primary_key])
        df.index = m_index
    else:
        # for other unexpected cases
        err = ValueError(f'wrong input!')
        raise err
    df.drop(columns=primary_key, inplace=True)

    return None


# noinspection PyUnresolvedReferences
def set_primary_key_frame(df: pd.DataFrame, primary_key: [str], pk_dtypes: [str]) -> pd.DataFrame:
    """ 与set_primary_key_index的功能相反，将index中的值放入DataFrame中，
        并重设df的index为0，1，2，3，4...

    Parameters
    ----------
    df: pd.DataFrame
        需要操作的df
    primary_key: list
        primary key的名称
    pk_dtypes: list
        primary key的数据类型

    Returns
    -------
    df: pd.DataFrame

    Examples
    --------
    >>> df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
    >>> df = set_primary_key_frame(df, ['a'], ['int'])
    >>> df
         a  b
    0    1  4
    1    2  5
    2    3  6
    >>> set_primary_key_index(df, ['a'], ['int'])
    >>> df
         b
    a
    1    4
    2    5
    3    6
    """

    if not isinstance(df, pd.DataFrame):
        err = TypeError(f'df should be a pandas DataFrame, got {type(df)} instead')
        raise err
    if df.empty:
        return df
    if not isinstance(primary_key, list):
        err = TypeError(f'primary key should be a list, got {type(primary_key)} instead')
        raise err
    if not isinstance(pk_dtypes, list):
        err = TypeError(f'primary key should be a list, got {type(primary_key)} instead')
        raise err

    all_columns = df.columns.to_list()
    all_columns.extend(df.index.names)
    # 检查primary_key是否能在dataframe的所有column或者index中找到
    if not all(item in all_columns for item in primary_key):
        msg = f'primary key contains invalid value: {[item for item in primary_key if item not in all_columns]}'
        raise KeyError(msg)

    idx_columns = list(df.index.names)
    pk_columns = primary_key

    if idx_columns != [None]:
        # index中有值，需要将index中的值放入DataFrame中
        index_frame = df.index.to_frame()
        for col in idx_columns:
            df[col] = index_frame[col]

    df.index = range(len(df))
    # 此时primary key有可能被放到了columns的最后面，需要将primary key移动到columns的最前面：
    columns = df.columns.to_list()
    new_col = [col for col in columns if col not in pk_columns]
    new_col = pk_columns + new_col
    df = df.reindex(columns=new_col, copy=False)

    # 设置正确的时间日期格式(找到pk_dtype中是否有"date"或"TimeStamp"类型，将相应的列设置为TimeStamp
    set_datetime_format_frame(df, primary_key, pk_dtypes)

    return df


def set_datetime_format_frame(df, primary_key: [str], pk_dtypes: [str]) -> None:
    """ 根据primary_key的rule为df的主键设置正确的时间日期类型

    Parameters
    ----------
    df: pd.DataFrame
        需要操作的df
    primary_key: list of str
        主键列
    pk_dtypes: list of str
        主键数据类型，主要关注"date" 和"TimeStamp"

    Returns
    -------
    None

    Examples
    --------
    >>> df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
    >>> df = set_primary_key_frame(df, ['a'], [int])
    >>> df
         a    b
    0    1    4
    1    2    5
    2    3    6
    >>> set_primary_key_index(df, ['a'], ['int'])
    >>> df
         b
    a
    1    4
    2    5
    3    6
    >>> set_datetime_format_frame(df, ['a'], ['date'])
    >>> df
                                     b
    a
    1970-01-01 00:00:00.000000001    4
    1970-01-01 00:00:00.000000002    5
    1970-01-01 00:00:00.000000003    6

    """
    # 设置正确的时间日期格式(找到pk_dtype中是否有"date", "datetime"或"TimeStamp"类型，将相应的列设置为TimeStamp
    datetime_dtypes = ['date', 'datetime', 'TimeStamp']

    if any(dtype in pk_dtypes for dtype in datetime_dtypes):
        # 需要设置正确的时间日期格式：
        # 有时候pk会包含多列，可能有多个时间日期，因此需要逐个设置
        for pk_item, dtype in zip(primary_key, pk_dtypes):
            if dtype in datetime_dtypes:
                df[pk_item] = pd.to_datetime(df[pk_item])
    return None


def get_primary_key_range(df, primary_key: [str], pk_dtypes: [str]) -> dict:
    """ 给定一个dataframe，给出这个df表的主键的范围，用于下载数据时用作传入参数
        如果主键类型为string，则给出一个list，包含所有的元素
        如果主键类型为date，则给出上下界

    Parameters
    ----------
    df: pd.DataFrame
        需要操作的df
    primary_key: list of str
        以列表形式给出的primary_key列名
    pk_dtypes: list of str
        primary_key的数据类型

    Returns
    -------
    dict，形式为{primary_key1: [values], 'start': start_date, 'end': end_date}

    # TODO: 下面的Example由Copilot生成，需要检查
    Examples
    --------
    >>> df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
    >>> df
            a  b
    0    1    4
    1    2    5
    2    3    6
    >>> df = set_primary_key_index(df, ['a'], ['int'])
    >>> df
            b
    a
    1    4
    2    5
    3    6
    >>> get_primary_key_range(df, ['a'], ['int'])
    {'shares': [1, 2, 3]}
    >>> df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
    >>> df = set_primary_key_frame(df, ['a'], ['date'])
    >>> df
            a  b
    0    1    4
    1    2    5
    2    3    6
    >>> df = set_primary_key_index(df, ['a'], ['date'])
    >>> df
            b
    a
    1970-01-01 00:00:00.000000001    4
    1970-01-01 00:00:00.000000002    5
    1970-01-01 00:00:00.000000003    6
    >>> get_primary_key_range(df, ['a'], ['date'])
    {'start': Timestamp('1970-01-01 00:00:00.000000001'), 'end': Timestamp('1970-01-01 00:00:00.000000003')}

    """
    if df.index.name is not None:
        df = set_primary_key_frame(df, primary_key=primary_key, pk_dtypes=pk_dtypes)
    res = {}
    for pk, dtype in zip(primary_key, pk_dtypes):
        if (dtype == 'str') or (dtype[:7] == 'varchar'):
            res['shares'] = (list(set(df[pk].values)))
        elif dtype.lower() in ['date', 'timestamp', 'datetime', 'int', 'float', 'double']:
            res['start'] = df[pk].min()
            res['end'] = df[pk].max()
        else:
            raise KeyError(f'invalid dtype: {dtype}')
    return res


def table_is_basics(table: str) -> bool:
    """判断内置表是否为 basics 用途表（update 合并时对空下载值保留本地字段）。"""
    if table not in TABLE_MASTERS:
        return False
    usage = TABLE_MASTERS[table][TABLE_MASTER_COLUMNS.index('table_usage')]
    return usage == 'basics'


@lru_cache(maxsize=16)
def get_built_in_table_schema(table, *, with_remark=False, with_primary_keys=True) -> tuple:
    """ 给出数据表的名称，从相关TABLE中找到表的主键名称及其数据类型

    Parameters
    ----------
    table:
        str, 表名称(注意不是表的结构名称)
    with_remark: bool
        为True时返回remarks，否则不返回
    with_primary_keys: bool
        为True时返回primary_keys以及primary_key的数据类型，否则不返回

    Returns
    -------
    Tuple: 包含四个List，包括:
        columns: 整张表的列名称
        dtypes: 整张表所有列的数据类型
        primary_keys: 主键列名称
        pk_dtypes: 主键列的数据类型
    """
    if not isinstance(table, str):
        err = TypeError(f'table name should be a string, got {type(table)} instead')
        raise err
    if table not in TABLE_MASTERS.keys():
        raise KeyError(f'invalid table name')

    table_schema = TABLE_MASTERS[table][TABLE_MASTER_COLUMNS.index('schema')]
    schema = TABLE_SCHEMA[table_schema]
    columns = schema['columns']
    dtypes = schema['dtypes']
    remarks = schema['remarks']
    pk_loc = schema['prime_keys']
    primary_keys = [columns[i] for i in pk_loc]
    pk_dtypes = [dtypes[i] for i in pk_loc]

    if (not with_remark) and with_primary_keys:
        return columns, dtypes, primary_keys, pk_dtypes
    if with_remark and (not with_primary_keys):
        return columns, dtypes, remarks
    if (not with_remark) and (not with_primary_keys):
        return columns, dtypes
    if with_remark and with_primary_keys:
        return columns, dtypes, remarks, primary_keys, pk_dtypes


def get_table_kinds(table: str) -> dict:
    """表定义里的列种类 {列: (种类, 倍数)}：读取函数按它换单位、口径、币种，没写的列原样返回。倍数把库里的单位换成基本单位
    (万股、万元 = 1e4)。种类：internal 只在库里用，读取时不返回；label 标识，原样返回：period 说的是公司财年里的哪一段，和
    cumulative 一起看(Q3 + 0 单独一季，Q2 + 1 = H1，Q3 + 1 前三季，Q4 + 1 = Y)，不是财季，财季只看读取函数给的 quarter；share 股数(最新口径 × F)；per_share 每股金额(÷ F，换币种)；per_share_qty 每股对应别家的股数
    (÷ F，不换币种)；money 金额(换币种)；money_begin、money_end 流量表里的期初、期末余额(换币种，不能加减)；pct 百分比(÷ 100 成小数)。每股配几股新股(allotment.ratio)不写：拆股后分子分母一起变。"""
    if table not in TABLE_MASTERS:
        raise KeyError(f'invalid table name {table}')
    return TABLE_SCHEMA[TABLE_MASTERS[table][TABLE_MASTER_COLUMNS.index('schema')]].get('kinds', {})


def get_table_column_dtype(table: str, column: str) -> Optional[str]:
    """返回内置表某一列的 SQL 数据类型字符串。

    复用 ``get_built_in_table_schema``，供 DataType 消费元数据判断格子是否为数值。

    Parameters
    ----------
    table : str
        数据表名称（``TABLE_MASTERS`` 键，不是 schema 名）。
    column : str
        列名。

    Returns
    -------
    Optional[str]
        列的 dtype（如 ``float``、``varchar(14)``）；表或列不存在时返回 ``None``。
    """
    if not isinstance(table, str) or not isinstance(column, str):
        return None
    if table not in TABLE_MASTERS:
        return None
    try:
        columns, dtypes = get_built_in_table_schema(
            table, with_remark=False, with_primary_keys=False,
        )
    except (TypeError, KeyError):
        return None
    try:
        idx = columns.index(column)
    except ValueError:
        return None
    return dtypes[idx]


class DataConflictWarning(Warning):
    """ Warning Type: Data conflict detected"""
    pass


class MissingDataWarning(Warning):
    """ Warning Type: Local Data Missing"""
    pass
