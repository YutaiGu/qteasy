# coding=utf-8
# ======================================
# File:     data_channels.py
# Author:   Jackie PENG
# Contact:  jackie.pengzhao@gmail.com
# Created:  2024-10-09
# Desc:
#   Definition of interface to
# acquire or download historical data
# that can be stored in the datasource
# from different channels such as
# tushare, yahoo finance, akshare, etc.
# ======================================
import numpy as np
import pandas as pd
import time
import logging

from dataclasses import dataclass
from typing import Generator, Union, Any, Optional, Callable
from functools import lru_cache

from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed,
)

from ._arg_validators import QT_CONFIG
from . import api_guard

from .utilfuncs import (
    str_to_list,
    list_to_str_format,
    get_current_timezone_datetime,
    regulate_date_format,
)

"""
这个模块提供一个统一数据下载api：
data_channels.download_data(
    channel=channel,
    table=table_name,
    shares=shares,
    start_date=start_date,
    end_date=end_date,
    columns=columns,
    kwargs=kwargs,
)
其中table_name为数据表名，shares为股票代码，start_date和end_date为开始和
结束日期，columns为需要的列名，kwargs为其他参数。
这个api会根据channel的不同，找到不同数据源的下载api，然后调用这个api下载数据，
下载的数据将会被去重以后保存到一个DataFrame中，并返回。

数据的column整理不在这个模块中进行，而是在database模块中进行。这里只进行row方
向的去重处理

针对不同的数据源，本模块定义不同的数据表和下载api的对照表以及参数表，根据
这些表，将采用优化的方式下载数据。

优化方式包括：
1，数据量拆分，对于数据量较大的数据，可以将数据拆分成多组小数据，分批下载，拆分的方式依据对照表。
2，并行下载，拆分后的数据可以并行下载，加快下载速度。
3，数据缓存组装，对于大量数据，进行优化组装，提高速度

"""

BUILTIN_DATA_CHANNELS = ('tushare', 'akshare', 'eastmoney', 'sina', 'fmp', 'lixingren', 'sharadar')
DATA_CHANNEL_ALIASES = {
    'emoney': 'eastmoney',
}


class TableNotSupportedInChannelError(ValueError):
    """数据通道不支持指定数据表时抛出的异常。"""


class FeatureNotImplementedError(NotImplementedError):
    """数据通道声明能力不存在时抛出的异常。"""


@dataclass(frozen=True)
class TableFetchSpec:
    """描述数据表在某个通道中的下载参数规范。"""

    api: str
    fill_arg_name: str
    fill_arg_type: str
    arg_rng: str
    allowed_code_suffix: str
    allow_start_end: str
    start_end_chunk_size: str
    dependent_tables: str = ''  # 第 8 列(可省略)：额外的依赖表，逗号分隔

    @classmethod
    def from_raw(cls, raw_spec: Any) -> 'TableFetchSpec':
        """从 API_MAP 的一行构建规范对象：7 列，或加上第 8 列(额外的依赖表)。"""
        if isinstance(raw_spec, cls):
            return raw_spec
        if not isinstance(raw_spec, (list, tuple)):
            raise TypeError(f'raw_spec should be a list or tuple, got {type(raw_spec)} instead.')
        if len(raw_spec) not in (7, 8):
            raise ValueError(f'raw_spec should contain 7 or 8 items, got {len(raw_spec)} instead.')
        return cls(
            api=raw_spec[0],
            fill_arg_name=raw_spec[1],
            fill_arg_type=raw_spec[2],
            arg_rng=raw_spec[3],
            allowed_code_suffix=raw_spec[4],
            allow_start_end=raw_spec[5],
            start_end_chunk_size=raw_spec[6],
            dependent_tables=raw_spec[7] if len(raw_spec) == 8 else '',
        )

    def as_tuple(self) -> tuple[str, str, str, str, str, str, str]:
        """按旧版 API_MAP 顺序导出为元组。"""
        return (
            self.api,
            self.fill_arg_name,
            self.fill_arg_type,
            self.arg_rng,
            self.allowed_code_suffix,
            self.allow_start_end,
            self.start_end_chunk_size,
        )


@dataclass(frozen=True)
class DataChannel:
    """数据通道抽象，封装通道能力与映射。"""

    name: str
    api_map_getter: Callable[[], dict]
    fetch_table_func: Callable[..., pd.DataFrame]
    fetch_realtime_kline_func: Callable[..., pd.DataFrame]
    supports_realtime_klines: bool = True
    supports_realtime_quotes: bool = False


_CHANNEL_REGISTRY: dict[str, DataChannel] = {}


def validate_channel(channel: str) -> str:
    """校验并规范化 channel 名称（含别名）。"""
    if not isinstance(channel, str):
        raise TypeError(f'channel should be a str, got {type(channel)} instead')
    normalized = channel.strip().lower()
    normalized = DATA_CHANNEL_ALIASES.get(normalized, normalized)
    if normalized not in BUILTIN_DATA_CHANNELS:
        supported = ', '.join(BUILTIN_DATA_CHANNELS)
        raise ValueError(f'channel should be one of "{supported}", got {channel} instead.')
    return normalized


def _build_channel_registry() -> dict[str, DataChannel]:
    """构建内置通道注册表。"""
    return {
        'tushare': DataChannel(
            name='tushare',
            api_map_getter=lambda: TUSHARE_API_MAP,
            fetch_table_func=_fetch_table_data_from_tushare,
            fetch_realtime_kline_func=_fetch_realtime_kline_from_tushare,
            supports_realtime_klines=True,
            supports_realtime_quotes=False,
        ),
        'akshare': DataChannel(
            name='akshare',
            api_map_getter=lambda: AKSHARE_API_MAP,
            fetch_table_func=_fetch_table_data_from_akshare,
            fetch_realtime_kline_func=_fetch_realtime_kline_from_akshare,
            supports_realtime_klines=True,
            supports_realtime_quotes=False,
        ),
        'eastmoney': DataChannel(
            name='eastmoney',
            api_map_getter=lambda: EASTMONEY_API_MAP,
            fetch_table_func=_fetch_table_data_from_eastmoney,
            fetch_realtime_kline_func=_fetch_realtime_kline_from_eastmoney,
            supports_realtime_klines=True,
            supports_realtime_quotes=False,
        ),
        'sina': DataChannel(
            name='sina',
            api_map_getter=lambda: SINA_API_MAP,
            fetch_table_func=_fetch_table_data_from_sina,
            fetch_realtime_kline_func=_fetch_realtime_kline_from_sina,
            supports_realtime_klines=True,
            supports_realtime_quotes=False,
        ),
        'fmp': DataChannel(
            name='fmp',
            api_map_getter=lambda: FMP_API_MAP,
            fetch_table_func=_fetch_table_data_from_fmp,
            fetch_realtime_kline_func=None,
            supports_realtime_klines=False,
            supports_realtime_quotes=False,
        ),
        'lixingren': DataChannel(
            name='lixingren',
            api_map_getter=lambda: LIXINGREN_API_MAP,
            fetch_table_func=_fetch_table_data_from_lixingren,
            fetch_realtime_kline_func=None,
            supports_realtime_klines=False,
            supports_realtime_quotes=False,
        ),
        'sharadar': DataChannel(
            name='sharadar',
            api_map_getter=lambda: SHARADAR_API_MAP,
            fetch_table_func=_fetch_table_data_from_sharadar,
            fetch_realtime_kline_func=None,
            supports_realtime_klines=False,
            supports_realtime_quotes=False,
        ),
    }


def _ensure_channel_registry() -> None:
    """按需初始化通道注册表。"""
    if not _CHANNEL_REGISTRY:
        _CHANNEL_REGISTRY.update(_build_channel_registry())


def get_channel(channel: str) -> DataChannel:
    """获取规范化后的数据通道对象。"""
    _ensure_channel_registry()
    normalized = validate_channel(channel)
    try:
        return _CHANNEL_REGISTRY[normalized]
    except KeyError as exc:
        raise ValueError(f'Unknown channel: {channel}') from exc


def list_builtin_channels() -> list[str]:
    """返回内置通道名列表。"""
    return list(BUILTIN_DATA_CHANNELS)


def _get_channel_specs(channel: str) -> dict[str, list[TableFetchSpec]]:
    """获取指定通道的表抓取规范。每张表为按优先级排列的多行，单行表为长度 1 的列表。"""
    channel_obj = get_channel(channel)
    raw_map = channel_obj.api_map_getter()
    return {table: [TableFetchSpec.from_raw(row) for row in (rows if isinstance(rows[0], list) else [rows])]
            for table, rows in raw_map.items()}


def list_channel_tables(channel: str) -> list[str]:
    """列出指定通道支持的数据表。"""
    return list(_get_channel_specs(channel).keys())


def channel_supports_table(channel: str, table: str) -> bool:
    """判断指定通道是否支持某张数据表。"""
    return table in _get_channel_specs(channel)


def get_table_fetch_spec(channel: str, table: str) -> list[TableFetchSpec]:
    """获取指定通道/数据表的抓取规范（按优先级排列的多行）。"""
    specs = _get_channel_specs(channel)
    if table not in specs:
        normalized_channel = validate_channel(channel)
        raise TableNotSupportedInChannelError(
            f'table "{table}" is not supported in channel "{normalized_channel}".'
        )
    return specs[table]


def route_table_specs(channel: str, table: str, symbols=None) -> list[TableFetchSpec]:
    """路由：按请求类型选出适用的行，顺序即优先级。

    传了 symbols 一律逐股，只走 table_index 行；未传先走非 table_index 行，它们都失败时退到 table_index 行
    (逐股下载全部代码，数据范围相同)，表只有 table_index 行时直接用它。
    没有适用的行是 map 设计错误，直接报错。
    """
    specs = get_table_fetch_spec(channel, table)
    if symbols:
        routed = [s for s in specs if s.fill_arg_type == 'table_index']
    else:
        routed = sorted(specs, key=lambda s: s.fill_arg_type == 'table_index')  # 稳定排序：全市场行在前
    if not routed:
        raise ValueError(f'table "{table}" has no table_index row in channel "{channel}", '
                         f'symbols can not be used')
    return routed


# =====================
# data_channel模块主要API的解析函数，根据channel解析正确的API以执行
# =====================
def _fetch_table_data_from_tushare(table, api, **kwargs):
    """使用kwargs参数，从tushare获取一次金融数据

    Parameters
    ----------
    table: str,
        数据表名，必须是API_MAP中定义的数据表
    api: str,
        路由选中那一行的api
    **kwargs:
        用于下载金融数据的函数参数

    Returns
    -------
    pd.DataFrame:
        下载后的数据
    """

    from .tsfuncs import acquire_data
    dnld_data = acquire_data(api, **kwargs)

    return dnld_data


def _fetch_table_data_from_akshare(table, api, **kwargs):
    """ 使用kwargs参数，从akshare获取一次金融数据

    Parameters
    ----------
    table: str,
        数据表名，必须是API_MAP中定义的数据表
    api: str,
        路由选中那一行的api
    **kwargs:
        用于下载金融数据的函数参数

    Returns
    -------
    pd.DataFrame:
        下载后的数据
    """
    from .akfuncs import acquire_data
    dnld_data = acquire_data(api, **kwargs)

    return dnld_data


def _fetch_table_data_from_eastmoney(table, api, **kwargs):
    """ 使用kwargs参数，从东方财富网获取一次金融数据

    Parameters
    ----------
    table: str,
        数据表名，必须是API_MAP中定义的数据表
    api: str,
        路由选中那一行的api
    **kwargs:
        用于下载金融数据的函数参数

    Returns
    -------
    pd.DataFrame:
        下载后的数据
    """
    from .emfuncs import acquire_data
    dnld_data = acquire_data(api, **kwargs)

    return dnld_data


def _fetch_table_data_from_sina(table, api, **kwargs):
    """ 使用kwargs参数，从新浪财经获取一次金融数据

    Parameters
    ----------
    table: str,
        数据表名，必须是API_MAP中定义的数据表
    api: str,
        路由选中那一行的api
    **kwargs:
        用于下载金融数据的函数参数

    Returns
    -------
    pd.DataFrame:
        下载后的数据
    """
    from .sinafuncs import acquire_data
    dnld_data = acquire_data(api, **kwargs)

    return dnld_data


def _fetch_table_data_from_fmp(table, api, **kwargs):
    """ 使用kwargs参数，从FMP获取一次金融数据；api 为路由选中那一行的api"""
    from .fmpfuncs import acquire_data
    return acquire_data(api, **kwargs)


def _fetch_table_data_from_lixingren(table, api, **kwargs):
    """ 使用kwargs参数，从理杏仁获取一次金融数据；api 为路由选中那一行的api"""
    from .lxrfuncs import acquire_data
    return acquire_data(api, **kwargs)


def _fetch_table_data_from_sharadar(table, api, **kwargs):
    """ 使用kwargs参数，从 Sharadar 获取一次金融数据；api 为路由选中那一行的api"""
    from .sharadarfuncs import acquire_data
    return acquire_data(api, **kwargs)


def _fetch_realtime_kline_from_tushare(qt_code, date, freq):
    """ 从tushare获取实时K线数据"""
    from .tsfuncs import acquire_data
    api_name = TUSHARE_REALTIME_API_MAP['realtime_bars'][API_MAP_COLUMNS.index('api')]
    dnld_data = acquire_data(api_name, **{'ts_code': qt_code, 'freq': freq})

    return dnld_data


def _fetch_realtime_kline_from_akshare(qt_code, date, freq):
    """ 从akshare获取实时K线数据"""
    from .akfuncs import acquire_data
    api_name = AKSHARE_REALTIME_API_MAP['realtime_bars'][API_MAP_COLUMNS.index('api')]
    dnld_data = acquire_data(api_name, **{'qt_code': qt_code, 'date': date, 'freq': freq})

    return dnld_data


def _fetch_realtime_kline_from_eastmoney(qt_code, date, freq):
    """ 从eastmoney获取实时K线数据"""
    from .emfuncs import acquire_data
    api_name = EASTMONEY_REALTIME_API_MAP['realtime_bars'][API_MAP_COLUMNS.index('api')]
    dnld_data = acquire_data(api_name, **{'qt_code': qt_code, 'date': date, 'freq': freq})

    return dnld_data


def _fetch_realtime_kline_from_sina(qt_code, date, freq):
    """ 从新浪财经获取实时K线数据"""
    from .sinafuncs import acquire_data
    api_name = SINA_REALTIME_API_MAP['realtime_bars'][API_MAP_COLUMNS.index('api')]
    dnld_data = acquire_data(api_name, **{'qt_code': qt_code, 'date': date, 'freq': freq})

    return dnld_data


def _get_fetch_table_func(channel: str):
    """ 获取数据下载函数

    Parameters
    ----------
    channel: str,
        数据获取渠道，指定本地文件、金融数据API，或直接给出local_df，支持以下选项：
        - 'tushare'     : 从Tushare API获取金融数据，请自行申请相应权限和积分
        - 'akshare'     : 从AKshare API获取金融数据
        - 'eastmoney'   : 从东方财富网获取金融数据

    Returns
    -------
    function:
        数据下载函数
    """
    return get_channel(channel).fetch_table_func


def _get_realtime_kline_func(channel: str):
    """ 获取实时K线下载函数"""
    return get_channel(channel).fetch_realtime_kline_func


# =====================
# data_channel模块的主要API，分别用于从不同的渠道获取数据表数据以及实时价格数据（实时数据仅包含实时价格数据，且格式统一）
# =====================
def parse_data_fetch_args(table, channel, symbols, start_date, end_date, list_arg_filter, reversed_par_seq,
                          fetch_spec) -> dict:
    """ 解析数据获取API的参数，生成下载数据的参数序列

    本函数为data_channel的主API进行参数解析，用户在获取数据时，一般仅会指定需要获取的数据
    类型、频率、开始和结束日期，以及可能的筛选参数，如股票代码、交易所等。Data_channel会将
    这些参数解析成一组参数序列，用于调用数据获取API。

    Parameters
    ----------
    table: str,
        数据表名，必须是database中定义的数据表
    channel: str,
        数据获取渠道，指定本地文件、金融数据API，或直接给出local_df，支持以下选项：
        - 'tushare'     : 从Tushare API获取金融数据，请自行申请相应权限和积分
        - 'akshare'     : 从AKshare API获取金融数据
        - 'eastmoney'   : 从东方财富网获取金融数据
    start_date: str, optional
        数据下载的开始日期
    end_date: str, optional
        数据下载的结束日期
    list_arg_filter: str or list of str, optional
        用于下载数据时的筛选参数，某些数据表以列表的形式给出可筛选参数，如stock_basic表，它有一个可筛选
        参数"exchange"，选项包含 'SSE', 'SZSE', 'BSE'，可以通过此参数限定下载数据的范围。
        如果filter_arg为None，则下载所有数据。
        例如，下载stock_basic表数据时，下载以下输入均为合法输入：
        - 'SZSE'
            仅下载深圳交易所的股票数据
        - ['SSE', 'SZSE']
        - 'SSE, SZSE'
            上面两种写法等效，下载上海和深圳交易所的股票数据
    symbols: str or list of str, optional
        用于下载数据的股票代码，如果给出了symbols，只有这些股
        票代码的数据会被下载
    reversed_par_seq: bool, default False
        是否将参数序列反转，如果为True，则会将参数序列反转，用于下载数据时的优化
    fetch_spec: TableFetchSpec,
        用哪一行生成清单，由路由(route_table_specs)给出

    Returns
    -------
    dict:
        用于下载数据的参数序列
    """

    channel = validate_channel(channel)
    if not channel_supports_table(channel, table):
        return {}

    arg_name = fetch_spec.fill_arg_name
    arg_type = fetch_spec.fill_arg_type
    arg_range = fetch_spec.arg_rng
    allowed_code_suffix = fetch_spec.allowed_code_suffix
    additional_start_end = fetch_spec.allow_start_end
    start_end_chunk_size = fetch_spec.start_end_chunk_size

    if isinstance(symbols, list):
        symbols = list_to_str_format(symbols)

    # parse the filling args and pick the first filling arg value from the range

    if arg_name == 'none':
        arg_name = None

    if arg_type == 'list':
        arg_values = _parse_list_args(arg_range, list_arg_filter, reversed_par_seq)
    elif arg_type == 'datetime':
        from .datatables import TABLE_MASTERS
        freq = TABLE_MASTERS[table][4]
        arg_values = _parse_datetime_args(arg_range, start_date, end_date, freq, reversed_par_seq)
    elif arg_type == 'trade_date':
        from .datatables import TABLE_MASTERS
        freq = TABLE_MASTERS[table][4]
        arg_values = _parse_trade_date_args(arg_range, start_date, end_date, freq, 'SSE', reversed_par_seq)
    elif arg_type == 'hk_trade_date':
        from .datatables import TABLE_MASTERS
        freq = TABLE_MASTERS[table][4]
        arg_values = _parse_trade_date_args(arg_range, start_date, end_date, freq, 'XHKG', reversed_par_seq)
    elif arg_type == 'us_trade_date':
        from .datatables import TABLE_MASTERS
        freq = TABLE_MASTERS[table][4]
        arg_values = _parse_trade_date_args(arg_range, start_date, end_date, freq, 'NYSE', reversed_par_seq)
    elif arg_type == 'quarter':
        arg_values = _parse_quarter_args(arg_range, start_date, end_date, reversed_par_seq)
    elif arg_type == 'month':
        arg_values = _parse_month_args(arg_range, start_date, end_date, reversed_par_seq)
    elif arg_type == 'table_index':
        arg_values = _parse_table_index_args(arg_range, symbols, allowed_code_suffix, reversed_par_seq)
    elif arg_type == 'none':
        arg_values = []
    else:
        raise ValueError('unexpected arg type:', arg_type)

    # build the args dict
    # 第 6 列 Y 或 C 都附加 start/end：C 只表示翻页接口跳过截断验证，日期照带，下载函数用不上可以忽略
    with_dates = additional_start_end.lower() in ('y', 'c')
    if (arg_name is None) and not with_dates:
        kwargs = {}
    elif (arg_name is None) and with_dates:
        additional_args = _parse_additional_time_args(start_end_chunk_size, start_date, end_date)
        kwargs = ({**add_arg} for add_arg in additional_args)
    elif not with_dates:
        # only standard args
        kwargs = ({arg_name: val} for val in arg_values)
    elif with_dates:
        # build additional start/end args
        additional_args = _parse_additional_time_args(start_end_chunk_size, start_date, end_date)
        import itertools
        kwargs = ({arg_name: val, **add_arg} for val, add_arg in
                  itertools.product(arg_values, additional_args))
    else:
        raise ValueError('unexpected additional_start_end:', additional_start_end)

    return kwargs


def iter_table_fetch_plan(
        *,
        table: str,
        channel: str,
        symbols: str = None,
        start_date: str = None,
        end_date: str = None,
        list_arg_filter: str = None,
        reversed_par_seq: bool = False,
) -> Generator[dict[str, Any], Any, None]:
    """按数据表生成下载参数序列（parse_data_fetch_args 的语义化别名），用路由选出的第一行。"""
    kwargs_seq = parse_data_fetch_args(
        table=table,
        channel=channel,
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
        list_arg_filter=list_arg_filter,
        reversed_par_seq=reversed_par_seq,
        fetch_spec=route_table_specs(channel, table, symbols)[0],
    )
    return (item for item in kwargs_seq)


def fetch_table_once(*, channel: str, table: str, fetch_spec: TableFetchSpec, **kwargs) -> pd.DataFrame:
    """从指定通道拉取单次数据表数据。fetch_spec 为路由选中的行。"""
    fetch_func = _get_fetch_table_func(channel)
    return fetch_func(table, fetch_spec.api, **kwargs)


def fetch_basics(
        *,
        channel: str,
        symbols: str = None,
        start_date: str = None,
        end_date: str = None,
        list_arg_filter: str = None,
        reversed_par_seq: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """按 basics/cal 表用途生成下载计划。"""
    from .datatables import get_tables_by_name_or_usage

    table_set = get_tables_by_name_or_usage(tables='basics,cal')
    plan = {}
    for table in table_set:
        if not channel_supports_table(channel, table):
            continue
        plan[table] = list(iter_table_fetch_plan(
            table=table,
            channel=channel,
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            list_arg_filter=list_arg_filter,
            reversed_par_seq=reversed_par_seq,
        ))
    return plan


def fetch_bars(
        *,
        channel: str,
        symbols: str = None,
        start_date: str = None,
        end_date: str = None,
        list_arg_filter: str = None,
        reversed_par_seq: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """按 data/mins 表用途生成下载计划。"""
    from .datatables import get_tables_by_name_or_usage

    table_set = get_tables_by_name_or_usage(tables='data,mins')
    plan = {}
    for table in table_set:
        if not channel_supports_table(channel, table):
            continue
        plan[table] = list(iter_table_fetch_plan(
            table=table,
            channel=channel,
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            list_arg_filter=list_arg_filter,
            reversed_par_seq=reversed_par_seq,
        ))
    return plan


def _hist_dnld_thread_pool_max_workers(process_count: Optional[int] = None) -> int:
    """解析 ``ThreadPoolExecutor.max_workers``：来自 ``hist_dnld_parallel`` 或显式 ``process_count``。

    ``hist_dnld_parallel`` 为 0 时按单线程处理，映射为 1（``max_workers`` 不得为 0）。
    显式传入的 ``process_count`` 若小于 1，同样规范为 1，避免构造线程池失败。

    Parameters
    ----------
    process_count : int, optional
        若为 ``None``，使用全局 ``QT_CONFIG['hist_dnld_parallel']``；否则使用该正整数意图值。

    Returns
    -------
    int
        至少为 1 的 worker 数量。
    """
    if process_count is None:
        n = int(QT_CONFIG['hist_dnld_parallel'])
    else:
        n = int(process_count)
    return max(1, n)


def fetch_batched_table_data(
        *,
        table: str,
        channel: str,
        fetch_spec: TableFetchSpec,
        arg_list: Any,
        parallel: bool = True,
        process_count: int = None,
        logger: logging.Logger = None,
        download_batch_size: int = 0,
        download_batch_interval: int = 0.,
) -> Generator[dict[str, Any], Any, None]:
    """ 一个Generator，顺序循环批量获取同一张数据表的数据，支持并行下载并逐个返回数据

    Parameters
    ----------
    table: str,
        数据表名，必须是database中定义的数据表
    channel: str,
        数据获取渠道，指定本地文件、金融数据API，或直接给出local_df，支持以下选项：
        - 'tushare'     : 从Tushare API获取金融数据，请自行申请相应权限和积分
        - 'akshare'     : 从AKshare API获取金融数据
        - 'eastmoney'   : 从东方财富网获取金融数据
    fetch_spec: TableFetchSpec,
        路由选中的那一行，用它的api下载
    arg_list: iterable
        用于下载数据的函数参数
    parallel: bool, default True
        是否并行下载数据
    process_count: int, default None
        并行下载时的 ``ThreadPoolExecutor.max_workers``。为 ``None`` 时使用全局配置
        ``hist_dnld_parallel``（与 ``fetch_real_time_klines`` 等多标的并行拉取共用语义）；
        为 0 或与配置 0 一样时按单线程映射为 1。
    logger: logger
        用于记录下载数据的日志
    download_batch_size: int
        为降低网络请求的频率，在暂停之前连续网络请求的次数，单位为次，如果设置为0，则不暂停
    download_batch_interval: float
        为降低网络请求的频率，连续网络请求一定次数后，暂停的时间，单位为秒

    Yields
    -------
    dict: {'kwargs': kwargs, 'data': pd.DataFrame}
        下载的数据，包含参数和数据
    """

    fetch_table_data = _get_fetch_table_func(channel)

    # 防静默截断与主动节流都在 API 请求层(api_guard)：每次真实请求计数、验证，下载函数在其上组合过滤
    api_guard.configure_throttle(download_batch_size, download_batch_interval)

    def fetch(kw):
        api_guard.set_row(fetch_spec)  # guard 据当前行判断：C 跳过验证，无区间又非 C 报错
        try:
            return fetch_table_data(table, fetch_spec.api, **kw)
        finally:
            api_guard.set_row(None)

    if not parallel:
        for kwargs in arg_list:
            df = fetch(kwargs)
            if logger is not None:
                logger.info(f'[{table}:{kwargs}] {len(df)} rows downloaded')
            yield {'kwargs': kwargs, 'data': df}

    else:  # parallel
        # 使用ThreadPoolExecutor循环下载数据，节奏由 api_guard 按真实请求计数控制
        max_workers = _hist_dnld_thread_pool_max_workers(process_count)
        with ThreadPoolExecutor(max_workers=max_workers) as worker:
            futures = {worker.submit(fetch, kw): kw for kw in arg_list}
            try:
                for f in as_completed(futures):
                    kwargs = futures[f]
                    if logger is not None:
                        logger.info(f'[{table}:{kwargs}] {len(f.result())} rows downloaded')
                    yield {'kwargs': kwargs, 'data': f.result()}
            except BaseException:   # 一个任务失败(或调用方中断)：排队的任务取消，只等在跑的，错误马上报出；否则 with 退出要等全部任务跑完
                worker.shutdown(wait=False, cancel_futures=True)
                raise


def fetch_real_time_klines(
        *,
        channel: str,
        qt_codes: Union[str, list[str]],
        freq: str = 'd',
        parallel: bool = True,
        time_zone: str = 'local',
        verbose: bool = True,
        matured_kline_only: bool = False,
        matured_kline_scope: str = 'last',
        logger: Any = None,
) -> pd.DataFrame:
    """ 从 channels 调用实时K线接口获取当天的最新实时K线数据，K线频率最低为‘d'，最高为'1min'
    获取的数据仅包括当天的数据，如果当天不是交易日，返回空数据框。

    Parameters
    ----------
    channel: str,
        数据获取渠道，指定本地文件、金融数据API，或直接给出local_df，支持以下选项：
        - 'tushare'     : 从Tushare API获取金融数据，请自行申请相应权限和积分
        - 'akshare'     : 从AKshare API获取金融数据
        - 'eastmoney'   : 从东方财富网获取金融数据
    qt_codes: str or [str],
        股票代码
    freq: str,
        数据频率，支持以下频率：
        - 'd': 如果
        - 'h':
        - '30min':
        - '15min':
        - '5min':
        - '1min':
    parallel: bool, optional, default True
        是否并行获取数据，默认 True。为 True 时并行度为全局 ``hist_dnld_parallel``
        （``ThreadPoolExecutor.max_workers``，0 按单线程计为 1）；为 False 时逐标的串行请求。
    time_zone: str, optional
        时区，默认local即系统当地时区，可以指定特定的时区以获取不同时区市场的实时价格
    verbose: bool, optional, default False
        如果为True，给出更多的数据，否则返回简化的数据：
        - verbose = True: 'trade_time, symbol, name, pre_close, open, close, high, low, vol, amount'
        - verbose = False: 'trade_time, symbol, open, close, high, low, vol, amount'
    matured_kline_only: bool, default False
        是否只返回已经成熟的(也就是完整的上一个)K线数据，如果为True，则只返回已经成熟的K线数据，即已经完整的上一根K线数据
        如果为False，则返回最新的K线数据，哪怕这根K线数据并未完整
    matured_kline_scope: str, default 'last'
        当 ``matured_kline_only=True`` 时，控制返回范围：
        - 'last'：仅返回最后一根成熟K线（兼容旧行为）
        - 'all'：返回截至当前时刻所有成熟K线
    logger: logger
        用于记录下载数据的日志

    Returns
    -------
    pd.DataFrame
    """

    fetch_realtime_kline = _get_realtime_kline_func(channel)

    data = []
    if isinstance(qt_codes, str):
        qt_codes = str_to_list(qt_codes)

    normalized_scope = str(matured_kline_scope).strip().lower()
    if normalized_scope not in ('last', 'all'):
        raise ValueError(
            f'Invalid matured_kline_scope: {matured_kline_scope}. '
            f'Expected one of ["last", "all"].'
        )

    # 获取当前时间以及当天日期
    current_time = get_current_timezone_datetime(time_zone)
    today =current_time.strftime('%Y%m%d')

    # 使用 ThreadPoolExecutor + as_completed 加速数据获取；并行度见 hist_dnld_parallel
    if parallel:
        try:
            max_workers = _hist_dnld_thread_pool_max_workers(None)
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(fetch_realtime_kline, qt_code=symbol, date=today, freq=freq): symbol
                    for symbol
                    in qt_codes
                }
                for future in as_completed(futures):
                    try:
                        df = future.result(timeout=2)
                        symbol = futures[future]
                    except TimeoutError:
                        continue
                    except Exception as exc:
                        print(f'Encountered an exception: {exc}')
                        if '权限' in str(exc):
                            continue
                        elif 'not_implemented' in str(exc):
                            continue
                        else:
                            raise exc
                    else:
                        if df.empty:
                            continue
                        df = df.copy()
                        df['ts_code'] = symbol
                        # 根据当前时间确定哪个是matured kline，而不是直接取最后一个，因为最后一个可能是不完整的
                        if matured_kline_only:
                            last_matured_index = np.searchsorted(df.index, current_time, side='right') - 1
                            if last_matured_index < 0:
                                continue
                            if normalized_scope == 'all':
                                k_line = df.iloc[:last_matured_index + 1, :]
                            else:
                                k_line = df.iloc[last_matured_index:last_matured_index + 1, :]
                        else:  # 否则就直接取最后一个，不管是否完整
                            k_line = df.iloc[-1:, :]
                        data.append(k_line)
        except RuntimeError as exc:
            warning_msg = f'Parallel realtime fetch aborted due to runtime shutdown state: {exc}'
            if logger is not None:
                logger.warning(warning_msg)
            else:
                logging.getLogger(__name__).warning(warning_msg)
            return pd.DataFrame()
    else:  # parallel == False, 不使用多进程
        for symbol in qt_codes:
            df = fetch_realtime_kline(qt_code=symbol, date=today, freq=freq)
            if df.empty:
                continue
            df = df.copy()
            df['ts_code'] = symbol
            # 根据当前时间确定哪个是matured kline，而不是直接取最后一个，因为最后一个可能是不完整的
            if matured_kline_only:
                last_matured_index = np.searchsorted(df.index, current_time, side='right') - 1
                if last_matured_index < 0:
                    continue
                if normalized_scope == 'all':
                    k_line = df.iloc[:last_matured_index + 1, :]
                else:
                    k_line = df.iloc[last_matured_index:last_matured_index + 1, :]
            else:  # 否则就直接取最后一个，不管是否完整
                k_line = df.iloc[-1:, :]
            data.append(k_line)
    try:
        data = pd.concat(data)
    except:
        return pd.DataFrame()  # 返回空DataFrame

    data = scrub_realtime_klines(data, verbose=verbose)

    return data


def fetch_real_time_quotes(
        *,
        channel: str,
        shares: str or [str],
        parallel: bool = True,
        logger: any = None,
) -> pd.DataFrame:
    """ 从 channels 调用实时盘口API获取实时盘口数据，包括实时价格、成交数据、五档委买委卖数据等。

    Parameters
    ----------
    channel: str,
        数据获取渠道，指定本地文件、金融数据API，或直接给出local_df，支持以下选项：
        - 'tushare'     : 从Tushare API获取金融数据，请自行申请相应权限和积分
        - 'akshare'     : 从AKshare API获取金融数据
        - 'eastmoney'   : 从东方财富网获取金融数据
    shares: str or [str],
        股票代码
    parallel: bool, optional, default True
        是否并行获取数据，默认True
    logger: logger
        用于记录下载数据的日志

    Returns
    -------
    pd.DataFrame
    """
    channel_obj = get_channel(channel)
    if not channel_obj.supports_realtime_quotes:
        raise FeatureNotImplementedError(
            f'realtime quotes are not implemented for channel "{channel_obj.name}".'
        )
    raise FeatureNotImplementedError(
        f'realtime quotes fetcher for channel "{channel_obj.name}" is not implemented yet.'
    )


def normalize_table_frame(table: str, raw: pd.DataFrame) -> pd.DataFrame:
    """按内置表结构规范化下载数据。"""
    if not isinstance(raw, pd.DataFrame):
        raise TypeError(f'raw should be a DataFrame, got {type(raw)} instead.')
    if raw.empty:
        return raw
    from .datatables import get_built_in_table_schema, set_primary_key_frame

    table_columns, _, primary_keys, pk_dtypes = get_built_in_table_schema(table)
    data = set_primary_key_frame(raw, primary_key=primary_keys, pk_dtypes=pk_dtypes)
    data = data.drop(columns=[col for col in data.columns if col not in table_columns], errors='ignore')
    data = data.reindex(columns=table_columns, copy=False)
    return data


def scrub_table_data(data: pd.DataFrame, table: str) -> pd.DataFrame:
    """ 清洗数据，确保数据data的字段和数据类型符合数据表table的定义

    Parameters
    ----------
    data: pd.DataFrame,
        下载的数据
    table: str,
        数据表名，必须是API_MAP中定义的数据表

    Returns
    -------
    pd.DataFrame:
        清洗后的数据
    """
    return normalize_table_frame(table=table, raw=data)


def scrub_realtime_quote_data(raw_data, verbose) -> pd.DataFrame:
    """ 清洗数据，去除不一致及错误数据，并使数据符合realtime_quote的数据格式"""
    raise NotImplementedError


def scrub_realtime_klines(raw_data, verbose) -> pd.DataFrame:
    """ 清洗数据，去除不一致及错误的数据，并使数据符合实时K线图的数据格式"""

    if "trade_time" not in raw_data.columns:
        # trade_time 在 index 中，将它移到frame中
        assert raw_data.index.name in ['trade_time', 'trade_date'], AssertionError('trade_time should be in index')
        raw_data['trade_time'] = raw_data.index
    # 重新整理数据列名称
    if verbose:
        target_columns = ['trade_time', 'ts_code', 'name', 'pre_close', 'open', 'close',
                          'high', 'low', 'vol', 'amount']

    else:

        target_columns = ['trade_time', 'ts_code', 'open', 'close', 'high', 'low', 'vol', 'amount']

    data = raw_data.reindex(
            columns=target_columns
    )
    # set index
    data.set_index('trade_time', inplace=True)

    return data


# ======================================
# 一系列函数数据获取原子函数，针对不同的API主参数类型，生成下载数据的参数序列
# ======================================
def _parse_list_args(arg_range: str or [str], list_arg_filter: str or [str] = None, reversed_par_seq: bool = False):
    """ 解析list类型的参数，生成下载数据的参数序列

    Parameters
    ----------
    arg_range: str or list of str,
        用于下载数据时的筛选参数，某些数据表以列表的形式给出可筛选参数，如stock_basic表，它有一个可筛选
        参数"exchange"，选项包含 'SSE', 'SZSE', 'BSE'，可以通过此参数限定下载数据的范围。
    list_arg_filter: str or list of str, optional
        用于下载数据时的筛选参数，某些数据表以列表的形式给出可筛选参数，如stock_basic表，它有一个可筛选
        参数"exchange"，选项包含 'SSE', 'SZSE', 'BSE'，可以通过此参数限定下载数据的范围。
        如果filter_arg为None，则下载所有数据。
        例如，下载stock_basic表数据时，下载以下输入均为合法输入：
        - 'SZSE'
            仅下载深圳交易所的股票数据
        - ['SSE', 'SZSE']
        - 'SSE, SZSE'
            上面两种写法等效，下载上海和深圳交易所的股票数据
    reversed_par_seq: bool, default False
        是否将参数序列反转，如果为True，则会将参数序列反转，用于下载数据时的优化

    Returns
    -------
    list generator:
        用于下载数据的参数序列
    """
    if isinstance(arg_range, str):
        arg_range = str_to_list(arg_range)

    if reversed_par_seq:
        arg_range = arg_range[::-1]

    if list_arg_filter is None:
        return (item for item in arg_range)

    if (isinstance(list_arg_filter, str)) and ":" not in list_arg_filter:
        # 如果list_arg_filter是字符串，且不包含":"，则将其转换为列表
        list_arg_filter = str_to_list(list_arg_filter)

    if isinstance(list_arg_filter, str):
        # 如果list_arg_filter是字符串，且包含":"，则将其转换为上下限
        list_arg_bounds = list_arg_filter.split(':')
        list_idx_lower = arg_range.index(list_arg_bounds[0])
        list_idx_upper = arg_range.index(list_arg_bounds[1])
        if list_idx_lower > list_idx_upper:
            # reverse the lower and upper index if lower is larger than upper
            list_idx_lower, list_idx_upper = list_idx_upper, list_idx_lower
        # 确认上下限的位置
        return (item for item in arg_range[list_idx_lower:list_idx_upper + 1])

    return (item for item in arg_range if item in list_arg_filter)


def _parse_yyyymmdd_arg(date_value, param_name: str) -> pd.Timestamp:
    """将通道参数映射中的 start/end 解析为 Timestamp；类型或格式非法时抛错。"""
    try:
        text = regulate_date_format(
                date_value,
                force_format='%Y%m%d',
                boundary_mode=True,
        )
    except TypeError as exc:
        raise TypeError(
                f'{param_name} must be a str in YYYYMMDD format or a calendar date, '
                f'got {type(date_value).__name__}'
        ) from exc
    except ValueError as exc:
        raise ValueError(f'Invalid {param_name} {date_value!r}: {exc}') from exc
    return pd.Timestamp(pd.to_datetime(text, format='%Y%m%d'))


def _bound_date_sequence(
        first_date,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
) -> tuple:
    """在表最早日期之后裁剪起止日期，必要时交换起止。"""
    first_date = pd.Timestamp(pd.to_datetime(first_date))
    if start_date < first_date:
        start_date = first_date
    if end_date < first_date:
        end_date = first_date
    if end_date < start_date:
        start_date, end_date = end_date, start_date
    return start_date, end_date


def _parse_datetime_args(arg_range: str, start_date: str, end_date: str,
                         freq: str = 'd', reversed_par_seq: bool = False):
    """ 根据开始和结束日期，生成数据获取的参数序列

    Parameters
    ----------
    arg_range: str,
        表示数据的时间范围的起始日期，如'20210101'表示从2021年1月1日开始
    start_date: str, YYYYMMDD
        数据下载的开始日期
    end_date: str, YYYYMMDD
        数据下载的结束日期
    freq: str, optional
        数据下载的频率，支持以下选项：
        - 'd':  日频率
        - 'w':  周频率
        - 'm':  月频率
    reversed_par_seq: bool, default False
        是否将参数序列反转，如果为True，则会将参数序列反转，用于下载数据时的优化

    Returns
    -------
    list:
        用于下载数据的参数序列
    """

    start_date, end_date = _ensure_date_sequence(arg_range, start_date, end_date, strict=True)

    if freq is None:
        freq = 'd'
    if freq.lower() == 'w':
        freq = 'w-Fri'
    if freq.lower() == 'm':
        freq = 'ME'

    res = pd.date_range(start_date, end_date, freq=freq).strftime('%Y%m%d').to_list()

    if reversed_par_seq:
        return res[::-1]
    else:
        return res


def _parse_trade_date_args(arg_range: str, start_date: str, end_date: str,
                           freq: str = 'd', market: str = 'SSE', reversed_par_seq: bool = False):
    """ 根据开始和结束日期，生成数据获取的参数序列

    Parameters
    ----------
    start_date: str,
        数据下载的开始日期
    end_date: str,
        数据下载的结束日期
    freq: str, optional
        数据下载的频率，支持以下选项：
        - 'd':  日频率
        - 'w':  周频率
        - 'm':  月频率
    market: str, optional
        交易市场，支持数据表Trade_calendar中定义的交易市场
    reversed_par_seq: bool, default False
        是否将参数序列反转，如果为True，则会将参数序列反转，用于下载数据时的优化

    Returns
    -------
    list:
        用于下载数据的参数序列
    """

    from .utilfuncs import is_market_trade_day, nearest_market_trade_day
    if freq is not None and freq.lower() not in ('d', 'w', 'm'):   # 分钟表按交易日一天一次
        freq = 'd'
    full_dates = _parse_datetime_args(arg_range, start_date, end_date, freq, reversed_par_seq)

    if freq is None:
        freq = 'd'
    # 如果频率是月或周，分别查找所有日期的nearest_trade_day并删除重复日期
    if freq.lower() in ['w', 'm']:
        trade_dates = list(map(nearest_market_trade_day, full_dates))
        trade_dates = list(set(trade_dates))
        trade_dates.sort(reverse=reversed_par_seq)
        trade_dates = [date.strftime('%Y%m%d') for date in trade_dates]
    else:
        # 如果频率是日，删除所有非交易日
        trade_dates = [date for date in full_dates if is_market_trade_day(date, market)]

    return trade_dates


def _parse_table_index_args(arg_range: str, symbols: str, allowed_code_suffix: str = None,
                            reversed_par_seq: bool = False):
    """ 根据开始和结束日期，生成数据获取的参数序列

    Parameters
    ----------
    arg_range: str,
        数据表名，定义为basics的数据表，包含股票代码等基本信息
    symbols: str or list of str,
        用于下载数据的股票代码，如果给出了symbols，只有这些股票代码的数据会被下载
    allowed_code_suffix: str, optional
        用于下载数据的股票代码后缀，如果给出了allowed_code_suffix，只有这些股票代码的数据会被下载
    reversed_par_seq: bool, default False
        是否将参数序列反转，如果为True，则会将参数序列反转，用于下载数据时的优化

    Returns
    -------
    list:
        用于下载数据的参数序列
    """

    from qteasy import QT_DATA_SOURCE

    basic = QT_DATA_SOURCE.read_table_data(arg_range)   # 第 4 列的基础表，非空由 refill 的依赖检查保证
    if 'cur_code' in basic:   # 多行基本信息表(一行 = 一个代码的一段时间)：只要现在的、在池的行，主键里只取代码
        basic = basic[basic['end_date'].isna() & (basic['in_pool'] == 'Y')].droplevel('start_date')
    all_args = basic.index.to_list()

    if symbols is not None:  # assert symbols is a str, 进行第一次筛选
        # 冒号分隔的字符串，表示股票代码的上下限
        if ':' in symbols:
            symbols = symbols.split(':')
            lower = symbols[0].split('.')[0]
            upper = symbols[1].split('.')[0]
            if lower > upper:
                lower, upper = upper, lower
            all_args = [arg for arg in all_args if (lower <= arg.split('.')[0] <= upper)]

        else:
            symbols = str_to_list(symbols)
            all_args = [arg for arg in all_args if arg in symbols]

    if allowed_code_suffix:  # assert allowed_code_suffix is a str, 进行第二次筛选
        suffix = str_to_list(allowed_code_suffix)
        all_args = [arg for arg in all_args if arg[-2:] in suffix]

    if reversed_par_seq:
        all_args = all_args[::-1]

    return all_args


def _parse_quarter_args(arg_range: str, start_date: str, end_date: str, reversed_par_seq: bool = False) -> list:
    """ 根据开始和结束日期，生成数据获取的参数序列，类似2022Q1等

    Parameters
    ----------
    arg_range: str,
        可以下载的最早数据的季度标识，如1976Q1标识1976年第一季度
    start_date: str,
        数据下载的开始日期
    end_date: str,
        数据下载的结束日期

    Returns
    -------
    list:
        用于下载数据的参数序列
    """
    start_date, end_date = _ensure_date_sequence(arg_range, start_date, end_date, strict=True)

    # calculate absolute quarter number
    start_quarter = _convert_date_to_absolute_quarter(start_date)
    end_quarter = _convert_date_to_absolute_quarter(end_date)

    # convert year and quarter to string
    quarter_list = list(range(start_quarter, end_quarter + 1))
    quarter_list = [_convert_absolute_quarter_to_quarter_str(q) for q in quarter_list]

    if reversed_par_seq:
        return quarter_list[::-1]

    return quarter_list


def _get_year_and_quarter(date) -> tuple:
    """ convert date like 2020-01-01 to year and quarter like 2020, 1"""
    return date.year, (date.month - 1) // 3 + 1


def _get_year_and_month(date) -> tuple:
    """ convert date like 2020-03-01 to year and month like 2020, 3"""
    return date.year, date.month


def _convert_date_to_absolute_quarter(date) -> int:
    """ convert date like 2020-01-01 to absolute quarter number like 2020*4+1"""
    year, quarter = _get_year_and_quarter(date)
    return year * 4 + quarter


def _convert_quarter_str_to_absolute_quarter(quarter: str) -> int:
    """ converte quarter str like 2020Q1 to absolute quarter number like 2020*4+1"""
    year, quarter = quarter.split('Q')
    return int(year) * 4 + int(quarter)


def _convert_date_to_absolute_month(date) -> int:
    """ convert date like 2020-03-01 to absolute month number like 2020*12+3"""
    year, month = _get_year_and_month(date)
    return year * 12 + month


def _convert_month_str_to_absolute_month(date: str) -> int:
    """ convert month str like 202003 to absolute month like 2020*12+3"""
    year, month = date[:4], date[4:]
    return int(year) * 12 + int(month)


def _convert_absolute_quarter_to_quarter_str(quarter_num) -> str:
    """ convert absolute quarter number like 2020*4+1 to quarter like 2020Q1"""
    year, quarter = quarter_num // 4, quarter_num % 4
    if quarter == 0:
        year = year - 1
        quarter = 4
    return f'{year}Q{quarter}'


def _convert_absolute_month_to_month_str(month_num) -> str:
    """ convert absolute month number like 2020*12+3 to month like 202003"""
    year, month = month_num // 12, month_num % 12
    if month == 0:
        year = year - 1
        month = 12
    return f'{year}{month:02d}'


def _parse_month_args(arg_range: str, start_date: str, end_date: str, reversed_par_seq: bool = False) -> list:
    """ 根据开始和结束日期，生成数据获取的参数序列

    Parameters
    ----------
    arg_range: str,
        数据下载的开始日期
    start_date: str,
        数据下载的开始日期
    end_date: str,
        数据下载的结束日期
    reversed_par_seq: bool, default False
        是否将参数序列反转，如果为True，则会将参数序列反转，用于下载数据时的优化

    Returns
    -------
    list:
        用于下载数据的参数序列
    """
    start_date, end_date = _ensure_date_sequence(arg_range, start_date, end_date, strict=True)

    # calculate absolute month number
    start_month = _convert_date_to_absolute_month(start_date)
    end_month = _convert_date_to_absolute_month(end_date)

    # complete list with all months
    month_list = list(range(start_month, end_month + 1))

    # convert year and month to string
    month_list = [_convert_absolute_month_to_month_str(month) for month in month_list]

    if reversed_par_seq:
        return month_list[::-1]

    return month_list


def _parse_additional_time_args(chunk_size, start_date, end_date) -> list:
    """ 生成附加的开始/结束日期参数。对于分钟类型的数据表，按照qt_code生成参数序列
    还有可能无法完整下载所有数据，因此需要增加start/end限制参数，限制每次下载的数据量
    确保数据下载的完整性。

    Parameters
    ----------
    chunk_size: str,
        分批下载数据时，每一批数据包含的数据量，单位为天，表示每次下载多少天的数据
    start_date: str,
        数据下载的开始日期
    end_date: str,
        数据下载的结束日期

    Returns
    -------
    list: [{'start': date, 'end': date}, ...]
        用于下载数据的额外参数序列，在主参数序列的基础上，增加了start和end参数
    """

    start_date, end_date = _ensure_date_sequence('19700101', start_date, end_date)

    if chunk_size is None:
        return [{'start': start_date.strftime('%Y%m%d'), 'end': end_date.strftime('%Y%m%d')}]
    try:
        chunk_size = int(chunk_size)
    except ValueError:
        chunk_size = 0

    if chunk_size <= 0:
        return [{'start': start_date.strftime('%Y%m%d'), 'end': end_date.strftime('%Y%m%d')}]  # return the whole period

    start_end_chunk_lbounds = list(pd.date_range(start=start_date,
                                                 end=end_date,
                                                 freq=f'{chunk_size}d'
                                                 ).strftime('%Y%m%d'))
    if len(start_end_chunk_lbounds) > 1 and start_end_chunk_lbounds[-1] == end_date.strftime('%Y%m%d'):
        # 跨度正好整除时最后一块是 [end, end]：前一块已含 end，单独这一天 guard 证明不了完整(DOWNLOAD_DESIGN #11)
        start_end_chunk_lbounds.pop()
    start_end_chunk_rbounds = start_end_chunk_lbounds[1:]

    start_end_chunk_rbounds.append(end_date.strftime('%Y%m%d'))
    chunked_additional_args = [{'start': s, 'end': e} for s, e in
                               zip(start_end_chunk_lbounds, start_end_chunk_rbounds)]

    return chunked_additional_args


def _normalize_refill_date(date_value, default: pd.Timestamp) -> pd.Timestamp:
    """将 refill 的 start/end 规范为 Timestamp；None、NaT 或空串时回落到 default。"""
    if date_value is None:
        return default
    if isinstance(date_value, str) and not str(date_value).strip():
        return default
    dt = pd.to_datetime(date_value, errors='coerce')
    if dt is None:
        return default
    try:
        if pd.isna(dt):
            return default
    except (TypeError, ValueError):
        return default
    return pd.Timestamp(dt)


def _ensure_date_sequence(
        first_date,
        start_date,
        end_date,
        *,
        strict: bool = False,
) -> tuple:
    """规范起止日期并裁剪到表最早日期之后，必要时交换起止。

    strict=False（默认）用于 refill / 附加 start-end 分块：start 为 None、空串或
    无法解析时回落到 first_date；end 必须给，没给即抛错。strict=True 用于通道参数序列生成：
    start/end 必须为 YYYYMMDD 字符串，非法类型或格式时抛错。


    Parameters
    ----------
    first_date: str,
        数据表中的最早日期
    start_date: str,
        数据下载的开始日期
    end_date: str,
        数据下载的结束日期
    strict: bool, default False
        是否严格检查日期格式，如果为True，则日期格式必须为YYYYMMDD，否则抛错

    Returns
    -------
    tuple:
        规范后的起止日期
    """

    first_ts = pd.Timestamp(pd.to_datetime(first_date))

    if strict:
        start_date = _parse_yyyymmdd_arg(start_date, 'start_date')
        end_date = _parse_yyyymmdd_arg(end_date, 'end_date')
    else:
        start_date = _normalize_refill_date(start_date, first_ts)
        end_date = _normalize_refill_date(end_date, None)
        if end_date is None:
            raise ValueError('end_date is required')

    return _bound_date_sequence(first_ts, start_date, end_date)


def get_dependent_table(table: str, channel: str, symbols=None) -> list or None:
    """ 获取数据表的依赖表. 依赖表是指在获取某个数据表之前，需要先获取的数据表

    依赖表主要包括在api_map中定义的fill_arg_type为'table_index'的数据表，如stock_basic表

    Parameters
    ----------
    table: str,
        数据表名，必须是database中定义的数据表
    channel: str,
        数据获取渠道，指定本地文件、金融数据API，或直接给出local_df，支持以下选项：
        - 'tushare'     : 从Tushare API获取金融数据，请自行申请相应权限和积分
        - 'akshare'     : 从AKshare API获取金融数据
        - 'eastmoney'   : 从东方财富网获取金融数据
    symbols: str or list of str, optional
        与下载时相同的symbols，依赖表按路由选中的行确定（如传了symbols的stock_daily逐股，依赖stock_basic）

    Returns
    -------
    list:
        数据表的依赖表名称，另含该行在api_map第8列声明的额外依赖表

    Notes
    -----
    如果数据表不存在或者无法找到依赖表，则返回None
    """

    if not channel_supports_table(channel, table):
        return None

    spec = route_table_specs(channel, table, symbols)[0]
    fill_type = spec.fill_arg_type
    dependent_tables = str_to_list(spec.dependent_tables) if spec.dependent_tables else []
    if fill_type in ('trade_date', 'us_trade_date', 'hk_trade_date'):
        dependent_tables.append(fill_type.replace('trade_date', 'trade_calendar'))
    elif fill_type == 'table_index':
        dependent_tables.append(spec.arg_rng)
    return dependent_tables or None


def full_flag(table: str, channel: str):
    """ 逐股表的全量标记(DOWNLOAD_DESIGN #10)：(基本信息表, 标记列)。标记列先找 表名_通道(两个通道各写一部分列的表，
    第二个通道用这个)，再找 表名；这个通道没有逐股行，或逐股行的基本信息表没有这一列时为 None"""
    from .datatables import get_built_in_table_schema
    rows = [s for s in get_table_fetch_spec(channel, table) if s.fill_arg_type == 'table_index']
    if not rows:
        return None
    columns = get_built_in_table_schema(rows[0].arg_rng)[0]
    flags = columns[columns.index('in_pool') + 1:] if 'in_pool' in columns else []
    column = next((c for c in (f'{table}_{validate_channel(channel)}', table) if c in flags), None)
    return (rows[0].arg_rng, column) if column else None


def unflagged_codes(table: str, channel: str, data_source) -> list:
    """ 在池、这张表还没全量下过的代码；表没有全量标记时为空"""
    flag = full_flag(table, channel)
    if flag is None:
        return []
    basic, column = flag
    rows = data_source.read_table_data(basic, primary_key_in_index=False)
    return rows.loc[rows['end_date'].isna() & (rows['in_pool'] == 'Y') & (rows[column] != 'Y'), 'ts_code'].tolist()


def set_full_flags(table: str, channel: str, codes, data_source) -> None:
    """ 这些代码现在的行把这张表的全量标记置 Y，codes 为 None 时是全部在池的；表没有全量标记时不做"""
    flag = full_flag(table, channel)
    if flag is None:
        return
    basic, column = flag
    rows = data_source.read_table_data(basic, primary_key_in_index=False)
    rows = rows[rows['end_date'].isna() & (rows['in_pool'] == 'Y' if codes is None else rows['ts_code'].isin(set(codes)))]
    if not rows.empty:
        data_source.update_table_data(basic, rows.assign(**{column: 'Y'}), merge_type='update')


def move_renamed_codes(basic: str, data_source) -> None:
    """ 证券改了代码，它在所有数据表里旧代码下的行都改到现代码下。只看多行基本信息表现在的记录，搬过的不再搬，没搬成的下次补上；
    basic 不是多行基本信息表时不做。只搬这只证券用旧代码的那段：上市日起，到下一只用这个代码的证券上市前。
    所有表在一个事务里，出错全部退回。"""
    from . import logger_core
    from .datatables import TABLE_MASTERS, get_built_in_table_schema, table_is_basics
    if not table_is_basics(basic) or 'cur_code' not in get_built_in_table_schema(basic)[0]:
        return
    rows = data_source.read_table_data(basic, primary_key_in_index=False)
    if rows.empty:
        return
    rows['list_date'] = pd.to_datetime(rows['list_date'])
    renamed = rows.loc[rows['ts_code'] != rows['cur_code'], ['ts_code', 'cur_code', 'list_date']].drop_duplicates()
    if renamed.empty:
        return
    tables = [t for t in TABLE_MASTERS if data_source._security_basic(t) == basic]

    def move():
        for old, new, listed in renamed.itertuples(index=False, name=None):
            later = rows.loc[(rows['ts_code'] == old) & (rows['list_date'] > listed), 'list_date']
            end = None if later.empty else later.min()
            moved = {t: data_source.change_table_code(t, old, new, listed, end) for t in tables}
            if any(moved.values()):
                logger_core.warning(f'<{basic}> {old} changed its code to {new}, rows moved: { {t: n for t, n in moved.items() if n} }')
    data_source.db_run_in_transaction(move)


@lru_cache(maxsize=4)
def get_api_map(channel: str) -> pd.DataFrame:
    """ 获取指定金融数据API的MAP表

    Parameters
    ----------
    channel: str,
        数据获取渠道，金融数据API，支持以下选项:
        - 'tushare'     : 从Tushare API获取金融数据，请自行申请相应权限和积分
        - 'akshare'     : 从AKshare API获取金融数据
        - 'eastmoney'   : 从东方财富网获取金融数据

    Returns
    -------
    pd.DataFrame
        根据channel返回对应的API MAP表，DataFrame格式
    """

    channel = validate_channel(channel)
    specs = _get_channel_specs(channel)
    api_map = pd.DataFrame({name: rows[0].as_tuple() for name, rows in specs.items()}).T  # 多行表取第一行
    api_map.columns = API_MAP_COLUMNS
    return api_map


"""
TUSHARE API MAP表column的定义：
1, api:                     对应的tushare API函数名, 参见tsfuncs.py中的定义

2, fill_arg_name:           从tushare下载数据时的关键参数，使用该关键参数来分多次下载完整的数据
                            例如，所有股票所有日期的日K线数据一共有超过1500万行，这些数据无法一次性下载
                            必须分步多次下载。要么每次下载一只股票所有日期的数据，要么下载每天所有股票的数据。
                            -   如果每次下载一只股票的数据，股票的代码就是关键参数，将所有股票的代码依次作为关键参数
                                输入tushare API，就可以下载所有数据
                            -   如果每次下载一天的数据，交易日期就是关键参数，将所有的交易日作为关键参数，也可以下载
                                所有的数据
                            对很多API来说，上述两种方式都是可行的，但是以日期为关键参数的方式更好，因为两个原因：
                            1,  作为关键参数，交易日的数量更少，每年200个交易日，20年的数据也只需要下载4000次，如果
                                使用股票代码，很多证券类型的代码远远超过4000个
                            2,  补充下载数据时更方便，如果过去20年的数据都已经下载好了，仅需要补充下载最新一天的数据
                                如果使用日期作为关键参数，仅下载一次就可以了，如果使用证券代码作为关键参数，需要下载
                                数千次
                            因此，应该尽可能使用日期作为关键参数
                            可惜的是，并不是所有API都支持使用日期作为关键参数，所以，只要能用日期的数据表，都用日期
                            为关键参数，否则采用其他类型的关键参数。

3, fill_arg_type:           关键参数的数据类型，可以为list、table_index、datetime、trade_date，含义分别为：
                            -   list: 
                                列表类型，这个关键参数的取值只能是列表中的某一个元素
                            -   table_index: 
                                表索引，这个关键参数的取值只能是另一张数据表的索引值，这通常表示tushare不支持使用日期
                                作为关键参数，因此必须使用一系列股票或证券代码作为关键参数的值，这些值保存在另一张数据
                                表中，且是这个表的索引值。例如，所有股票的代码就保存在stock_basic表的索引中。
                            -   datetime:
                                日期类型，表示使用日期作为下载数据的关键参数。此时的日期不带时间类型，包含交易日与非
                                交易日
                            -   trade_date:
                                交易日，与日期类型功能相同，但作为关键参数的日期必须为交易日

4, arg_rng:                 关键参数的取值范围，
                            -   如果数据类型为datetime或trade_date，是一个起始日期，表示取值范围从该日期到今日之间
                            -   如果数据类型为table_index，取值范围是一张表，如stock_basic，表示数据从stock_basic的
                                索引中取值
                            -   如果数据类型为list，则直接给出取值范围，如"SSE,SZSE"表示可以取值SSE以及SZSE。

5, arg_allowed_code_suffix:
                            table_index类型取值范围的限制值，限制只有特定后缀的证券代码才会被用作参数下载数据。
                            例如，取值"SH,SZ"表示只有以SH、SZ结尾的证券代码才会被用作参数从tushare下载数据。

6, arg_allow_start_end:     使用table_index类型参数时，是否同时允许传入开始结束日期作为参数。如果设置为"Y"，则会在使用
                            table_index中的代码作为参数下载数据时，同时传入开始和结束日期作为附加参数，否则仅传入代码

7, start_end_chunk_size:    传入开始结束日期作为附加参数时，是否分块下载。可以设置一个正整数或空字符串如"300"。如果设置了
                            一个正整数字符串，表示一个天数，并将开始结束日期之间的数据分块下载，每个块中数据的时间跨度不超
                            过这个天数。
                            例如，设置该参数为100，则每个分块内的时间跨度不超过100天
"""

API_MAP_COLUMNS = [
    'api',  # 1, 从channel获取数据时使用的api名
    'fill_arg_name',  # 2, 获取数据时使用的api参数名
    'fill_arg_type',  # 3, 从获取数据时使用的api参数类型
    'arg_rng',  # 4, 获取数据时使用的api参数取值范围
    'allowed_code_suffix',  # 5, 获取数据时使用的api参数允许的股票代码后缀
    'allow_start_end',  # 6, 获取数据时使用的api参数需要的额外参数类型
    'start_end_chunk_size',  # 7, 从tushare获取数据时使用的api参数start_date和end_date时的分段大小
    # TODO: 修改column6/column7 for minor upgrades of version 1.4：
    #  将6改为"table_row_limiter”,含义是限制同时下载的数据行方法，取值包括：
    #  -   '':   没有额外的参数用于限制下载数据的行数
    #  -   'Y':  使用开始结束日期作为参数，限制下载数据的行数
    #  -   'C':  使用limit/offset作为参数，直接限制下载数据的行数
    #  -   'other':  其他方法，如使用日期作为参数，但不限制下载数据的行数
    #  将7改为“table_row_limiter_args”，含义是限制下载数据行数的参数，取值包括：
    #  -   当table_row_limiter为''时，table_row_limiter_args为''
    #  -   当table_row_limiter为'Y'时，table_row_limiter_args为起止日期之间的天数，如200代表最多下载200天的数据
    #  -   当table_row_limiter为'C'时，table_row_limiter_args为limit/offset的值，如100代表每次下载100行数据
]

TUSHARE_API_MAP = {
    'trade_calendar':  # [已审 20261012] 按交易所，不传区间，一次取成立至明年底全部日历(日历须超前于今天)，offset 翻页取全(稳定，越界返回空页)
        ['trade_cal', 'exchange', 'list', 'SSE, SZSE, CFFEX, SHFE, CZCE, DCE, INE', '', 'C', ''],

    # 'hk_trade_calendar':  # tsfuncs
    #     ['hk_tradecal', 'none', 'none', 'none', '', 'C', '2000'],

    'hk_trade_calendar':  # [已审 20261201] hk_tradecal：start_date/end_date 两端包含(实测)，单次 2000 行(文档)、按日期倒序(实测)
        ['hk_trade_cal', 'none', 'none', '', '', 'Y', ''],

    # 'us_trade_calendar':  # tsfuncs
    #     ['us_tradecal', 'none', 'none', 'none', '', 'C', '6000'],

    # 'stock_basic':  # [已审 20261012] 按交易所，无日期参数，offset 翻页取全(稳定，越界返回空页)
    #     ['stock_basic', 'exchange', 'list', 'SSE,SZSE,BSE', '', 'C', '', ],

    'stock_basic':  # [已审 20261128] 函数内串两个接口，等价于两行：
        # stock_basic  ['list_status', 'list', 'L,D', '', 'C', '']：无日期参数，offset 翻页取全(稳定，越界返回空页)
        # namechange   ['ts_code', 'list', '', '', 'Y', '']：start_date/end_date 按 ann_date 过滤、两端包含(实测)
        ['stock_basic', 'none', 'none', 'none', '', 'C', ''],

    # 'hk_stock_basic':  # tsfuncs
    #     ['hk_stock_basic', 'none', 'none', 'none', '', '', ''],
    #
    # 'us_stock_basic':  # tsfuncs
    #     ['us_stock_basic', 'none', 'none', 'none', '', 'C', '6000'],

    'delisted_stock_basic':  # [已审 20261128] 与 stock_basic 同一个接口
        ['delisted_stock_basic', 'list_status', 'list', 'D', '', 'C', ''],

    'stock_names':  # [已审 20261227] namechange：start_date/end_date 按 ann_date 过滤、两端包含(实测)；不传区间，一次取全部历史(含退市)，offset 翻页取全(稳定，越界返回空页)
        ['stock_names', 'none', 'none', 'none', '', 'C', ''],

    'stock_company':
        ['stock_company', 'exchange', 'list', 'SSE, SZSE, BSE', '', '', ''],

    'stk_managers':
        ['stk_managers', 'ann_date', 'datetime', '19901211', '', '', ''],

    'new_share':
        ['new_share', 'none', 'none', 'none', '', 'Y', '200'],

    'money_flow':  # [已审 20261228] 全市场按交易日 offset 翻页取全(稳定，越界返回空页)
        ['moneyflow', 'trade_date', 'trade_date', '20070104', '', 'C', ''],

    'stock_limit':  # [已审 20261227] 全市场按交易日 offset 翻页取全(稳定，越界返回空页)
        ['stk_limit', 'trade_date', 'trade_date', '20070104', '', 'C', ''],

    'stock_suspend':
        ['suspend_d', 'trade_date', 'trade_date', '20000101', '', '', ''],

    'hs_money_flow':
        ['moneyflow_hsgt', 'trade_date', 'trade_date', '20100101', '', '', ''],

    'hs_top10_stock':
        ['hsgt_top10', 'trade_date', 'trade_date', '20100101', '', '', ''],

    'hk_top10_stock':
        ['ggt_top10', 'trade_date', 'trade_date', '20100101', '', '', ''],

    # 'index_basic':  # [已审 20261012] 按 market，无日期参数，offset 翻页取全(稳定，越界返回空页)；MSCI/CICC/OTH 实测 0 行
    #     ['index_basic', 'market', 'list', 'SSE,MSCI,CSI,SZSE,CICC,SW,OTH', '', 'C', ''],

    'index_basic':  # [已审 20261201] 只要清单里的基准指数，一次一只(一次传多只返回 0 行)；无日期参数，offset 翻页取全(稳定，越界返回空页)
        ['index_basic', 'ts_code', 'list',
         '000300.SH, 000905.SH, 000852.SH, 932000.CSI, 000016.SH, 000906.SH, 000985.CSI, '   # 沪深300、中证500、中证1000、中证2000、上证50、中证800、中证全指
         '000001.SH, 399001.SZ, 399006.SZ, 000688.SH, 000922.CSI',                           # 上证指数、深证成指、创业板指、科创50、中证红利
         '', 'C', ''],

    'fund_basic':
        ['fund_basic', 'market', 'list', 'E,O', '', '', ''],

    'future_basic':
        ['future_basic', 'exchange', 'list', 'CFFEX,DCE,CZCE,SHFE,INE', '', '', ''],

    'opt_basic':
        ['options_basic', 'exchange', 'list', 'SSE,SZSE,CFFEX,DCE,CZCE,SHFE', '', '', ''],

    'ths_index_basic':
        ['ths_index', 'exchange', 'list', 'A, HK, US', '', '', ''],

    'sw_industry_basic':  # [已审 20261012] 按 src(2014/2021 版)，无日期参数，offset 翻页取全(稳定，越界返回空页)
        ['index_classify', 'src', 'list', 'sw2014, sw2021', '', 'C', ''],

    'stock_1min':
        ['mins1', 'ts_code', 'table_index', 'stock_basic', '', 'y', '30'],

    'stock_5min':
        ['mins5', 'ts_code', 'table_index', 'stock_basic', '', 'y', '90'],

    'stock_15min':
        ['mins15', 'ts_code', 'table_index', 'stock_basic', '', 'y', '180'],

    'stock_30min':
        ['mins30', 'ts_code', 'table_index', 'stock_basic', '', 'y', '360'],

    'stock_hourly':
        ['mins60', 'ts_code', 'table_index', 'stock_basic', '', 'y', '360'],

    'stock_daily':  # [已审 20261012] 全市场按交易日 offset 翻页取全(稳定，越界返回空页)
        [['daily', 'trade_date', 'trade_date', '19901211', '', 'C', ''],
         ['daily', 'ts_code', 'table_index', 'stock_basic', '', 'Y', '']],

    'stock_weekly':
        ['weekly', 'trade_date', 'trade_date', '19901221', '', '', ''],

    'stock_monthly':
        ['monthly', 'trade_date', 'trade_date', '19901211', '', '', ''],

    'hk_stock_daily':
        ['hk_daily', 'trade_date', 'hk_trade_date', '19901211', '', '', ''],

    'us_stock_daily':
        ['us_stock_daily', 'trade_date', 'us_trade_date', '19601211', '', '', ''],

    'index_1min':
        ['mins1', 'ts_code', 'table_index', 'index_basic', 'SH,SZ', 'y', '30'],

    'index_5min':
        ['mins5', 'ts_code', 'table_index', 'index_basic', 'SH,SZ', 'y', '90'],

    'index_15min':
        ['mins15', 'ts_code', 'table_index', 'index_basic', 'SH,SZ', 'y', '180'],

    'index_30min':
        ['mins30', 'ts_code', 'table_index', 'index_basic', 'SH,SZ', 'y', '360'],

    'index_hourly':
        ['mins60', 'ts_code', 'table_index', 'index_basic', 'SH,SZ', 'y', '360'],

    'index_daily':  # [已审 20261012] 清单是 index_basic；start/end 区间两端包含；不含申万行业指数
        ['index_daily', 'ts_code', 'table_index', 'index_basic', '', 'Y', ''],

    'index_weekly':
        ['index_weekly', 'trade_date', 'trade_date', '19910705', '', '', ''],

    'index_monthly':
        ['index_monthly', 'trade_date', 'trade_date', '19910731', '', '', ''],

    'ths_index_daily':
        ['ths_daily', 'trade_date', 'trade_date', '20070801', '', '', ''],

    'ths_index_weight':
        ['ths_member', 'ts_code', 'table_index', 'ths_index_basic', '', '', ''],

    'ci_index_daily':
        ['ci_daily', 'trade_date', 'trade_date', '20100101', '', '', ''],

    'sw_index_daily':
        ['sw_daily', 'trade_date', 'trade_date', '20000101', '', '', ''],

    'global_index_basic':  # 不调接口，函数只填名称
        ['global_index_basic', 'ts_code', 'list', 'N225,HKTECH,SPX,DJI', '', 'C', ''],

    'global_index_daily':  # [已审 20261102] start/end 两端包含(实测)
        ['index_global', 'ts_code', 'table_index', 'global_index_basic', '', 'Y', ''],

    'fund_1min':
        ['mins1', 'ts_code', 'table_index', 'fund_basic', 'SH,SZ', 'y', '30'],

    'fund_5min':
        ['mins5', 'ts_code', 'table_index', 'fund_basic', 'SH,SZ', 'y', '90'],

    'fund_15min':
        ['mins15', 'ts_code', 'table_index', 'fund_basic', 'SH,SZ', 'y', '180'],

    'fund_30min':
        ['mins30', 'ts_code', 'table_index', 'fund_basic', 'SH,SZ', 'y', '360'],

    'fund_hourly':
        ['mins60', 'ts_code', 'table_index', 'fund_basic', 'SH,SZ', 'y', '360'],

    'fund_daily':
        ['fund_daily', 'trade_date', 'trade_date', '19980417', '', '', ''],

    'fund_nav':
        ['fund_net_value', 'nav_date', 'datetime', '20000107', '', '', ''],

    'fund_share':
        ['fund_share', 'ts_code', 'table_index', 'fund_basic', '', '', ''],

    'fund_manager':
        ['fund_manager', 'ts_code', 'table_index', 'fund_basic', 'OF, SZ, SH', '', ''],

    'fund_portfolio':  # 无symbols按公告日逐日全市场；有symbols按基金代码全量拉取后按公告日过滤
        [['fund_portfolio', 'ann_date', 'datetime', '19980101', '', '', ''],
         ['fund_portfolio', 'ts_code', 'table_index', 'fund_basic', 'OF, SZ, SH', 'Y', '']],

    'future_mapping':
        ['fut_mapping', 'trade_date', 'trade_date', '19901219', '', '', ''],

    'future_1min':  # future_xmin 表应该通过trade_time(start/end)来切表索引，而不是通过table_index
        ['ft_mins1', 'ts_code', 'table_index', 'future_basic', '', 'y', '30'],

    'future_5min':
        ['ft_mins5', 'ts_code', 'table_index', 'future_basic', '', 'y', '90'],

    'future_15min':
        ['ft_mins15', 'ts_code', 'table_index', 'future_basic', '', 'y', '180'],

    'future_30min':
        ['ft_mins30', 'ts_code', 'table_index', 'future_basic', '', 'y', '360'],

    'future_hourly':
        ['ft_mins60', 'ts_code', 'table_index', 'future_basic', '', 'y', '360'],

    'future_daily':
        ['future_daily', 'trade_date', 'trade_date', '19950417', '', '', ''],

    'future_weekly':
        ['fut_weekly', 'trade_date', 'trade_date', '19950417', '', '', ''],

    'future_monthly':
        ['fut_monthly', 'trade_date', 'trade_date', '19950417', '', '', ''],

    'options_1min':  # options_xmin 表应该通过trade_time(start/end)来切表索引，而不是通过table_index
        ['mins1', 'ts_code', 'table_index', 'opt_basic', '', 'y', '30'],

    'options_5min':
        ['mins5', 'ts_code', 'table_index', 'opt_basic', '', 'y', '90'],

    'options_15min':
        ['mins15', 'ts_code', 'table_index', 'opt_basic', '', 'y', '180'],

    'options_30min':
        ['mins30', 'ts_code', 'table_index', 'opt_basic', '', 'y', '360'],

    'options_hourly':
        ['mins60', 'ts_code', 'table_index', 'opt_basic', '', 'y', '360'],

    'options_daily':
        ['options_daily', 'trade_date', 'trade_date', '20150209', '', '', ''],

    'stock_adj_factor':  # [已审 20261012] 全市场按交易日 offset 翻页取全(稳定，越界返回空页)；存除权比率，见 tsfuncs._adj_ratios
        [['adj_factors', 'trade_date', 'trade_date', '19901219', '', 'C', ''],
         ['adj_factors', 'ts_code', 'table_index', 'stock_basic', '', 'Y', '']],

    'fund_adj_factor':
        ['fund_adj', 'trade_date', 'trade_date', '19980407', '', '', ''],

    'stock_conv_factor':  # 自算：只读本地拆合股、配股表和日线，不调接口(utilfuncs.conv_factor)；依赖表靠日更顺序
        ['stock_conv_factor', 'ts_code', 'table_index', 'stock_basic', '', 'C', ''],

    'stock_indicator':  # [已审 20261012] daily_basic 全市场按交易日 offset 翻页取全(稳定，越界返回空页)
        [['daily_basic', 'trade_date', 'trade_date', '19990101', '', 'C', ''],
         ['daily_basic', 'ts_code', 'table_index', 'stock_basic', '', 'Y', '']],

    'holder_number':  # [已审 20261227] stk_holdernumber(2000 积分)：start_date/end_date 按公告日过滤、两端包含(实测)
        [['holder_number', 'none', 'none', 'none', '', 'Y', ''],
         ['holder_number', 'ts_code', 'table_index', 'stock_basic', '', 'Y', '']],

    'stock_indicator2':
        ['bak_daily', 'trade_date', 'trade_date', '19990101', '', '', ''],

    'hk_stock_indicator':  # tsfuncs
        ['hk_indicators', 'trade_date', 'hk_trade_date', '19900101', '', '', ''],

    'us_stock_indicator':  # tsfuncs
        ['us_indicators', 'trade_date', 'us_trade_date', '19600101', '', '', ''],

    'index_indicator':
        ['index_dailybasic', 'trade_date', 'trade_date', '20040102', '', '', ''],

    'index_weight':  # [已审 20261012] 清单是 index_basic；月度数据，每月最后一个交易日一批；start/end 区间两端包含；offset 翻页取全(稳定，越界返回空页；offset ≤ 10 万(实测)，按年分段：000985 一年约 6 万行)
        ['composite', 'index', 'table_index', 'index_basic', '', 'C', '365'],

    'income':  # [已审 20261012] income_vip(5000 积分)全市场：逐天按 f_ann_date(实际发布日)时点请求，翻页不稳定、无文档，实测上限 9000 行
        [['income_vip', 'none', 'none', 'none', '', 'C', '90'],
         ['income_vip', 'ts_code', 'table_index', 'stock_basic', '', 'Y', ''],
         ['income', 'ts_code', 'table_index', 'stock_basic', '', 'Y', '']],

    'balance':  # [已审 20261012] balancesheet_vip：同 income，实测上限 7000 行
        [['balance_vip', 'none', 'none', 'none', '', 'C', '90'],
         ['balance_vip', 'ts_code', 'table_index', 'stock_basic', '', 'Y', ''],
         ['balance', 'ts_code', 'table_index', 'stock_basic', '', 'Y', '']],

    'cashflow':  # [已审 20261012] cashflow_vip：同 income，实测上限 6400 行
        [['cashflow_vip', 'none', 'none', 'none', '', 'C', '90'],
         ['cashflow_vip', 'ts_code', 'table_index', 'stock_basic', '', 'Y', ''],
         ['cashflow', 'ts_code', 'table_index', 'stock_basic', '', 'Y', '']],

    'financial':
        ['indicators', 'ts_code', 'table_index', 'stock_basic', '', 'Y', ''],

    'forecast':  # [已审 20261012] forecast_vip 可按公告日区间拉全市场；forecast(普通)只认 ts_code
        [['forecast_vip', 'none', 'none', 'none', '', 'Y', ''],
         ['forecast_vip', 'ts_code', 'table_index', 'stock_basic', '', 'Y', ''],
         ['forecast', 'ts_code', 'table_index', 'stock_basic', '', 'Y', '']],

    'disclosure_date':  # [已审 20261012] start/end 不是区间参数；全市场逐天按 ann_date(计划公告日)时点请求，逐股一次全部历史，
        # 都按 offset 翻页取全(稳定，越界返回空页)
        [['disclosure_date', 'none', 'none', 'none', '', 'C', '30'],
         ['disclosure_date', 'ts_code', 'table_index', 'stock_basic', '', 'C', '']],

    'fina_mainbz':  # [已审 20261203] fina_mainbz_vip(5000 积分)全市场，fina_mainbz 只能逐股(文档)：start_date/end_date 按报告期过滤、两端包含(实测)；
        # offset 翻页稳定，越界返回空页(实测)；不传 type 返回全部拆分方式(实测)
        [['fina_mainbz_vip', 'none', 'none', 'none', '', 'C', '365'],
         ['fina_mainbz', 'ts_code', 'table_index', 'stock_basic', '', 'C', '']],

    'report_rc':  # [已审 20261129] start/end 按 report_date 过滤；全市场逐天按 report_date 时点请求、offset 翻页取全
        # (稳定，越界返回空页；单天可超单次上限 5000 行，2023-08-29 共 5172 行)
        [['report_rc', 'none', 'none', 'none', '', 'C', '30'],
         ['report_rc', 'ts_code', 'table_index', 'stock_basic', '', 'Y', '']],

    'estimates':  # 派生表，不调接口：从本地 report_rc/forecast/express/income/stock_indicator 全部历史算一致预期(稀疏时点 change-log)。
        # 这几张表要先单独更新好，不写第 8 列：依赖表机制按本次 refill 的区间拉，派生需要的是全部历史
        ['estimates', 'ts_code', 'table_index', 'stock_basic', '', 'Y', ''],

    'express':  # [已审 20261012] express_vip 可按公告日区间拉全市场；express(普通)只认 ts_code
        [['express_vip', 'none', 'none', 'none', '', 'Y', ''],
         ['express_vip', 'ts_code', 'table_index', 'stock_basic', '', 'Y', ''],
         ['express', 'ts_code', 'table_index', 'stock_basic', '', 'Y', '']],

    # 'dividend':  # [已审 20261012] 日期参数都是单日时点、无发布日；全市场逐天各查 ann_date 和 imp_ann_date，逐股全部历史，
    #     # 都 offset 翻页取全(稳定，越界返回空页)。"股东大会通过"行沿用预案 ann_date 且无 imp_ann_date，按日增量拿不到(无金额无日期)
    #     [['dividend', 'none', 'none', 'none', '', 'C', '30'],
    #      ['dividend', 'ts_code', 'table_index', 'stock_basic', '', 'C', '']],

    'dividend':  # [已审 20261128] dividend：日期参数都是单日时点、无发布日；全市场逐天查 ex_date(实施行实施公告当天就有，早于除权日)，
        # 逐股全部历史，都 offset 翻页取全(稳定，越界返回空页)
        [['cash_dividend', 'none', 'none', 'none', '', 'C', '30'],
         ['cash_dividend', 'ts_code', 'table_index', 'stock_basic', '', 'C', '']],

    'split':  # [已审 20261128] 同 dividend
        [['split', 'none', 'none', 'none', '', 'C', '30'],
         ['split', 'ts_code', 'table_index', 'stock_basic', '', 'C', '']],

    'equity_change':  # [已审 20261128] stk_seasoned：start_date/end_date 按 ann_date 过滤、两端包含(实测)
        [['equity_change', 'none', 'none', '', '', 'Y', '', 'stock_indicator,split'],
         ['equity_change', 'ts_code', 'table_index', 'stock_basic', '', 'Y', '', 'stock_indicator,split']],

    'top_list':
        ['top_list', 'trade_date', 'trade_date', '20050101', '', '', ''],

    'top_inst':
        ['top_inst', 'trade_date', 'trade_date', '19901211', '', '', ''],

    'sw_industry_detail':  # [已审 20261228] is_new：Y 现在的、N 以前的，不传只给 Y(实测)；无日期参数，offset 翻页取全(稳定，越界返回空页)
        ['index_member_all', 'is_new', 'list', 'Y,N', '', 'C', ''],

    'block_trade':
        ['block_trade', 'trade_date', 'trade_date', '20100101', '', '', ''],

    'stock_holder_trade':
        ['stk_holdertrade', 'ann_date', 'datetime', '20100101', '', '', ''],

    'margin':
        ['margin', 'exchange_id', 'list', 'SSE,SZSE,BSE', '', '', ''],

    'margin_detail':
        ['margin_detail', 'trade_date', 'trade_date', '20190910', '', '', ''],

    'shibor':
        ['shibor', 'none', 'none', '', '', 'Y', '365'],

    'libor':
        ['libor', 'none', 'none', '', '', 'Y', '365'],

    'hibor':
        ['hibor', 'none', 'none', '', '', 'Y', '365'],

    'wz_index':
        ['wz_index', 'none', 'none', '', '', 'Y', '365'],

    'gz_index':
        ['gz_index', 'none', 'none', '', '', 'Y', '365'],

    'cn_gdp':
        ['cn_gdp', 'start', 'quarter', '1976Q4', '', '', ''],

    'cn_cpi':
        ['cn_cpi', 'start', 'month', '19760101', '', '', ''],

    'cn_ppi':
        ['cn_ppi', 'start', 'month', '19760101', '', '', ''],

    'cn_money':
        ['cn_money', 'start', 'month', '19760101', '', '', ''],

    'cn_sf':
        ['cn_sf', 'start', 'month', '19760101', '', '', ''],

    'cn_pmi':
        ['cn_pmi', 'start', 'month', '19760101', '', '', ''],
}

TUSHARE_REALTIME_API_MAP = {
    'realtime_bars':  # 实时行情数据
        ['realtime_min', 'ts_code', 'list', 'none', '', 'N', '', ''],
    'realtime_quotes':
        ['realtime_quote', 'ts_code', 'list', 'none', '', 'N', '', '']
}

AKSHARE_API_MAP = {
    'trade_calendar':
        ['trade_cal', 'exchange', 'list', 'SSE,SZSE,CFFEX,SHFE,CZCE,DCE,INE', '', '', ''],

    # 'stock_basic':  # 单行结构，stock_basic 已改成多行(tsfuncs.stock_basic)
    #     ['stock_basic', 'exchange', 'list', 'SSE,SZSE,BSE', '', '', ''],

    'index_basic':
        ['index_basic', 'exchange', 'list', 'ALL,SSE,SZSE', '', '', ''],

    'fund_basic':
        ['fund_basic', 'market', 'list', 'ALL,E', '', '', ''],

    'stock_daily':
        ['stock_daily', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '30'],

    'stock_weekly':
        ['stock_weekly', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '90'],

    'stock_monthly':
        ['stock_monthly', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '180'],

    'stock_1min':
        ['stock_1min', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '1'],

    'stock_5min':
        ['stock_5min', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '10'],

    'stock_15min':
        ['stock_15min', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '10'],

    'stock_30min':
        ['stock_30min', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '10'],

    'stock_hourly':
        ['stock_hourly', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '10'],

    'index_daily':
        ['index_daily', 'qt_code', 'table_index', 'index_basic', 'SH,SZ', 'Y', '30'],

    'index_weekly':
        ['index_weekly', 'qt_code', 'table_index', 'index_basic', 'SH,SZ', 'Y', '90'],

    'index_monthly':
        ['index_monthly', 'qt_code', 'table_index', 'index_basic', 'SH,SZ', 'Y', '180'],

    'fund_daily':
        ['fund_daily', 'qt_code', 'table_index', 'fund_basic', 'SH,SZ', 'Y', '30'],

    'fund_weekly':
        ['fund_weekly', 'qt_code', 'table_index', 'fund_basic', 'SH,SZ', 'Y', '90'],

    'fund_monthly':
        ['fund_monthly', 'qt_code', 'table_index', 'fund_basic', 'SH,SZ', 'Y', '180'],

    'fund_1min':
        ['fund_1min', 'qt_code', 'table_index', 'fund_basic', 'SH,SZ', 'Y', '1'],

    'stock_suspend':
        ['stock_suspend', 'trade_date', 'trade_date', '20000101', '', '', ''],

    'money_flow':
        ['money_flow', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '30'],

    # 'dividend':  # 写原来的 tushare 分红送股表，dividend 已换成 us_dividend 的结构
    #     ['dividend', 'qt_code', 'table_index', 'stock_basic', '', '', ''],

    'allotment':  # [已审 20261128] stock_pg_em：api 无任何参数，单次返回全部历史(文档)
        ['allotment', 'none', 'none', 'none', '', 'C', '', 'trade_calendar'],

    'new_share':
        ['new_share', 'qt_code', 'table_index', 'stock_basic', '', 'Y', ''],

    'stock_company':
        ['stock_company', 'qt_code', 'table_index', 'stock_basic', '', '', ''],
}

AKSHARE_REALTIME_API_MAP = {
    'realtime_bars':  # 实时行情数据
        ['realtime_bars', 'qt_code', 'list', 'none', '', 'N', '', ''],

    'realtime_quotes':
        ['realtime_quotes', 'qt_code', 'list', 'none', '', 'N', '', '']
}

EASTMONEY_API_MAP = {  # 从EastMoney的数据API不区分asset_type，只要给出qt_code即可，因此index和stock共用API
    'stock_daily':
        ['stock_daily', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '30'],

    'stock_1min':
        ['stock_1min', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '1'],

    'stock_5min':
        ['stock_5min', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '10'],

    'stock_15min':
        ['stock_15min', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '10'],

    'stock_30min':
        ['stock_30min', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '10'],

    'stock_hourly':
        ['stock_hourly', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '10'],

    'stock_weekly':
        ['stock_weekly', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '100'],

    'stock_monthly':
        ['stock_monthly', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '300'],

    'index_daily':
        ['stock_daily', 'qt_code', 'table_index', 'index_basic', 'SH,SZ', 'Y', '30'],

    'index_1min':
        ['stock_1min', 'qt_code', 'table_index', 'index_basic', 'SH,SZ', 'Y', '1'],

    'index_5min':
        ['stock_5min', 'qt_code', 'table_index', 'index_basic', 'SH,SZ', 'Y', '10'],

    'index_15min':
        ['stock_15min', 'qt_code', 'table_index', 'index_basic', 'SH,SZ', 'Y', '10'],

    'index_30min':
        ['stock_30min', 'qt_code', 'table_index', 'index_basic', 'SH,SZ', 'Y', '10'],

    'index_hourly':
        ['stock_hourly', 'qt_code', 'table_index', 'index_basic', 'SH,SZ', 'Y', '10'],

    'index_weekly':
        ['stock_weekly', 'qt_code', 'table_index', 'index_basic', 'SH,SZ', 'Y', '100'],

    'index_monthly':
        ['stock_monthly', 'qt_code', 'table_index', 'index_basic', 'SH,SZ', 'Y', '300'],

    'fund_daily':
        ['stock_daily', 'qt_code', 'table_index', 'fund_basic', 'SH,SZ', 'Y', '30'],

    'fund_1min':
        ['stock_1min', 'qt_code', 'table_index', 'fund_basic', 'SH,SZ', 'Y', '1'],

    'fund_5min':
        ['stock_5min', 'qt_code', 'table_index', 'fund_basic', 'SH,SZ', 'Y', '10'],

    'fund_15min':
        ['stock_15min', 'qt_code', 'table_index', 'fund_basic', 'SH,SZ', 'Y', '10'],

    'fund_30min':
        ['stock_30min', 'qt_code', 'table_index', 'fund_basic', 'SH,SZ', 'Y', '10'],

    'fund_hourly':
        ['stock_hourly', 'qt_code', 'table_index', 'fund_basic', 'SH,SZ', 'Y', '10'],

    'fund_weekly':
        ['stock_weekly', 'qt_code', 'table_index', 'fund_basic', 'SH,SZ', 'Y', '100'],

    'fund_monthly':
        ['stock_monthly', 'qt_code', 'table_index', 'fund_basic', 'SH,SZ', 'Y', '300'],

}

EASTMONEY_REALTIME_API_MAP = {
    'realtime_bars':  # 实时K线行情数据
        ['real_time_klines', 'qt_code', 'list', 'none', '', 'N', '', ''],

    'realtime_quotes':  # 实时报价数据
        ['real_time_quote', 'qt_code', 'list', 'none', '', 'N', '', '']
}

SINA_API_MAP = {
    'stock_daily':
        ['stock_daily', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '30'],

    'stock_1min':
        ['stock_1min', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '1'],

    'stock_5min':
        ['stock_5min', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '10'],

    'stock_15min':
        ['stock_15min', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '10'],

    'stock_30min':
        ['stock_30min', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '10'],

    'stock_hourly':
        ['stock_hourly', 'qt_code', 'table_index', 'stock_basic', '', 'Y', '10'],

    # SINA does not provide weekly/monthly data
}

SINA_REALTIME_API_MAP = {
    'realtime_bars':  # 实时K线行情数据
        ['realtime_klines', 'qt_code', 'list', 'none', '', 'N', '', ''],

    'realtime_quotes':  # 实时报价数据
        ['realtime_quote', 'qt_code', 'list', 'none', '', 'N', '', '']
}

FMP_API_MAP = {
    'us_trade_calendar':  # [已审 20261012] holidays-by-exchange(NYSE)：from 不含当日，函数前推一天；函数忽略 refill 区间，固定拉全段休市日再算日历
        ['us_trade_calendar', 'none', 'none', '', '', 'Y', ''],

    'us_stock_basic':  # [已审 20261129] 函数内串四个接口，等价于四行：
        # etf/holdings(VTI)       ['symbol', 'list', 'VTI', '', 'C', '']：api 只认 symbol，自保
        # company-screener        ['exchange', 'list', 'NASDAQ,NYSE,AMEX,CBOE', '', 'C', '']：按 page 翻到空页
        # Sharadar tickers        ['ticker', 'list', '', '', 'C', '']：一次 ≤30 只、逗号连接 ≤200 字符(超出返回 400)，每只 ≤5 行，自保
        # Sharadar actions        ['none', 'none', '', '', 'Y', '']：只取 tickerchangefrom，同 us_split 的接口；声明全量不查
        ['us_stock_basic', 'exchange', 'list', 'ALL', '', 'C', ''],

    'global_stock_basic':  # [已审 20261218] 函数内串两个接口，等价于两行：
        # etf/holdings(IXUS)  ['symbol', 'list', 'IXUS', '', 'C', '']：同 us_stock_basic
        # profile-bulk        ['none', 'none', '', '', 'C', '']：返回 CSV；文档只有 part 参数，未写页数与越界；按 part 从 0 翻，越界返回 400(实测)；同一 part 隔几秒重复请求返回 429(实测)
        ['global_stock_basic', 'none', 'none', '', '', 'C', ''],

  # 停用，改由理杏仁下载(LIXINGREN_API_MAP)。
  # 'hk_stock_basic':  # [已审 20261012] company-screener 按 page 翻到空页；analyst-estimates、profile 只认 symbol
  #     ['hk_stock_basic', 'none', 'none', '', '', 'C', ''],

    'us_stock_daily':  # [已审 20261006] non-split-adjusted：from/to 两端包含；AAPL 1980年起
        ['us_stock_daily', 'ts_code', 'table_index', 'us_stock_basic', '', 'Y', ''],

    'hk_stock_daily':  # [已审 20261006] 与 us_stock_daily 同一个接口
        ['us_stock_daily', 'ts_code', 'table_index', 'hk_stock_basic', '', 'Y', ''],

    'us_stock_indicator':  # [已审 20261006] historical-market-capitalization：from/to 两端包含
        ['us_stock_indicator', 'ts_code', 'table_index', 'us_stock_basic', '', 'Y', ''],

    'hk_stock_indicator':  # [已审 20261006] 与 us_stock_indicator 同一个接口
        ['hk_stock_indicator', 'ts_code', 'table_index', 'hk_stock_basic', '', 'Y', '', 'hk_stock_daily'],

    'us_stock_daily_adj':  # [已审 20261006] dividend-adjusted：from/to 两端包含
        ['us_stock_daily_adj', 'ts_code', 'table_index', 'us_stock_basic', '', 'Y', ''],

    'us_fund_basic':  # [已审 20261006] etf/info：只认 symbol，一次返回一只
        ['us_fund_basic', 'ts_code', 'list', 'QQQ,IWM,TLT,GLD', '', 'C', ''],

    'us_fund_daily':  # [已审 20261006] 与 us_stock_daily 同一个接口；原始价原样存，拆股不处理
        ['us_stock_daily', 'ts_code', 'table_index', 'us_fund_basic', '', 'Y', ''],

    'us_fund_daily_adj':  # [已审 20261006] 与 us_stock_daily_adj 同一个接口
        ['us_stock_daily_adj', 'ts_code', 'table_index', 'us_fund_basic', '', 'Y', ''],

    'us_index_basic':  # [已审 20261016] index-list：api 无任何参数，自保；只留 USD 计价
        ['us_index_basic', 'none', 'none', '', '', 'C', ''],
    
    'index_5min':  # [已审 20261015] historical-chart/5min：from/to 两端包含；只返回 to 往前 10 个自然日(实测，文档未写)，更早的静默丢弃，按 9 天分段；A 股指数只有 000001.SS，2023 年起，成交量不可靠
        ['index_5min', 'ts_code', 'table_index', 'index_basic', 'SH,SZ', 'Y', '9'],

    'us_fund_5min':  # [已审 20261017] 与 index_5min 同一个接口；QQQ 2011-04 起
        ['index_5min', 'ts_code', 'table_index', 'us_fund_basic', '', 'Y', '9'],

    'us_index_5min':  # [已审 20261016] 与 index_5min 同一个接口；美东时间，bar 为开始时刻；^NDX 2020-11 起、^IXIC 2024 年起
        ['index_5min', 'ts_code', 'table_index', 'us_index_basic', '', 'Y', '9'],

    'index_1min':  # [已审 20261020] historical-chart/1min：from/to 两端包含；只返回 to 当天和之前 2 个自然日(实测，文档未写)，更早的静默丢弃，按交易日一天一次；A 股指数只有 000001.SS，2023-10-30 起
        ['index_1min', 'ts_code', 'table_index', 'index_1min_basic', '', 'C', '30', 'trade_calendar'],

    'us_fund_1min':  # [已审 20261020] 与 index_1min 同一个接口，按交易日一天一次；美东时间，bar 为开始时刻；QQQ 2011 起、GLD 2005 起
        ['us_fund_1min', 'ts_code', 'table_index', 'us_fund_1min_basic', '', 'C', '30', 'us_trade_calendar'],

    'crypto_basic':  # 不调接口，函数只填名称
        ['crypto_basic', 'ts_code', 'list', 'BTCUSD,ETHUSD', '', 'C', ''],

    'crypto_1min_basic':  # 同 crypto_basic
        ['crypto_basic', 'ts_code', 'list', 'BTCUSD', '', 'C', ''],

    'us_fund_1min_basic':  # 不调接口，函数只填名称
        ['us_fund_1min_basic', 'ts_code', 'list', 'QQQ,GLD', '', 'C', ''],

    'index_1min_basic':  # 不调接口，函数只填名称
        ['index_1min_basic', 'ts_code', 'list', '000001.SH', '', 'C', ''],

    'crypto_1min':  # [已审 20261020] 与 index_1min 同一个接口；接口给美东时间，函数换成 UTC；BTCUSD 2014 起(2016 前有缺日)
        ['crypto_1min', 'ts_code', 'table_index', 'crypto_1min_basic', '', 'Y', '2'],

    'crypto_daily':  # [已审 20261006] 与 us_stock_daily 同一个接口；BTCUSD 2009-10-05 起(2016 前成交额为 0，2013 前有缺日)
        ['crypto_daily', 'ts_code', 'table_index', 'crypto_basic', '', 'Y', ''],

    'fx_basic':  # [已审 20261012] forex-list：api 无任何参数，自保
        ['fx_basic', 'none', 'none', '', '', 'C', ''],

    'fx_daily':  # [已审 20261006] historical-price-eod/full：股票/外汇同一接口，from/to 两端包含
        ['fx_daily', 'ts_code', 'table_index', 'fx_basic', '', 'Y', ''],

    'us_treasury':  # [已审 20261012] treasury-rates：from/to 两端包含，区间最多 90 天(文档)；1990年起
        ['us_treasury', 'none', 'none', '', '', 'Y', '89'],

    'us_estimates':  # [已审 20261012] analyst-estimates：symbol+period(annual/quarter)，按 page 翻到空页，默认页 10 条、传文档最大 limit 1000；不给币种；低档套餐无 quarter 时跳过
        ['us_estimates', 'ts_code', 'table_index', 'us_stock_basic', '', 'C', ''],

    'hk_estimates':  # [已审 20261007] 与 us_estimates 同一个接口
        ['hk_estimates', 'ts_code', 'table_index', 'hk_stock_basic', '', 'C', ''],

    'global_estimates':  # [已审 20261012] 同 us_estimates
        ['global_estimates', 'ts_code', 'table_index', 'global_stock_basic', '', 'C', ''],

    'estimates_fmp':  # [已审 20261227] 函数内串两个接口，等价于两行：
        # analyst-estimates  ['ts_code', 'table_index', 'stock_basic', '', 'C', '']：与 us_estimates 同一个接口，只取 quarter
        # income-statement   ['ts_code', 'table_index', 'stock_basic', '', 'C', '']：与 us_income 同一个接口；limit=1 返回最新一期(实测)
        ['estimates_fmp', 'ts_code', 'table_index', 'stock_basic', '', 'C', ''],

    'us_income':
        # latest-financial-statements  ['none', 'none', '', '', 'C', '']：无日期参数，按收录日从新到旧翻页，page 最大 100(文档)，越界报 400；返回全球公司
        # earnings-calendar            ['none', 'none', '', '', 'Y', '89']：与 us_earnings 同一个接口
        [['us_income_latest', 'none', 'none', '', '', 'C', '', 'us_stock_basic,us_split'],
         # 函数内串两个接口，等价于两行：
         # income-statement              ['ts_code', 'table_index', 'us_stock_basic', '', 'C', '']：只认 symbol/limit/period，不翻页；≤1000条；filingDate 不可靠
         # earnings                      ['ts_code', 'table_index', 'us_stock_basic', '', 'C', '']：只认 symbol/limit，page 不起作用；≤1000条；传 includeReportTimes 才给 periodEnding/fiscalPeriod/fiscalYear
         ['us_income', 'ts_code', 'table_index', 'us_stock_basic', '', 'C', '', 'us_split']],

    'us_earnings':  # [已审 20261203] earnings-calendar：from 当天只返回一部分、to 的下一天混进一部分(实测，相邻区间首尾相接)，函数前推一天、只留区间内的；≤4000条、≤90天(文档)；传 includeReportTimes 才给 periodEnding/fiscalPeriod/fiscalYear；返回全球股票
        ['us_earnings', 'none', 'none', '', '', 'Y', '', 'us_stock_basic'],

    'hk_earnings':  # [已审 20261203] 同 us_earnings
        ['hk_earnings', 'none', 'none', '', '', 'Y', '', 'hk_stock_basic'],

    'us_balance':  # [已审 20261012]
        # latest-financial-statements：无日期参数，按收录日从新到旧翻页，page 最大 100(文档)，越界报 400；返回全球公司
        [['us_balance_latest', 'none', 'none', '', '', 'C', '', 'us_stock_basic'],
         # balance-sheet-statement：只认 symbol/limit/period，不翻页；≤1000条；filingDate 不可靠
         ['us_balance', 'ts_code', 'table_index', 'us_stock_basic', '', 'C', '']],

    'us_mainbz':  # [已审 20261203]
        # latest-financial-statements：与 us_income 同一个接口
        [['us_mainbz_latest', 'none', 'none', '', '', 'C', '', 'us_stock_basic'],
         # 函数内串两个接口，等价于两行：
         # revenue-product-segmentation     ['ts_code', 'table_index', 'us_stock_basic', '', 'C', '']：传不传 limit=1000 条数相同(实测)
         # revenue-geographic-segmentation  ['ts_code', 'table_index', 'us_stock_basic', '', 'C', '']：同上
         ['us_mainbz', 'ts_code', 'table_index', 'us_stock_basic', '', 'C', '']],

    'us_dividend':  # [已审 20261005]
         # dividends-calendar：from/to 两端包含，≤90天；≤4000条，截断时混入区间外的行，全球一周约 1800 条(2026 实测)，按 6 天分段免切；返回全球股票
        [['us_dividend_calendar', 'none', 'none', '', '', 'Y', '6', 'us_stock_basic,us_stock_daily'],
         # dividends：只认 symbol/limit，不翻页；≤1000条；同一笔分红偶有重复行；写入时现拉 dividend-adjusted 前复权价 ÷ 本地 us_stock_daily 原始价反推 FMP 实际用的美元金额：外国公司的本币金额换成它，同日多条按它挑选
         ['us_dividend', 'ts_code', 'table_index', 'us_stock_basic', '', 'C', '', 'us_stock_daily']],

    'hk_dividend':  # [已审 20261018] 与 us_dividend 同一个接口；金额已折成港币
        [['hk_dividend_calendar', 'none', 'none', '', '', 'Y', '6', 'hk_stock_basic,hk_stock_daily'],
         ['hk_dividend', 'ts_code', 'table_index', 'hk_stock_basic', '', 'C', '', 'hk_stock_daily']],

    'us_split':  # [已审 20261018]
         # splits-calendar：from/to 两端包含，≤90天(文档)；≤4000条(文档)；返回全球股票
        [['us_split_calendar', 'none', 'none', '', '', 'Y', '89', 'us_stock_basic'],
         # splits：只认 symbol/limit，不翻页；≤1000条(文档)
         ['us_split', 'ts_code', 'table_index', 'us_stock_basic', '', 'C', '']],

    'hk_split':  # [已审 20261018] 与 us_split 同一个接口
        [['hk_split_calendar', 'none', 'none', '', '', 'Y', '89', 'hk_stock_basic'],
         ['hk_split', 'ts_code', 'table_index', 'hk_stock_basic', '', 'C', '']],

    'us_stock_adj_factor':  # 自算：只按本地表，不调 FMP；[start, end] 内的事件日各一行，用 indicator 的股数分辨分拆是否已被 FMP 调过
        ['us_stock_adj_factor', 'ts_code', 'table_index', 'us_stock_basic', '', 'C', '', 'us_stock_daily,us_dividend,us_split,us_stock_indicator'],

    'us_fund_dividend':  # [已审 20261005] 与 us_dividend 同一组接口
        [['us_fund_dividend_calendar', 'none', 'none', '', '', 'Y', '6', 'us_fund_basic,us_fund_daily'],
         ['us_fund_dividend', 'ts_code', 'table_index', 'us_fund_basic', '', 'C', '', 'us_fund_daily']],

    'us_fund_split':  # [已审 20261018] 与 us_split 同一组接口
        [['us_fund_split_calendar', 'none', 'none', '', '', 'Y', '89', 'us_fund_basic'],
         ['us_fund_split', 'ts_code', 'table_index', 'us_fund_basic', '', 'C', '']],

    'us_fund_adj_factor':  # 与 us_stock_adj_factor 同一个函数，ETF 没有分拆，不用股数分辨
        ['us_fund_adj_factor', 'ts_code', 'table_index', 'us_fund_basic', '', 'C', '', 'us_fund_daily,us_fund_dividend,us_fund_split'],

    'us_fund_conv_factor':  # 自算：只读本地拆合股、配股表和日线，不调接口(utilfuncs.conv_factor)；依赖表靠日更顺序
        ['us_fund_conv_factor', 'ts_code', 'table_index', 'us_fund_basic', '', 'C', ''],

    'us_cashflow':  # [已审 20261012]
        # latest-financial-statements：无日期参数，按收录日从新到旧翻页，page 最大 100(文档)，越界报 400；返回全球公司
        [['us_cashflow_latest', 'none', 'none', '', '', 'C', '', 'us_stock_basic'],
         # cash-flow-statement：只认 symbol/limit/period，不翻页；≤1000条；filingDate 不可靠
         ['us_cashflow', 'ts_code', 'table_index', 'us_stock_basic', '', 'C', '']],

    'hk_income':  # 与 us_income 逐股行的 income-statement 同一个接口
        ['hk_income_da', 'ts_code', 'table_index', 'hk_stock_basic', '', 'C', ''],

    'hk_balance':  # [已审 20261006] 与 us_balance 逐股行同一个接口；只有 total_debt/net_debt(理杏仁没有)，source 是 fmp，与理杏仁的行各占一行
        ['hk_balance_debt', 'ts_code', 'table_index', 'hk_stock_basic', '', 'C', ''],

    'hk_cashflow':  # [已审 20261006] 与 us_cashflow 逐股行同一个接口
        ['us_cashflow', 'ts_code', 'table_index', 'hk_stock_basic', '', 'C', ''],
}


LIXINGREN_API_MAP = {
    'hk_stock_basic':  # [已审 20261020] 函数内串三个接口，等价于三行：
        # hk/index/constituents  ['index', 'list', 'HSLI,HSMI,HSSI', '', 'C', '']：永久次数额度，不许拿来测试；stockCodes ≤100(文档)；不能翻页、文档无成分数上限(实测 232)，自保
        # hk/company             ['ts_code', 'list', '', '', 'C', '100']：stockCodes ≤100(文档)；按 pageIndex 翻到空页(越界返回空 data)
        # hk/company/industries  ['ts_code', 'table_index', '', '', 'C', '']：不能翻页、无限额，一次返回该股全部层级(实测 ≤3 行)，自保
        ['hk_stock_basic', 'none', 'none', '', '', 'C', ''],

    'hk_stock_daily':  # [已审 20261020] hk/company/candlestick：startDate/endDate 两端包含，跨度 ≤10 年(文档)
        ['hk_stock_daily', 'ts_code', 'table_index', 'hk_stock_basic', '', 'Y', '3600', 'hk_trade_calendar'],

    'hk_split':  # hk/company/split：只能逐股(文档+实测)；startDate/endDate 按公告日期、两端包含(实测)，跨度 ≤10 年(文档；实测 4018 天起 403)
        ['hk_split', 'ts_code', 'table_index', 'hk_stock_basic', '', 'Y', '3234'],

    'hk_allotment':  # hk/company/allotment：只能逐股(文档+实测)；startDate/endDate 按公告日期、两端包含(实测)，跨度 ≤10 年(文档；实测 4018 天起 403)
        ['hk_allotment', 'ts_code', 'table_index', 'hk_stock_basic', '', 'Y', '3234'],

    'hk_stock_adj_factor':  # 自算(自保)：只读本地日线 + ABCE 四张事件表 + 汇率，不调接口；只写 [start, end]，事件从 start 前最后一个有价格的日子之后读起
        ['hk_stock_adj_factor', 'ts_code', 'table_index', 'hk_stock_basic', '', 'C', '', 'hk_stock_daily,hk_split,hk_dividend,hk_spinoff,hk_allotment,fx_daily'],

    'hk_stock_conv_factor':  # 自算：只读本地拆合股、配股表和日线，不调接口(utilfuncs.conv_factor)；依赖表靠日更顺序
        ['hk_stock_conv_factor', 'ts_code', 'table_index', 'hk_stock_basic', '', 'C', ''],

    'hk_equity_change':  # hk/company/equity-change：只能逐股(实测)；startDate/endDate 按变动日期(不是公告日)，两端包含，跨度 ≤10 年(文档)
        ['hk_equity_change', 'ts_code', 'table_index', 'hk_stock_basic', '', 'Y', '', 'hk_split'],

    'hk_income':  # [已审 20261020] hk/company/fs：startDate/endDate 按财报日(不是公告日)，两端包含，跨度 ≤10 年(文档)；metricsList 单只 ≤128 个(文档)
        ['hk_income', 'ts_code', 'table_index', 'hk_stock_basic', '', 'Y', '3234'],

    'hk_balance':  # [已审 20261020] 与 hk_income 同一个接口
        ['hk_balance', 'ts_code', 'table_index', 'hk_stock_basic', '', 'Y', '3234'],

    'hk_stock_indicator':  # [已审 20261020] hk/company/fundamental：startDate/endDate 两端包含，跨度 ≤10 年(文档)；metricsList 单只 ≤36 个(文档)
        ['hk_stock_indicator', 'ts_code', 'table_index', 'hk_stock_basic', '', 'Y', '3600', 'hk_trade_calendar'],

    'hk_dividend':  # [已审 20261020] hk/company/dividend：只能逐股(文档+实测)；startDate/endDate 按公告日期，两端包含，跨度 ≤10 年(文档)
        ['hk_dividend', 'ts_code', 'table_index', 'hk_stock_basic', '', 'Y', '3234'],

  # 停用，hk_spinoff 手填：理杏仁、FMP 都没有分拆的价值，理杏仁还漏记(2026-12-21 对 Compustat)。
  # 'hk_spinoff':  # [已审 20261020] 函数内串两个接口，等价于两行：
  #     # hk/company/dividend     ['ts_code', 'table_index', 'hk_stock_basic', '', 'Y', '3234']：与 hk_dividend 同一个接口
  #     # hk/company/candlestick  ['ts_code', 'table_index', 'hk_stock_basic', '', 'Y', '3600']：与 hk_stock_daily 同一个接口
  #     ['hk_spinoff', 'ts_code', 'table_index', 'hk_stock_basic', '', 'Y', '3234'],

    'hk_mainbz':  # [已审 20261020] hk/company/operation-revenue-constitution：startDate/endDate 按真实期末过滤、两端包含(实测 start=09-30 含 Q3、end=12-31 含 Q4)，返回的 date 是 UTC 时间(期末前一天 16:00)；跨度 ≤10 年(文档)
        ['hk_mainbz', 'ts_code', 'table_index', 'hk_stock_basic', '', 'Y', '3234', 'hk_income'],
}

SHARADAR_API_MAP = {
    'us_stock_daily':  # [已审 20261025] stocks：from/to 两端包含(实测)；不传时默认 from=1 年前、to=前一日，默认 10000 行(文档)、按日期倒序
        [['us_stock_daily', 'none', 'none', '', '', 'Y', '', 'us_stock_basic,us_split,us_trade_calendar'],
         ['us_stock_daily', 'ts_code', 'table_index', 'us_stock_basic', '', 'Y', '', 'us_split,us_trade_calendar']],
    'us_stock_indicator':  # [已审 20261020] daily：from/to 两端包含(实测)；单次上限 10000 行(文档)，逐股 5 年约 1255 行
        [['us_stock_indicator', 'none', 'none', '', '', 'Y', '', 'us_stock_basic,us_trade_calendar'],
         ['us_stock_indicator', 'ts_code', 'table_index', 'us_stock_basic', '', 'Y', '', 'us_trade_calendar']],
    'us_split':  # [已审 20261025] actions：from/to 两端包含(实测)；默认 10000 行、按日期倒序；逐只按代码查(全量)
        [['us_split', 'none', 'none', '', '', 'Y', '30', 'us_stock_basic'],
         ['us_split', 'ts_code', 'table_index', 'us_stock_basic', '', 'Y', '']],
    'us_dividend':  # [已审 20261025] 与 us_split 同一个接口
        [['us_dividend', 'none', 'none', '', '', 'Y', '30', 'us_stock_basic,us_split'],
         ['us_dividend', 'ts_code', 'table_index', 'us_stock_basic', '', 'Y', '', 'us_split']],
    'us_spinoff':  # [已审 20261025] 与 us_split 同一个接口
        [['us_spinoff', 'none', 'none', '', '', 'Y', '30', 'us_stock_basic,us_split'],
         ['us_spinoff', 'ts_code', 'table_index', 'us_stock_basic', '', 'Y', '', 'us_split']],
    'us_equity_change':  # [已审 20261112] fundamentals：from/to 按申报日(date)过滤(文档)、两端包含(实测)；lastupdated.gte(文档)/lte(实测)按最后修改日；
        # 不传时默认 from=1 年前、to=前一日，默认 10000 行(文档)、按申报日倒序
        [['us_equity_change_latest', 'none', 'none', '', '', 'Y', '', 'us_stock_basic,us_split'],
         ['us_equity_change', 'ts_code', 'table_index', 'us_stock_basic', '', 'Y', '', 'us_stock_basic,us_split']],
    'us_stock_adj_factor':  # 自算(自保)：真实原始价 + ABC 三张事件表；事件日各一行。日更：名单取自 ABC 这次的请求(缓存)；全量退到逐股行
        [['us_stock_adj_factor_latest', 'none', 'none', '', '', 'C', '', 'us_stock_daily,us_split,us_dividend,us_spinoff'],
         ['us_stock_adj_factor', 'ts_code', 'table_index', 'us_stock_basic', '', 'C', '', 'us_stock_daily,us_split,us_dividend,us_spinoff']],
    'us_stock_conv_factor':  # 自算：只读本地拆合股、配股表和日线，不调接口(utilfuncs.conv_factor)；依赖表靠日更顺序。日更：名单取自 us_split 这次的请求(缓存)；全量退到逐股行
        [['us_stock_conv_factor_latest', 'none', 'none', '', '', 'C', ''],
         ['us_stock_conv_factor', 'ts_code', 'table_index', 'us_stock_basic', '', 'C', '']],
}
