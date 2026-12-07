# 取值器 fetch(qteasy 层)

## 全局约定

- qteasy 层函数；根目录 tools/database_api 的 API 是另一层，另议。
- 只读本地库，不发网络请求，不写库。
- 调用方写表名；取值器不判断市场、品种。
- 时间二选一：`start`/`end`(可只给一头)，或 `period` 标签；两者都给、或标签不适用于这张表 → 报错。
- 原样返回 read_table_data 的结果；read_table_data 不改。
- 取值器只做一件事：把时间参数换算成 read_table_data 的取数范围。复权、单季/TTM、估值等计算以后另做，内部调 fetch。

## 接口

```python
fetch(table, symbols, start=None, end=None, period=None) -> pd.DataFrame
# symbols: 'AAPL' 或 ['0700.HK', '0005.HK']
# start/end: 'YYYYMMDD'
# period: 按表的频率
#   财报(主键含 end_date、period)：只收 '2025Q3'(日历季度)
#   月度表(主键含 month，如 CPI)：只收 '202501'
#   其他表(日线、分钟线、事件、指标、预期快照…)：不收，只用 start/end
```

## 时间怎么换算

每张表用自己的时间列(表定义里的日期主键)。

```python
if start or end:
    rows = 时间列 在 [start, end]                 # 只给一头时另一头补到 1900 / 2100；分钟线 end 取当天整天
elif 月度表:
    rows = 时间列 == period 这个月
elif 财报:  # period = 'YYYYQn'
    读该季前后各 15 个月的行(够找到每行所属财年的年报)
    日历季 = calendar_quarter(end_date, annual_end_of(...))   # utilfuncs 已有：归月 + 按财年末月切 4 个窗口
    rows = 日历季 == period                       # 前后两年都没有年报的行归不了季，不返回
else:
    报错：这张表只收 start/end
```

## 例子

```python
fetch('stock_daily', '600519.SH', start='20250101', end='20251231')   # A股日线
fetch('us_stock_daily', 'AAPL', start='20250101', end='20251231')     # 美股日线
fetch('hk_stock_daily', ['0700.HK', '0005.HK'], start='20250701')     # 港股，多只，7 月起
fetch('us_fund_1min', 'QQQ', start='20251101', end='20251130')        # 1 分钟线
fetch('us_stock_adj_factor', 'AAPL', start='20200101')                # 复权比例，2020 年起
fetch('us_income', 'AAPL', period='2025Q3')                           # 美股财报：日历归到 2025Q3 的行
fetch('income', '600519.SH', start='20200101', end='20251231')        # A股财报：end_date 在区间内
fetch('us_dividend', 'AAPL', start='20150101', end='20151231')        # 分红：除权日在 2015 年
fetch('us_estimates', 'AAPL', start='20240630', end='20240630')       # 预期：那一天的快照
fetch('cn_cpi', None, period='202501')                                # 月度表(表名示意)
```

## 分页：fetch_page(另加，fetch 不变)

给数据量大的读取用(数据 API 的分页接口)：一次只从库里读一页，内存只占一页。

```python
fetch_page(table, symbols=None, start=None, end=None, after=None, limit=50_000)
# 主键 > after(上一页最后一行的主键值，按主键列的顺序；None 为第一页)的前 limit 行，按主键排序；返回同 read_table_data
# symbols 筛主键里第一个文字列，start/end 筛主键里第一个日期列(两端包含；分钟表 end 只给日期取到当天 23:59:59)
# 值一律走 SQL 参数，不拼进 SQL；游标条件展开成 OR，MySQL 才走主键范围扫描
fetch_bounds(table, symbols=None, start=None, end=None)   # 同样条件下的 (总行数, 最后一行主键)：分页前定上界、翻完核对行数
```

```python
page = fetch_page('crypto_1min', 'BTCUSD', start='20260101')                      # 第一页
page = fetch_page('crypto_1min', 'BTCUSD', start='20260101', after=page.index[-1]) # 下一页；返回 < limit 行说明到底
```
