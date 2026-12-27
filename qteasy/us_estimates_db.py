# coding=utf-8
"""us_estimates 表的领域对象：schema(与 datatables.py 镜像) + 多源下载 + 写入。"""

import warnings

import numpy as np
import pandas as pd

ERROR_FLOOR = 1e-3      # 误差下限占实际值的比例，避免 log(0)
MAX_HERDING = 0.95      # 抱团程度上限，避免权重塌缩到单个人


def fill_currency(est: pd.DataFrame, income: pd.DataFrame) -> pd.DataFrame:
    """美港预期里 FMP 行的币种：库里为空(FMP 不给)，读取时补成观测日当时本地财报的申报币种；IBES 行有自己的，不动。
    当时 = end_date 不晚于 trade_date 的最后一期财报行；这只股有 FMP 财报的只看 FMP 的(预测是 FMP 的)。
    只看财报行：同一期还有财报日历的 EPS 行(只有 eps_adjusted，交易币种：ADR 是美元，港股是港元)，取到它会把人民币、
    日元等的预测标成美元、港元。找不到的仍为空，折算时为 NaN、不出数。est、income 都是库里原样的列。"""
    missing = est['currency'].isna()
    if not missing.any() or income.empty:
        return est
    values = income.drop(columns=['ts_code', 'end_date', 'period', 'cumulative', 'currency', 'source',
                                  'filing_date', 'fiscal_year', 'eps_adjusted', 'split_factor'], errors='ignore')
    filled = income[values.notna().any(axis=1)]
    fmp = filled['source'].eq('fmp')
    filled = filled[fmp | ~fmp.groupby(filled['ts_code']).transform('any')]
    left = pd.DataFrame({'ts_code': est.loc[missing, 'ts_code'], 'day': pd.to_datetime(est.loc[missing, 'trade_date']),
                         'row': est.index[missing]}).sort_values('day')
    right = pd.DataFrame({'ts_code': filled['ts_code'], 'day': pd.to_datetime(filled['end_date']),
                          'currency': filled['currency']}).sort_values('day')
    hit = pd.merge_asof(left, right, on='day', by='ts_code')
    est = est.copy()
    est.loc[hit['row'].values, 'currency'] = hit['currency'].values
    return est


class EstimateDatabase:
    """一致预期领域基类（source/市场无关）：统一的 changelog 去重 + insert 写入。

    各市场做子类，声明自己的 TABLE / SCHEMA / PRIMARY_KEYS 及源专属逻辑：
      UsEstimateDatabase   美股(FMP 源)    -> us_estimates
      HkEstimateDatabase   港股(FMP 源)    -> hk_estimates
      GlobalEstimateDatabase 美港 A 以外(FMP 源) -> global_estimates
      AEstimateDatabase    A股(tushare 源)  -> estimates
    去重/写库逻辑只写一遍，靠 self.TABLE / self.COMPARE_KEYS 多态适配各自的表。

    一期怎么定按源给什么存，不自己算：FMP 源(美股、港股、A 股季度)只给目标期截止日，一期由 (target_date, cumulative)
    确定，cumulative 按 FMP 的 period(quarter 0、annual 1)；A 股 report_rc 给财年和期别，一期由
    (fiscal_year, target_period, cumulative) 确定，target_period 同 report_rc.period(Q1 / Q2 / Q3 / Y，全是年初累计)。
    单期是一季还是半年记在 period：FMP 不说，下载时按全部返回里和前一期的间隔定(只有那时看得到全部历史)。
    和财报配对在读取时按截止日算，不存配对结果。金额为申报币种：IBES 行 currency 列是 IBES 给的；FMP 不给，美港 FMP 行为空，
    读取时用 fill_currency 按财报补；A 股的 FMP 行下载时按 FMP 财报的币种存，report_rc 恒为 CNY；
    report_rc 只存尚未披露的期；FMP 源存期末日在下载日前 1 年内的全部期，已披露的(FMP 给发布前最后一版，冻结)
    也存，按已披露切在读取时做。report_rc 相对上一版变动 >1% 才写一条；FMP 源任一列有任何变化就写一条。

    另附一组共识加权的纯计算方法(score/skill/herding/weights/consensus)：按分析师历史准确度
    定权重，代替简单平均。只有拿得到单个分析师预测的市场用得上(A股 report_rc)；FMP 只给共识，
    美股用不到这组方法。所有取值都由数据算出，没有可调参数。
    """
    COMPARE_KEYS = ['eps', 'revenue', 'net_profit', 'ebitda', 'ebit', 'dividend']
    COMPARE_TOL = 0.01  # 共识相对变化 >1% 才记一条；吸收汇率抖动与单分析师噪声

    # ── 共识加权：打分 → 能力 → 权重 ──
    @staticmethod
    def score(forecast: pd.Series, actual: float) -> pd.Series:
        """同期各条预测的得分：log(本条误差 ÷ 同期误差中位数)。0=与同行持平，负=更准。

        除以同期中位数而不是实际值，抵消了"预测期越远越难"，不同时点的分数才可比；
        用中位数不用均值，避免被个别离谱值带偏。同期不足 2 条无从比较，返回空。
        """
        forecast = pd.to_numeric(forecast, errors='coerce').dropna()
        if len(forecast) < 2 or not actual or pd.isna(actual):
            return pd.Series(dtype=float)
        error = (forecast - actual).abs().clip(lower=abs(actual) * ERROR_FLOOR)
        middle = error.median()
        return np.log(error / middle) if middle > 0 else pd.Series(dtype=float)

    @staticmethod
    def skill(scores: pd.DataFrame, by: str = 'analyst') -> pd.Series:
        """各分析师的能力分 = 平均分 × 可信度。负数表示比同行准。

        可信度 = n / (n + 噪声方差/能力方差)：记录越多、或人与人差距越明显，越采信他自己的
        平均分，否则拉回平均水平。两个方差都从分数本身估计。差距全是噪声时返回全 0(等权)。
        """
        grouped = scores.groupby(by)['score']
        mean, count, var = grouped.mean(), grouped.size(), grouped.var()
        repeated = count > 1
        if not repeated.any():
            return mean * 0.0
        noise = ((count - 1) * var)[repeated].sum() / (count - 1)[repeated].sum()
        spread = mean.var() - (noise / count).mean()        # 总离散度扣掉噪声 = 真实差距
        if not noise or pd.isna(noise) or pd.isna(spread) or spread <= 0:
            return mean * 0.0
        return mean * count / (count + noise / spread)

    @staticmethod
    def herding(scores: pd.DataFrame, by: str = 'period') -> float:
        """抱团程度 0~1：同一期里"大家一起偏"的部分，占全部偏离的比例。

        接近 1 表示步调一致，多一个人不带来新信息，权重应当集中；接近 0 表示各想各的，
        人多能互相抵消误差，权重应当分散。scores 需含带符号的偏离列 bias。
        """
        grouped = scores.groupby(by)['bias'].agg(['mean', 'var', 'size'])
        grouped = grouped[grouped['size'] >= 3].dropna()
        if len(grouped) < 3:
            return 0.0
        common, individual = grouped['mean'].var(), grouped['var'].mean()
        total = common + individual
        return float(np.clip(common / total, 0.0, MAX_HERDING)) if total > 0 else 0.0

    @staticmethod
    def weights(skill: pd.Series, herding: float = 0.0) -> pd.Series:
        """能力分 → 归一化权重。

        误差互不相关时，最优权重是精度的平方(即误差平方的倒数)；抱团越重，重复的信息被扣得
        越多，跟不上的人权重归零，权重自然向少数人集中。退化时返回等权。
        """
        precision = np.exp(-skill.astype(float))
        if precision.empty:
            return precision
        overlap = (herding * precision.sum() / (1 + (len(precision) - 1) * herding)
                   if herding > 0 else 0.0)
        raw = (precision * (precision - overlap)).clip(lower=0)
        if raw.sum() <= 0:
            return pd.Series(1.0 / len(precision), index=precision.index)
        return raw / raw.sum()

    @staticmethod
    def consensus(forecast: pd.Series, weight: pd.Series) -> tuple:
        """加权共识 (均值, 最高, 最低)。高低值只在有权重的人里取，与均值同口径。

        离群值不参与：MAD 修正 z 分数 |0.6745·(x − 中位数) / MAD| > 3.5(Iglewicz & Hoaglin)，
        小样本、非正态也适用；MAD 为 0(多数人给同一个数)时按同一文献改用平均绝对偏差 × 1.2533。
        """
        forecast = pd.to_numeric(forecast, errors='coerce')
        valid = forecast.notna() & (weight.reindex(forecast.index).fillna(0) > 0)
        if valid.sum() >= 3:
            deviation = (forecast[valid] - forecast[valid].median()).abs()
            scale = deviation.median() / 0.6745 if deviation.median() > 0 else deviation.mean() * 1.2533
            if scale > 0:
                valid &= (forecast - forecast[valid].median()).abs() / scale <= 3.5
        if not valid.any():
            return None, None, None
        value, share = forecast[valid], weight.reindex(forecast.index)[valid]
        return (round(float((value * share).sum() / share.sum()), 4),
                round(float(value.max()), 4), round(float(value.min()), 4))

    def _changed(self, row, base) -> bool:
        """row 相对基线 base 是否实质变化:任一比较键相对变动 > 容差(或基线缺失)。base=None 视为新增。
        文本列(如 currency)不等即变化。"""
        if base is None:
            return True
        for c in self.COMPARE_KEYS:
            if pd.isna(row[c]) and pd.isna(base[c]):   # 两侧都缺 → 相同
                continue
            if pd.isna(row[c]) or pd.isna(base[c]):    # 缺值与有值之间 → 变化(如股息率首次出现)
                return True
            if isinstance(row[c], str) or isinstance(base[c], str):
                if row[c] != base[c]:
                    return True
                continue
            a, b = float(row[c]), float(base[c])
            if abs(a - b) > abs(b) * self.COMPARE_TOL:
                return True  # 相对变化超阈值 → 实质变化
        return False

    def changelog(self, df: pd.DataFrame, data_source=None) -> pd.DataFrame:
        if df.empty:
            return df
        if data_source is None:
            from qteasy import QT_DATA_SOURCE
            data_source = QT_DATA_SOURCE
        ts_code = df['ts_code'].iloc[0]
        dirty = df.duplicated(self.PRIMARY_KEYS)   # 同一期给了多条是数据源自己的脏数据，留接口返回的第一条
        if dirty.any():
            warnings.warn(f'{self.TABLE} {ts_code}: {int(dirty.sum())} more rows for the same period, kept the first')
            df = df[~dirty]
        existing = data_source.read_security_data(self.TABLE, shares=ts_code, primary_key_in_index=False)
        if existing.empty:
            return df
        period_keys = [k for k in self.PRIMARY_KEYS if k not in ('ts_code', 'trade_date')]   # 定一期的列，各表不同
        if 'target_date' in period_keys:
            existing = existing.assign(target_date=pd.to_datetime(existing['target_date']))
        # 每期最后一整行；不能用 groupby().last()，它逐列取最后的非空值，会把更早行(如 IBES 的 gps)拼进来
        baseline = existing.sort_values('trade_date').groupby(period_keys).tail(1).set_index(period_keys)
        keep = []
        for _, row in df.iterrows():
            key = tuple(row[k] for k in period_keys)
            base = baseline.loc[key] if key in baseline.index else None
            keep.append(self._changed(row, base))
        return df[keep]

    def insert(self, df: pd.DataFrame, data_source=None) -> int:
        if data_source is None:
            from qteasy import QT_DATA_SOURCE
            data_source = QT_DATA_SOURCE
        df = self.changelog(df, data_source)
        if df.empty:
            return 0
        return data_source.update_table_data(self.TABLE, df, merge_type='update')


class UsEstimateDatabase(EstimateDatabase):
    """美股一致预期(FMP 源)：写入 us_estimates；build 在 fmpfuncs.us_estimates。"""
    TABLE = 'us_estimates'
    # 金额单位: 财报申报币种，与财报三表同口径，估值时再折算；FMP 行的币种为空，读取时 fill_currency 补
    # 精度: 无代码层截断, 精度由各数据源保证
    SCHEMA = {
        'ts_code':              'varchar',  # 美股代码, 无后缀, 例: 'AAPL'
        'trade_date':           'date',     # 快照日(美东时区), 例: '2025-07-25'
        'target_date':          'date',     # 预测目标期截止日(FMP 的 date, 原样), 例: '2025-09-27'
        'cumulative':           'int',      # FMP period: quarter 记 0, annual 记 1
        'period':               'varchar',  # 长短: Q 一季, H 半年, Y 全年; IBES 行按原文件的 FISCALP, FMP 行见 forecast_period, 定不了为空
        'currency':             'varchar',  # 币种, IBES 行为 IBES 给的 CURCODE, 例: 'USD' / 'TWD'; FMP 行为空(FMP 不给)
        'eps':                  'double',   # 每股, 均值, 例: 7.25
        'eps_high':             'double',   # 每股, 最高预测
        'eps_low':              'double',   # 每股, 最低预测
        'revenue':              'double',   # 总额, 营业收入均值, 例: 3.95e11
        'revenue_high':         'double',   # 总额, 最高预测
        'revenue_low':          'double',   # 总额, 最低预测
        'net_profit':           'double',   # 总额, 净利润均值, 例: 9.7e10
        'net_profit_high':      'double',   # 总额, 最高预测
        'net_profit_low':       'double',   # 总额, 最低预测
        'ebitda':               'double',   # 总额, EBITDA均值
        'ebitda_high':          'double',   # 总额, 最高预测
        'ebitda_low':           'double',   # 总额, 最低预测
        'ebit':                 'double',   # 总额, EBIT均值
        'ebit_high':            'double',   # 总额, 最高预测
        'ebit_low':             'double',   # 总额, 最低预测
        'sga_expense':          'double',   # 总额, 销售管理费用均值
        'sga_expense_high':     'double',   # 总额, 最高预测
        'sga_expense_low':      'double',   # 总额, 最低预测
        'target_price':         'double',   # 每股, 目标价均值, FMP 不提供, 永远 NULL(结构对齐)
        'dividend':             'double',   # %, 股息率均值, FMP 不提供, 永远 NULL(结构对齐)
        'num_analysts_eps':     'int',      # EPS 预测分析师数, 例: 15
        'num_analysts_revenue': 'int',      # 营收预测分析师数, 例: 12
        'gps':                  'double',   # 每股, GAAP EPS 均值, 只有 IBES 历史行有, FMP 不提供
        'split_factor':         'double',   # IBES 行 = later_factor F(快照日, 版本日], A、E; eps/gps 已乘回原始值, 接口原值 = eps/gps ÷ 本列; FMP 行为空
    }
    COLUMNS = list(SCHEMA)
    PRIMARY_KEYS = ['ts_code', 'trade_date', 'target_date', 'cumulative']
    # FMP 是接口原样：任一列有任何变化就记一条(change-log 无损，可还原每天的快照)
    COMPARE_KEYS = list(pd.Index(COLUMNS).difference(PRIMARY_KEYS, sort=False))
    COMPARE_TOL = 0


class HkEstimateDatabase(UsEstimateDatabase):
    """港股一致预期(FMP 源)：与 us_estimates 同结构，写入 hk_estimates。"""
    TABLE = 'hk_estimates'


class AFmpEstimateDatabase(UsEstimateDatabase):
    """A 股的 FMP 季度预期：与 us_estimates 同结构，写入 estimates_fmp；年度在 estimates(tushare 源)。"""
    TABLE = 'estimates_fmp'


class GlobalEstimateDatabase(UsEstimateDatabase):
    """全球(美港 A 以外)的 FMP 预期：us_estimates 中 FMP 给的列，写入 global_estimates。
    不存期别、币种：FMP 不给；目标价、股息率、gps、split_factor 是别的源才有的。"""
    TABLE = 'global_estimates'
    SCHEMA = {k: v for k, v in UsEstimateDatabase.SCHEMA.items()
              if k not in ('period', 'currency', 'target_price', 'dividend', 'gps', 'split_factor')}
    COLUMNS = list(SCHEMA)
    COMPARE_KEYS = list(pd.Index(COLUMNS).difference(UsEstimateDatabase.PRIMARY_KEYS, sort=False))


class AEstimateDatabase(EstimateDatabase):
    """A股券商一致预期(来源 tushare 的 report_rc)：结构 = us_estimates + dividend，写入表 estimates。

    去重/写入逻辑全继承 EstimateDatabase；本类只声明自己的 schema(datatables 与之对齐)。
    report_rc → estimates 的 build 在源模块 tsfuncs(对称于 fmpfuncs.us_estimates)。
    """
    TABLE = 'estimates'
    # 金额单位: CNY(元)
    SCHEMA = {
        'ts_code':              'varchar',  # A股代码, .SH/.SZ/.BJ 后缀, 例: '600111.SH'
        'trade_date':           'date',     # 观测日(研报日), 例: '2025-07-25'
        'fiscal_year':          'varchar',  # 财年, 同 report_rc.fiscal_year, 例: '2025'
        'target_period':        'varchar',  # 期别: 'Q1' / 'Q2' / 'Q3' / 'Y', 同 report_rc.period
        'cumulative':           'int',      # 1 年初累计, 同 report_rc 全为 1
        'target_date':          'date',     # 预测目标期末日(财报截止日), 例: '2025-12-31'
        'currency':             'varchar',  # 币种, 恒为 'CNY'(结构对齐)
        'eps':                  'double',   # 元/股, 均值, round(4), 例: 1.2345
        'eps_high':             'double',   # 元/股, 最高预测, round(4)
        'eps_low':              'double',   # 元/股, 最低预测, round(4)
        'revenue':              'double',   # 元 总额, 营业收入均值, round(4), 例: 1.23e10
        'revenue_high':         'double',   # 元 总额, 最高预测, round(4)
        'revenue_low':          'double',   # 元 总额, 最低预测, round(4)
        'net_profit':           'double',   # 元 总额, 净利润均值, round(4), 例: 2.34e9
        'net_profit_high':      'double',   # 元 总额, 最高预测, round(4)
        'net_profit_low':       'double',   # 元 总额, 最低预测, round(4)
        'ebitda':               'double',   # 预留, 永远 NULL(结构对齐)
        'ebitda_high':          'double',   # 预留, 永远 NULL(结构对齐)
        'ebitda_low':           'double',   # 预留, 永远 NULL(结构对齐)
        'ebit':                 'double',   # 预留, 永远 NULL(结构对齐)
        'ebit_high':            'double',   # 预留, 永远 NULL(结构对齐)
        'ebit_low':             'double',   # 预留, 永远 NULL(结构对齐)
        'sga_expense':          'double',   # 预留, 永远 NULL(结构对齐)
        'sga_expense_high':     'double',   # 预留, 永远 NULL(结构对齐)
        'sga_expense_low':      'double',   # 预留, 永远 NULL(结构对齐)
        'target_price':         'double',   # 元/股, 目标价均值, round(2), 例: 45.50
        'dividend':             'double',   # %, 股息率均值, round(4), 例: 1.2345
        'num_analysts_eps':     'int',      # EPS 预测机构数, 例: 8
        'num_analysts_revenue': 'int',      # 营收预测机构数, 例: 6
    }
    COLUMNS = list(SCHEMA)
    PRIMARY_KEYS = ['ts_code', 'trade_date', 'fiscal_year', 'target_period', 'cumulative']

    # report_rc.period → 期末日(A 股全部 12 月结年)
    _PERIOD_END  = {'Q1': '0331', 'Q2': '0630', 'Q3': '0930', 'Y': '1231'}
    # 法定披露截止日,按 target_date.month 区分;未来期没真实披露日时拿它兜底
    _DEADLINE_MD = {3: (0, '0430'), 6: (0, '0831'), 9: (0, '1031'), 12: (1, '0430')}
    _share_cache = {}   # ts_code -> DataFrame(trade_date, total_share 万股)

    @classmethod
    def _legal_deadline(cls, target_date, target_period):
        """该期法定披露截止日;真实 ann_date 缺(未来期)时作右端兜底。"""
        off, md = cls._DEADLINE_MD[target_date.month]
        return pd.Timestamp(f'{target_date.year + off}{md}')

    @staticmethod
    def _disclosure_map(ts_code, data_source):
        """该股各期末日 -> 最早披露日(业绩预告/快报/正式财报三者取最早)。

        这一天起该期的数字已经公开，之后发的预测不再是预测，共识到此为止；同时它也是打分
        窗口的边界：同一窗口内的研报掌握同样的信息，彼此才可比。
        """
        dates = []
        for table in ('forecast', 'express', 'income'):
            # income 同期多个版本全部读出，快报版的公告日也算披露
            df = data_source.read_security_data(table, shares=ts_code, primary_key_in_index=False)
            if df.empty:
                continue
            part = df[['end_date', 'ann_date']].dropna()
            part['end_date'] = pd.to_datetime(part['end_date'])
            part['ann_date'] = pd.to_datetime(part['ann_date'])
            # Qt 的预告/快报只会在 Qt-1 结束之后出；更早的(如年报里附带的下年预计)不是披露
            if table != 'income':
                part = part[part['ann_date'] > part['end_date'] - pd.DateOffset(months=3)]
            dates.append(part)
        if not dates:
            return {}
        return pd.concat(dates).groupby('end_date')['ann_date'].min().to_dict()

    # ── tushare 源转换：report_rc(各分析师单条预测) → 快照 → 继承的 changelog/insert ──
    def build(self, ts_code, data_source=None, start_date=None, end_date=None, stale_days=365) -> pd.DataFrame:
        """report_rc → 该股 estimates 稀疏 change-log,返回去重后的 df(不写库)。
        在 [start_date, end_date] 内每个研报日产一个共识快照,以"库内已有 + 本次累积"为基线,
        只保留相对上一版变化>1%的行(吸收汇率/单分析师噪声)。区间留空=全历史回放。
        返回 df 交由上层 channel 走正常管线写入(进度条按标的可见),不再内部偷偷写。
        """
        if data_source is None:
            from qteasy import QT_DATA_SOURCE
            data_source = QT_DATA_SOURCE
        rc = data_source.read_security_data('report_rc', shares=ts_code, primary_key_in_index=False, relabel=True)
        if rc.empty:
            return pd.DataFrame(columns=self.COLUMNS)
        rc = self._prepare(rc, ts_code, data_source)
        if rc.empty:
            return pd.DataFrame(columns=self.COLUMNS)
        rc['_authors'] = rc['author_name'].map(self._authors) if 'author_name' in rc else [[]] * len(rc)
        disc = self._disclosure_map(ts_code, data_source)  # 期末 -> 最早披露日(右端切用)
        graded = self._graded(rc, ts_code, data_source)    # 已揭晓的分数，按人展开
        shares = self._share_history(ts_code, data_source)  # 各交易日总股本，eps 换算用
        obs = rc['report_date_dt'].dropna()
        if start_date:
            obs = obs[obs >= pd.Timestamp(start_date)]
        if end_date:
            obs = obs[obs <= pd.Timestamp(end_date)]
        # 基线 = 库内已有(增量去重) + 本次累积(同股内逐观测日去重)
        baseline = {}
        existing = data_source.read_security_data(self.TABLE, shares=ts_code, primary_key_in_index=False)
        if not existing.empty:
            for _, r in existing.sort_values('trade_date').iterrows():
                baseline[(r['fiscal_year'], r['target_period'], r['cumulative'])] = r
        kept = []
        tables = {}                                        # 最近一次揭晓日 -> (能力分, 抱团度)
        for d in sorted(obs.unique()):
            day = pd.Timestamp(d)
            known = graded[graded['reveal'] < day] if not graded.empty else graded
            key = known['reveal'].max() if not known.empty else None
            if key not in tables:
                tables[key] = self._skill_tables(known)    # 能力只在有新结果揭晓时才变，按此缓存
            skill_of, herd = tables[key]
            snap = self._snapshot(rc, day, ts_code, stale_days, disc, skill_of, herd, shares)
            for _, row in snap.iterrows():
                key = (row['fiscal_year'], row['target_period'], row['cumulative'])
                if self._changed(row, baseline.get(key)):
                    kept.append(row.to_dict())
                    baseline[key] = row
        return pd.DataFrame(kept).reindex(columns=self.COLUMNS) if kept else pd.DataFrame(columns=self.COLUMNS)

    def refill(self, ts_code, data_source=None, start_date=None, end_date=None, stale_days=365) -> int:
        """一只股票:build 出去重 df 后写库(merge=update),返回写入行数。"""
        if data_source is None:
            from qteasy import QT_DATA_SOURCE
            data_source = QT_DATA_SOURCE
        df = self.build(ts_code, data_source, start_date, end_date, stale_days)
        if df.empty:
            return 0
        return data_source.update_table_data(self.TABLE, df, merge_type='update')

    def refill_many(self, symbols, start_date=None, end_date=None, step='refill', workers=None) -> int:
        """按股票清单多进程跑 refill 或 rescore，返回总行数。

        权重计算是 pandas 纯计算，线程受 GIL 只用一核，所以用进程池；子进程各自 import qteasy、各自建库连接。
        任一只失败不中断其余，跑完一起抛，不静默丢。清单为空直接返回。
        """
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import os
        from tqdm import tqdm
        symbols = list(symbols)
        if not symbols:
            return 0
        total, failed = 0, {}
        with ProcessPoolExecutor(max_workers=workers or max(1, (os.cpu_count() or 2) - 1)) as pool:
            jobs = {pool.submit(_estimates_in_process, type(self), step, code, start_date, end_date): code
                    for code in symbols}
            for job in tqdm(as_completed(jobs), total=len(jobs), desc=f'<{self.TABLE} {step}>', unit='stock'):
                try:
                    total += job.result() or 0
                except Exception as e:  # noqa: BLE001  记下继续
                    failed[jobs[job]] = repr(e)
        if failed:
            raise RuntimeError(f'{self.TABLE} {step} failed for {len(failed)} stocks: {failed}')
        return total

    @classmethod
    def _share_history(cls, ts_code, data_source):
        """该股历年总股本(万股)，取自本地 stock_indicator，按交易日升序；没有数据则空。

        点时态:历史预测要用【当时】的股本换算，送转股前后口径才不会错位。早先逐条调
        tushare daily_basic，全量重建时会打爆接口，改读本地表后零外部调用。
        """
        if ts_code in cls._share_cache:
            return cls._share_cache[ts_code]
        ind = data_source.read_security_data('stock_indicator', shares=ts_code, primary_key_in_index=False)
        if ind.empty:
            history = pd.DataFrame(columns=['trade_date', 'total_share', 'close'])
        else:
            history = ind[['trade_date', 'total_share', 'close']].copy()   # close：股息率与每股分红互换用
            history['trade_date'] = pd.to_datetime(history['trade_date'], errors='coerce')
            history['total_share'] = pd.to_numeric(history['total_share'], errors='coerce')
            history['close'] = pd.to_numeric(history['close'], errors='coerce')
            history = history.dropna().drop_duplicates('trade_date', keep='last').sort_values('trade_date')
        cls._share_cache[ts_code] = history
        return history

    def _prepare(self, rc, ts_code, data_source=None):
        """report_rc 明细 → 附 target_date/target_period 及派生数值列(营收/净利 万元→元)。

        数值按原样(年初累计)用，期别即 report_rc.period，与 income 的同期实际值口径一致。只保留金额，不在此算 eps：跨送转日时各研报的股本口径不同，
        逐条换算再加权会把新旧口径混在一起，eps 改由 _snapshot 用快照当日股本统一换算。
        """
        rc = rc.assign(target_date=pd.to_datetime(rc['fiscal_year'] + rc['period'].map(self._PERIOD_END)),
                       target_period=rc['period'])
        rc['report_date_dt'] = pd.to_datetime(rc['report_date'], errors='coerce')
        rc = rc[rc['report_date_dt'].notna()]
        if rc.empty:
            return rc
        rc['_row'] = rc.index                                  # 原始行号，merge_asof 会重排索引

        rc['_revenue']    = pd.to_numeric(rc['op_rt'], errors='coerce') * 1e4
        rc['_net_profit'] = pd.to_numeric(rc['np'],    errors='coerce') * 1e4
        rc['_yield']      = pd.to_numeric(rc['rd'], errors='coerce').where(lambda s: s > 0)   # 预测股息率(%)，0 即未给
        rc['_tp']         = rc[['max_price', 'min_price']].apply(
                                lambda c: pd.to_numeric(c, errors='coerce')).mean(axis=1)

        shares = self._share_history(ts_code, data_source) if data_source is not None else None
        if shares is None or shares.empty:
            rc['_shares'] = None
            rc['_dividend'] = None
            return rc
        merged = pd.merge_asof(rc.sort_values('report_date_dt'), shares,
                               left_on='report_date_dt', right_on='trade_date', direction='backward')
        merged['_shares'] = merged['total_share'] * 1e4              # 研报当日总股本(股)
        # 研报给的是股息率，各自按研报日股价算，不可直接平均：按研报【当日】收盘价折成每股分红(元)，
        # 共识后再按快照日股价换回股息率，价格口径统一到快照日
        merged['_dividend'] = merged['_yield'] / 100 * merged['close']
        # 少数研报只给每股收益不给金额：用研报【当日】股本折成金额，口径与其他条一致
        only_eps = merged['_net_profit'].isna() & merged['_shares'].notna()
        merged.loc[only_eps, '_net_profit'] = (
            pd.to_numeric(merged.loc[only_eps, 'eps'], errors='coerce') * merged.loc[only_eps, '_shares'])
        return merged.drop(columns=['trade_date', 'total_share', 'close'])

    @staticmethod
    def _mhl(s):
        s = pd.to_numeric(s, errors='coerce').dropna()
        return (None, None, None) if s.empty else (
            round(float(s.mean()), 4), round(float(s.max()), 4), round(float(s.min()), 4))

    # ── 打分：把每条研报的准确度写回 report_rc，供 build 加权时取用 ──
    METRIC_SCORES = {'_net_profit': 'score_np', '_revenue': 'score_op_rt'}

    @staticmethod
    def _actuals(ts_code, data_source):
        """各期实际值与揭晓日：index=期末日，列 _net_profit/_revenue/reveal。

        实际值取正式财报【首次发布】的版本，揭晓日即该次公告日——分数只有过了这一天才允许使用，
        否则历史回放会用到当时还不知道的信息。income 同期存有多个版本，这里读全部版本自行挑：
        ann_date 最晚的是正式报告(早于它的是快报/初步数) → 其中 ann_date = f_ann_date 的是首次发布
        (f_ann_date 更晚的是公司日后的修订) → 同一天多条时优先 update_flag=1(tushare 补全过的)。
        """
        inc = data_source.read_security_data('income', shares=ts_code, primary_key_in_index=False)
        if inc.empty:
            return pd.DataFrame(columns=['_net_profit', '_revenue', 'reveal'])
        inc = inc.copy()
        for column in ('end_date', 'ann_date', 'f_ann_date'):
            inc[column] = pd.to_datetime(inc[column], errors='coerce')
        if 'report_type' in inc.columns:
            merged = inc[inc['report_type'].astype(str) == '1']       # 1 = 合并报表
            inc = merged if not merged.empty else inc
        inc = inc.dropna(subset=['end_date', 'ann_date'])
        official = inc[inc['ann_date'] == inc.groupby('end_date')['ann_date'].transform('max')]
        official = official.assign(_restated=official['f_ann_date'] != official['ann_date'],
                                   _flag=official['update_flag'].astype(str))
        official = official.sort_values(['end_date', '_restated', 'f_ann_date', '_flag'],
                                        ascending=[True, True, True, False])
        first = official.groupby('end_date').first()
        actual = pd.DataFrame({
            '_net_profit': pd.to_numeric(first.get('n_income_attr_p'), errors='coerce'),
            '_revenue': pd.to_numeric(first.get('revenue'), errors='coerce'),
            'reveal': first['ann_date'],
        })
        return actual[actual['reveal'].notna()]

    def rescore(self, ts_code, data_source=None, start_date=None, end_date=None) -> int:
        """给该股研报打分并写回 report_rc 的 score_* 列，返回写回行数。

        分数只给"该期尚未披露任何信息"时发出的预测：预告或快报一出，后续预测等于抄答案。
        同一披露窗口内每家机构取最新一条参与比较，窗口内不足 2 条则整窗不打分。

        start_date/end_date 限定【实际值揭晓日】(正式财报公告日)：只重写该区间内揭晓的期对应的行，
        其余行一概不碰；留空则全部重写。研报始终整只读入——若按研报日截断，被切开的窗口会少掉
        比较对象，算出的分数就会错，并覆盖掉原本正确的值。
        """
        if data_source is None:
            from qteasy import QT_DATA_SOURCE
            data_source = QT_DATA_SOURCE
        raw = data_source.read_security_data('report_rc', shares=ts_code, primary_key_in_index=False)   # 不 relabel：分数按原行写回
        if raw.empty:
            return 0
        rc = self._prepare(raw.copy(), ts_code, data_source)
        actual = self._actuals(ts_code, data_source)
        disc = self._disclosure_map(ts_code, data_source)
        if rc.empty or actual.empty or not disc:
            return 0

        revealed = actual['reveal']
        if start_date is not None:
            revealed = revealed[revealed >= pd.Timestamp(start_date)]
        if end_date is not None:
            revealed = revealed[revealed <= pd.Timestamp(end_date)]
        targets = revealed.index
        rows = rc.loc[rc['target_date'].isin(targets), '_row']           # 需要重写的 raw 行号
        if rows.empty:
            return 0

        bounds = pd.DatetimeIndex(sorted(set(disc.values())))
        rc['_window'] = bounds[bounds.searchsorted(rc['report_date_dt'], side='right') - 1].where(
            rc['report_date_dt'] >= bounds[0])
        rc['_cutoff'] = rc['target_date'].map(disc)                   # 该期最早披露日
        live = rc[rc['_cutoff'].notna() & (rc['report_date_dt'] < rc['_cutoff'])
                  & rc['_window'].notna()]
        usable = live[live['target_date'].isin(targets)]
        for column, score_column in self.METRIC_SCORES.items():
            if score_column not in raw.columns:
                raw[score_column] = np.nan
            raw.loc[rows, score_column] = np.nan
            for _, group in usable.groupby(['target_date', 'target_period', '_window']):
                target = group['target_date'].iloc[0]
                latest = group.sort_values('report_date_dt').groupby('org_name').last()
                value = self.score(latest.set_index('_row')[column], actual.loc[target, column])
                if value.empty:
                    continue
                raw.loc[value.index, score_column] = value.values   # _row 即 raw 的行号
        return data_source.update_table_data('report_rc', raw.loc[rows], merge_type='update')

    def _graded(self, rc, ts_code, data_source):
        """已打分的研报 → 按作者展开的长表：analyst/score/bias/period/reveal/metric。

        bias 是带符号的偏离(log 预测/实际)，用来量化抱团；reveal 是该期正式财报的公告日，
        分数过了这天才可用。report_rc 尚未打分(score 列全空)时返回空表，共识退化为等权。
        """
        columns = ['analyst', 'score', 'bias', 'period', 'reveal', 'metric']
        actual = self._actuals(ts_code, data_source)
        disc = self._disclosure_map(ts_code, data_source)
        if actual.empty or not disc:
            return pd.DataFrame(columns=columns)
        bounds = pd.DatetimeIndex(sorted(set(disc.values())))
        window = pd.Series(bounds[bounds.searchsorted(rc['report_date_dt'], side='right') - 1],
                           index=rc.index).where(rc['report_date_dt'] >= bounds[0])
        parts = []
        for column, score_column in self.METRIC_SCORES.items():
            if score_column not in rc.columns:
                continue
            scored = rc[pd.to_numeric(rc[score_column], errors='coerce').notna()
                        & rc['target_date'].isin(actual.index)]
            if scored.empty:
                continue
            truth = actual.loc[scored['target_date'], column].values
            forecast = pd.to_numeric(scored[column], errors='coerce').values
            with np.errstate(divide='ignore', invalid='ignore'):
                bias = np.log(np.where((forecast > 0) & (truth > 0), forecast / truth, np.nan))
            part = pd.DataFrame({
                'analyst': scored['_authors'].values,
                'score': pd.to_numeric(scored[score_column], errors='coerce').values,
                'bias': bias,
                # 抱团度要在同一批信息条件下比较，所以按"目标期 + 所在披露窗口"分组
                'period': scored['target_date'].astype(str).values + '|'
                          + window[scored.index].astype(str).values,
                'reveal': actual.loc[scored['target_date'], 'reveal'].values,
                'metric': score_column,
            })
            parts.append(part.explode('analyst').dropna(subset=['analyst']))
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)

    def _skill_tables(self, graded):
        """已揭晓的分数 → ({指标: 各分析师能力分}, {指标: 抱团度})。空表则都为空，等权。"""
        skill_of, herd = {}, {}
        if graded.empty:
            return skill_of, herd
        for metric, part in graded.groupby('metric'):
            skill_of[metric] = self.skill(part)
            herd[metric] = self.herding(part.dropna(subset=['bias']))
        return skill_of, herd

    @staticmethod
    def _authors(name):
        """作者栏 → 作者列表。一份研报常由多人署名，分数与权重按人计。"""
        import re
        if not isinstance(name, str) or not name.strip():
            return []
        return [a for a in re.split(r'[、,，;；/\\|]+|\s{1,}', name.strip()) if a]

    def _metric_weights(self, group, score_column, skill_of, herd):
        """某指标在该组内的权重：机构 → 其作者能力分的均值 → 基类权重公式。

        score_column 只用来区分指标(净利润/营收各有各的分数与权重)，能力分已按该指标算好。
        """
        if score_column not in skill_of or skill_of[score_column].empty:
            return pd.Series(1.0 / len(group), index=group.index)
        table = skill_of[score_column]
        skill = pd.Series(
            [float(np.mean([table.get(a, 0.0) for a in authors])) if authors else 0.0
             for authors in group['_authors']], index=group.index)
        return self.weights(skill, herd.get(score_column, 0.0))

    @staticmethod
    def _shares_at(shares, day):
        """快照当日(或之前最近交易日)的总股本，单位股；查不到返回 None。"""
        if shares is None or shares.empty:
            return None
        position = shares['trade_date'].searchsorted(day, side='right') - 1
        if position < 0:
            return None
        return float(shares['total_share'].iloc[position]) * 1e4

    @staticmethod
    def _close_at(shares, day):
        """快照当日(或之前最近交易日)的收盘价；查不到返回 None。"""
        if shares is None or shares.empty:
            return None
        position = shares['trade_date'].searchsorted(day, side='right') - 1
        return float(shares['close'].iloc[position]) if position >= 0 else None

    def _snapshot(self, rc, obs_date, ts_code, stale_days, disc=None, skill_of=None, herd=None,
                  shares=None):
        """obs_date 这天的共识快照(每机构取≤该日最新预测) → df(列对齐 self.COLUMNS)。

        窗口左端 = 该股最近一次披露日(任一期的预告/快报/财报最早者)：披露后信息更新，之前的研报不再参与，
        与打分窗口同一口径；没有披露记录时退到 stale_days。
        只保留 obs_date < 该期披露日(缺则法定截止)的期:已披露=实际,不再算预期。
        共识按分析师历史准确度加权；skill_of/herd 由 build 按"当日已揭晓"的分数算好传入，
        不传则退化为等权(即简单平均)。
        """
        skill_of, herd = skill_of or {}, herd or {}
        disc = disc or {}
        since = [d for d in disc.values() if d <= obs_date]
        left = max(since) if since else obs_date - pd.Timedelta(days=stale_days)
        win = rc[(rc['report_date_dt'] <= obs_date) & (rc['report_date_dt'] >= left)]
        if win.empty:
            return pd.DataFrame(columns=self.COLUMNS)
        latest = (win.sort_values('report_date_dt')
                     .groupby(['org_name', 'target_date', 'target_period'], as_index=False).last())
        rows = []
        for (tdate, tp), g in latest.groupby(['target_date', 'target_period']):
            expiry = disc.get(tdate) or self._legal_deadline(tdate, tp)
            if obs_date >= expiry:        # 该期实际已披露 → 共识失效,右开不含
                continue
            # 每个指标只在给了该值的机构里算权重再加权：抱团扣减在子集内做，不会被不给该值的机构挤成 0
            def agg(values, score_column):
                values = pd.to_numeric(values, errors='coerce')
                given = g[values.notna()]
                if given.empty:
                    return None, None, None
                return self.consensus(values[given.index], self._metric_weights(given, score_column, skill_of, herd))

            np_m,  np_h,  np_l  = agg(g['_net_profit'], 'score_np')
            rev_m, rev_h, rev_l = agg(g['_revenue'], 'score_op_rt')
            if np_m is None and rev_m is None:                        # 该期无可用预测
                continue
            # eps 由共识净利润除以【快照当日】股本派生：送转前后各研报的股本口径不同，
            # 逐条换算再加权会混口径，统一用当日股本换算，送转日干净地跳一次
            base = self._shares_at(shares, obs_date)
            eps_m, eps_h, eps_l = ((round(v / base, 4) if v is not None else None)
                                   for v in (np_m, np_h, np_l)) if base else (None, None, None)
            # 目标价、每股分红都是每股值，送转后旧研报的口径会失真，按股本比例折到当日再加权
            target = pd.to_numeric(g['_tp'], errors='coerce')
            dps = pd.to_numeric(g['_dividend'], errors='coerce')
            if base and '_shares' in g:
                ratio = pd.to_numeric(g['_shares'], errors='coerce') / base
                target, dps = target * ratio, dps * ratio
            tp_v, _, _ = agg(target, 'score_np')
            dps_v, _, _ = agg(dps, 'score_np')   # 每股分红(元)
            close = self._close_at(shares, obs_date)
            dv_v = dps_v / close * 100 if dps_v is not None and close else None            # 按快照日股价换回股息率(%)
            rows.append({
                'ts_code': ts_code, 'trade_date': obs_date.normalize(),
                'target_date': tdate, 'fiscal_year': str(tdate.year), 'target_period': tp, 'cumulative': 1,
                'currency': 'CNY',
                'eps': eps_m, 'eps_high': eps_h, 'eps_low': eps_l,
                'revenue': rev_m, 'revenue_high': rev_h, 'revenue_low': rev_l,
                'net_profit': np_m, 'net_profit_high': np_h, 'net_profit_low': np_l,
                'target_price': round(tp_v, 2) if tp_v is not None else None,
                'dividend': round(dv_v, 4) if dv_v is not None else None,
                'num_analysts_eps': int(pd.to_numeric(g['_net_profit'], errors='coerce').notna().sum()),
                'num_analysts_revenue': int(pd.to_numeric(g['_revenue'], errors='coerce').notna().sum()),
            })
        return pd.DataFrame(rows).reindex(columns=self.COLUMNS)


def _estimates_in_process(cls, step, ts_code, start_date, end_date):
    """子进程入口(模块级才能被 spawn 调用)：用子进程自己的 QT_DATA_SOURCE 算一只股票并写库。"""
    from qteasy import QT_DATA_SOURCE
    db = cls()
    if step == 'rescore':
        return db.rescore(ts_code, QT_DATA_SOURCE, start_date=start_date, end_date=end_date)
    return db.refill(ts_code, QT_DATA_SOURCE, start_date=start_date, end_date=end_date)
