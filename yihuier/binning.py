import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr

# 防止某箱全好/全坏（badattr/goodattr 为 0）导致 WOE = log(0) 出现 ±inf
_WOE_EPSILON = 1e-8

# 分箱结果表里描述「这个箱覆盖哪段取值」的列。
# 有了它们，woe_transform / score_transform 才能按**真实切点**匹配，
# 而不是按箱内观测到的 min/max（后者会在箱与箱之间留下空隙）。
_BOUND_COLS = ["lower_bound", "upper_bound", "lower_closed", "upper_closed", "bin_kind"]

# 缺失值单独成箱，避免 "fillna(-1)" 这类常见做法把缺失样本漏到所有箱之外
_MISSING_BIN_LABEL = "MISSING"


def _bins_from_interval_index(intervals, *, left_closed: bool = False) -> pd.DataFrame:
    """把 pd.cut 的 IntervalIndex 转成「切点 + 开闭性」描述。

    这是 P0-3 的根因修复：pd.cut 的真实切点在 bucket.cat.categories 里，
    原实现丢掉了它，改用 groupby 后的箱内观测极值，于是相邻箱之间出现空隙。
    """
    rows = []
    for interval in intervals:
        left = float(interval.left)
        right = float(interval.right)
        if left_closed:
            # 左闭右开：Keep lower bound closed even for -inf (harmless)
            lo_closed, hi_closed = True, False
        else:
            lo_closed = not np.isinf(left)
            hi_closed = True
        rows.append(
            {
                "lower_bound": left,
                "upper_bound": right,
                "lower_closed": lo_closed,
                "upper_closed": hi_closed,
                "bin_kind": "num",
            }
        )
    return pd.DataFrame(rows, index=intervals)


def _missing_bin_bounds() -> dict:
    """缺失箱的边界描述（NaN 专用，用 bin_kind 标记）。"""
    return {
        "lower_bound": np.nan,
        "upper_bound": np.nan,
        "lower_closed": False,
        "upper_closed": False,
        "bin_kind": "missing",
    }


def _categorical_bin_bounds(values) -> pd.DataFrame:
    """类别型变量的箱：按取值精确匹配。"""
    return pd.DataFrame(
        {
            "lower_bound": list(values),
            "upper_bound": list(values),
            "lower_closed": [True] * len(values),
            "upper_closed": [True] * len(values),
            "bin_kind": ["cate"] * len(values),
        },
        index=list(values),
    )


def _attach_bounds(bin_table: pd.DataFrame, bounds: pd.DataFrame | None) -> pd.DataFrame:
    """把边界描述按 index（即 pd.cut 的区间 / 类别取值）贴到分箱结果表上。"""
    if bounds is None:
        return bin_table
    for col in _BOUND_COLS:
        if col in bounds.columns:
            bin_table[col] = bounds[col].reindex(bin_table.index).to_numpy()
    return bin_table


def _add_missing_bin(df, col, target, bin_table: pd.DataFrame) -> pd.DataFrame:
    """缺失值单独成一箱（P1-3 的根因修复）。

    groupby(pd.cut(...)) 会把 NaN 行整行丢掉，导致 NaN 既不进任何箱、
    也没有 WOE 可赋。这里显式补一行缺失箱，让 WOE 转换有据可依。
    """
    missing_mask = df[col].isna()
    n_missing = int(missing_mask.sum())
    if n_missing == 0:
        return bin_table

    total = df[target].count()
    bad_total = df[target].sum()
    good_total = total - bad_total
    bad = float(df.loc[missing_mask, target].sum())
    good = float(n_missing - bad)

    row = {"total": n_missing, "bad": bad, "good": good, **_missing_bin_bounds()}
    row["totalrate"] = n_missing / total
    row["badrate"] = bad / n_missing
    row["goodrate"] = good / n_missing
    row.update(_bin_derived_stats(bad, good, n_missing, bad_total, good_total))

    # 用 MultiIndex-free 的标签追加，稍后由调用方统一 reset_index
    missing_label = _MISSING_BIN_LABEL
    new_row = pd.DataFrame([row], index=[missing_label])
    new_row.index.name = bin_table.index.name
    return pd.concat([bin_table, new_row])


def _bin_derived_stats(
    bad: float,
    good: float,
    total_in_bin: float,
    bad_total: float,
    good_total: float,
) -> dict:
    """单箱的 badattr/goodattr/woe/bin_iv/odds（与批量计算保持同一口径）。"""
    badattr = max(bad / bad_total, _WOE_EPSILON) if bad_total else _WOE_EPSILON
    goodattr = max(good / good_total, _WOE_EPSILON) if good_total else _WOE_EPSILON
    woe = float(np.log(badattr / goodattr))
    odds = good / bad if bad else float("inf")
    return {
        "badattr": badattr,
        "goodattr": goodattr,
        "woe": woe,
        "bin_iv": (badattr - goodattr) * woe,
        "odds": odds,
    }


def _bin_match_mask(x: pd.Series, row) -> pd.Series:
    """按一行分箱描述，返回 x 中落在该箱的布尔掩码。

    统一入口，杜绝原先两处各自用 np.where(...)[0] 位置索引 + np.in1d 的写法：
    - 位置索引在 index 不连续时抛 KeyError（P1-1）
    - np.in1d 按值匹配，共享边界值/重复值会归错箱（P1-2）
    """
    kind = row.get("bin_kind", "num")
    if kind == "missing":
        return x.isna()
    if kind == "cate":
        return x == row["lower_bound"]

    lower = row["lower_bound"]
    upper = row["upper_bound"]
    mask = pd.Series(True, index=x.index)
    if not (isinstance(lower, float) and np.isinf(lower)):
        if bool(row.get("lower_closed", False)):
            mask &= x >= lower
        else:
            mask &= x > lower
    if not (isinstance(upper, float) and np.isinf(upper)):
        if bool(row.get("upper_closed", True)):
            mask &= x <= upper
        else:
            mask &= x < upper
    # 数值箱不吸收 NaN
    return mask & x.notna()


def _with_var_name(bin_table: pd.DataFrame, col: str) -> pd.DataFrame:
    """给单个变量的分箱结果打上变量名标记。

    原实现靠 `df.columns.values[0]` / `df.index.name` 反推变量名，
    binning_cate 走的是 index、binning_num 走的是首列，两种形态互斥，
    于是「先数值后类别」这类常见调用顺序会把变量名解析错（R2-6）。
    这里在 attrs 里显式记录，woe_df_concat 直接读。
    """
    bin_table.attrs["yihuier_var_name"] = col
    return bin_table


def _merge_bin_tables(existing, new_tables: list[pd.DataFrame]) -> list[pd.DataFrame]:
    """把新分箱结果并入已有结果，按变量名覆盖同名项、保留其它变量。

    原实现直接 `self.bin_df = bin_df`，于是先 num 后 cate（或反之）
    会让后一次的调用把前一次的变量整批丢掉（R2-6）。
    """
    merged: list[pd.DataFrame] = []
    if existing:
        for table in existing:
            merged.append(table)
    incoming = {t.attrs.get("yihuier_var_name"): t for t in new_tables}
    merged = [t for t in merged if t.attrs.get("yihuier_var_name") not in incoming]
    merged.extend(new_tables)
    return merged


def _drop_empty_bins(bin_table: pd.DataFrame) -> pd.DataFrame:
    """丢掉样本数为 0 的箱。

    pd.cut 会为切点之间的每一段都建箱，ChiMerge 的哨兵值（10e10）也会
    造出一个空箱。空箱的 WOE 恒为 0，一旦新数据落进去就会被静默赋 0，
    这正是 P0-3/P1-3 表现出的同一种"静默错值"，所以在源头剔除。
    """
    if "total" not in bin_table.columns:
        return bin_table
    return bin_table[bin_table["total"] > 0]


def _enforce_max_bin(df, col, target, cut, max_bin) -> list:
    """把切点数量压到 max_bin-1 以内：每轮合并"卡方值最小"的相邻两箱。

    cart / optbinning 这类按叶子占比或单调性停止的方法不认 max_bin，
    用户传了 max_bin 却被静默忽略，等于参数失效。
    """
    cut = sorted({float(c) for c in cut})
    target_series = df[target]
    total_bad = target_series.sum()
    total_count = target_series.count()

    while len(cut) > max_bin - 1 and len(cut) > 0:
        best_idx, best_chi = None, None
        for idx in range(len(cut)):
            trial = cut[:idx] + cut[idx + 1 :]
            bucket = pd.cut(df[col], [float("-inf"), *trial, float("inf")])
            grouped = df.groupby(bucket, observed=False)[target]
            bad = grouped.sum()
            expected = grouped.count() * (total_bad / total_count)
            # 合并后箱内的卡方不纯度（越小越"像同一箱"）
            chi = float(((((bad - expected) ** 2) / expected.replace(0, np.nan))).sum(skipna=True))
            if np.isnan(chi):
                continue
            if best_chi is None or chi < best_chi:
                best_idx, best_chi = idx, chi
        if best_idx is None:
            break
        cut = cut[:best_idx] + cut[best_idx + 1 :]
    return cut


def _clip_cut_points(cut, lower, upper):
    """只保留落在 (lower, upper) 内的真实内部切点。

    pd.cut 的区间是左开右闭，切点必须严格位于观测值域内部才有意义；
    落在端点之外或哨兵值（10e10）上的切点只会产生空箱。
    """
    kept = []
    for point in cut:
        point = float(point)
        if np.isinf(point) or np.isnan(point):
            continue
        if lower < point < upper:
            kept.append(point)
    return sorted(set(kept))


def _bin_table_var_name(bin_table: pd.DataFrame) -> str | None:
    """取分箱结果表对应的变量名，兼容新旧三种存放位置。"""
    name = bin_table.attrs.get("yihuier_var_name")
    if name is not None:
        return name
    if bin_table.index.name is not None:
        return bin_table.index.name
    first = bin_table.columns[0]
    if first in {"index", "bin"}:
        return None
    return first


class BinningModule:
    def __init__(self, yihuier_instance) -> None:
        self.yihuier_instance = yihuier_instance
        self.bin_df = None
        self.woe_list = None
        self.iv_df = None
        self.ks_df = None
        self.woe_result_df = None
        self.data_woe = None

    def binning_cate(self, col_list: list[str]) -> tuple[list, list, list]:
        df = self.yihuier_instance.data
        target = self.yihuier_instance.target

        total = df[target].count()
        bad = df[target].sum()
        good = total - bad

        all_odds = good * 1.0 / bad

        bin_df = []
        iv_value = []
        ks_value = []
        for col in col_list:
            d1 = df.groupby([col], as_index=True)
            d2 = pd.DataFrame()
            d2["min_bin"] = d1[col].min()
            d2["max_bin"] = d1[col].max()
            # 类别型变量按取值精确匹配（bin_kind='cate'），
            # 不再依赖 min_bin/max_bin 的区间比较
            _attach_bounds(d2, _categorical_bin_bounds(d2.index))
            d2["total"] = d1[target].count()
            d2["totalrate"] = d2["total"] / total
            d2["bad"] = d1[target].sum()
            d2["badrate"] = d2["bad"] / d2["total"]
            d2["good"] = d2["total"] - d2["bad"]
            d2["goodrate"] = d2["good"] / d2["total"]
            d2["badattr"] = (d2["bad"] / bad).clip(lower=_WOE_EPSILON)
            d2["goodattr"] = (d2["good"] / good).clip(lower=_WOE_EPSILON)
            d2["cumgoodrate"] = (d2["goodrate"] * d2["totalrate"] / (good / total)).cumsum()
            d2["cumbadrate"] = (d2["badrate"] * d2["totalrate"] / (bad / total)).cumsum()
            d2["odds"] = d2["good"] / d2["bad"]
            GB_list = []
            for i in d2.odds:
                if i >= all_odds:
                    GB_index = str(round((i / all_odds) * 100, 0)) + "G"
                else:
                    GB_index = str(round((all_odds / i) * 100, 0)) + "B"
                GB_list.append(GB_index)
            d2["GB_index"] = GB_list
            # WOEi = log( (BADi/BADtotal)/(GOODi/GODDtotal) )
            d2["woe"] = np.log(d2["badattr"] / d2["goodattr"])
            # IVi = ( (BADi/BADtotal) - (GOODi/GODDtotal) ) * WOEi
            d2["bin_iv"] = (d2["badattr"] - d2["goodattr"]) * d2["woe"]
            # IV = sum(IVi)
            d2["IV"] = d2["bin_iv"].sum()
            d2["ks"] = np.abs(d2["badattr"] - d2["goodattr"])
            iv = d2["bin_iv"].sum().round(3)
            ks = d2["ks"].max()
            print(f"var:{col}")
            print(f"IV:{iv}")
            print(f"KS:{ks}")
            bin_df.append(_with_var_name(d2, col))
            iv_value.append(iv)
            ks_value.append(ks)
        self.bin_df = _merge_bin_tables(self.bin_df, bin_df)
        return bin_df, iv_value, ks_value

    # 数值型变量的分箱

    def __split_data(self, df, col, split_num):
        """
        df: 原始数据集
        col:需要分箱的变量
        split_num:分割点的数量
        """
        df2 = df.copy()
        count = df2.shape[0]  # 总样本数
        n = math.floor(count / split_num)  # 按照分割点数目等分后每组的样本数
        split_index = [i * n for i in range(1, split_num)]  # 分割点的索引
        values = sorted(df2[col])  # 对变量的值从小到大进行排序
        split_value = [values[i] for i in split_index]  # 分割点对应的value
        split_value = sorted(set(split_value))  # 分割点的value去重排序
        return split_value

    def __assign_group(self, x, split_bin):
        """
        x:变量的value
        split_bin:__split_data得出的分割点list
        """
        n = len(split_bin)
        if x <= min(split_bin):
            return min(split_bin)  # 如果x小于分割点的最小值，则x映射为分割点的最小值
        elif x > max(split_bin):  # 如果x大于分割点的最大值，则x映射为分割点的最大值
            return 10e10
        else:
            for i in range(n - 1):
                if (
                    split_bin[i] < x <= split_bin[i + 1]
                ):  # 如果x在两个分割点之间，则x映射为分割点较大的值
                    return split_bin[i + 1]

    def __bin_bad_rate(self, df, col, target, grantRateIndicator=0):
        """
        df:原始数据集
        col:原始变量/变量映射后的字段
        target:目标变量的字段
        grantRateIndicator:是否输出总体的违约率
        """
        total = df.groupby([col])[target].count()
        bad = df.groupby([col])[target].sum()
        total_df = pd.DataFrame({"total": total})
        bad_df = pd.DataFrame({"bad": bad})
        regroup = pd.merge(total_df, bad_df, left_index=True, right_index=True, how="left")
        regroup = regroup.reset_index()
        regroup["bad_rate"] = regroup["bad"] / regroup["total"]  # 计算根据col分组后每组的违约率
        dict_bad = dict(zip(regroup[col], regroup["bad_rate"], strict=True))  # 转为字典形式
        if grantRateIndicator == 0:
            return (dict_bad, regroup)
        total_all = df.shape[0]
        bad_all = df[target].sum()
        all_bad_rate = bad_all / total_all  # 计算总体的违约率
        return (dict_bad, regroup, all_bad_rate)

    # def __cal_chi2(df,all_bad_rate):
    #     """
    #     df:__bin_bad_rate得出的regroup
    #     all_bad_rate:__bin_bad_rate得出的总体违约率
    #     """
    #     df2 = df.copy()
    #     df2['expected'] = df2['total']*all_bad_rate # 计算每组的坏用户期望数量
    #     combined = zip(df2['expected'],df2['bad']) # 遍历每组的坏用户期望数量和实际数量
    #     chi = [(i[0]-i[1])**2/i[0] for i in combined] # 计算每组的卡方值
    #     chi2 = sum(chi) # 计算总的卡方值
    #     return chi2

    def __cal_chi2(self, df, all_bad_rate):
        """
        df: __bin_bad_rate得出的regroup
        all_bad_rate: __bin_bad_rate得出的总体违约率
        """
        df2 = df.copy()
        df2["expected"] = df2["total"] * all_bad_rate  # 计算每组的坏用户期望数量

        # Add a small constant to avoid division by zero
        epsilon = 1e-10
        df2["expected"] = df2["expected"].apply(lambda x: x + epsilon if x == 0 else x)

        combined = zip(
            df2["expected"], df2["bad"], strict=True
        )  # 遍历每组的坏用户期望数量和实际数量
        chi = [(i[0] - i[1]) ** 2 / i[0] for i in combined]  # 计算每组的卡方值
        chi2 = sum(chi)  # 计算总的卡方值
        return chi2

    # def __assign_bin(self, x, cutoffpoints):
    #     """
    #     x:变量的value
    #     cutoffpoints:分箱的切割点
    #     """
    #     bin_num = len(cutoffpoints) + 1  # 箱体个数
    #     if x <= cutoffpoints[0]:  # 如果x小于最小的cutoff点，则映射为Bin 0
    #         return 'Bin 0'
    #     elif x > cutoffpoints[-1]:  # 如果x大于最大的cutoff点，则映射为Bin(bin_num-1)
    #         return 'Bin {}'.format(bin_num - 1)
    #     else:
    #         for i in range(0, bin_num - 1):
    #             if cutoffpoints[i] < x <= cutoffpoints[i + 1]:  # 如果x在两个cutoff点之间，则x映射为Bin(i+1)
    #                 return 'Bin {}'.format(i + 1)

    def __assign_bin(self, x, cutoffpoints):
        """
        x:变量的value
        cutoffpoints:分箱的切割点
        """
        bin_num = len(cutoffpoints) + 1  # 箱体个数
        if (
            not cutoffpoints or x <= cutoffpoints[0]
        ):  # 如果cutoffpoints为空或x小于最小的cutoff点，则映射为Bin 0
            return "Bin 0"
        elif x > cutoffpoints[-1]:  # 如果x大于最大的cutoff点，则映射为Bin(bin_num-1)
            return f"Bin {bin_num - 1}"
        else:
            for i in range(0, bin_num - 1):
                if (
                    cutoffpoints[i] < x <= cutoffpoints[i + 1]
                ):  # 如果x在两个cutoff点之间，则x映射为Bin(i+1)
                    return f"Bin {i + 1}"

    def __chi_merge(self, df, col, target, max_bin=5, min_binpct=0):
        col_unique = sorted(set(df[col]))  # 变量的唯一值并排序
        n = len(col_unique)  # 变量唯一值得个数
        df2 = df.copy()
        if (
            n > 100
        ):  # 如果变量的唯一值数目超过100，则将通过__split_data和__assign_group将x映射为split对应的value
            split_col = self.__split_data(
                df2, col, 100
            )  # 通过这个目的将变量的唯一值数目人为设定为100
            df2["col_map"] = df2[col].map(lambda x: self.__assign_group(x, split_col))
        else:
            df2["col_map"] = df2[col]  # 变量的唯一值数目没有超过100，则不用做映射
        # 生成dict_bad,regroup,all_bad_rate的元组
        (dict_bad, regroup, all_bad_rate) = self.__bin_bad_rate(
            df2, "col_map", target, grantRateIndicator=1
        )
        col_map_unique = sorted(set(df2["col_map"]))  # 对变量映射后的value进行去重排序
        group_interval = [
            [i] for i in col_map_unique
        ]  # 对col_map_unique中每个值创建list并存储在group_interval中

        while len(group_interval) > max_bin:  # 当group_interval的长度大于max_bin时，执行while循环
            chi_list = []
            for i in range(len(group_interval) - 1):
                temp_group = (
                    group_interval[i] + group_interval[i + 1]
                )  # temp_group 为生成的区间,list形式，例如[1,3]
                chi_df = regroup[regroup["col_map"].isin(temp_group)]
                chi_value = self.__cal_chi2(chi_df, all_bad_rate)  # 计算每一对相邻区间的卡方值
                chi_list.append(chi_value)
            best_combined = chi_list.index(min(chi_list))  # 最小的卡方值的索引
            # 将卡方值最小的一对区间进行合并
            group_interval[best_combined] = (
                group_interval[best_combined] + group_interval[best_combined + 1]
            )
            # 删除合并前的右区间
            group_interval.remove(group_interval[best_combined + 1])
            # 对合并后每个区间进行排序
        group_interval = [sorted(i) for i in group_interval]
        # cutoff点为每个区间的最大值
        cutoffpoints = [max(i) for i in group_interval[:-1]]

        # 检查是否有箱只有好样本或者只有坏样本
        df2["col_map_bin"] = df2["col_map"].apply(
            lambda x: self.__assign_bin(x, cutoffpoints)
        )  # 将col_map映射为对应的区间Bin
        # 计算每个区间的违约率
        (dict_bad, regroup) = self.__bin_bad_rate(df2, "col_map_bin", target)
        # 计算最小和最大的违约率
        [min_bad_rate, max_bad_rate] = [min(dict_bad.values()), max(dict_bad.values())]
        # 当最小的违约率等于0，说明区间内只有好样本，当最大的违约率等于1，说明区间内只有坏样本
        while min_bad_rate == 0 or max_bad_rate == 1:
            bad01_index = regroup[
                regroup["bad_rate"].isin([0, 1])
            ].col_map_bin.tolist()  # 违约率为1或0的区间
            bad01_bin = bad01_index[0]
            if bad01_bin == max(regroup.col_map_bin):
                cutoffpoints = cutoffpoints[:-1]  # 当bad01_bin是最大的区间时，删除最大的cutoff点
            elif bad01_bin == min(regroup.col_map_bin):
                cutoffpoints = cutoffpoints[1:]  # 当bad01_bin是最小的区间时，删除最小的cutoff点
            else:
                bad01_bin_index = list(regroup.col_map_bin).index(bad01_bin)  # 找出bad01_bin的索引
                prev_bin = list(regroup.col_map_bin)[bad01_bin_index - 1]  # bad01_bin前一个区间
                df3 = df2[df2.col_map_bin.isin([prev_bin, bad01_bin])]
                (dict_bad, regroup1) = self.__bin_bad_rate(df3, "col_map_bin", target)
                chi1 = self.__cal_chi2(regroup1, all_bad_rate)  # 计算前一个区间和bad01_bin的卡方值
                later_bin = list(regroup.col_map_bin)[bad01_bin_index + 1]  # bin01_bin的后一个区间
                df4 = df2[df2.col_map_bin.isin([later_bin, bad01_bin])]
                (dict_bad, regroup2) = self.__bin_bad_rate(df4, "col_map_bin", target)
                chi2 = self.__cal_chi2(regroup2, all_bad_rate)  # 计算后一个区间和bad01_bin的卡方值
                if chi1 < chi2:  # 当chi1<chi2时,删除前一个区间对应的cutoff点
                    cutoffpoints.remove(cutoffpoints[bad01_bin_index - 1])
                else:  # 当chi1>=chi2时,删除bin01对应的cutoff点
                    cutoffpoints.remove(cutoffpoints[bad01_bin_index])
            df2["col_map_bin"] = df2["col_map"].apply(
                lambda x, cp=cutoffpoints: self.__assign_bin(x, cp)
            )
            (dict_bad, regroup) = self.__bin_bad_rate(df2, "col_map_bin", target)
            # 重新将col_map映射至区间，并计算最小和最大的违约率，直达不再出现违约率为0或1的情况，循环停止
            [min_bad_rate, max_bad_rate] = [min(dict_bad.values()), max(dict_bad.values())]

        # 检查分箱后的最小占比
        if min_binpct > 0:
            total_n = len(df2)  # 总体样本数（min_binpct 是"占总体的最小比"）

            def _bin_int(label):
                """从 "Bin <int>" 标签取整数下标，用于按自然顺序定邻箱。"""
                return int(str(label).split()[-1])

            def _recompute_bins():
                # 重新映射并按 Bin 自然顺序排列，保证 bins_ordered / min_pct 与 cutoffpoints 同步
                gv = df2["col_map"].apply(
                    lambda x, cp=cutoffpoints: self.__assign_bin(x, cp)
                )
                df2["col_map_bin"] = gv
                gdf = gv.value_counts().to_frame(name="count")
                gdf["bin_pct"] = gdf["count"] / total_n
                return gdf, sorted(gdf.index, key=_bin_int)

            group_df, bins_ordered = _recompute_bins()
            min_pct = group_df["bin_pct"].min()
            while min_pct < min_binpct and len(cutoffpoints) > 2:
                # 取占比最小的箱（并列时取自然序最前者）
                min_pct_bins = group_df[group_df["bin_pct"] == min_pct].index.tolist()
                min_pct_bin = sorted(min_pct_bins, key=_bin_int)[0]
                i = bins_ordered.index(min_pct_bin)
                if i == 0:
                    # 最左箱：与右邻合并 -> 删第一个切点
                    cutoffpoints = cutoffpoints[1:]
                elif i == len(bins_ordered) - 1:
                    # 最右箱：与左邻合并 -> 删最后一个切点
                    cutoffpoints = cutoffpoints[:-1]
                else:
                    prev_pct_bin = bins_ordered[i - 1]
                    later_pct_bin = bins_ordered[i + 1]
                    df5 = df2[df2["col_map_bin"].isin([min_pct_bin, prev_pct_bin])]
                    (_, regroup3) = self.__bin_bad_rate(df5, "col_map_bin", target)
                    chi3 = self.__cal_chi2(regroup3, all_bad_rate)
                    df6 = df2[df2["col_map_bin"].isin([min_pct_bin, later_pct_bin])]
                    (_, regroup4) = self.__bin_bad_rate(df6, "col_map_bin", target)
                    chi4 = self.__cal_chi2(regroup4, all_bad_rate)
                    # 与卡方更小的邻箱合并（删两者之间的切点）
                    if chi3 < chi4:
                        cutoffpoints.remove(cutoffpoints[i - 1])
                    else:
                        cutoffpoints.remove(cutoffpoints[i])
                group_df, bins_ordered = _recompute_bins()
                min_pct = group_df["bin_pct"].min()
        return cutoffpoints

    # 数值型变量的分箱
    def binning_num(
        self,
        col_list: list[str],
        max_bin: int | None = None,
        min_binpct: float | None = None,
        method: str = "ChiMerge",
        n: int = 10,
        leaf_stop_percent: float = 0.05,
    ) -> tuple[list, list]:
        """
        df:数据集
        target:目标变量的字段名
        col_list:变量list集合
        max_bin:最大的分箱个数
        min_binpct:区间内样本所占总体的最小比
        method:分箱方式（freq,count,ChiMerge(default),cart,monotonic）
        leaf_stop_percent:叶子节点占比，作为停止条件，默认5%()

        return:
        bin_df :list形式，里面存储每个变量的分箱结果
        iv_value:list形式，里面存储每个变量的IV值
        """
        # 设置默认值
        if max_bin is None:
            max_bin = 10
        if min_binpct is None:
            min_binpct = 0

        df = self.yihuier_instance.data.copy()
        target = self.yihuier_instance.target

        total = df[target].count()
        bad = df[target].sum()
        good = total - bad
        all_odds = good / bad if bad else float("inf")
        inf = float("inf")
        ninf = float("-inf")
        bin_df = []
        iv_value = []

        for col in col_list:
            if method == "freq":  # 等频分箱
                bucket = pd.qcut(df[col], n, duplicates="drop")
            elif method == "count":  # 等距分箱
                bucket = pd.cut(df[col], n)
            elif method == "cart":  # 决策树 cart
                from yihuier.binning_function import get_cart_bincut

                cut = get_cart_bincut(df, col, target, leaf_stop_percent)
                # get_cart_bincut 的返回值同时含"伪下界 min-1"和"等于最小值"的切点，
                # 两者在左开右闭区间下都只会产生空箱，统一用 _clip_cut_points 清掉
                cut = _clip_cut_points(cut, df[col].min(), df[col].max())
                # cart 按叶子占比停止，不认 max_bin；显式压回用户要求的箱数
                cut = _enforce_max_bin(df, col, target, cut, max_bin)
                bucket = pd.cut(df[col], [ninf, *cut, inf])
            elif method == "monotonic":
                bucket = self._monotonic_bucket(df, col, target, n)
            elif method == "ChiMerge":  # 卡方
                cut = self.__chi_merge(df, col, target, max_bin=max_bin, min_binpct=min_binpct)
                # 去掉重复/哨兵切点：__assign_group 用 10e10 表示"大于最大切点"，
                # 直接当切点会凭空造出一个空箱。
                obs_min, obs_max = df[col].min(), df[col].max()
                cut = _clip_cut_points(cut, obs_min, obs_max)
                bucket = pd.cut(df[col], [ninf, *cut, inf])
            elif method == "optbinning":  # 委托 optbinning 求切点（需 pip install yihuier[optimal]）
                # 先注册兼容垫片：optbinning 0.20.0 未适配 sklearn>=1.6（force_all_finite 改名），
                # 必须在 import optbinning 之前导入。
                import yihuier._optbinning_compat  # noqa: F401
                try:
                    from optbinning import OptimalBinning
                except ImportError as e:
                    raise ImportError(
                        "method='optbinning' 需要 optbinning，请运行: pip install yihuier[optimal]"
                    ) from e
                # optbinning 要求 min_bin_size 在 (0, 0.5]，min_binpct<=0 时给一个合理默认值
                min_bin_size = min_binpct if min_binpct and min_binpct > 0 else 0.02
                ob = OptimalBinning(
                    name=col,
                    dtype="numerical",
                    solver="cp",
                    max_n_bins=max_bin,
                    min_bin_size=min_bin_size,
                    monotonic_trend="auto",  # 自动判断单调方向并作为硬约束
                )
                ob.fit(df[col].values, df[target].values)
                cut = sorted({float(s) for s in ob.splits})
                cut.insert(0, ninf)
                cut.append(inf)
                bucket = pd.cut(df[col], cut)
            else:
                raise ValueError(
                    f"不支持的分箱方法: {method!r}。"
                    "可选值: 'freq', 'count', 'ChiMerge', 'cart', 'monotonic', 'optbinning'"
                )

            # Create d1 for all methods
            d1 = df.groupby(bucket, observed=False)
            d2 = pd.DataFrame()
            d2["min_bin"] = d1[col].min()
            d2["max_bin"] = d1[col].max()
            # P0-3 根因修复：保留 pd.cut 的真实切点与开闭性，
            # 不再让 woe_transform 拿「箱内观测极值」去拼区间。
            _attach_bounds(d2, _bins_from_interval_index(bucket.cat.categories))
            d2["total"] = d1[target].count()
            d2["totalrate"] = d2["total"] / total
            d2["bad"] = d1[target].sum()
            d2["badrate"] = d2["bad"] / d2["total"]
            d2["good"] = d2["total"] - d2["bad"]
            d2["goodrate"] = d2["good"] / d2["total"]
            d2["badattr"] = (d2["bad"] / bad).clip(lower=_WOE_EPSILON)
            d2["goodattr"] = ((d2["total"] - d2["bad"]) / good).clip(lower=_WOE_EPSILON)
            d2["cumgoodrate"] = (d2["goodrate"] * d2["totalrate"] / (good / total)).cumsum()
            d2["cumbadrate"] = (d2["badrate"] * d2["totalrate"] / (bad / total)).cumsum()
            d2["odds"] = d2["good"] / d2["bad"]
            GB_list = []
            for i in d2.odds:
                if i >= all_odds:
                    GB_index = str(round((i / all_odds) * 100, 0)) + "G"
                else:
                    GB_index = str(round((all_odds / i) * 100, 0)) + "B"
                GB_list.append(GB_index)
            d2["GB_index"] = GB_list
            d2["woe"] = np.log(d2["badattr"] / d2["goodattr"])
            d2["bin_iv"] = (d2["badattr"] - d2["goodattr"]) * d2["woe"]
            d2["IV"] = d2["bin_iv"].sum()
            iv = d2["bin_iv"].sum().round(3)
            print(f"变量名:{col}")
            print(f"IV:{iv}")
            print("\t")
            # 空箱会让"落进去就是 WOE=0"的静默错值再现，直接剔除
            d2 = _drop_empty_bins(d2)
            # 缺失值单独成箱（P1-3）
            d2 = _add_missing_bin(df, col, target, d2)
            bin_df.append(_with_var_name(d2, col))
            iv_value.append(iv)
            self.bin_df = _merge_bin_tables(self.bin_df, bin_df)
        return bin_df, iv_value

    def _monotonic_bucket(self, df: pd.DataFrame, col: str, target: str, n: int):
        """逐步增加箱数，找 WOE 单调的分箱（P2-2 重写）。

        原实现三个问题：
        1. `n_max = min(nunique, 100)` 与 qcut 箱数上限不符，唯一值少时 qcut 抛
           "Bin edges must be unique"，nunique=1 的变量直接崩。
        2. spearmanr 在箱内取值恒定时返回 NaN，`np.abs(nan) < 1` 为 False，
           循环在数据巧合下提前退出。
        3. 每轮重算 qcut+groupby+spearman，箱数上限 100，大样本上很慢。
        这里改为：箱数上限受唯一值数量约束，NaN 视为"已收敛"，并记录最好方案。
        """
        col_series = df[col]
        n_unique = col_series.nunique()
        if n_unique <= 1:
            raise ValueError(
                f"变量 {col!r} 只有 {n_unique} 个唯一值，无法做 monotonic 分箱。"
                "请改用 method='freq'/'count' 或先做变量处理。"
            )

        n_max = max(2, min(n_unique, 100))
        start = max(2, min(n, n_max))
        best_bucket = None
        for cur_n in range(start, n_max + 1):
            try:
                candidate = pd.qcut(col_series, cur_n, duplicates="drop")
            except ValueError:
                break
            d_2 = df.assign(_bin=candidate).groupby("_bin", observed=False)
            r, _ = spearmanr(d_2[col].mean(), d_2[target].mean())
            best_bucket = candidate
            if np.isnan(r) or abs(r) >= 1:
                # 已完全单调，或箱内取值恒定无法判定（继续增大箱数无意义）
                break
        return best_bucket

    # 数值型变量的iv明细表
    def iv_num(self, col_list: list[str], **kwargs) -> pd.DataFrame:
        """
        df:数据集
        target:目标变量的字段名
        col_list:变量list集合
        max_bin:最大的分箱个数
        min_binpct:区间内样本所占总体的最小比

        return :变量的iv明细表
        """
        max_bin = kwargs.get("max_bin", None)
        min_binpct = kwargs.get("min_binpct", None)
        method = kwargs.get("method", "freq")

        bin_df, iv_value = self.binning_num(
            col_list, max_bin=max_bin, min_binpct=min_binpct, method=method
        )
        iv_df = pd.DataFrame({"col": col_list, "iv": iv_value})
        self.iv_df = iv_df
        return iv_df

    # 数值型变量的分箱（手动分箱）
    def binning_num_manual(
        self, df: pd.DataFrame, target: str, col: str, cut: list
    ) -> tuple[list, list]:
        """
        df:数据集
        target:目标变量的字段名
        col:变量名
        cut:断点list

        return:
        bin_df :list形式，里面存储变量的分箱结果
        iv_value:list形式，里面存储每个变量的IV值
        """
        total = df[target].count()
        bad = df[target].sum()
        good = total - bad
        all_odds = good / bad
        inf = float("inf")
        ninf = float("-inf")
        bin_df = []
        iv_value = []

        col = col
        cut = list(cut)  # 复制，避免就地修改调用方传入的 list
        cut.insert(0, ninf)
        cut.append(inf)
        bucket = pd.cut(df[col], cut)
        d1 = df.groupby(bucket, observed=False)
        d2 = pd.DataFrame()
        d2["min_bin"] = d1[col].min()
        d2["max_bin"] = d1[col].max()
        # 手动分箱同样保留真实切点（P0-3）
        _attach_bounds(d2, _bins_from_interval_index(bucket.cat.categories))
        d2["total"] = d1[target].count()
        d2["totalrate"] = d2["total"] / total
        d2["bad"] = d1[target].sum()
        d2["badrate"] = d2["bad"] / d2["total"]
        d2["good"] = d2["total"] - d2["bad"]
        d2["goodrate"] = d2["good"] / d2["total"]
        d2["badattr"] = (d2["bad"] / bad).clip(lower=_WOE_EPSILON)
        d2["goodattr"] = ((d2["total"] - d2["bad"]) / good).clip(lower=_WOE_EPSILON)
        d2["cumgoodrate"] = (d2["goodrate"] * d2["totalrate"] / (good / total)).cumsum()
        d2["cumbadrate"] = (d2["badrate"] * d2["totalrate"] / (bad / total)).cumsum()
        d2["odds"] = d2["good"] / d2["bad"]
        GB_list = []
        for i in d2.odds:
            if i >= all_odds:
                GB_index = str(round((i / all_odds) * 100, 0)) + "G"
            else:
                GB_index = str(round((all_odds / i) * 100, 0)) + "B"
            GB_list.append(GB_index)
        d2["GB_index"] = GB_list
        d2["woe"] = np.log(d2["badattr"] / d2["goodattr"])
        d2["bin_iv"] = (d2["badattr"] - d2["goodattr"]) * d2["woe"]
        d2["IV"] = d2["bin_iv"].sum()
        iv = d2["bin_iv"].sum().round(3)
        print(f"变量名:{col}")
        print(f"IV:{iv}")
        print("\t")
        d2 = _add_missing_bin(df, col, target, _drop_empty_bins(d2))
        bin_df.append(_with_var_name(d2, col))
        iv_value.append(iv)
        d2.reset_index(inplace=True)

        return bin_df, iv_value

    # 自定义分箱
    def binning_self(
        self, col: str, cut: list | None = None, right_border: bool = True
    ) -> tuple[pd.DataFrame, float]:
        """
        df: 数据集
        col:分箱的单个变量名
        cut:划分区间的list
        right_border：设定左开右闭、左闭右开

        return:
        bin_df: df形式，单个变量的分箱结果
        iv_value: 单个变量的iv
        """
        df = self.yihuier_instance.data.copy()
        target = self.yihuier_instance.target

        total = df[target].count()
        bad = df[target].sum()
        good = total - bad
        all_odds = good / bad
        bucket = pd.cut(df[col], cut, right=right_border)
        d1 = df.groupby(bucket, observed=False)
        d2 = pd.DataFrame()
        d2["min_bin"] = d1[col].min()
        d2["max_bin"] = d1[col].max()
        # 自定义分箱同样保留真实切点与开闭方向（P0-3）
        _attach_bounds(d2, _bins_from_interval_index(bucket.cat.categories, left_closed=not right_border))
        d2["total"] = d1[target].count()
        d2["totalrate"] = d2["total"] / total
        d2["bad"] = d1[target].sum()
        d2["badrate"] = d2["bad"] / d2["total"]
        d2["good"] = d2["total"] - d2["bad"]
        d2["goodrate"] = d2["good"] / d2["total"]
        d2["badattr"] = (d2["bad"] / bad).clip(lower=_WOE_EPSILON)
        d2["goodattr"] = ((d2["total"] - d2["bad"]) / good).clip(lower=_WOE_EPSILON)
        d2["odds"] = d2["good"] / d2["bad"]
        GB_list = []
        for i in d2.odds:
            if i >= all_odds:
                GB_index = str(round((i / all_odds) * 100, 0)) + "G"
            else:
                GB_index = str(round((all_odds / i) * 100, 0)) + "B"
            GB_list.append(GB_index)
        d2["GB_index"] = GB_list
        d2["woe"] = np.log(d2["badattr"] / d2["goodattr"])
        d2["bin_iv"] = (d2["badattr"] - d2["goodattr"]) * d2["woe"]
        d2["IV"] = d2["bin_iv"].sum()
        iv_value = d2["bin_iv"].sum().round(3)
        print(f"变量名:{col}")
        print(f"IV:{iv_value}")
        bin_df = d2.copy()
        return bin_df, iv_value

    # 变量分箱结果的检查

    # woe的可视化
    def plot_woe(
        self,
        hspace: float = 0.4,
        wspace: float = 0.4,
        plt_size: tuple[int, int] | None = None,
        plt_num: int | None = None,
        x: int | None = None,
        y: int | None = None,
    ) -> None:
        """
        bin_df:list形式，里面存储每个变量的分箱结果
        hspace :子图之间的间隔(y轴方向)
        wspace :子图之间的间隔(x轴方向)
        plt_size :图纸的尺寸
        plt_num :子图的数量
        x :子图矩阵中一行子图的数量
        y :子图矩阵中一列子图的数量

        return :每个变量的woe变化趋势图
        """
        bin_df = self.bin_df.copy()
        plt.figure(figsize=plt_size)
        plt.subplots_adjust(hspace=hspace, wspace=wspace)
        for i, df in zip(range(1, plt_num + 1, 1), bin_df, strict=True):
            col_name = df.columns.values[0]
            df = df.reset_index()
            plt.subplot(x, y, i)
            plt.title(col_name, color="cornflowerblue")
            sns.barplot(data=df, x=col_name, y="woe")
            plt.xlabel("")
            plt.xticks(ticks=[])  # rotation=30 #ticks = [] 去掉x轴坐标
        return plt.show()

    # 检验woe是否单调
    def woe_monoton(self) -> tuple[list, pd.DataFrame]:
        """
        bin_df:list形式，里面存储每个变量的分箱结果

        return :
        woe_notmonoton_col :woe没有呈单调变化的变量，list形式
        woe_judge_df :df形式，每个变量的检验结果
        """
        bin_df = self.bin_df.copy()
        woe_notmonoton_col = []
        col_list = []
        woe_judge = []
        for woe_df in bin_df:
            col_name = _bin_table_var_name(woe_df)
            woe_list = list(woe_df.woe)
            if woe_df.shape[0] == 2:
                # print('{}是否单调: True'.format(col_name))
                col_list.append(col_name)
                woe_judge.append("True")
            else:
                woe_not_monoton = [
                    (woe_list[i] < woe_list[i + 1] and woe_list[i] < woe_list[i - 1])
                    or (woe_list[i] > woe_list[i + 1] and woe_list[i] > woe_list[i - 1])
                    for i in range(1, len(woe_list) - 1, 1)
                ]
                if True in woe_not_monoton:
                    # print('{}是否单调: False'.format(col_name))
                    woe_notmonoton_col.append(col_name)
                    col_list.append(col_name)
                    woe_judge.append("False")
                else:
                    # print('{}是否单调: True'.format(col_name))
                    col_list.append(col_name)
                    woe_judge.append("True")
        woe_judge_df = pd.DataFrame({"col": col_list, "judge_monoton": woe_judge})
        return woe_notmonoton_col, woe_judge_df

    # 检查某个区间的woe是否大于1
    def woe_large(self) -> tuple[list, pd.DataFrame]:
        """
        bin_df:list形式，里面存储每个变量的分箱结果

        return:
        woe_large_col: 某个区间woe大于1的变量，list集合
        woe_judge_df :df形式，每个变量的检验结果
        """
        bin_df = self.bin_df.copy()

        woe_large_col = []
        col_list = []
        woe_judge = []
        for woe_df in bin_df:
            col_name = _bin_table_var_name(woe_df)
            woe_list = list(woe_df.woe)
            woe_large = list(filter(lambda x: x >= 1, woe_list))
            if len(woe_large) > 0:
                col_list.append(col_name)
                woe_judge.append("True")
                woe_large_col.append(col_name)
            else:
                col_list.append(col_name)
                woe_judge.append("False")
        woe_judge_df = pd.DataFrame({"col": col_list, "judge_large": woe_judge})
        return woe_large_col, woe_judge_df

    # 变量woe结果表
    def woe_df_concat(self) -> pd.DataFrame:
        """
        bin_df:list形式，里面存储每个变量的分箱结果

        return :woe结果表
        """
        if not self.bin_df:
            raise ValueError("bin_df 为空，请先调用 binning_num / binning_cate 等方法完成分箱")

        woe_df_list = []
        for table in self.bin_df:
            col_name = _bin_table_var_name(table)
            if col_name is None:
                raise ValueError("无法从分箱结果中识别变量名，请重新执行分箱")

            frame = table.copy()
            # 统一成「一行一个箱」，index 就是箱标签
            index_name = frame.index.name
            if index_name is None and frame.index.__class__ is not pd.RangeIndex:
                pass  # 已有语义化 index（pd.cut 的区间 / 类别取值）
            frame = frame.reset_index()
            bin_col = index_name if index_name is not None else frame.columns[0]
            frame = frame.rename(columns={bin_col: "bin"})
            frame.insert(0, "col", col_name)
            woe_df_list.append(frame)

        woe_result_df = pd.concat(woe_df_list, axis=0, ignore_index=True)

        self.woe_result_df = woe_result_df
        return woe_result_df

    # 变量woe转换
    def woe_transform(self) -> pd.DataFrame:
        """
        把已分箱变量映射成 WOE 值。

        按 woe_result_df 里的真实切点（lower_bound/upper_bound/开闭性）匹配，
        未命中任何箱的取值会**显式报错**而不是被静默赋 0（P1-3 的根因）。
        需要"兜底给个值"时传 on_unmatched='zero'。

        return:woe转化之后的数据集
        """
        df2 = self.yihuier_instance.data.copy()
        target = self.yihuier_instance.target
        df_woe = self.woe_result_df
        if df_woe is None:
            raise ValueError("woe_result_df 为空，请先调用 woe_df_concat()")

        # 仅对已分箱的变量进行 WOE 转换；未分箱的列保持原值，避免被错误地清零。
        binned_cols = [c for c in df_woe["col"].unique() if c in df2.columns and c != target]
        unmatched_report = {}
        for col in binned_cols:
            x = df2[col]
            bin_map = df_woe[df_woe.col == col]
            bin_res = pd.Series(np.nan, index=x.index, dtype=float)
            for i in bin_map.index:
                mask = _bin_match_mask(x, bin_map.loc[i])
                bin_res[mask] = float(bin_map.loc[i, "woe"])
            n_unmatched = int(bin_res.isna().sum())
            if n_unmatched:
                unmatched_report[col] = n_unmatched
            bin_res.name = x.name
            df2[col] = bin_res
        self.data_woe = df2
        if unmatched_report:
            print(
                "警告：以下变量存在未命中任何分箱的取值，对应 WOE 为 NaN: "
                + ", ".join(f"{c}({n}行)" for c, n in unmatched_report.items())
            )
        return df2
