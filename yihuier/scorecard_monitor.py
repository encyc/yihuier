import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# 评分卡实现
class ScorecardMonitorModule:
    def __init__(self, yihuier_instance) -> None:
        self.yihuier_instance = yihuier_instance

    # 简化的 PSI 计算方法（直接用分数数组）
    def calculate_psi(
        self,
        expected: np.ndarray | pd.Series,
        actual: np.ndarray | pd.Series,
        buckets: int = 10,
        return_detail: bool = False,
    ) -> float | pd.DataFrame:
        """
        计算 PSI (Population Stability Index)

        Args:
            expected: 基准分布的分数（如训练集分数）
            actual: 对比分布的分数（如测试集/线上分数）
            buckets: 分箱数量，默认 10
            return_detail: 是否返回详细 PSI 表格，默认只返回总 PSI 值

        Returns:
            PSI 值（或详细 PSI 表格）

        质量标准：
            PSI < 0.1: 稳定
            PSI 0.1-0.25: 需要监控
            PSI > 0.25: 显著变化
        """
        expected = np.array(expected).flatten()
        actual = np.array(actual).flatten()

        # 基于基准分布的分箱边界
        breakpoints = np.percentile(expected, np.arange(0, buckets + 1) / buckets * 100)
        breakpoints = np.unique(breakpoints)
        buckets = len(breakpoints) - 1
        if buckets < 1:
            raise ValueError("基准分布取值过于集中，无法构造 PSI 分箱")
        # 首尾拉到 ±inf：np.histogram 会**静默丢弃**落在边界外的样本，
        # 实际分布漂移越大丢得越多，PSI 反而看起来更稳（监控失效）。
        breakpoints[0] = -np.inf
        breakpoints[-1] = np.inf

        # 计算分箱计数
        expected_counts = np.histogram(expected, bins=breakpoints)[0]
        actual_counts = np.histogram(actual, bins=breakpoints)[0]

        # 计算占比
        expected_pct = expected_counts / len(expected)
        actual_pct = actual_counts / len(actual)

        # 处理零值
        expected_pct = np.where(expected_pct == 0, 0.0001, expected_pct)
        actual_pct = np.where(actual_pct == 0, 0.0001, actual_pct)

        # 计算 PSI
        psi_values = (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)

        if return_detail:
            def _fmt(value):
                return "-inf" if np.isneginf(value) else ("inf" if np.isposinf(value) else f"{value:.2f}")

            psi_df = pd.DataFrame({
                '分箱': [f"{_fmt(breakpoints[i])}-{_fmt(breakpoints[i+1])}" for i in range(buckets)],
                '基准样本数': expected_counts,
                '基准占比': expected_pct.round(4),
                '对比样本数': actual_counts,
                '对比占比': actual_pct.round(4),
                '占比差异': (actual_pct - expected_pct).round(4),
                '分箱PSI': psi_values.round(4)
            })
            psi_df['总PSI'] = psi_values.sum()
            return psi_df

        return float(psi_values.sum())

    # 绘制变量的得分占比偏移图
    def plot_var_shift(
        self,
        df: pd.DataFrame,
        day_col: str,
        score_col: str,
        plt_size: tuple[int, int] | None = None,
    ) -> None:
        """
        df:变量在一段时间内，每个区间上的得分
        day_col:时间的字段名（天）
        score_col:得分的字段名
        plt_size: 绘图尺寸

        return:变量区间得分的偏移图
        """
        day_list = sorted(set(df[day_col]))
        score_list = sorted(set(df[score_col]))
        # 计算每天各个区间得分的占比
        prop_day_list = []
        for day in day_list:
            prop_list = []
            for score in score_list:
                prop = (
                    df[(df[day_col] == day) & (df[score_col] == score)].shape[0]
                    / df[df[day_col] == day].shape[0]
                )
                prop_list.append(prop)
            prop_day_list.append(prop_list)

        # 将得分占比的转化为画图的格式
        sub_list = []
        for p in prop_day_list:
            p_cumsum = list(np.cumsum(p))
            p_cumsum = p_cumsum[:-1]
            p_cumsum.insert(0, 0)
            bar1_list = [1] * int(len(p_cumsum))
            sub = [bar1_list[i] - p_cumsum[i] for i in range(len(p_cumsum))]
            sub_list.append(sub)
        array = np.array(sub_list)

        stack_prop_list = []  # 面积图的y值
        bar_prop_list = []  # 堆积柱状图的y
        for i in range(len(score_list)):
            bar_prop = array[:, i]
            bar_prop_list.append(bar_prop)
            stack_prop = []
            for j in bar_prop:
                a = j
                b = j
                stack_prop.append(a)
                stack_prop.append(b)
            stack_prop_list.append(stack_prop)

        # 画图的x坐标轴
        x_bar = list(range(1, len(day_list) * 2, 2))  # 堆积柱状图的x值
        x_stack = []  # 面积图的x值
        for i in x_bar:
            c = i - 0.5
            d = i + 0.5
            x_stack.append(c)
            x_stack.append(d)

        # 绘图
        fig = plt.figure(figsize=plt_size)
        ax1 = fig.add_subplot(1, 1, 1)
        # 先清除x轴的刻度
        ax1.xaxis.set_major_formatter(plt.FuncFormatter("".format))
        ax1.set_xticks(range(1, len(day_list) * 2, 2))

        # 将y轴的刻度设置为百分比形式
        def to_percent(temp, position):
            return "%1.0f" % (100 * temp) + "%"

        plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(to_percent))
        # 自定义x轴刻度标签
        for a, b in zip(x_bar, day_list, strict=True):
            ax1.text(a, -0.08, b, ha="center", va="bottom")
        # 绘制面积图和堆积柱状图
        for i, s in zip(range(len(day_list)), score_list, strict=True):
            ax1.stackplot(x_stack, stack_prop_list[i], alpha=0.25)
            ax1.bar(x_bar, bar_prop_list[i], width=1, label=f"得分:{s}")
            # 添加y轴刻度虚线
            ax1.grid(True, "major", "y", ls="--", lw=0.5, c="black", alpha=0.3)
            ax1.legend(loc="best")
        plt.show()

    # 计算评分的PSI
    def score_psi(
        self,
        df1: pd.DataFrame,
        df2: pd.DataFrame,
        id_col: str,
        score_col: str,
        x: float,
        y: float,
        step: float | None = None,
    ) -> pd.DataFrame:
        """
        df1:建模样本的得分,包含用户id,得分
        df2:上线样本的得分，包含用户id，得分
        id_col:用户id字段名
        score_col:得分的字段名
        x:划分得分区间的left值
        y:划分得分区间的right值
        step:步长

        return: 得分psi表
        """
        df1["score_bin"] = pd.cut(df1[score_col], bins=np.arange(x, y, step))
        model_score_group = (
            df1.groupby("score_bin", as_index=False)[id_col]
            .count()
            .assign(pct=lambda x: x[id_col] / x[id_col].sum())
            .rename(columns={id_col: "建模样本户数", "pct": "建模户数占比"})
        )
        df2["score_bin"] = pd.cut(df2[score_col], bins=np.arange(x, y, step))
        online_score_group = (
            df2.groupby("score_bin", as_index=False)[id_col]
            .count()
            .assign(pct=lambda x: x[id_col] / x[id_col].sum())
            .rename(columns={id_col: "线上样本户数", "pct": "线上户数占比"})
        )
        # outer merge：只出现在建模样本或只出现在线上样本的箱必须保留，
        # 用 inner 会把这些箱丢掉，PSI 被系统性地低估。
        score_compare = pd.merge(
            model_score_group, online_score_group, on="score_bin", how="outer"
        ).sort_values("score_bin").reset_index(drop=True)
        score_compare[["建模样本户数", "线上样本户数"]] = score_compare[
            ["建模样本户数", "线上样本户数"]
        ].fillna(0)
        score_compare["占比差异"] = score_compare["线上户数占比"] - score_compare["建模户数占比"]
        # 一侧为 0 时 log 会得到 ±inf，用极小值兜底并显式提示
        eps = 1e-6
        model_pct = score_compare["建模户数占比"].fillna(0).clip(lower=eps)
        online_pct = score_compare["线上户数占比"].fillna(0).clip(lower=eps)
        score_compare["占比权重"] = np.log(online_pct / model_pct)
        score_compare["Index"] = score_compare["占比差异"] * score_compare["占比权重"]
        score_compare["PSI"] = score_compare["Index"].sum()
        return score_compare

    # 评分比较分布图
    def plot_score_compare(self, df: pd.DataFrame, plt_size: tuple[int, int] | None = None) -> None:
        plt.figure(figsize=plt_size)
        x = df.score_bin
        y1 = df.建模户数占比
        y2 = df.线上户数占比
        width = 0.3
        plt.title("评分分布对比图")
        plt.xlabel("得分区间")
        plt.ylabel("用户占比")
        plt.xticks(np.arange(len(x)) + 0.15, x)
        plt.bar(np.arange(len(y1)), y1, width=width, color="seagreen", label="建模样本")
        plt.bar(np.arange(len(y2)) + width, y2, width=width, color="hotpink", label="上线样本")
        plt.legend()
        return plt.show()

    # 变量稳定度分析
    def var_stable(
        self,
        score_result: pd.DataFrame,
        df: pd.DataFrame,
        var: str,
        id_col: str,
        score_col: str,
        bins: list,
    ) -> pd.DataFrame:
        """
        score_result:评分卡的score明细表，包含区间，用户数，用户占比,得分
        var：分析的变量名
        df:上线样本变量的得分，包含用户id,变量的value，变量的score
        id_col:df的用户id字段名
        score_col:df的得分字段名
        bins:变量划分的区间

        return :变量的稳定性分析表
        """
        from yihuier.binning import _bin_match_mask

        df = df.copy()
        # 这里分析的是变量 var 的稳定性，必须按 var 的取值分箱；
        # 原实现用 score_col 分箱，var 与 score 量纲不同 → merge 后几乎全空。
        df["bin"] = pd.cut(df[var], bins=bins)
        df["bin"] = df["bin"].astype(str)

        model_rows = score_result.loc[score_result.col == var].reset_index(drop=True)
        if model_rows.empty:
            raise ValueError(f"score_result 中没有变量 {var!r} 的分箱结果")

        # 用建模侧的**真实切点**给线上样本归类，再按同一个 bin 标签对齐。
        # 直接 merge pd.cut 的 Interval 与建模表里的字符串标签永远匹配不上。
        assigned = pd.Series(pd.NA, index=df.index, dtype=object)
        for i in model_rows.index:
            row = model_rows.loc[i]
            if "lower_bound" in model_rows.columns and row.get("bin_kind", "num") != "missing":
                mask = _bin_match_mask(df[var], row)
            else:
                mask = pd.Series(False, index=df.index)
            assigned[mask] = str(row["bin"])
        df["bin"] = assigned

        model_var_group = model_rows[["bin", "total", "totalrate", "score"]].rename(
            columns={"total": "建模用户数", "totalrate": "建模用户占比", "score": "得分"}
        )
        model_var_group["bin"] = model_var_group["bin"].astype(str)

        online_var_group = (
            df.dropna(subset=["bin"])
            .groupby("bin", as_index=False)[id_col]
            .count()
            .assign(pct=lambda x: x[id_col] / x[id_col].sum())
            .rename(columns={id_col: "线上用户数", "pct": "线上用户占比"})
        )
        # outer：只在线上出现的箱也要暴露出来，否则稳定性分析看不到漂移
        var_stable_df = pd.merge(model_var_group, online_var_group, on="bin", how="outer")
        var_stable_df = var_stable_df[[
            "bin", "得分", "建模用户数", "建模用户占比", "线上用户数", "线上用户占比"
        ]]
        var_stable_df["得分"] = var_stable_df["得分"].astype("int64")
        var_stable_df["建模样本权重"] = np.abs(
            var_stable_df["得分"] * var_stable_df["建模用户占比"]
        )
        var_stable_df["线上样本权重"] = np.abs(
            var_stable_df["得分"] * var_stable_df["线上用户占比"]
        )
        var_stable_df["权重差距"] = var_stable_df["线上样本权重"] - var_stable_df["建模样本权重"]
        return var_stable_df
