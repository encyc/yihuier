import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator

from yihuier.binning import _bin_match_mask

# 评分卡实现


class ScorecardImplementModule:
    def __init__(self, yihuier_instance) -> None:
        self.yihuier_instance = yihuier_instance

    # 评分卡刻度
    def cal_scale(
        self, score: float, odds: float, PDO: float, model: BaseEstimator
    ) -> tuple[float, float, float]:
        """
        odds：设定的坏好比（odds = good/bad）
        score:在这个odds下的分数
        PDO: 好坏翻倍比 (Points to Double the Odds)
        model:逻辑回归模型

        return :A,B,base_score

        标准公式（Siddiqi）：
            B = -PDO / ln(2)
            A = score - B * ln(odds)
            score = A + B * ln(odds)  =>  score += -B * logit

        原实现写死 B = 20/(ln(odds)-ln(2*odds))，分母恒为 -ln2、分子恒为 20，
        导致 PDO 参数完全失效（P0-2）。
        """
        if PDO is None or PDO == 0:
            raise ValueError("PDO 不能为空或 0")
        if odds is None or odds <= 0:
            raise ValueError(f"odds 必须大于 0，当前为 {odds!r}")

        B = -float(PDO) / np.log(2)
        A = float(score) - B * np.log(odds)
        base_score = A + B * model.intercept_[0]
        print(f"B: {B:.2f}")
        print(f"A: {A:.2f}")
        print(f"基础分为：{base_score:.2f}")
        return A, B, base_score

    # 变量得分表
    def score_df_concat(
        self,
        woe_df: pd.DataFrame,
        model: BaseEstimator,
        B: float,
        feature_names: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        woe_df: woe结果表
        model:逻辑回归模型
        B: 刻度因数（cal_scale 返回的 B）
        feature_names: 入模变量顺序，默认取 model.feature_names_in_

        return:变量得分结果表

        按**变量名**对齐系数，而不是按位置（P0-1）。
        woe_df.col.unique() 是「所有被分箱的变量」，
        model.coef_[0] 是「最终入模变量」的顺序与子集，两者通常长度不同、
        顺序也不同；原实现用 zip(strict=True) 按位置配，一旦长度相等就会静默错配。
        """
        if B is None:
            raise ValueError("B 不能为空，请先调用 cal_scale 获取刻度因数")

        names = list(feature_names) if feature_names is not None else None
        if names is None:
            names = getattr(model, "feature_names_in_", None)
            names = list(names) if names is not None else None
        if names is None:
            raise ValueError(
                "无法确定入模变量顺序：请传入 feature_names，"
                "或用 DataFrame（带列名）训练模型以生成 feature_names_in_"
            )

        coefs = np.asarray(model.coef_)
        coefs = coefs[0] if coefs.ndim > 1 else coefs
        if len(names) != len(coefs):
            raise ValueError(
                f"入模变量数({len(names)})与系数个数({len(coefs)})不一致，无法对齐"
            )
        coef_map = dict(zip(names, coefs, strict=True))

        score_df = woe_df.copy()
        scores = []
        missing = []
        for _, row in score_df.iterrows():
            col = row["col"]
            coef = coef_map.get(col)
            if coef is None:
                missing.append(col)
                scores.append(np.nan)
                continue
            scores.append(round(float(coef) * float(row["woe"]) * float(B), 0))
        if missing:
            print(
                "警告：以下已分箱变量不在模型中，得分留空: " + ", ".join(sorted(set(missing)))
            )
        score_df["score"] = scores
        return score_df

    # 分数转换
    def score_transform(
        self, df: pd.DataFrame, target: str, df_score: pd.DataFrame
    ) -> pd.DataFrame:
        """
        df:数据集，评分卡里的变量必须是**原始取值**（不是 WOE 值）
        target:目标变量的字段名
        df_score:得分结果表

        return:得分转化之后的数据集

        只替换评分卡里包含的变量，其余列保持原样（原实现会把
        所有非 target 列都覆盖成 0/分数）。

        注意：分箱是按变量的原始取值区间定义的，因此这里必须传原始数据。
        传 woe_transform() 的输出会拿 WOE 值去比原始切点，得分全错。
        """
        df2 = df.copy()
        card_cols = [c for c in df_score["col"].unique() if c in df2.columns and c != target]
        skipped = [c for c in df2.columns if c not in card_cols and c != target]
        for col in card_cols:
            x = df2[col]
            bin_map = df_score[df_score.col == col]
            bin_res = pd.Series(np.nan, index=x.index, dtype=float)
            for i in bin_map.index:
                mask = _bin_match_mask(x, bin_map.loc[i])
                bin_res[mask] = bin_map.loc[i, "score"]
            n_unmatched = int(bin_res.isna().sum())
            if n_unmatched:
                print(f"警告：{col} 有 {n_unmatched} 行未命中任何分箱，得分为 NaN")
            bin_res.name = x.name
            df2[col] = bin_res
        if skipped:
            print("提示：以下列不在评分卡中，保持原值: " + ", ".join(map(str, skipped)))
        return df2

    # 得分的KS
    def plot_score_ks(self, df: pd.DataFrame, score_col: str, target: str) -> None:
        """
        df:数据集
        target:目标变量的字段名
        score_col:最终得分的字段名
        """
        total_bad = df[target].sum()
        total_good = df[target].count() - total_bad
        score_list = list(df[score_col])
        target_list = list(df[target])
        items = sorted(zip(score_list, target_list, strict=True), key=lambda x: x[0])
        step = (max(score_list) - min(score_list)) / 200

        score_bin = []
        good_rate = []
        bad_rate = []
        ks_list = []
        for i in range(1, 201):
            idx = min(score_list) + i * step
            score_bin.append(idx)
            target_bin = [x[1] for x in items if x[0] < idx]
            bad_num = sum(target_bin)
            good_num = len(target_bin) - bad_num
            goodrate = good_num / total_good
            badrate = bad_num / total_bad
            ks = abs(goodrate - badrate)
            good_rate.append(goodrate)
            bad_rate.append(badrate)
            ks_list.append(ks)

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(1, 1, 1)
        ax.plot(score_bin, good_rate, color="green", label="good_rate")
        ax.plot(score_bin, bad_rate, color="red", label="bad_rate")
        ax.plot(score_bin, ks_list, color="blue", label="good-bad")
        ax.set_title(f"KS:{max(ks_list):.3f}")
        ax.legend(loc="best")
        plt.show()

    # PR曲线
    def plot_PR(
        self,
        df: pd.DataFrame,
        score_col: str,
        target: str,
        plt_size: tuple[int, int] | None = None,
    ) -> None:
        """
        df:得分的数据集
        score_col:分数的字段名
        target:目标变量的字段名
        plt_size:绘图尺寸

        return: PR曲线
        """
        total_bad = df[target].sum()
        score_list = list(df[score_col])
        target_list = list(df[target])
        score_unique_list = sorted(set(df[score_col]))
        items = sorted(zip(score_list, target_list, strict=True), key=lambda x: x[0])

        precison_list = []
        tpr_list = []
        for score in score_unique_list:
            target_bin = [x[1] for x in items if x[0] <= score]
            bad_num = sum(target_bin)
            total_num = len(target_bin)
            precison = bad_num / total_num
            tpr = bad_num / total_bad
            precison_list.append(precison)
            tpr_list.append(tpr)

        plt.figure(figsize=plt_size)
        plt.title("PR曲线")
        plt.xlabel("查全率")
        plt.ylabel("精确率")
        plt.plot(tpr_list, precison_list, color="tomato", label="PR曲线")
        plt.legend(loc="best")
        return plt.show()

    # 得分分布图
    def plot_score_hist(
        self,
        df: pd.DataFrame,
        target: str,
        score_col: str,
        plt_size: tuple[int, int] | None = None,
        cutoff: float | None = None,
    ) -> None:
        """
        df:数据集
        target:目标变量的字段名
        score_col:最终得分的字段名
        plt_size:图纸尺寸
        cutoff :划分拒绝/通过的点

        return :好坏用户的得分分布图
        """
        plt.figure(figsize=plt_size)
        x1 = df[df[target] == 1][score_col]
        x2 = df[df[target] == 0][score_col]
        sns.kdeplot(x1, fill=True, label="坏用户", color="hotpink")
        sns.kdeplot(x2, fill=True, label="好用户", color="seagreen")
        if cutoff is not None:
            plt.axvline(x=cutoff)
        plt.legend()
        plt.show()

    # 得分明细表
    def score_info(
        self,
        df: pd.DataFrame,
        score_col: str,
        target: str,
        x: float | None = None,
        y: float | None = None,
        step: float | None = None,
    ) -> pd.DataFrame:
        """
        df:数据集
        target:目标变量的字段名
        score_col:最终得分的字段名
        x:最小区间的左值，默认取分数最小值
        y:最大区间的右值，默认取分数最大值略上浮
        step:区间的分数间隔，默认 20

        return :得分明细表
        """
        if step is None:
            step = 20
        if step <= 0:
            raise ValueError(f"step 必须大于 0，当前为 {step!r}")
        if x is None:
            x = float(np.floor(df[score_col].min() / step) * step)
        if y is None:
            y = float(np.ceil((df[score_col].max() + 1) / step) * step)

        # 不修改调用方传入的 df
        df = df.copy()
        df["score_bin"] = pd.cut(df[score_col], bins=np.arange(x, y, step), right=True)
        total = df[target].count()
        bad = df[target].sum()
        good = total - bad

        group = df.groupby("score_bin", observed=False)
        score_info_df = pd.DataFrame()
        score_info_df["用户数"] = group[target].count()
        score_info_df["坏用户"] = group[target].sum()
        score_info_df["好用户"] = score_info_df["用户数"] - score_info_df["坏用户"]
        score_info_df["违约占比"] = score_info_df["坏用户"] / score_info_df["用户数"]
        score_info_df["累计用户"] = score_info_df["用户数"].cumsum()
        score_info_df["坏用户累计"] = score_info_df["坏用户"].cumsum()
        score_info_df["好用户累计"] = score_info_df["好用户"].cumsum()
        score_info_df["坏用户累计占比"] = score_info_df["坏用户累计"] / bad
        score_info_df["好用户累计占比"] = score_info_df["好用户累计"] / good
        score_info_df["累计用户占比"] = score_info_df["累计用户"] / total
        score_info_df["累计违约占比"] = score_info_df["坏用户累计"] / score_info_df["累计用户"]
        score_info_df = score_info_df.reset_index()
        return score_info_df

    # 绘制提升图和洛伦兹曲线
    def plot_lifting(
        self,
        df: pd.DataFrame,
        score_col: str,
        target: str,
        bins: int = 10,
        plt_size: tuple[int, int] | None = None,
    ) -> None:
        """
        df:数据集，包含最终的得分
        score_col:最终分数的字段名
        target:目标变量名
        bins:分数划分成的等份数
        plt_size:绘图尺寸

        return:提升图和洛伦兹曲线
        """
        score_list = list(df[score_col])
        label_list = list(df[target])
        items = sorted(zip(score_list, label_list, strict=True), key=lambda x: x[0])
        step = round(df.shape[0] / bins, 0)
        bad = df[target].sum()
        all_badrate = float(1 / bins)
        all_badrate_list = [all_badrate] * bins
        all_badrate_cum = list(np.cumsum(all_badrate_list))
        all_badrate_cum.insert(0, 0)

        score_bin_list = []
        bad_rate_list = []
        for i in range(0, bins, 1):
            index_a = int(i * step)
            index_b = int((i + 1) * step)
            score = [x[0] for x in items[index_a:index_b]]
            tup1 = (min(score),)
            tup2 = (max(score),)
            score_bin = tup1 + tup2
            score_bin_list.append(score_bin)
            label_bin = [x[1] for x in items[index_a:index_b]]
            bin_bad = sum(label_bin)
            bin_bad_rate = bin_bad / bad
            bad_rate_list.append(bin_bad_rate)
        bad_rate_cumsum = list(np.cumsum(bad_rate_list))
        bad_rate_cumsum.insert(0, 0)

        plt.figure(figsize=plt_size)
        x = score_bin_list
        y1 = bad_rate_list
        y2 = all_badrate_list
        y3 = bad_rate_cumsum
        y4 = all_badrate_cum
        plt.subplot(1, 2, 1)
        plt.title("提升图")
        plt.xticks(np.arange(bins) + 0.15, x, rotation=90)
        bar_width = 0.3
        plt.bar(np.arange(bins), y1, width=bar_width, color="hotpink", label="score_card")
        plt.bar(np.arange(bins) + bar_width, y2, width=bar_width, color="seagreen", label="random")
        plt.legend(loc="best")
        plt.subplot(1, 2, 2)
        plt.title("洛伦兹曲线图")
        plt.plot(y3, color="hotpink", label="score_card")
        plt.plot(y4, color="seagreen", label="random")
        plt.xticks(np.arange(bins + 1), rotation=0)
        plt.legend(loc="best")
        return plt.show()

    # 设定cutoff点，衡量有效性
    def rule_verify(
        self, df: pd.DataFrame, col_score: str, target: str, cutoff: float
    ) -> pd.DataFrame:
        """
        df:数据集
        target:目标变量的字段名
        col_score:最终得分的字段名
        cutoff :划分拒绝/通过的点

        return :混淆矩阵
        """
        # 不修改调用方传入的 df（原实现会往里塞一列 result）
        df = df.copy()
        df["result"] = np.where(df[col_score] <= cutoff, 30, 10)
        TP = df[(df["result"] == 30) & (df[target] == 1)].shape[0]
        FN = df[(df["result"] == 30) & (df[target] == 0)].shape[0]
        bad = df[df[target] == 1].shape[0]
        good = df[df[target] == 0].shape[0]
        refuse = df[df["result"] == 30].shape[0]

        acc = round(TP / refuse, 3)
        tpr = round(TP / bad, 3)
        fpr = round(FN / good, 3)
        pass_rate = round(refuse / df.shape[0], 3)
        matrix_df = pd.pivot_table(
            df,
            index="result",
            columns=target,
            aggfunc={col_score: pd.Series.count},
            values=col_score,
        )

        print(f"精确率:{acc}")
        print(f"查全率:{tpr}")
        print(f"误伤率:{fpr}")
        print(f"规则拒绝率:{pass_rate}")
        return matrix_df
