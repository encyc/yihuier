"""监控 / 数据处理 / 变量选择模块的回归测试（第二轮举一反三发现的问题）。"""

import numpy as np
import pandas as pd
import pytest

from yihuier.scorecard_monitor import ScorecardMonitorModule
from yihuier.yihuier import Yihuier


def _yihuier(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "v1": rng.uniform(0, 10, n),
            "v2": rng.uniform(0, 10, n),
            "cat": rng.choice(["A", "B", "C"], n),
            "y": (rng.random(n) < 0.25).astype(int),
        }
    )
    return Yihuier(df, "y")


# ============ calculate_psi：越界样本不能被静默丢弃 ============

def test_calculate_psi_keeps_out_of_range_samples():
    """实际分布整体漂移时，落在基准分箱之外的点必须计入。"""
    rng = np.random.default_rng(0)
    expected = rng.normal(600, 30, 5000)
    actual = rng.normal(700, 30, 5000)  # 整体右移 100 分

    detail = ScorecardMonitorModule(_yihuier()).calculate_psi(
        expected, actual, buckets=10, return_detail=True
    )

    assert detail["基准样本数"].sum() == len(expected)
    assert detail["对比样本数"].sum() == len(actual), (
        "对比样本被分箱边界截断丢弃，PSI 会被系统性低估"
    )


def test_calculate_psi_monotonic_in_drift():
    """漂移越大，PSI 必须越大。"""
    rng = np.random.default_rng(1)
    expected = rng.normal(600, 30, 5000)
    monitor = ScorecardMonitorModule(_yihuier())

    psi_small = monitor.calculate_psi(expected, rng.normal(610, 30, 5000))
    psi_big = monitor.calculate_psi(expected, rng.normal(750, 30, 5000))
    assert psi_big > psi_small


# ============ var_stable：必须按变量本身分箱，且不能丢样本 ============

def test_var_stable_bins_by_variable_not_score():
    """线上样本要按被分析变量分箱，而不是按分数分箱。"""
    rng = np.random.default_rng(2)
    n = 600
    df = pd.DataFrame(
        {"v1": rng.uniform(0, 10, n), "y": (rng.random(n) < 0.2).astype(int)}
    )
    yh = Yihuier(df, "y")
    yh.binning_module.binning_num(["v1"], max_bin=3)
    score_result = yh.binning_module.woe_df_concat()
    score_result["score"] = np.arange(len(score_result))

    online = pd.DataFrame(
        {
            "id": np.arange(n),
            "v1": df["v1"].to_numpy(),
            "score": rng.uniform(0, 100, n),  # 与 v1 完全不同的量纲
        }
    )
    result = ScorecardMonitorModule(yh).var_stable(
        score_result, online, "v1", "id", "score", bins=[-np.inf, 3, 7, np.inf]
    )

    assert len(result) > 0, "var_stable 结果为空：线上样本没有分到任何箱"
    # 每个线上样本必须落在且仅落在一个箱里
    assert result["线上用户数"].sum() == n


def test_var_stable_reports_unknown_variable():
    yh = _yihuier()
    yh.binning_module.binning_num(["v1"], max_bin=3)
    score_result = yh.binning_module.woe_df_concat()
    score_result["score"] = 1

    online = pd.DataFrame({"id": [1, 2], "v9": [1.0, 2.0], "score": [1.0, 2.0]})
    with pytest.raises(ValueError, match="没有变量"):
        ScorecardMonitorModule(yh).var_stable(
            score_result, online, "v9", "id", "score", bins=[-np.inf, 1, np.inf]
        )


# ============ score_psi：不能丢只在一边出现的箱 ============

def test_score_psi_keeps_one_sided_bins():
    """只在线上出现的分数箱必须保留，否则 PSI 被低估。"""
    rng = np.random.default_rng(3)
    n = 1000
    model_df = pd.DataFrame({"id": range(n), "score": rng.normal(600, 30, n)})
    online_df = pd.DataFrame({"id": range(n), "score": rng.normal(780, 30, n)})

    result = ScorecardMonitorModule(_yihuier()).score_psi(
        model_df, online_df, "id", "score", 400, 900, 50
    )

    assert np.isfinite(result["PSI"].iloc[0]), "PSI 出现 inf，说明零占比没有兜底"
    # 建模样本里够不到的箱，线上有样本，必须体现出来
    assert result["线上样本户数"].sum() > 0


# ============ const_delete：不能删掉目标变量 ============

def test_const_delete_keeps_target():
    """二分类 target 的唯一值占比天然很低，绝不能被当常变量删掉。"""
    rng = np.random.default_rng(4)
    df = pd.DataFrame(
        {
            "cat": rng.choice(["A", "B"], 100),
            "num": rng.uniform(0, 1, 100),
            "y": rng.choice([0, 1], 100),
        }
    )
    yh = Yihuier(df, "y")
    result = yh.dp_module.const_delete(threshold=0.9)

    assert "y" in result.columns, "目标变量被当成常变量删掉了"
    assert "cat" not in result.columns  # 唯一值占比 2/100 < 0.9


# ============ date_var_shift_binary：replace 语义 ============

def test_date_var_shift_binary_replace_true_drops_original():
    df = pd.DataFrame({"d": ["20240101", "20240102"], "y": [0, 1]})
    yh = Yihuier(df, "y")
    result = yh.dp_module.date_var_shift_binary(["d"], replace=True)

    assert "d_binary" in result.columns
    assert "d" not in result.columns, "replace=True 应替换掉原始日期列"


def test_date_var_shift_binary_replace_false_keeps_original():
    df = pd.DataFrame({"d": ["20240101", "20240102"], "y": [0, 1]})
    yh = Yihuier(df, "y")
    result = yh.dp_module.date_var_shift_binary(["d"], replace=False)

    assert "d" in result.columns and "d_binary" in result.columns


# ============ select_xgboost：imp_num 必须生效 ============

def test_select_xgboost_respects_imp_num():
    rng = np.random.default_rng(5)
    n = 400
    df = pd.DataFrame({f"v{i}": rng.uniform(0, 1, n) for i in range(6)})
    df["y"] = (rng.random(n) < 0.3).astype(int)
    yh = Yihuier(df, "y")

    imp, rank, selected = yh.var_select_module.select_xgboost(
        [f"v{i}" for i in range(6)], imp_num=3
    )
    assert len(selected) == 3, "imp_num 被忽略，返回了全部变量"
    assert len(rank) == 3
    # 返回的是按重要性排序的 Top-N
    assert selected == list(rank["col"])


# ============ forward_delete_corr_ivfirst：删掉 IV 较低的那个 ============

def test_forward_delete_corr_ivfirst_keeps_higher_iv():
    """两个高相关变量，应保留 IV 更高者（原实现两个分支都删 row）。"""
    rng = np.random.default_rng(6)
    n = 800
    base = rng.normal(0, 1, n)
    df = pd.DataFrame(
        {
            "strong": base + rng.normal(0, 0.01, n),
            "weak": base + rng.normal(0, 0.01, n),
            "noise": rng.normal(0, 1, n),
        }
    )
    # strong 与 target 强相关，weak 几乎不相关但和 strong 高度共线
    df["y"] = (df["strong"] > 0).astype(int)
    yh = Yihuier(df, "y")

    iv_rank = pd.DataFrame({"col": ["strong", "weak"], "iv": [0.5, 0.01]})
    yh.binning_module.iv_df = iv_rank

    kept = yh.var_select_module.forward_delete_corr_ivfirst(
        ["strong", "weak"], threshold=0.5
    )
    assert "strong" in kept, f"应保留 IV 更高的 strong，实际保留 {kept}"
    assert "weak" not in kept


def test_forward_delete_corr_ivfirst_no_global_leak():
    """模块里不应再依赖 global iv_rank。"""
    import yihuier.var_select as vs

    src = open(vs.__file__, encoding="utf-8").read()
    assert "global iv_rank" not in src
