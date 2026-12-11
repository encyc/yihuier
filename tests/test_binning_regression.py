"""分箱 / WOE 转换的回归测试。

每个用例对应 yihuier-bugs-0.4.0.md 里的一条缺陷，断言的是"修复后的行为"，
而不是当前的实现细节。
"""

import numpy as np
import pandas as pd
import pytest

from yihuier.yihuier import Yihuier


def _make_yihuier(x, y, target="y"):
    return Yihuier(pd.DataFrame({"x": x, "y": y}), target=target)


# ============ P0-3：分箱必须输出真实切点，箱与箱之间不能有"空隙" ============

def test_bins_have_real_cut_points():
    """woe_result_df 必须带 lower_bound/upper_bound/开闭性，而不是只用观测极值。"""
    rng = np.random.default_rng(0)
    n = 2000
    x = np.concatenate([rng.uniform(0, 5, 1000), rng.uniform(10, 20, 1000)])
    y = (rng.random(n) < np.where(x > 8, 0.4, 0.1)).astype(int)
    yh = _make_yihuier(x, y)

    yh.binning_module.binning_num(["x"], max_bin=4, method="ChiMerge", min_binpct=0.05)
    woe_df = yh.binning_module.woe_df_concat()

    for col in ["lower_bound", "upper_bound", "lower_closed", "upper_closed", "bin_kind"]:
        assert col in woe_df.columns, f"缺少真实切点列 {col}"

    # 相邻箱必须严丝合缝地接上（左开右闭 → 前箱 upper == 后箱 lower）
    bounds = woe_df[["lower_bound", "upper_bound"]].to_numpy()
    for i in range(len(bounds) - 1):
        assert bounds[i][1] == bounds[i + 1][0], (
            f"箱 {i} 的 upper_bound={bounds[i][1]} 与箱 {i + 1} 的 "
            f"lower_bound={bounds[i + 1][0]} 之间存在空隙"
        )


def test_no_sample_falls_through_bins():
    """所有训练样本都必须命中某个箱（原实现有 1 行落在空隙里被静默赋 WOE=0）。"""
    rng = np.random.default_rng(0)
    n = 2000
    x = np.concatenate([rng.uniform(0, 5, 1000), rng.uniform(10, 20, 1000)])
    y = (rng.random(n) < np.where(x > 8, 0.4, 0.1)).astype(int)
    yh = _make_yihuier(x, y)

    yh.binning_module.binning_num(["x"], max_bin=4, method="ChiMerge", min_binpct=0.05)
    yh.binning_module.woe_df_concat()
    data_woe = yh.binning_module.woe_transform()

    assert data_woe["x"].notna().all(), (
        f"有 {int(data_woe['x'].isna().sum())} 行未命中任何箱"
    )


@pytest.mark.parametrize("method", ["freq", "count", "ChiMerge", "cart", "monotonic"])
def test_all_methods_leaves_no_gap(method):
    """所有分箱方法产生的箱必须覆盖全域，落空即为静默错值。"""
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 100, 800)
    y = (rng.random(800) < 0.25).astype(int)
    yh = _make_yihuier(x, y)

    yh.binning_module.binning_num(["x"], max_bin=5, method=method)
    yh.binning_module.woe_df_concat()
    data_woe = yh.binning_module.woe_transform()

    assert data_woe["x"].notna().all(), f"method={method} 有样本落在分箱空隙里"


# ============ P1-1：index 不连续时不能抛 KeyError ============

def test_woe_transform_with_non_contiguous_index():
    """先过滤样本再分箱（index 保留原值）是最自然的用法，不能崩。"""
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"x": rng.uniform(0, 100, 600)})
    df["y"] = (rng.random(600) < 0.2).astype(int)
    filtered = df[df["x"] > 30]
    assert not filtered.index.equals(pd.RangeIndex(len(filtered)))

    yh = Yihuier(filtered.copy(), "y")
    yh.binning_module.binning_num(["x"], max_bin=3)
    yh.binning_module.woe_df_concat()

    data_woe = yh.binning_module.woe_transform()  # 修复前 KeyError
    assert data_woe["x"].notna().all()
    assert list(data_woe.index) == list(filtered.index)


# ============ P1-2：共享边界值 / 重复值必须按区间语义归箱 ============

def test_shared_boundary_value_goes_to_right_bin():
    """左开右闭区间下，边界值只应属于左侧那个箱。"""
    yh = _make_yihuier(np.array([1.0, 2.0, 3.0]), np.array([0, 1, 0]))
    yh.binning_module.woe_result_df = pd.DataFrame(
        {
            "col": ["x", "x"],
            "bin": ["(-inf, 3.0]", "(3.0, inf]"],
            "lower_bound": [-np.inf, 3.0],
            "upper_bound": [3.0, np.inf],
            "lower_closed": [False, False],
            "upper_closed": [True, True],
            "bin_kind": ["num", "num"],
            "woe": [-1.0, 1.0],
        }
    )
    transformed = yh.binning_module.woe_transform()

    assert transformed.loc[yh.data["x"] == 3.0, "x"].iloc[0] == -1.0


def test_duplicate_values_do_not_cross_bins():
    """整数变量大量重复值时，每行只能落进一个箱。"""
    rng = np.random.default_rng(3)
    x = rng.integers(1, 7, 900).astype(float)
    y = (rng.random(900) < 0.3).astype(int)
    yh = _make_yihuier(x, y)

    yh.binning_module.binning_num(["x"], max_bin=3)
    woe_df = yh.binning_module.woe_df_concat()
    transformed = yh.binning_module.woe_transform()

    assert transformed["x"].notna().all()
    # 每个 WOE 值必须恰好来自一个箱，不能出现"一箱的样本拿到另一箱的 WOE"
    assert set(transformed["x"].unique()).issubset(set(woe_df["woe"]))


# ============ P1-3：缺失值必须显式成箱，不能被静默赋 0 ============

def test_missing_values_get_their_own_bin():
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 100, 1000)
    x[:100] = np.nan
    y = (rng.random(1000) < 0.2).astype(int)
    yh = _make_yihuier(x, y)

    yh.binning_module.binning_num(["x"], max_bin=4)
    woe_df = yh.binning_module.woe_df_concat()

    assert (woe_df["bin_kind"] == "missing").any(), "缺失值没有独立成箱"
    # 缺失样本不能丢失
    assert woe_df["total"].sum() == 1000

    transformed = yh.binning_module.woe_transform()
    assert transformed.loc[pd.isna(yh.data["x"]), "x"].notna().all()


def test_unmatched_value_is_reported_not_silently_zero():
    """打分数据出现训练时未见过、且不在任何箱内的取值时，必须显式暴露。"""
    rng = np.random.default_rng(5)
    x = rng.choice([2.0, 3.0, 4.0, 5.0, 6.0], 500)
    y = (rng.random(500) < 0.3).astype(int)
    yh = _make_yihuier(x, y)
    yh.binning_module.binning_num(["x"], max_bin=3)
    yh.binning_module.woe_df_concat()

    # 人为把箱的可达范围收窄，模拟"训练时没见过的取值"
    bin_map = yh.binning_module.woe_result_df
    bin_map.loc[bin_map["bin_kind"] == "num", "lower_bound"] = 2.5
    yh.data = pd.DataFrame({"x": [-1.0, 3.0], "y": [0, 1]})

    transformed = yh.binning_module.woe_transform()
    assert pd.isna(transformed.loc[0, "x"]), "未命中任何箱时应为 NaN，而不是静默 0"


# ============ P2-1：cart 必须可用，未知方法必须明确报错 ============

def test_cart_method_works_and_respects_max_bin():
    rng = np.random.default_rng(6)
    x = rng.uniform(0, 20, 800)
    y = (rng.random(800) < 0.3).astype(int)

    for max_bin in (2, 3, 4, 6, 10):
        yh = _make_yihuier(x, y)
        yh.binning_module.binning_num(["x"], max_bin=max_bin, method="cart")
        woe_df = yh.binning_module.woe_df_concat()
        assert len(woe_df) <= max_bin, f"cart 忽略了 max_bin={max_bin}（实际 {len(woe_df)} 箱）"
        assert woe_df["total"].sum() == 800


def test_unknown_method_raises_clear_error():
    yh = _make_yihuier(np.array([1.0, 2.0, 3.0]), np.array([0, 1, 0]))
    with pytest.raises(ValueError, match="不支持的分箱方法"):
        yh.binning_module.binning_num(["x"], method="not-a-method")


# ============ P2-2：monotonic 不能在唯一值少时崩 ============

def test_monotonic_handles_low_cardinality():
    rng = np.random.default_rng(7)
    x = rng.choice([1.0, 2.0, 3.0], 500)
    y = (rng.random(500) < 0.3).astype(int)
    yh = _make_yihuier(x, y)

    yh.binning_module.binning_num(["x"], method="monotonic", n=5)
    yh.binning_module.woe_df_concat()
    assert yh.binning_module.woe_transform()["x"].notna().all()


def test_monotonic_single_value_raises_clear_error():
    yh = _make_yihuier(np.full(100, 5.0), np.zeros(100, dtype=int))
    with pytest.raises(ValueError, match="唯一值"):
        yh.binning_module.binning_num(["x"], method="monotonic")


# ============ 分箱结果按变量名合并，不互相覆盖 ============

@pytest.mark.parametrize("order", ["num_first", "cate_first"])
def test_num_and_cate_binning_coexist(order):
    """先做哪一种分箱都不应丢掉另一种的结果（原实现后一次覆盖前一次）。"""
    rng = np.random.default_rng(8)
    df = pd.DataFrame(
        {
            "cat": rng.choice(["A", "B"], 400),
            "num": rng.uniform(0, 10, 400),
            "y": (rng.random(400) < 0.25).astype(int),
        }
    )
    yh = Yihuier(df, "y")

    def do_cate():
        yh.binning_module.binning_cate(["cat"])

    def do_num():
        yh.binning_module.binning_num(["num"], max_bin=3)

    if order == "num_first":
        do_num()
        do_cate()
    else:
        do_cate()
        do_num()

    woe_df = yh.binning_module.woe_df_concat()
    assert set(woe_df["col"].unique()) == {"cat", "num"}

    transformed = yh.binning_module.woe_transform()
    assert transformed["cat"].nunique() <= 2
    assert transformed["num"].nunique() <= 3
    assert transformed[["cat", "num"]].notna().all().all()


def test_woe_df_concat_names_categorical_variable():
    """只做类别分箱时，col 必须是真实变量名（原实现取到了 'min_bin'）。"""
    rng = np.random.default_rng(9)
    df = pd.DataFrame(
        {"cat": rng.choice(["A", "B", "C"], 300), "y": (rng.random(300) < 0.3).astype(int)}
    )
    yh = Yihuier(df, "y")
    yh.binning_module.binning_cate(["cat"])

    woe_df = yh.binning_module.woe_df_concat()
    assert list(woe_df["col"].unique()) == ["cat"]
