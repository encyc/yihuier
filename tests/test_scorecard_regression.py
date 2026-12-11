"""评分卡实现模块的回归测试。

对应 yihuier-bugs-0.4.0.md 的 P0-1 / P0-2 及同族缺陷。
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from yihuier.yihuier import Yihuier


class _FakeModel:
    """只需要 intercept_ 的最小模型桩，用来单独验证刻度公式。"""

    intercept_ = np.array([0.5])


def _dummy_yihuier():
    return Yihuier(pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [0, 1, 0]}), "y")


# ============ P0-2：PDO 必须真正生效 ============

@pytest.mark.parametrize("pdo", [20, 40, 50, 100])
def test_cal_scale_honours_pdo(pdo):
    """B 必须等于 -PDO / ln(2)，与 odds 无关。"""
    A, B, base_score = _dummy_yihuier().si_module.cal_scale(
        score=600, odds=20, PDO=pdo, model=_FakeModel()
    )
    assert B == pytest.approx(-pdo / np.log(2), rel=1e-9)


def test_cal_scale_pdo_controls_score_span():
    """PDO 翻倍，同样的 logit 跨度对应的分数跨度也要翻倍。"""
    yh = _dummy_yihuier()
    logit_span = 2.0

    _, B20, _ = yh.si_module.cal_scale(score=600, odds=20, PDO=20, model=_FakeModel())
    _, B100, _ = yh.si_module.cal_scale(score=600, odds=20, PDO=100, model=_FakeModel())

    span20 = abs(B20 * logit_span)
    span100 = abs(B100 * logit_span)
    assert span100 == pytest.approx(span20 * 5, rel=1e-9)
    # 修复前 PDO 无效，跨度锁死在 ~28.85*logit_span，业务上不可用
    assert span100 > span20


def test_cal_scale_score_is_anchor_point():
    """odds 处的分数必须等于传入的 score，与实际 logit 无关。"""
    yh = _dummy_yihuier()
    for odds in (5, 19, 20, 50):
        A, B, _ = yh.si_module.cal_scale(score=600, odds=odds, PDO=20, model=_FakeModel())
        assert A + B * np.log(odds) == pytest.approx(600.0)


def test_cal_scale_rejects_bad_input():
    yh = _dummy_yihuier()
    with pytest.raises(ValueError):
        yh.si_module.cal_scale(score=600, odds=20, PDO=0, model=_FakeModel())
    with pytest.raises(ValueError):
        yh.si_module.cal_scale(score=600, odds=0, PDO=20, model=_FakeModel())


# ============ P0-1：系数必须按变量名对齐 ============

@pytest.fixture
def binned_model():
    """分箱 3 个变量，但只用其中 2 个建模，且入模顺序与分箱顺序相反。"""
    rng = np.random.default_rng(0)
    n = 800
    data = pd.DataFrame(
        {
            "a": rng.choice([1, 2, 3, 4], n),
            "b": rng.choice([1, 2, 3], n),
            "c": rng.choice([1, 2, 3, 4, 5], n),
        }
    )
    data["y"] = ((data["a"] == 4) | (data["b"] == 3)).astype(int)

    yh = Yihuier(data, "y")
    yh.binning_module.binning_num(["a", "b", "c"], max_bin=3)
    woe_df = yh.binning_module.woe_df_concat()
    data_woe = yh.binning_module.woe_transform()

    # 只用 c、a 建模，顺序刻意与分箱顺序 [a, b, c] 不同
    model = LogisticRegression(max_iter=1000).fit(data_woe[["c", "a"]], data["y"])
    return yh, woe_df, model


def test_score_df_concat_aligns_by_name(binned_model):
    """每个箱的分数必须用**它自己变量**的系数算出来。"""
    yh, woe_df, model = binned_model
    _, B, _ = yh.si_module.cal_scale(score=600, odds=20, PDO=20, model=model)
    score_df = yh.si_module.score_df_concat(woe_df, model, B=B)

    coef = dict(zip(["c", "a"], model.coef_[0], strict=True))
    for _, row in score_df.iterrows():
        if row["col"] not in coef:
            continue
        expected = round(coef[row["col"]] * row["woe"] * B, 0)
        assert row["score"] == pytest.approx(expected, abs=0.51), (
            f"变量 {row['col']} 的分数用错了系数"
        )


def test_score_df_concat_flags_variables_outside_model(binned_model):
    """已分箱但未入模的变量，得分应留空而不是借用别人的系数。"""
    yh, woe_df, model = binned_model
    _, B, _ = yh.si_module.cal_scale(score=600, odds=20, PDO=20, model=model)
    score_df = yh.si_module.score_df_concat(woe_df, model, B=B)

    assert score_df.loc[score_df["col"] == "b", "score"].isna().all()
    assert score_df.loc[score_df["col"].isin(["a", "c"]), "score"].notna().all()


def test_score_df_concat_requires_feature_order(binned_model):
    """没有 feature_names_in_ 且未显式传顺序时必须报错，不能靠位置猜。"""
    yh, woe_df, model = binned_model
    # 抹掉 sklearn 记录的列名，模拟用 ndarray 训练出的模型
    model.feature_names_in_ = None
    model.__dict__.pop("feature_names_in_", None)
    with pytest.raises(ValueError, match="入模变量顺序"):
        yh.si_module.score_df_concat(woe_df, model, B=-28.85)

    # 显式给出顺序即可正常工作
    result = yh.si_module.score_df_concat(woe_df, model, B=-28.85, feature_names=["c", "a"])
    assert result["score"].notna().any()


# ============ 分数转换只动评分卡内的列 ============

def test_score_transform_preserves_unrelated_columns(binned_model):
    """不在评分卡里的列必须保持原值（原实现会把它们清零）。"""
    yh, woe_df, model = binned_model
    _, B, _ = yh.si_module.cal_scale(score=600, odds=20, PDO=20, model=model)
    score_df = yh.si_module.score_df_concat(woe_df, model, B=B)

    source = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [1.0, 2.0, 3.0, 1.0],
            "c": [1.0, 2.0, 3.0, 5.0],
            "keepme": [10.0, 20.0, 30.0, 40.0],
            "y": [0, 1, 0, 1],
        }
    )
    out = yh.si_module.score_transform(source, "y", score_df)

    assert out["keepme"].tolist() == source["keepme"].tolist()
    assert out["y"].tolist() == source["y"].tolist()
    assert out["a"].nunique() <= len(score_df[score_df["col"] == "a"])


def test_score_transform_with_non_contiguous_index(binned_model):
    """分数转换同样不能因为 index 不连续而崩。"""
    yh, woe_df, model = binned_model
    _, B, _ = yh.si_module.cal_scale(score=600, odds=20, PDO=20, model=model)
    score_df = yh.si_module.score_df_concat(woe_df, model, B=B)

    source = pd.DataFrame({"a": [1.0] * 5, "c": [2.0] * 5, "y": [0, 1, 0, 1, 0]})
    source.index = [3, 7, 11, 19, 42]
    out = yh.si_module.score_transform(source, "y", score_df)
    assert list(out.index) == [3, 7, 11, 19, 42]


# ============ score_info / rule_verify 的入参安全性 ============

def test_score_info_works_with_default_arguments():
    """x/y/step 不传时不能 TypeError。"""
    yh = _dummy_yihuier()
    score_df = pd.DataFrame({"s": [500.0, 600.0, 700.0, 650.0], "y": [0, 1, 0, 1]})
    result = yh.si_module.score_info(score_df.copy(), score_col="s", target="y")
    assert isinstance(result, pd.DataFrame)
    assert len(result) > 0


def test_score_info_does_not_mutate_input():
    yh = _dummy_yihuier()
    score_df = pd.DataFrame({"s": [500.0, 600.0, 700.0, 650.0], "y": [0, 1, 0, 1]})
    before = list(score_df.columns)
    yh.si_module.score_info(score_df, score_col="s", target="y")
    assert list(score_df.columns) == before


def test_rule_verify_does_not_mutate_input():
    yh = _dummy_yihuier()
    score_df = pd.DataFrame({"s": [500.0, 600.0, 700.0, 650.0], "y": [0, 1, 0, 1]})
    before = list(score_df.columns)
    yh.si_module.rule_verify(score_df, col_score="s", target="y", cutoff=650)
    assert list(score_df.columns) == before, "rule_verify 不应往调用方的 df 里塞列"


# ============ 端到端：分数跨度与排序能力 ============

def test_end_to_end_scores_can_discriminate(binned_model):
    """PDO 生效后，好坏人分数应能拉开明显差距（修复前只有几十分）。

    score_transform 的入参是**原始取值**：分箱按原始区间定义。
    """
    yh, woe_df, model = binned_model
    _, B, base_score = yh.si_module.cal_scale(score=600, odds=20, PDO=50, model=model)
    score_df = yh.si_module.score_df_concat(woe_df, model, B=B)

    raw = yh.data.copy()
    scored = yh.si_module.score_transform(raw, "y", score_df)
    card_cols = [c for c in score_df["col"].unique() if c in scored.columns]
    total = scored[card_cols].sum(axis=1) + base_score

    good = total[raw["y"] == 0]
    bad = total[raw["y"] == 1]
    assert bad.mean() < good.mean(), "坏人得分应低于好人"
    assert total.max() - total.min() > 50, (
        f"分数跨度只有 {total.max() - total.min():.1f} 分，业务无法使用"
    )


def test_score_transform_needs_raw_values_not_woe(binned_model):
    """回归：把 WOE 值当成原始取值传入时，得分会全部塌成同一个数。

    这个断言锁定的是"文档契约"：score_transform 必须拿原始数据。
    """
    yh, woe_df, model = binned_model
    _, B, base_score = yh.si_module.cal_scale(score=600, odds=20, PDO=50, model=model)
    score_df = yh.si_module.score_df_concat(woe_df, model, B=B)

    data_woe = yh.binning_module.woe_transform()
    scored = yh.si_module.score_transform(data_woe, "y", score_df)
    card_cols = [c for c in score_df["col"].unique() if c in scored.columns]
    woe_total = scored[card_cols].sum(axis=1) + base_score

    raw_scored = yh.si_module.score_transform(yh.data.copy(), "y", score_df)
    raw_total = raw_scored[card_cols].sum(axis=1) + base_score

    # 原始取值算出的分数必须有区分度；WOE 入参则是错误用法
    assert raw_total.nunique() > 1
    assert woe_total.nunique() <= raw_total.nunique()
