# 更新日志

本文档记录 Yihuier 的所有重要变更。

格式基于 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [0.5.0] - 2026-08-14

本次是一次**正确性修复版本**：修掉 8 个实测缺陷 + 12 个同族缺陷。
其中多个属于「结果错误但没有任何报错」，强烈建议所有使用者升级。

> ⚠️ **行为变更**（见文末「不兼容变更」）：`cal_scale` 的 B 值、`woe_transform`
> 的未命中处理、`score_transform` 的入参约定都有变化，升级前请阅读。

### 修复（P0：会导致结果错误且无报错）

- **`score_df_concat` 系数按位置配对**：`woe_df.col.unique()` 是"所有被分箱的变量"，
  `model.coef_[0]` 是"最终入模变量"，两者顺序与长度通常都不同。原实现按位置
  `zip`，长度不等时抛 `ValueError`，**长度相等时静默配错系数**。
  现改为按变量名对齐；已分箱但未入模的变量得分留空并告警。
- **`cal_scale` 的 PDO 完全失效**：分母 `ln(odds)-ln(2·odds)` 恒等于 `-ln2`、
  分子写死 20，导致 `B` 恒为 `-28.85`，与 PDO 无关。分数跨度被锁死，
  相邻十分位只差 3~4 分，业务无法使用。现改为标准公式 `B = -PDO/ln2`。
- **`min_bin`/`max_bin` 存的是箱内观测极值，不是分箱切点**：`pd.cut` 的真实切点
  被丢掉，相邻箱之间出现空隙，落在空隙里的样本**不命中任何箱、WOE 被静默赋 0**。
  现新增 `lower_bound`/`upper_bound`/`lower_closed`/`upper_closed`/`bin_kind`
  五列输出真实切点，`woe_transform` 按切点做区间匹配。

### 修复（P1）

- **`woe_transform` 用位置索引切 Series**：`x[np.where(...)[0]]` 走的是标签索引，
  `index` 不连续（如先过滤样本再建模，最自然的用法）时抛 `KeyError`。
  现统一走布尔掩码。
- **`np.in1d` 按值匹配导致共享边界值归错箱**：整数型变量（年龄、期数）且切点落在
  整数上时必然触发。现改用区间语义 + 开闭性。
- **缺失值必然漏出分箱**：`groupby(pd.cut(...))` 会丢掉 NaN 行，缺失样本既不入箱
  也拿不到 WOE。现缺失值显式成 `MISSING` 箱，未命中值返回 NaN 并告警。

### 修复（P2）

- **`binning_num` 的 `cart` 方法**：实现被注释但 docstring 仍宣称支持，传入后抛
  `UnboundLocalError: cannot access local variable 'bucket'`。现恢复实现并强制遵守
  `max_bin`；未知方法给明确 `ValueError`。
- **`binning_num` 的 `monotonic` 方法**：唯一值少时 `qcut` 抛
  `Bin edges must be unique`；`spearmanr` 返回 NaN 时判断反了会提前退出。
  现箱数上限受唯一值数量约束，单值变量给明确报错。

### 修复（举一反三，同族缺陷）

- **`woe_df_concat` 用 `df.columns.values[0]` 猜变量名**：只做 `binning_cate` 时
  `col` 列取到 `'min_bin'`，整个类别变量随后被映射成 0（静默）。
- **`bin_df` 整体覆盖**："先 num 后 cate"（README 的调用顺序）会丢掉数值分箱结果。
  现按变量名合并。
- **`var_stable` 用 `score_col` 给变量分箱**：变量与分数量纲不同，结果恒为空表。
- **`score_psi` 用 `inner` merge** 丢掉只在单侧出现的分数箱，PSI 被系统性低估；
  零占比还会算出 `inf`。
- **`calculate_psi` 静默丢弃越界样本**：`np.histogram` 会丢掉落在基准分箱外的点，
  实测实际分布右移 100 分时 5000 个对比样本只剩 2381 个（漏 52%），
  PSI 严重低估，监控形同虚设。现首尾分箱拉到 ±inf。
- **空箱产生静默错值**：ChiMerge 的哨兵切点 `10e10` 造出 `total=0` 的空箱，
  空箱 WOE 恒为 0。现剔除空箱并只保留值域内的切点。
- **`select_xgboost` 忽略 `imp_num`**：传 `imp_num=3` 仍返回全部变量
  （`select_rf` 行为正确，两者不一致）。
- **`score_info` 默认参数是 `None`**：不传 `x/y/step` 抛 `TypeError`。
  现从数据推导默认值。
- **`const_delete` 会删掉目标变量**：二分类 target 唯一值占比天然很低，
  会被当常变量删掉。现永不删 target。
- **`date_var_shift_binary` 的 `replace` 语义反了**：`replace=True` 反而保留原列。
- **`rule_verify` 往调用方 df 里塞 `result` 列**；**`score_transform` 把所有
  非 target 列清成 0**。现都不修改入参。

### 测试

- 新增 47 个回归测试，逐条锁定上述缺陷：
  `tests/test_binning_regression.py`、`tests/test_scorecard_regression.py`、
  `tests/test_round2_regression.py`
- 全量 `152 passed`

### 不兼容变更

1. **`cal_scale` 的 `B` 值变了**：从恒定 `-28.85` 变为 `-PDO/ln2`。
   依赖旧分数绝对值的 cut-off 阈值必须重新标定。
2. **`woe_transform` 对未命中任何分箱的取值返回 `NaN` 并告警**，不再静默返回 0。
   若下游必须拿到数字，请先处理缺失/异常值。
3. **`score_transform` 的入参必须是原始取值**（不是 WOE 值），
   因为分箱区间是按原始取值定义的。
4. **`woe_result_df` 新增 5 列**（`lower_bound`/`upper_bound`/`lower_closed`/
   `upper_closed`/`bin_kind`），缺失值会多出一个 `MISSING` 箱。
   `min_bin`/`max_bin` 保留原语义以兼容旧代码，但**不应再用于上线口径**。
5. **`score_df_concat` 对未入模的已分箱变量给 `NaN` 分**（原来借用别人的系数）。

## [0.4.0] - 2026-07-14

### 新增
- 🎯 **特征工程模块（FeatureEngineeringModule）**：评分卡场景的宽表特征衍生
  - 交叉特征：`gen_ratio()`（比率）、`gen_sum()`（求和）、`gen_diff()`（差分）、`gen_cross()`（通用四则运算）
  - 数学变换：`gen_transform()`，支持 log/log1p/sqrt/square/abs/reciprocal，非正值自动转 NaN
  - 缺失指示符：`gen_missing_flag()`，每列独立生成 0/1 flag，应在 fillna 之前调用
  - 批量交叉 + IV 预筛：`batch_cross()`，自动两两组合并复用 `binning_module.iv_num` 过滤低 IV 特征
  - Yihuier 类新增 `fe_module` 属性，位于流程中 dp_module 之后、binning_module 之前
  - 36 个单元测试覆盖所有函数（happy path + 边界：除零、负数、缺失、非法参数）

## [0.3.0] - 2026-05-XX

### 新增
- 集成 [optbinning](https://github.com/guillermo-navas-palencia/optbinning) 作为可选分箱方法
  - `pip install yihuier[optimal]` 后可用 `method='optbinning'`
  - 强制 WOE 单调、求解器更优（真实数据上 IV 均值 +10%、单调变量 50/93 vs 自研 1/93）
  - 内置兼容垫片，无需降级 sklearn

## [0.2.3] - 2026-04-XX

### 修复
- 修复 ChiMerge 最小占比合并循环的 IndexError

## [0.2.2] - 2026-04-29

### 修复
- 修复 ChiMerge 分箱的重复分箱边界 bug（`bins must increase monotonically` 错误）
  - 问题：ChiMerge 可能产生重复的分箱边界，导致 `pd.cut` 失败
  - 修复：使用 `sorted(set(cut))` 去重并排序分箱边界

## [0.2.1] - 2026-04-28

### 修复
- 修复 ChiMerge 分箱方法的 bug（`value_counts().to_frame()` 列名错误）
  - 问题：当变量唯一值超过 100 时，ChiMerge 分箱失败并抛出 `KeyError: 'col_map'`
  - 修复：正确设置 DataFrame 列名为 `'count'`

### 新增
- 新增 `ScorecardMonitorModule.calculate_psi()` 方法
  - 支持直接传入分数数组计算 PSI，无需指定分箱边界
  - 参数：`expected`, `actual`, `buckets=10`, `return_detail=False`
  - 返回 PSI 值或详细 PSI 表格
- Yihuier 类新增 `sm_module` 属性（评分卡监控模块）

### 改进
- 更新 risk-modeling Skill 文档，修复 API 使用示例

## [0.2.0] - 2026-04-23

### 新增
- 🤖 **AI 智能建模 Skill**：内置专业的风控建模 Skill，让 AI 助手自动引导完成 10 步建模全流程
  - 自动触发：当询问信用评分卡建模时自动激活
  - 质量保证：内置 AUC ≥ 0.65、KS ≥ 0.15、PSI < 0.25 质量标准
  - 智能诊断：自动检测问题并提供优化建议
- 📚 **完整的 VitePress 文档网站**
  - 模块化文档结构（指南、概念、API、示例）
  - GitHub Pages 自动部署
  - Mermaid 图表支持
  - 搜索功能
- ✅ **完善的测试框架**
  - 61 个单元测试，核心功能全覆盖
  - pytest 配置和 CI 集成
  - 测试覆盖率报告
- 🔧 **类型提示和代码规范化**
  - 完整的类型注解（Python 3.13+）
  - ruff 代码格式化和检查
  - 统一的代码风格

### 修复
- 修复文档中的死链问题（18 个）
- 修复绘图函数返回值类型不一致
- 修复分箱边界处理逻辑
- 修复数据预处理模块中的常变量删除逻辑
- 修复 XGBoost API 变更导致的兼容性问题

### 文档
- 新增快速开始指南
- 新增 API 参考文档
- 新增最佳实践指南
- 新增高级示例集合
- 新增 AI Skill 专题文档
- 新增架构设计文档

### 改进
- 优化项目结构和模块组织
- 改进错误处理和异常提示
- 增强 API 一致性和易用性
- 提升代码可维护性

### 技术栈
- Python 3.13+
- pandas >= 2.1.4
- scikit-learn >= 1.3.2
- xgboost >= 2.0.3
- matplotlib >= 3.8.2
- seaborn >= 0.12.2

## [0.1.13] - 2024-XX-XX

### 新增
- 🎉 首次发布 Yihuier 评分卡建模工具包
- 完整的面向对象建模架构
- 9 个核心模块：EDA、数据预处理、分箱、变量选择、模型评估、评分卡实现、评分卡监控、聚类、流水线
- 支持多种分箱方法：ChiMerge、等频、等距、单调性分箱
- 完整的 WOE 转换和 IV 计算
- 多种变量选择策略：XGBoost、随机森林、相关性筛选
- 评分卡刻度计算和分数转换
- PSI 稳定性分析和模型监控
- 完整的类型提示（Python 3.13+）
- 61 个单元测试，核心功能全覆盖
- AI 智能建模 Skill（Claude Code 支持）

### 文档
- 完整的 VitePress 文档站点
- 快速开始指南
- API 参考文档
- 最佳实践指南
- 高级示例集合
- 模块化文档结构

### 技术栈
- Python 3.13+
- pandas >= 2.1.4
- scikit-learn >= 1.3.2
- xgboost >= 2.0.3
- matplotlib >= 3.8.2
- seaborn >= 0.12.2

## [未发布]

### 计划中
- 更多分箱方法（决策树分箱、最优分箱）
- 模型对比和自动选择
- 更多评估指标和可视化
- GPU 加速支持
- 分布式计算支持

---

## 版本说明

- **[0.1.0]** - 初始发布版本，包含完整的评分卡建模功能
- **[未发布]** - 计划中的功能和改进
