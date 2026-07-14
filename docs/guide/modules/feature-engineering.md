# 特征工程模块 (FeatureEngineeringModule)

## 概述

`FeatureEngineeringModule` 提供评分卡场景常用的宽表特征衍生功能，位于建模流程中数据预处理之后、分箱之前。

### 主要功能

- **交叉特征** - 比率、求和、差分、通用四则运算
- **数学变换** - log、sqrt、square 等，处理偏态变量
- **缺失指示符** - 将缺失信息显式化为 0/1 特征
- **批量交叉 + IV 预筛** - 自动两两组合并用 IV 过滤

### 设计原则

- 所有方法返回新的 DataFrame（不原地修改），由用户赋值回 `yh.data`，与 `dp_module` 风格一致
- 仅处理扁平宽表（一行一客户），不涉及交易明细聚合
- 除零自动转为 NaN（非 inf），避免下游分箱报错

---

## 初始化

```python
from yihuier import Yihuier
import pandas as pd

data = pd.read_csv('data.csv')
yh = Yihuier(data, target='dlq_flag')

fe = yh.fe_module
```

---

## API 参考

### 1. gen_cross() - 通用四则运算

对两列做四则运算，生成新特征。

#### 语法

```python
fe.gen_cross(
    a: str,
    b: str,
    op: str,
    name: str
) -> pd.DataFrame
```

#### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `a` | str | 必填 | 第一个列名 |
| `b` | str | 必填 | 第二个列名 |
| `op` | str | 必填 | 运算符：`'+'`, `'-'`, `'*'`, `'/'` |
| `name` | str | 必填 | 新特征列名 |

#### 使用示例

```python
# 加法
yh.data = fe.gen_cross('balance', 'credit', '+', 'total_credit')

# 减法
yh.data = fe.gen_cross('income', 'debt', '-', 'net_income')

# 乘法
yh.data = fe.gen_cross('price', 'quantity', '*', 'revenue')

# 除法（除零 → NaN）
yh.data = fe.gen_cross('debt', 'income', '/', 'dti_ratio')
```

---

### 2. gen_ratio() - 比率特征

`gen_cross(num, den, '/', name)` 的语义化快捷方式，评分卡最常用（负债比、利用率等）。

#### 语法

```python
fe.gen_ratio(
    num: str,
    den: str,
    name: str
) -> pd.DataFrame
```

#### 使用示例

```python
# 负债收入比 (DTI)
yh.data = fe.gen_ratio('total_debt', 'annual_income', name='dti')

# 额度利用率
yh.data = fe.gen_ratio('balance', 'credit_limit', name='utilization')

# den == 0 时结果为 NaN（非 inf）
```

---

### 3. gen_sum() - 多列求和

#### 语法

```python
fe.gen_sum(
    cols: list[str],
    name: str
) -> pd.DataFrame
```

#### 使用示例

```python
# 多笔贷款总额
yh.data = fe.gen_sum(
    ['mortgage', 'auto_loan', 'credit_card', 'other_debt'],
    name='total_debt'
)
```

---

### 4. gen_diff() - 差分特征

#### 语法

```python
fe.gen_diff(
    a: str,
    b: str,
    name: str
) -> pd.DataFrame
```

#### 使用示例

```python
# 可用额度
yh.data = fe.gen_diff('credit_limit', 'balance', name='available_credit')
```

---

### 5. gen_transform() - 数学变换

对指定列做数学变换，处理偏态分布或非线性关系。

#### 语法

```python
fe.gen_transform(
    col: str,
    method: str,
    name: str
) -> pd.DataFrame
```

#### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `col` | str | 必填 | 原始列名 |
| `method` | str | 必填 | 变换方法（见下表） |
| `name` | str | 必填 | 新特征列名 |

#### 支持的变换方法

| 方法 | 说明 | 非正值处理 |
|------|------|-----------|
| `'log'` | 自然对数 ln(x) | x ≤ 0 → NaN |
| `'log1p'` | ln(1 + x) | x ≤ -1 → NaN |
| `'sqrt'` | 平方根 √x | x < 0 → NaN |
| `'square'` | 平方 x² | 正常计算 |
| `'abs'` | 绝对值 \|x\| | 正常计算 |
| `'reciprocal'` | 倒数 1/x | x = 0 → inf |

#### 使用示例

```python
# 收入取对数（处理右偏分布）
yh.data = fe.gen_transform('income', method='log1p', name='income_log')

# 金额取平方根
yh.data = fe.gen_transform('transaction_amount', method='sqrt', name='amount_sqrt')
```

> 💡 **提示**：`log1p` 比 `log` 更安全（对 0 值不会产生 NaN），适合收入、金额等非负偏态变量。

---

### 6. gen_missing_flag() - 缺失指示符

对每列生成独立的 0/1 flag 列：缺失 = 1，非缺失 = 0。应在 `fillna` **之前**调用。

#### 语法

```python
fe.gen_missing_flag(
    cols: list[str],
    prefix: str = 'miss_'
) -> pd.DataFrame
```

#### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `cols` | list[str] | 必填 | 需要生成缺失指示符的列名列表 |
| `prefix` | str | `'miss_'` | 新列名前缀，新列名为 `{prefix}{col}` |

#### 使用示例

```python
# 在 fillna 之前调用！
yh.data = fe.gen_missing_flag(['income', 'phone_verified'])
# → 新增 miss_income、miss_phone_verified 两列

# 自定义前缀
yh.data = fe.gen_missing_flag(['income'], prefix='is_na_')
# → 新增 is_na_income
```

> ⚠️ **重要**："是否缺失"本身在风控中常是强信号（如"收入缺失"可能暗示风险）。`dp_module.fillna` 填充后会抹掉缺失信息，因此缺失指示符必须在填充之前生成。每列独立生成（而非合并为一个 flag），因为不同变量的缺失含义不同。

---

### 7. batch_cross() - 批量交叉 + IV 预筛

自动对一组变量做两两组合交叉，并用 IV 过滤掉无区分力的特征。

#### 语法

```python
fe.batch_cross(
    col_list: list[str],
    ops: list[str] = ['/', '-'],
    iv_threshold: float = 0.02,
    max_features: int = 50,
    prefix: str = 'fe_'
) -> pd.DataFrame
```

#### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `col_list` | list[str] | 必填 | 参与交叉的列名列表 |
| `ops` | list[str] | `['/', '-']` | 运算符列表 |
| `iv_threshold` | float | 0.02 | IV 下限，低于此值的特征被丢弃 |
| `max_features` | int | 50 | 最多保留的特征数（按 IV 降序） |
| `prefix` | str | `'fe_'` | 新特征列名前缀 |

#### 使用示例

```python
# 批量交叉，IV 自动预筛
yh.data = fe.batch_cross(
    col_list=['income', 'debt', 'balance', 'credit_limit'],
    ops=['/', '-'],
    iv_threshold=0.02,
    max_features=50
)
# → 自动生成 fe_income_div_debt、fe_income_sub_debt 等特征
# → 仅保留 IV ≥ 0.02 的特征，最多 50 个
```

#### 命名规则

新特征列名格式：`{prefix}{a}_{op_name}_{b}`

| 运算符 | op_name |
|--------|---------|
| `+` | `add` |
| `-` | `sub` |
| `*` | `mul` |
| `/` | `div` |

例如 `fe_income_div_debt`、`fe_balance_sub_credit_limit`。

#### 工作原理

1. 对 `col_list` 做有序两两组合（i < j）× `ops`，生成所有候选特征
2. 调用 `binning_module.iv_num`（等频分箱）对候选特征计算 IV
3. 按 IV 降序排序，保留 IV ≥ `iv_threshold` 的特征
4. 截取前 `max_features` 个，与原始数据一起返回

---

## 完整使用流程

### 特征工程在建模流程中的位置

```mermaid
flowchart LR
    A[EDA] --> B[数据预处理<br/>dp_module]
    B --> C[特征工程<br/>fe_module]
    C --> D[变量分箱<br/>binning_module]
    D --> E[WOE 转换]
    E --> F[变量选择<br/>var_select_module]
```

### 推荐的特征工程流程

```python
from yihuier import Yihuier
import pandas as pd

# 初始化
data = pd.read_csv('data.csv')
yh = Yihuier(data, target='dlq_flag')

# ===== 第 1 步：缺失指示符（必须在 fillna 之前） =====
yh.data = yh.fe_module.gen_missing_flag(['income', 'assets'])
# → 新增 miss_income、miss_assets

# ===== 第 2 步：业务交叉特征 =====
# 负债收入比
yh.data = yh.fe_module.gen_ratio('total_debt', 'income', name='dti')
# 额度利用率
yh.data = yh.fe_module.gen_ratio('balance', 'credit_limit', name='utilization')
# 可用额度
yh.data = yh.fe_module.gen_diff('credit_limit', 'balance', name='available')

# ===== 第 3 步：数学变换 =====
# 收入取对数（处理右偏）
yh.data = yh.fe_module.gen_transform('income', method='log1p', name='income_log')

# ===== 第 4 步：批量交叉 + IV 预筛 =====
yh.data = yh.fe_module.batch_cross(
    col_list=['income', 'debt', 'balance', 'credit_limit'],
    ops=['/', '-'],
    iv_threshold=0.02,
    max_features=30
)

# ===== 之后进入分箱流程 =====
binning_vars = [c for c in yh.get_numeric_variables() if c != yh.target]
bin_df, iv_value = yh.binning_module.binning_num(
    col_list=binning_vars,
    max_bin=5,
    method='ChiMerge'
)
```

---

## 特征日志 (feature_log)

每次调用特征生成方法，都会在 `fe_module.feature_log` 中记录一条日志：

```python
yh.fe_module.gen_ratio('debt', 'income', name='dti')
yh.fe_module.gen_transform('income', method='log1p', name='income_log')

# 查看已生成的特征
for entry in yh.fe_module.feature_log:
    print(entry)
# {'name': 'dti', 'source': ('debt', 'income'), 'method': 'ratio'}
# {'name': 'income_log', 'source': 'income', 'method': 'transform:log1p'}
```

---

## 注意事项

### 1. 调用顺序

特征工程的正确顺序：

```
gen_missing_flag → gen_ratio/gen_cross → gen_transform → batch_cross → fillna → binning
```

- `gen_missing_flag` 必须在 `fillna` 之前（填充会抹掉缺失信息）
- 特征生成在分箱之前（衍生特征也需要参与分箱）
- `batch_cross` 建议放在手动特征之后（它自带 IV 预筛，可以评估手动特征之外的可能性）

### 2. 除零处理

`gen_cross`、`gen_ratio`、`batch_cross` 的除法运算，当分母为 0 时结果为 NaN（非 inf）。NaN 在后续分箱中会落入独立箱，不会报错。

### 3. 不要过度衍生

`batch_cross` 配合 `max_features` 可以控制特征数量。评分卡建议入模变量 7-15 个，特征工程的目的是丰富候选池，最终变量数由 `var_select_module` 控制。

---

## 相关文档

- [数据预处理模块](data-processing.md) - 特征工程前的数据清洗
- [分箱模块](binning.md) - 特征工程后的变量分箱
- [变量选择模块](var-select.md) - 从衍生特征中筛选入模变量
