# 误差分析

本分析只标记高误差样品，不自动删除。本分析基于合成演示数据，只用于软件自检，不是实验误差结论。

## 总体情况

- 平均残差（参考值 - 模型估计）：1.387；残差单位为 `mm/s`，当前表现为：整体偏低估。
- 残差标准差：9.440。
- 高误差标记：测试集中绝对误差最高的 10%。

## 不同目标值区域

| target_region   |   count |   mean |   median |
|:----------------|--------:|-------:|---------:|
| low             |      16 |  6.846 |    5.551 |
| middle          |      16 |  7.596 |    5.551 |
| high            |      16 |  7.775 |    6.987 |

## 类别分组

### 按 `weave_type` 分组

| weave_type   |   count |   mean |   median |
|:-------------|--------:|-------:|---------:|
| plain        |      21 |  8.389 |    7.477 |
| satin        |      11 |  6.053 |    4.84  |
| twill        |      16 |  7.045 |    5.551 |
### 按 `fiber_type` 分组

| fiber_type       |   count |   mean |   median |
|:-----------------|--------:|-------:|---------:|
| cotton           |       5 | 10.896 |   12.832 |
| cotton/polyester |      38 |  7.246 |    5.551 |
| polyester        |       5 |  5.13  |    3.017 |


## 误差最大的样品

| sample_id   | batch_id   | weave_type   | fiber_type       |   absolute_error |   residual_true_minus_pred |
|:------------|:-----------|:-------------|:-----------------|-----------------:|---------------------------:|
| demo_0098   | b016       | plain        | cotton/polyester |          21.3644 |                    21.3644 |
| demo_0116   | b019       | twill        | cotton/polyester |          19.8515 |                    19.8515 |
| demo_0115   | b019       | twill        | cotton/polyester |          17.8547 |                   -17.8547 |
| demo_0160   | b026       | plain        | cotton/polyester |          17.5799 |                   -17.5799 |
| demo_0096   | b016       | plain        | cotton/polyester |          16.5782 |                    16.5782 |
| demo_0162   | b027       | twill        | cotton/polyester |          16.2519 |                    16.2519 |
| demo_0100   | b016       | plain        | cotton           |          16.0768 |                    16.0768 |
| demo_0223   | b037       | plain        | cotton           |          15.7119 |                   -15.7119 |
| demo_0072   | b012       | plain        | cotton/polyester |          14.6934 |                    14.6934 |
| demo_0157   | b026       | plain        | cotton/polyester |          13.5945 |                   -13.5945 |

## 解读限制

大误差可能来自随机噪声、批次效应、单位/录入错误或未进入模型的特殊工艺。真实数据中应逐条回查原始实验记录；不得为了提高指标直接删除这些样品。残差随预测值扩大可能提示异方差，但当前测试集较小，不能据此下定论。
