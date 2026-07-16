# 数据质量报告

生成对象：`fabric_air_permeability_synthetic.csv`  
数据 SHA-256：`6cc27e6fe969fdcaf170a99dc65077e940becc1feccfe1ee0fe32c7cc5f85527`  
目标变量：`air_permeability`  
**本数据为演示合成数据，不可作为真实科研结论。**

## 数据概况

- 行数：240
- 列数：17
- 完全重复行：0
- 独立批次数：40
- 批次大小摘要：{'count': 40.0, 'mean': 6.0, 'std': 0.0, 'min': 6.0, '25%': 6.0, '50%': 6.0, '75%': 6.0, 'max': 6.0}
- 缺少的配置特征：无

## 缺失值

- `sample_id`: 0
- `batch_id`: 0
- `fiber_type`: 0
- `cotton_ratio`: 0
- `polyester_ratio`: 0
- `warp_yarn_linear_density`: 0
- `weft_yarn_linear_density`: 0
- `weave_type`: 0
- `warp_density`: 0
- `weft_density`: 0
- `fabric_weight`: 0
- `thickness`: 0
- `porosity`: 0
- `finishing_type`: 0
- `finishing_temperature`: 0
- `finishing_time`: 0
- `air_permeability`: 0

## 类别取值

- `fiber_type`: cotton, cotton/polyester, polyester
- `weave_type`: plain, satin, twill
- `finishing_type`: none, resin, softener

## 数值范围（已按数据契约换算为规范单位）

- `cotton_ratio`: 最小 0.7, 最大 99.2, 均值 49.3108
- `polyester_ratio`: 最小 0.8, 最大 99.3, 均值 50.6892
- `warp_yarn_linear_density`: 最小 10.0, 最大 40.0, 均值 24.4171
- `weft_yarn_linear_density`: 最小 10.0, 最大 39.9, 均值 24.8708
- `warp_density`: 最小 190.0, 最大 420.0, 均值 297.0667
- `weft_density`: 最小 150.0, 最大 360.0, 均值 252.0333
- `fabric_weight`: 最小 90.0, 最大 251.7, 均值 163.9288
- `thickness`: 最小 0.24, 最大 0.67, 均值 0.4916
- `porosity`: 最小 26.3, 最大 49.5, 均值 38.2138
- `finishing_temperature`: 最小 100.0, 最大 190.0, 均值 147.8792
- `finishing_time`: 最小 1.0, 最大 8.0, 均值 4.3917
- `air_permeability`: 最小 68.5, 最大 257.68, 均值 143.0469

## 异常与一致性检查

- 非有限值：{'cotton_ratio': 0, 'polyester_ratio': 0, 'warp_yarn_linear_density': 0, 'weft_yarn_linear_density': 0, 'warp_density': 0, 'weft_density': 0, 'fabric_weight': 0, 'thickness': 0, 'porosity': 0, 'finishing_temperature': 0, 'finishing_time': 0, 'air_permeability': 0}
- IQR 规则标记的潜在异常值数量：{'cotton_ratio': 0, 'polyester_ratio': 0, 'warp_yarn_linear_density': 0, 'weft_yarn_linear_density': 0, 'warp_density': 1, 'weft_density': 7, 'fabric_weight': 1, 'thickness': 1, 'porosity': 0, 'finishing_temperature': 2, 'finishing_time': 0, 'air_permeability': 2}
- 纤维比例之和不在 99%–101% 的行数：0
- 纤维比例含缺失、无法验证闭合的行数：0
- 重复样品编号：{'sample_id': 0}
- 疑似样品/批次标识列：['sample_id', 'batch_id']
- 疑似目标衍生列：未发现
- 物理边界问题：未发现

## 研究风险判断

- 样品编号不进入模型；存在批次时必须按批次隔离训练与测试。
- 单位由数据契约明确声明后换算，系统不会根据数值范围猜单位。
- 异常值仅标记，不自动删除；必须回查原始记录、仪器和试验条件。
- 透气率即使单位相同，压差、试验面积、调湿条件、气流方向或方法版本不同也不可直接混用。
- 类别拼写会清理大小写和首尾空格，但语义相同的不同术语仍需人工确认。

## 是否可以建模

仅可用于验证软件流程；数字预测在网页中被禁用。
