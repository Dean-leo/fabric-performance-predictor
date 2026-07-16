"""数据质量与建模门禁。

报告型检查用于帮助回查；会使数字失去含义的问题则直接阻断训练，避免把
单位错误、物理矛盾或目标泄漏包装成模型结果。
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    FIELD_SCHEMA,
    GROUP_COLUMN,
    ID_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_SCHEMA,
)


class DataQualityError(ValueError):
    """表示数据不满足安全建模的最低条件。"""


def validate_required_columns(frame: pd.DataFrame, required: list[str]) -> None:
    """检查建模/预测所需列。"""
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"缺少必要输入列：{missing}。请检查列名和数据契约中的单位声明。")


def physical_value_errors(
    frame: pd.DataFrame,
    schema: dict[str, dict] | None = None,
    *,
    columns: list[str] | None = None,
    allow_missing: bool = False,
) -> list[str]:
    """检查已经换算到规范单位的数值是否满足不可违背的物理边界。"""
    schema = schema or {**FIELD_SCHEMA, **TARGET_SCHEMA}
    errors: list[str] = []
    for column in columns or list(schema):
        if column not in frame or column not in schema or schema[column].get("kind") != "numeric":
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        invalid_count = int((~np.isfinite(values.astype(float)) & values.notna()).sum())
        missing_count = int(values.isna().sum())
        if invalid_count:
            errors.append(f"{column} 含 {invalid_count} 个 NaN/Infinity 之外的非有限值")
        if missing_count and not allow_missing:
            errors.append(f"{column} 缺失或无法解析 {missing_count} 行")
        finite = values[np.isfinite(values.astype(float))]
        spec = schema[column]
        if "physical_min" in spec:
            count = int((finite < spec["physical_min"]).sum())
            if count:
                errors.append(
                    f"{column} 有 {count} 行小于物理下限 {spec['physical_min']} {spec.get('canonical_unit', '')}"
                )
        if "physical_min_exclusive" in spec:
            count = int((finite <= spec["physical_min_exclusive"]).sum())
            if count:
                errors.append(
                    f"{column} 有 {count} 行不大于物理下限 {spec['physical_min_exclusive']} {spec.get('canonical_unit', '')}"
                )
        if "physical_max" in spec:
            count = int((finite > spec["physical_max"]).sum())
            if count:
                errors.append(
                    f"{column} 有 {count} 行大于物理上限 {spec['physical_max']} {spec.get('canonical_unit', '')}"
                )
    return errors


def composition_errors(frame: pd.DataFrame, *, allow_missing: bool = False) -> list[str]:
    """当前二元棉/涤模型要求两种质量比例合计为 100%（容许录入舍入误差）。"""
    columns = ["cotton_ratio", "polyester_ratio"]
    if not all(column in frame for column in columns):
        return []
    ratios = frame[columns].apply(pd.to_numeric, errors="coerce")
    errors: list[str] = []
    missing_rows = int(ratios.isna().any(axis=1).sum())
    if missing_rows and not allow_missing:
        errors.append(f"棉/涤比例有 {missing_rows} 行缺失，无法验证组成闭合")
    sums = ratios.sum(axis=1, min_count=len(columns))
    bad = int((sums.notna() & ~sums.between(99.0, 101.0)).sum())
    if bad:
        errors.append(f"棉/涤比例合计有 {bad} 行不在 99%–101% 内")
    return errors


def enforce_training_gate(
    frame: pd.DataFrame,
    target: str,
    *,
    invalid_numeric: dict[str, int],
    data_kind: str,
) -> None:
    """对会产生虚假模型结果的问题 fail closed。"""
    validate_required_columns(frame, [*FEATURE_COLUMNS, target])
    errors: list[str] = []
    if target in FEATURE_COLUMNS:
        errors.append(f"目标列 {target} 同时出现在输入特征中，存在直接数据泄漏")
    if len(frame) < 10:
        errors.append("样本少于 10 行，无法完成当前训练/测试与交叉验证流程")
    invalid_total = sum(invalid_numeric.values())
    if invalid_total:
        errors.append(f"预期数值列共有 {invalid_total} 个无法解析的字符串")

    allow_demo_missing = data_kind == "synthetic_demo"
    errors.extend(
        physical_value_errors(
            frame,
            columns=[*NUMERIC_FEATURES, target],
            allow_missing=allow_demo_missing,
        )
    )
    errors.extend(composition_errors(frame, allow_missing=False))

    target_values = pd.to_numeric(frame[target], errors="coerce")
    if target_values.isna().any():
        errors.append(f"目标列 {target} 含缺失或无法解析的值")
    elif target_values.nunique(dropna=True) < 2:
        errors.append(f"目标列 {target} 是常量，回归评价没有意义")

    for identifier in ID_COLUMNS:
        if identifier in frame:
            missing = int(frame[identifier].isna().sum())
            duplicates = int(frame[identifier].duplicated(keep=False).sum())
            if missing:
                errors.append(f"{identifier} 缺失 {missing} 行")
            if duplicates:
                errors.append(f"{identifier} 有 {duplicates} 行重复；请明确重复测量分组而不是复用样品编号")

    if data_kind == "real_experiment":
        missing_features = int(frame[FEATURE_COLUMNS].isna().sum().sum())
        if missing_features:
            errors.append(f"真实数据的必需输入共有 {missing_features} 个缺失值；系统不以中位数冒充实测值")
        categorical_missing = int(frame[CATEGORICAL_FEATURES].isna().sum().sum())
        if categorical_missing:
            errors.append(f"真实数据的类别输入共有 {categorical_missing} 个缺失值")
        if GROUP_COLUMN not in frame:
            errors.append(f"真实数据缺少分组列 {GROUP_COLUMN}，无法隔离实验批次")
        else:
            if frame[GROUP_COLUMN].isna().any():
                errors.append(f"分组列 {GROUP_COLUMN} 存在缺失")
            groups = int(frame[GROUP_COLUMN].nunique(dropna=True))
            if groups < 4:
                errors.append(f"真实数据只有 {groups} 个独立批次；至少需要 4 个才能保留测试批次并做分组交叉验证")
        if frame.duplicated().any():
            errors.append(f"发现 {int(frame.duplicated().sum())} 行完全重复记录")

    if errors:
        formatted = "\n- ".join(errors)
        raise DataQualityError(f"数据未通过建模门禁：\n- {formatted}")


def analyze_quality(frame: pd.DataFrame, target: str) -> dict[str, Any]:
    """计算缺失、重复、异常范围与潜在泄漏风险摘要。"""
    validate_required_columns(frame, [target])
    missing = frame.isna().sum().astype(int).to_dict()
    categories = {
        c: sorted(frame[c].dropna().astype(str).unique().tolist())
        for c in CATEGORICAL_FEATURES if c in frame
    }
    numeric_summary: dict[str, dict] = {}
    outliers: dict[str, int] = {}
    nonfinite: dict[str, int] = {}
    for c in [*NUMERIC_FEATURES, target]:
        if c not in frame:
            continue
        values = pd.to_numeric(frame[c], errors="coerce")
        finite = values.replace([np.inf, -np.inf], np.nan)
        numeric_summary[c] = finite.describe().round(4).to_dict()
        q1, q3 = finite.quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers[c] = int(((finite < q1 - 1.5 * iqr) | (finite > q3 + 1.5 * iqr)).sum())
        nonfinite[c] = int(np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).sum())

    ratio_columns = [
        c for c in ["cotton_ratio", "polyester_ratio", "viscose_ratio", "wool_ratio", "other_fiber_ratio"]
        if c in frame
    ]
    ratio_bad = 0
    ratio_missing = 0
    if len(ratio_columns) >= 2:
        ratios = frame[ratio_columns].apply(pd.to_numeric, errors="coerce")
        sums = ratios.sum(axis=1, min_count=len(ratio_columns))
        ratio_missing = int(sums.isna().sum())
        ratio_bad = int((sums.notna() & ~sums.between(99.0, 101.0)).sum())

    duplicate_sample_ids = {
        c: int(frame[c].duplicated(keep=False).sum()) for c in ID_COLUMNS if c in frame
    }
    group_sizes = (
        frame[GROUP_COLUMN].value_counts(dropna=False).describe().round(3).to_dict()
        if GROUP_COLUMN in frame else {}
    )
    suspicious = [c for c in frame if c.lower().endswith(("_id", "编号", "序号"))]
    possible_leakage = [c for c in frame if c != target and target in c]
    return {
        "rows": len(frame), "columns": len(frame.columns), "column_names": list(frame.columns),
        "dtypes": {c: str(t) for c, t in frame.dtypes.items()}, "missing": missing,
        "duplicate_rows": int(frame.duplicated().sum()), "duplicate_sample_identifiers": duplicate_sample_ids,
        "group_count": int(frame[GROUP_COLUMN].nunique(dropna=True)) if GROUP_COLUMN in frame else 0,
        "group_size_summary": group_sizes, "categories": categories, "numeric_summary": numeric_summary,
        "nonfinite": nonfinite, "iqr_outliers": outliers,
        "fiber_ratio_sum_outside_99_101": ratio_bad, "fiber_ratio_rows_with_missing": ratio_missing,
        "suspected_identifier_columns": suspicious,
        "possible_target_derived_columns": possible_leakage,
        "missing_feature_columns": [c for c in FEATURE_COLUMNS if c not in frame],
        "physical_value_errors": physical_value_errors(frame, columns=[*NUMERIC_FEATURES, target], allow_missing=True),
    }


def write_quality_report(
    quality: dict[str, Any],
    path: str | Path,
    *,
    data_path: Path,
    target: str,
    demo: bool,
    data_sha256: str | None = None,
) -> None:
    """保存不暴露本机绝对路径的数据质量报告。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    warning = "**本数据为演示合成数据，不可作为真实科研结论。**" if demo else "本报告基于已声明数据契约的实验数据。"
    missing_lines = "\n".join(f"- `{k}`: {v}" for k, v in quality["missing"].items())
    category_lines = "\n".join(f"- `{k}`: {', '.join(v)}" for k, v in quality["categories"].items())
    range_lines = "\n".join(
        f"- `{k}`: 最小 {v.get('min')}, 最大 {v.get('max')}, 均值 {v.get('mean')}"
        for k, v in quality["numeric_summary"].items()
    )
    content = f"""# 数据质量报告

生成对象：`{data_path.name}`  
数据 SHA-256：`{data_sha256 or '未记录'}`  
目标变量：`{target}`  
{warning}

## 数据概况

- 行数：{quality['rows']}
- 列数：{quality['columns']}
- 完全重复行：{quality['duplicate_rows']}
- 独立批次数：{quality['group_count']}
- 批次大小摘要：{quality['group_size_summary'] or '无分组列'}
- 缺少的配置特征：{quality['missing_feature_columns'] or '无'}

## 缺失值

{missing_lines}

## 类别取值

{category_lines or '无类别列'}

## 数值范围（已按数据契约换算为规范单位）

{range_lines}

## 异常与一致性检查

- 非有限值：{quality['nonfinite']}
- IQR 规则标记的潜在异常值数量：{quality['iqr_outliers']}
- 纤维比例之和不在 99%–101% 的行数：{quality['fiber_ratio_sum_outside_99_101']}
- 纤维比例含缺失、无法验证闭合的行数：{quality['fiber_ratio_rows_with_missing']}
- 重复样品编号：{quality['duplicate_sample_identifiers']}
- 疑似样品/批次标识列：{quality['suspected_identifier_columns']}
- 疑似目标衍生列：{quality['possible_target_derived_columns'] or '未发现'}
- 物理边界问题：{quality['physical_value_errors'] or '未发现'}

## 研究风险判断

- 样品编号不进入模型；存在批次时必须按批次隔离训练与测试。
- 单位由数据契约明确声明后换算，系统不会根据数值范围猜单位。
- 异常值仅标记，不自动删除；必须回查原始记录、仪器和试验条件。
- 透气率即使单位相同，压差、试验面积、调湿条件、气流方向或方法版本不同也不可直接混用。
- 类别拼写会清理大小写和首尾空格，但语义相同的不同术语仍需人工确认。

## 是否可以建模

{'仅可用于验证软件流程；数字预测在网页中被禁用。' if demo else '只有通过数据契约和建模门禁后才会发布为研究开发模型。'}
"""
    path.write_text(content, encoding="utf-8")
