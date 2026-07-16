"""JSON 数据契约的加载、校验与单位规范化。

契约遵循项目 ``config/dataset_profile*.json`` 的 2.0 结构。真实透气率
数据只有在标准、测试条件、仪器/实验室、重复汇总规则和所有输入测量
来源都可追溯时才会通过；合成数据则必须明确标为 ``demo_only``，且不得
伪装成标准试验。任何关键字段缺失都会 fail closed。
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from datetime import date
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
from typing import Any

from .config import FIELD_SCHEMA, SCHEMA_VERSION, TARGET_SCHEMA
from .standards import UnknownStandardError, require_standard_topic
from .units import (
    UnitError,
    convert_series,
    normalize_unit,
    require_unit_family,
)


class DataContractError(ValueError):
    """数据契约不足以支持可信换算或建模。"""


_TARGET_CONDITION_FIELDS = (
    "standard",
    "pressure_difference_pa",
    "test_area_cm2",
    "conditioning_standard",
    "material_scope",
    "specimen_state",
    "airflow_direction",
    "tested_face",
    "instrument",
    "calibration_date",
    "laboratory",
    "report_id",
    "replicate_policy",
    "aggregation_rule",
    "measurement_date",
)

_INPUT_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "yarn_linear_density": (
        "measurement_origin",
        "standard",
        "specimen_source",
        "moisture_basis",
        "ply_definition",
    ),
    "thread_density": ("measurement_origin", "standard"),
    "mass_per_area": ("measurement_origin", "standard", "sampling_option"),
    "thickness": ("measurement_origin", "standard", "pressure_pa"),
    "porosity": ("measurement_origin", "definition", "method"),
}

_PLACEHOLDERS = {
    "unknown",
    "unk",
    "n/a",
    "na",
    "none",
    "null",
    "todo",
    "tbd",
    "待定",
    "待确认",
    "待填写",
    "未知",
    "不详",
    "请填写",
}


def _blank(value: object) -> bool:
    if value is None or value is False:
        return True
    if isinstance(value, str):
        text = value.strip()
        lowered = text.casefold()
        return (
            not text
            or lowered in _PLACEHOLDERS
            or lowered.startswith("请填写")
            or lowered.startswith("请写清")
        )
    if isinstance(value, Mapping):
        return not value or all(_blank(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return not value or all(_blank(item) for item in value)
    return False


def _finite_positive(value: object) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    try:
        numeric = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return False
    return numeric.is_finite() and numeric > 0


def _append_missing_fields(
    errors: list[str], mapping: Mapping[str, Any], fields: tuple[str, ...], path: str
) -> None:
    for field in fields:
        if field not in mapping:
            errors.append(f"{path}.{field} 缺失")


def _mapping_at(
    parent: Mapping[str, Any], key: str, errors: list[str], path: str = "contract"
) -> Mapping[str, Any]:
    value = parent.get(key)
    if not isinstance(value, Mapping):
        errors.append(f"{path}.{key} 必须是 JSON object")
        return {}
    return value


def _require_substantive(
    errors: list[str], mapping: Mapping[str, Any], field: str, path: str
) -> None:
    if field not in mapping:
        errors.append(f"{path}.{field} 缺失")
    elif _blank(mapping[field]):
        errors.append(f"{path}.{field} 必须填写可追溯内容，不能留空或使用占位词")


def _validate_iso_date(errors: list[str], value: object, path: str) -> None:
    if _blank(value):
        return
    if not isinstance(value, str):
        errors.append(f"{path} 必须使用 YYYY-MM-DD 日期字符串")
        return
    try:
        date.fromisoformat(value)
    except ValueError:
        errors.append(f"{path} 不是有效的 YYYY-MM-DD 日期")


def _validate_standard(
    errors: list[str],
    mapping: dict[str, Any],
    field: str,
    path: str,
    topics: str | tuple[str, ...],
    *,
    require_effective: bool = True,
) -> None:
    if field not in mapping:
        errors.append(f"{path}.{field} 缺失")
        return
    value = mapping[field]
    if _blank(value) or not isinstance(value, str):
        errors.append(f"{path}.{field} 必须声明已核对的标准号")
        return
    try:
        record = require_standard_topic(value, topics)
    except UnknownStandardError as exc:
        errors.append(f"{path}.{field}: {exc}")
        return
    if require_effective and not record.is_effective_on_as_of_date:
        errors.append(
            f"{path}.{field}: {record.identifier} 在目录核对日尚未生效或已失效"
        )
        return
    mapping[field] = record.identifier


def _validate_column_units(contract: dict[str, Any], errors: list[str]) -> None:
    units = contract.get("column_units")
    if not isinstance(units, Mapping):
        errors.append("contract.column_units 必须是列名到单位的 JSON object")
        return
    normalized_units = dict(units)
    schema = {**FIELD_SCHEMA, **TARGET_SCHEMA}
    for column, spec in schema.items():
        if spec.get("kind") != "numeric":
            continue
        if column not in units:
            errors.append(f"contract.column_units.{column} 缺失；系统禁止猜测列单位")
            continue
        unit = units[column]
        if not isinstance(unit, str):
            errors.append(f"contract.column_units.{column} 必须是单位字符串")
            continue
        try:
            normalized_units[column] = require_unit_family(unit, spec["quantity"])
        except UnitError as exc:
            errors.append(f"contract.column_units.{column}: {exc}")

    # 额外数值列即使暂未进入模型，也不允许携带未知单位。
    for column, unit in units.items():
        if column in schema:
            continue
        if not isinstance(unit, str):
            errors.append(f"contract.column_units.{column} 必须是单位字符串")
            continue
        try:
            normalized_units[column] = normalize_unit(unit)
        except UnitError as exc:
            errors.append(f"contract.column_units.{column}: {exc}")
    contract["column_units"] = normalized_units


def _validate_synthetic(contract: dict[str, Any], errors: list[str]) -> None:
    if contract.get("release_status") != "demo_only":
        errors.append("合成演示数据的 release_status 必须严格为 demo_only")

    target = _mapping_at(contract, "target_measurement", errors)
    _append_missing_fields(errors, target, ("measurement_origin", *_TARGET_CONDITION_FIELDS), "target_measurement")
    if target.get("measurement_origin") != "synthetic_formula":
        errors.append("合成演示 target_measurement.measurement_origin 必须为 synthetic_formula")
    for field in _TARGET_CONDITION_FIELDS:
        if field in target and not _blank(target[field]):
            errors.append(
                f"合成演示 target_measurement.{field} 必须为空，不能伪装成标准实测条件"
            )

    measurements = _mapping_at(contract, "input_measurements", errors)
    for group, fields in _INPUT_REQUIREMENTS.items():
        item = _mapping_at(measurements, group, errors, "input_measurements")
        _append_missing_fields(errors, item, fields, f"input_measurements.{group}")
        if item.get("measurement_origin") != "synthetic_formula":
            errors.append(
                f"合成演示 input_measurements.{group}.measurement_origin 必须为 synthetic_formula"
            )
        for field in fields:
            if field == "measurement_origin":
                continue
            if field in item and not _blank(item[field]):
                errors.append(
                    f"合成演示 input_measurements.{group}.{field} 必须为空"
                )


def _validate_real(contract: dict[str, Any], errors: list[str]) -> None:
    if contract.get("release_status") == "demo_only" or _blank(contract.get("release_status")):
        errors.append("真实数据必须填写非 demo_only 的 release_status")

    target_value = contract.get("target_measurement")
    target = _mapping_at(contract, "target_measurement", errors)
    if not isinstance(target_value, dict):
        # 只有 dict 才能安全写回规范标准号；Mapping 的自定义对象仍可检查其余字段。
        mutable_target: dict[str, Any] = dict(target)
        contract["target_measurement"] = mutable_target
        target = mutable_target
    _append_missing_fields(errors, target, ("measurement_origin", *_TARGET_CONDITION_FIELDS), "target_measurement")
    if target.get("measurement_origin") != "laboratory_measurement":
        errors.append("真实透气率 target_measurement.measurement_origin 必须为 laboratory_measurement")

    _validate_standard(errors, target, "standard", "target_measurement", "air_permeability")
    _validate_standard(errors, target, "conditioning_standard", "target_measurement", "conditioning")

    if not _finite_positive(target.get("pressure_difference_pa")):
        errors.append("target_measurement.pressure_difference_pa 必须是有限正数（Pa）")
    if not _finite_positive(target.get("test_area_cm2")):
        errors.append("target_measurement.test_area_cm2 必须是有限正数（cm²）")

    for field in (
        "material_scope",
        "specimen_state",
        "airflow_direction",
        "tested_face",
        "instrument",
        "calibration_date",
        "laboratory",
        "report_id",
        "replicate_policy",
        "aggregation_rule",
    ):
        _require_substantive(errors, target, field, "target_measurement")
    _validate_iso_date(errors, target.get("calibration_date"), "target_measurement.calibration_date")
    if "measurement_date" in target and not _blank(target.get("measurement_date")):
        _validate_iso_date(errors, target.get("measurement_date"), "target_measurement.measurement_date")

    replicate = target.get("replicate_policy")
    if isinstance(replicate, Mapping) and "count" in replicate:
        count = replicate["count"]
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            errors.append("target_measurement.replicate_policy.count 必须是正整数")

    measurements_value = contract.get("input_measurements")
    measurements = _mapping_at(contract, "input_measurements", errors)
    if not isinstance(measurements_value, dict):
        mutable_measurements: dict[str, Any] = dict(measurements)
        contract["input_measurements"] = mutable_measurements
        measurements = mutable_measurements

    topic_by_group: dict[str, str | tuple[str, ...]] = {
        "yarn_linear_density": "yarn_linear_density",
        "thread_density": "thread_density",
        "mass_per_area": "mass_per_area",
        "thickness": "thickness",
    }
    substantive_by_group = {
        "yarn_linear_density": ("specimen_source", "moisture_basis", "ply_definition"),
        "thread_density": (),
        "mass_per_area": ("sampling_option",),
        "thickness": (),
        "porosity": ("definition", "method"),
    }

    for group, fields in _INPUT_REQUIREMENTS.items():
        item_value = measurements.get(group)
        item = _mapping_at(measurements, group, errors, "input_measurements")
        if not isinstance(item_value, dict):
            mutable_item: dict[str, Any] = dict(item)
            if isinstance(measurements, dict):
                measurements[group] = mutable_item
            item = mutable_item
        _append_missing_fields(errors, item, fields, f"input_measurements.{group}")
        _require_substantive(errors, item, "measurement_origin", f"input_measurements.{group}")
        if item.get("measurement_origin") == "synthetic_formula":
            errors.append(
                f"真实数据 input_measurements.{group}.measurement_origin 不能是 synthetic_formula"
            )
        if group in topic_by_group:
            _validate_standard(
                errors,
                item,  # type: ignore[arg-type]
                "standard",
                f"input_measurements.{group}",
                topic_by_group[group],
            )
        for field in substantive_by_group[group]:
            _require_substantive(errors, item, field, f"input_measurements.{group}")

    thickness = measurements.get("thickness", {})
    if isinstance(thickness, Mapping) and not _finite_positive(thickness.get("pressure_pa")):
        errors.append("input_measurements.thickness.pressure_pa 必须是有限正数（Pa）")


def validate_data_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    """校验数据契约并返回不修改调用方对象的规范化副本。

    返回副本中的标准号和单位会转换为目录中的规范写法。所有错误会一次性
    汇总，便于用户补齐实验记录；只要存在一个错误就不会返回部分结果。
    """
    if not isinstance(contract, Mapping):
        raise DataContractError("数据契约根节点必须是 JSON object。")
    normalized: dict[str, Any] = deepcopy(dict(contract))
    errors: list[str] = []

    if normalized.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"schema_version 必须为 {SCHEMA_VERSION!r}，收到 {normalized.get('schema_version')!r}"
        )
    data_kind = normalized.get("data_kind")
    if data_kind not in {"synthetic_demo", "real_experiment"}:
        errors.append("data_kind 必须是 synthetic_demo 或 real_experiment")
    target = normalized.get("target")
    if target not in TARGET_SCHEMA:
        errors.append(f"target {target!r} 不在已声明的目标数据契约中")
    if _blank(normalized.get("source_description")):
        errors.append("source_description 必须说明数据来源，不能留空或保留模板占位词")

    _validate_column_units(normalized, errors)
    if data_kind == "synthetic_demo":
        _validate_synthetic(normalized, errors)
    elif data_kind == "real_experiment":
        _validate_real(normalized, errors)

    if errors:
        detail = "\n- ".join(errors)
        raise DataContractError(f"数据契约未通过可信门禁：\n- {detail}")
    return normalized


def load_data_contract(path: str | Path) -> dict[str, Any]:
    """从 UTF-8 JSON 文件加载契约；加载成功前必定完成严格校验。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到数据契约：{path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except json.JSONDecodeError as exc:
        raise DataContractError(
            f"数据契约不是有效 JSON：{path} 第 {exc.lineno} 行第 {exc.colno} 列"
        ) from exc
    return validate_data_contract(value)


def normalize_dataframe_units(
    frame,
    contract: Mapping[str, Any],
    canonical_units: Mapping[str, str],
):
    """按契约逐列换算 DataFrame，且不修改输入对象。

    ``canonical_units`` 通常传入 ``config.CANONICAL_UNITS``。真实数据中的
    缺失或非有限值会阻断换算；只有明确标记的合成演示允许原样保留缺失值。
    """
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - 项目依赖始终包含 pandas
        raise RuntimeError("normalize_dataframe_units 需要 pandas。") from exc
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame 必须是 pandas.DataFrame。")
    if not isinstance(canonical_units, Mapping):
        raise TypeError("canonical_units 必须是列名到规范单位的 mapping。")

    profile = validate_data_contract(contract)
    source_units = profile["column_units"]
    missing_columns = [column for column in canonical_units if column not in frame]
    if missing_columns:
        raise DataContractError(f"数据缺少需要单位规范化的列：{missing_columns}")
    missing_units = [column for column in canonical_units if column not in source_units]
    if missing_units:
        raise DataContractError(f"数据契约缺少列单位：{missing_units}")

    result = frame.copy()
    allow_missing = profile["data_kind"] == "synthetic_demo"
    for column, target_unit in canonical_units.items():
        result[column] = convert_series(
            result[column],
            source_units[column],
            target_unit,
            allow_missing=allow_missing,
        )
    result.attrs["column_units"] = {
        column: normalize_unit(unit) for column, unit in canonical_units.items()
    }
    result.attrs["data_kind"] = profile["data_kind"]
    return result


# 简短别名，便于脚本和未来版本平滑接入。
load_contract = load_data_contract
validate_contract = validate_data_contract
normalize_frame_units = normalize_dataframe_units

