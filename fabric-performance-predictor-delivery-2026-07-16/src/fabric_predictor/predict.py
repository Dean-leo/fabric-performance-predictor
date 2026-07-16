"""单位感知、默认拒绝不可信输入的预测入口。"""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .artifacts import ArtifactIntegrityError, load_current_bundle
from .config import BUNDLE_MANIFEST_PATH, FIELD_SCHEMA, METADATA_PATH, MODEL_PATH
from .data_loader import normalize_frame_columns
from .data_validation import composition_errors, physical_value_errors, validate_required_columns
from .units import UnitError, convert_series, convert_value, normalize_unit, units_compatible
from .utils import sha256_file


class PredictionBlockedError(RuntimeError):
    """当前模型未达到发布预测数字的条件。"""


class InputValidationError(ValueError):
    """某个预测输入不满足单位、物理或适用域要求。"""


def load_artifacts(
    model_path: Path | None = None,
    metadata_path: Path | None = None,
    *,
    manifest_path: Path = BUNDLE_MANIFEST_PATH,
) -> tuple[Any, dict]:
    """默认加载并校验版本包；显式传入两个旧路径时仅用于兼容/测试。"""
    if model_path is None and metadata_path is None:
        return load_current_bundle(manifest_path)
    if model_path is None or metadata_path is None:
        raise ValueError("兼容加载必须同时提供 model_path 和 metadata_path。")
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("尚未找到训练完成的模型或元数据，请先运行：python scripts/train_model.py")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactIntegrityError("模型元数据不是有效 JSON。") from exc
    expected_hash = metadata.get("model_sha256")
    if expected_hash and sha256_file(model_path) != expected_hash:
        raise ArtifactIntegrityError("模型与元数据哈希不匹配，已拒绝加载。")
    try:
        model = joblib.load(model_path)
    except Exception as exc:
        raise ArtifactIntegrityError(f"模型文件无法加载：{exc}") from exc
    return model, metadata


def _ensure_prediction_release(metadata: dict, allow_unreleased: bool) -> None:
    if metadata.get("prediction_enabled") is True or allow_unreleased:
        return
    reasons = metadata.get("prediction_blocking_reasons") or ["当前模型未通过发布门禁"]
    raise PredictionBlockedError("数字预测已禁用：" + "；".join(map(str, reasons)))


def _validated_unit_map(metadata: dict, input_units: dict[str, str] | None) -> dict[str, str]:
    numeric = metadata["numeric_features"]
    canonical = metadata.get("canonical_units", {})
    if input_units is None:
        raise InputValidationError("必须逐列明确输入单位；系统不会默认猜成训练单位。")
    missing = [column for column in numeric if not input_units.get(column)]
    if missing:
        raise InputValidationError(f"以下数值列没有声明单位：{missing}")
    result: dict[str, str] = {}
    for column in numeric:
        target_unit = canonical.get(column)
        if not target_unit:
            raise InputValidationError(f"模型元数据缺少 {column} 的规范单位，已拒绝预测。")
        try:
            source = normalize_unit(input_units[column])
            target = normalize_unit(target_unit)
            if not units_compatible(source, target):
                raise InputValidationError(
                    f"{column} 的单位 {source} 与模型规范单位 {target} 物理量不兼容。"
                )
        except UnitError as exc:
            raise InputValidationError(f"{column} 单位错误：{exc}") from exc
        result[column] = source
    return result


def _prepare_normalized_frame(
    frame: pd.DataFrame,
    metadata: dict,
    unit_map: dict[str, str],
    *,
    strict_domain: bool,
) -> tuple[pd.DataFrame, list[str]]:
    prepared = frame.copy()
    errors: list[str] = []
    warnings: list[str] = []
    canonical_units = metadata["canonical_units"]

    for column in metadata["numeric_features"]:
        original = prepared[column]
        converted = pd.to_numeric(original, errors="coerce")
        invalid = int((original.notna() & converted.isna()).sum())
        missing = int(converted.isna().sum())
        infinite = int(np.isinf(converted.to_numpy(dtype=float, na_value=np.nan)).sum())
        if invalid:
            errors.append(f"{column} 有 {invalid} 个无法解析的数值")
        if missing:
            errors.append(f"{column} 有 {missing} 个缺失值；预测端不使用中位数冒充实测输入")
        if infinite:
            errors.append(f"{column} 有 {infinite} 个 Infinity")
        if invalid or missing or infinite:
            continue
        try:
            prepared[column] = convert_series(
                converted,
                unit_map[column],
                canonical_units[column],
            )
        except UnitError as exc:
            errors.append(f"{column} 换算失败：{exc}")

    for column in metadata["categorical_features"]:
        values = prepared[column]
        missing = values.isna() | values.astype("string").str.strip().eq("")
        if missing.any():
            errors.append(f"{column} 有 {int(missing.sum())} 个缺失/空类别")
            continue
        prepared[column] = values.map(
            lambda value: value.strip().lower() if isinstance(value, str) else str(value).strip().lower()
        )
        known = set(metadata["categorical_values"].get(column, []))
        unknown = sorted(set(prepared[column]) - known)
        if unknown:
            errors.append(f"{column} 出现训练中未见类别：{unknown}")

    schema = metadata.get("field_schema") or {
        column: FIELD_SCHEMA[column] for column in metadata["features"] if column in FIELD_SCHEMA
    }
    errors.extend(
        physical_value_errors(
            prepared,
            schema=schema,
            columns=metadata["numeric_features"],
            allow_missing=False,
        )
    )
    errors.extend(composition_errors(prepared, allow_missing=False))

    domain_messages = range_warnings(prepared, metadata)
    if strict_domain:
        errors.extend(domain_messages)
    else:
        warnings.extend(domain_messages)

    if errors:
        # 保留出现顺序同时去重，避免“无法解析”和“物理边界”重复刷屏。
        unique = list(dict.fromkeys(errors))
        raise InputValidationError("；".join(unique))
    return prepared[metadata["features"]], warnings


def prepare_prediction_frame(
    data: pd.DataFrame,
    metadata: dict,
    *,
    input_units: dict[str, str] | None,
    strict_domain: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """统一列名、严格换算单位并检查物理边界和训练适用域。"""
    frame = normalize_frame_columns(data)
    validate_required_columns(frame, metadata["features"])
    unit_map = _validated_unit_map(metadata, input_units)
    return _prepare_normalized_frame(frame, metadata, unit_map, strict_domain=strict_domain)


def range_warnings(frame: pd.DataFrame, metadata: dict) -> list[str]:
    """对已经换算到规范单位的数据报告训练域外值。"""
    messages: list[str] = []
    for column, limits in metadata["numeric_ranges"].items():
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        count = int(((values < limits["min"]) | (values > limits["max"])).sum())
        if count:
            unit = metadata.get("canonical_units", {}).get(column, "")
            messages.append(
                f"{column} 有 {count} 行超出训练域 [{limits['min']}, {limits['max']}] {unit}"
            )
    return messages


def _target_output_unit(metadata: dict, output_unit: str | None) -> str:
    canonical = metadata["target_unit"]
    requested = normalize_unit(output_unit or canonical)
    if not units_compatible(canonical, requested):
        raise InputValidationError(f"目标单位 {requested} 与 {canonical} 不兼容。")
    return requested


def _predict_prepared(
    prepared: pd.DataFrame,
    model: Any,
    metadata: dict,
    output_unit: str,
) -> np.ndarray:
    canonical_prediction = np.asarray(model.predict(prepared), dtype=float)
    if not np.isfinite(canonical_prediction).all():
        raise InputValidationError("模型产生 NaN/Infinity，已拒绝发布结果。")
    if (canonical_prediction < 0).any():
        raise InputValidationError("模型产生物理上不可能的负透气率，已拒绝发布结果。")
    converted = np.array([
        convert_value(value, metadata["target_unit"], output_unit)
        for value in canonical_prediction
    ])
    return converted


def predict_batch(
    data: pd.DataFrame,
    model: Any,
    metadata: dict,
    *,
    input_units: dict[str, str] | None = None,
    output_unit: str | None = None,
    strict_domain: bool = True,
    allow_unreleased: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """逐行验证批量输入；被拒绝行保持预测为空并附原因。"""
    _ensure_prediction_release(metadata, allow_unreleased)
    normalized = normalize_frame_columns(data)
    validate_required_columns(normalized, metadata["features"])
    unit_map = _validated_unit_map(metadata, input_units)
    target_unit = _target_output_unit(metadata, output_unit)

    output = data.copy()
    prediction_column = f"predicted_{metadata['target']}"
    output[prediction_column] = np.nan
    output[f"{prediction_column}_unit"] = target_unit
    output["prediction_status"] = "REJECTED"
    output["prediction_error"] = ""
    messages: list[str] = []

    for position in range(len(normalized)):
        row = normalized.iloc[[position]].copy()
        try:
            prepared, row_warnings = _prepare_normalized_frame(
                row,
                metadata,
                unit_map,
                strict_domain=strict_domain,
            )
            value = float(_predict_prepared(prepared, model, metadata, target_unit)[0])
        except (InputValidationError, UnitError, ValueError) as exc:
            output.iloc[position, output.columns.get_loc("prediction_error")] = str(exc)
            messages.append(f"第 {position + 1} 行已拒绝：{exc}")
            continue
        output.iloc[position, output.columns.get_loc(prediction_column)] = value
        output.iloc[position, output.columns.get_loc("prediction_status")] = "VALID"
        if row_warnings:
            messages.extend(f"第 {position + 1} 行：{item}" for item in row_warnings)
    return output, messages


def predict_one(
    sample: dict[str, Any],
    model: Any,
    metadata: dict,
    *,
    input_units: dict[str, str] | None = None,
    output_unit: str | None = None,
    strict_domain: bool = True,
    allow_unreleased: bool = False,
) -> tuple[float, list[str]]:
    """严格验证单样品；任何问题都不返回数字。"""
    output, messages = predict_batch(
        pd.DataFrame([sample]),
        model,
        metadata,
        input_units=input_units,
        output_unit=output_unit,
        strict_domain=strict_domain,
        allow_unreleased=allow_unreleased,
    )
    if output.loc[output.index[0], "prediction_status"] != "VALID":
        raise InputValidationError(str(output.loc[output.index[0], "prediction_error"]))
    return float(output.loc[output.index[0], f"predicted_{metadata['target']}"]), messages
