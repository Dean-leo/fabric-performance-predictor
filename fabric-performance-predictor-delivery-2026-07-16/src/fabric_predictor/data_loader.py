"""CSV/Excel 数据读取、列名标准化与基础类型清理。"""

from pathlib import Path
import re

import pandas as pd

from .config import COLUMN_ALIASES, NUMERIC_FEATURES


def normalize_column_name(name: object) -> str:
    """把列名转换为便于代码使用的形式，并应用常见中文映射。"""
    text = str(name).strip()
    mapped = COLUMN_ALIASES.get(text) or COLUMN_ALIASES.get(text.lower())
    if mapped:
        return mapped
    text = re.sub(r"[\s\-/（）()]+", "_", text.lower())
    return text.strip("_")


def normalize_frame_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """统一列名并拒绝标准化后的重复列；训练和预测共用同一规则。"""
    result = frame.copy()
    original = list(result.columns)
    result.columns = [normalize_column_name(c) for c in result.columns]
    if result.columns.duplicated().any():
        duplicates = result.columns[result.columns.duplicated(keep=False)].tolist()
        raise ValueError(f"列名标准化后出现重复列 {duplicates}。原始列：{original}")
    return result


def load_data(path: str | Path, *, target_column: str | None = None) -> pd.DataFrame:
    """读取 CSV/XLSX；文件不存在或目标列缺失时给出中文错误。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到数据文件：{path}。请检查 config.py 中的 DATA_PATH。")
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    elif path.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(path)
    else:
        raise ValueError(f"不支持的文件格式 {path.suffix}，请使用 CSV 或 XLSX。")
    frame = normalize_frame_columns(frame)
    for column in frame.select_dtypes(include="object"):
        frame[column] = frame[column].map(lambda x: x.strip().lower() if isinstance(x, str) else x)
    if target_column and target_column not in frame.columns:
        raise ValueError(f"数据中缺少目标列 '{target_column}'。现有列：{list(frame.columns)}")
    return frame


def coerce_expected_numeric(
    frame: pd.DataFrame,
    numeric_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """将预期数值列中的可解析字符串转成数值，并报告无法解析的数量。"""
    result = frame.copy()
    invalid: dict[str, int] = {}
    for column in numeric_columns or NUMERIC_FEATURES:
        if column not in result:
            continue
        before = result[column].notna()
        converted = pd.to_numeric(result[column], errors="coerce")
        invalid[column] = int((before & converted.isna()).sum())
        result[column] = converted
    return result, invalid
