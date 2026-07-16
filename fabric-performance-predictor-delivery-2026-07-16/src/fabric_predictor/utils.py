"""项目通用小工具。"""

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np


def to_jsonable(value: Any) -> Any:
    """将 NumPy 等对象转换为 JSON 可保存的 Python 类型。"""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        converted = value.item()
        if isinstance(converted, float) and not np.isfinite(converted):
            return None
        return converted
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def save_json(data: dict, path: str | Path) -> None:
    """以严格 JSON 原子写入文件；NaN/Infinity 会在 ``to_jsonable`` 中转为 null。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(to_jsonable(data), ensure_ascii=False, indent=2, allow_nan=False)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def sha256_file(path: str | Path) -> str:
    """流式计算文件 SHA-256，用于追踪训练数据和模型产物。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(data: Any) -> str:
    """计算规范化 JSON 内容的 SHA-256。"""
    payload = json.dumps(to_jsonable(data), ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
