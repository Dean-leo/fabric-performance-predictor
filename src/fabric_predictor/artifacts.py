"""版本化、可校验的模型产物发布与加载。"""

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import joblib

from .config import (
    BUNDLE_MANIFEST_PATH,
    BUNDLE_ROOT,
    METADATA_PATH,
    MODEL_PATH,
    SCHEMA_VERSION,
)
from .utils import save_json, sha256_file


class ArtifactIntegrityError(RuntimeError):
    """模型、元数据或清单不完整/不匹配时抛出。"""


def _atomic_joblib_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        joblib.dump(value, temporary_path)
        # 重新加载，避免把不可读产物发布出去。
        joblib.load(temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def publish_bundle(
    model: Any,
    metadata: dict,
    *,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
    bundle_root: Path | None = None,
    manifest_path: Path | None = None,
) -> dict:
    """先完整写入版本目录，最后原子切换 current 清单。

    ``best_model.joblib`` 和 ``model_metadata.json`` 仍会生成，供教学脚本查看；
    网页只加载带哈希校验的版本包，不会静默混用新旧文件。
    """
    artifact_id = str(metadata.get("artifact_id", "")).strip()
    if not artifact_id or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for ch in artifact_id):
        raise ValueError("metadata.artifact_id 缺失或包含不安全字符")

    model_path = Path(model_path)
    metadata_path = Path(metadata_path)
    bundle_root = Path(bundle_root or (model_path.parent / "bundles" if model_path != MODEL_PATH else BUNDLE_ROOT))
    manifest_path = Path(manifest_path or (model_path.parent / "current_bundle.json" if model_path != MODEL_PATH else BUNDLE_MANIFEST_PATH))
    bundle_root.mkdir(parents=True, exist_ok=True)
    final_dir = bundle_root / artifact_id
    if final_dir.exists():
        raise FileExistsError(f"模型版本目录已存在：{artifact_id}")
    temporary_dir = Path(tempfile.mkdtemp(prefix=f".{artifact_id}.", suffix=".tmp", dir=bundle_root))

    try:
        bundle_model = temporary_dir / "model.joblib"
        joblib.dump(model, bundle_model)
        joblib.load(bundle_model)
        model_sha256 = sha256_file(bundle_model)

        published_metadata = deepcopy(metadata)
        published_metadata["model_sha256"] = model_sha256
        bundle_metadata = temporary_dir / "metadata.json"
        save_json(published_metadata, bundle_metadata)
        metadata_sha256 = sha256_file(bundle_metadata)

        os.replace(temporary_dir, final_dir)
        relative_model = (final_dir / "model.joblib").relative_to(manifest_path.parent)
        relative_metadata = (final_dir / "metadata.json").relative_to(manifest_path.parent)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "artifact_id": artifact_id,
            "model_file": relative_model.as_posix(),
            "metadata_file": relative_metadata.as_posix(),
            "model_sha256": model_sha256,
            "metadata_sha256": metadata_sha256,
        }
        save_json(manifest, manifest_path)

        # 兼容快照不参与网页加载；即使复制中断，current 版本包仍然一致。
        _atomic_joblib_dump(model, model_path)
        save_json(published_metadata, metadata_path)
        return published_metadata
    finally:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)


def _resolve_inside(base: Path, relative: str) -> Path:
    candidate = (base / relative).resolve()
    try:
        candidate.relative_to(base.resolve())
    except ValueError as exc:
        raise ArtifactIntegrityError("模型清单包含越界路径") from exc
    return candidate


def load_current_bundle(
    manifest_path: Path = BUNDLE_MANIFEST_PATH,
) -> tuple[Any, dict]:
    """校验清单、模型和元数据哈希后再反序列化模型。"""
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError("尚未找到版本化模型包，请先运行：python scripts/train_model.py")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ArtifactIntegrityError(f"模型清单损坏：{exc}") from exc
    required = {"schema_version", "artifact_id", "model_file", "metadata_file", "model_sha256", "metadata_sha256"}
    missing = sorted(required - set(manifest))
    if missing:
        raise ArtifactIntegrityError(f"模型清单缺少字段：{missing}")
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ArtifactIntegrityError(
            f"模型 schema={manifest['schema_version']}，当前程序 schema={SCHEMA_VERSION}；请重新训练。"
        )

    model_file = _resolve_inside(manifest_path.parent, manifest["model_file"])
    metadata_file = _resolve_inside(manifest_path.parent, manifest["metadata_file"])
    if not model_file.exists() or not metadata_file.exists():
        raise ArtifactIntegrityError("当前模型版本文件不完整，请重新训练；系统不会回退到不匹配的旧文件。")
    if sha256_file(model_file) != manifest["model_sha256"]:
        raise ArtifactIntegrityError("模型文件哈希不匹配，已拒绝加载。")
    if sha256_file(metadata_file) != manifest["metadata_sha256"]:
        raise ArtifactIntegrityError("模型元数据哈希不匹配，已拒绝加载。")
    try:
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactIntegrityError("模型元数据不是有效 JSON。") from exc
    if metadata.get("artifact_id") != manifest["artifact_id"]:
        raise ArtifactIntegrityError("模型清单与元数据的 artifact_id 不一致。")
    if metadata.get("model_sha256") != manifest["model_sha256"]:
        raise ArtifactIntegrityError("元数据记录的模型哈希与清单不一致。")
    try:
        model = joblib.load(model_file)
    except Exception as exc:
        raise ArtifactIntegrityError(f"模型文件无法加载：{exc}") from exc
    return model, metadata


def current_bundle_token(manifest_path: Path = BUNDLE_MANIFEST_PATH) -> str:
    """供网页缓存键使用；重训练切换清单后会自动失效。"""
    path = Path(manifest_path)
    return sha256_file(path) if path.exists() else "missing"
