import json

import pytest

from fabric_predictor.artifacts import (
    ArtifactIntegrityError,
    load_current_bundle,
    publish_bundle,
)
from fabric_predictor.config import SCHEMA_VERSION


def _publish_test_bundle(tmp_path):
    models = tmp_path / "models"
    manifest = models / "current_bundle.json"
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "artifact_id": "test-artifact-001",
        "prediction_enabled": False,
    }
    published = publish_bundle(
        {"model": "test-only"},
        metadata,
        model_path=models / "best_model.joblib",
        metadata_path=models / "model_metadata.json",
        bundle_root=models / "bundles",
        manifest_path=manifest,
    )
    return manifest, published


def test_versioned_bundle_round_trip(tmp_path):
    manifest, published = _publish_test_bundle(tmp_path)

    model, loaded_metadata = load_current_bundle(manifest)

    assert model == {"model": "test-only"}
    assert loaded_metadata == published
    assert loaded_metadata["model_sha256"]


def test_metadata_tampering_is_rejected(tmp_path):
    manifest, _ = _publish_test_bundle(tmp_path)
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    metadata_path = manifest.parent / manifest_data["metadata_file"]
    metadata_path.write_text(
        metadata_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ArtifactIntegrityError, match="元数据哈希不匹配"):
        load_current_bundle(manifest)


def test_manifest_path_traversal_is_rejected(tmp_path):
    manifest, _ = _publish_test_bundle(tmp_path)
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    manifest_data["model_file"] = "../outside.joblib"
    manifest.write_text(
        json.dumps(manifest_data, ensure_ascii=False),
        encoding="utf-8",
    )

    with pytest.raises(ArtifactIntegrityError, match="越界路径"):
        load_current_bundle(manifest)
