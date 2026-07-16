from pathlib import Path
import sys

from fabric_predictor.train import train_project

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from generate_demo_data import generate_demo_data  # noqa: E402


def test_training_flow_completes_on_demo_data(tmp_path):
    data_path = tmp_path / "tiny_synthetic.csv"
    generate_demo_data(rows=90, output=data_path)
    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "metadata.json"
    metadata = train_project(data_path=data_path, model_path=model_path, metadata_path=metadata_path,
                             report_dir=tmp_path / "reports", processed_dir=tmp_path / "processed")
    assert model_path.exists() and metadata_path.exists()
    assert metadata["rows_total"] == 90
    assert len(metadata["model_comparison"]) >= 5
