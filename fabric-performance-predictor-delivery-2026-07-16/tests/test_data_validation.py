from pathlib import Path

import pandas as pd
import pytest

from fabric_predictor.data_loader import coerce_expected_numeric, load_data
from fabric_predictor.data_validation import analyze_quality, validate_required_columns


def test_missing_file_has_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="找不到数据文件"):
        load_data(tmp_path / "missing.csv")


def test_missing_target_has_clear_error(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"x": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="缺少目标列"):
        load_data(path, target_column="air_permeability")


def test_missing_input_columns_has_clear_error():
    with pytest.raises(ValueError, match="缺少必要输入列"):
        validate_required_columns(pd.DataFrame({"a": [1]}), ["a", "b"])


def test_numeric_strings_are_converted():
    converted, invalid = coerce_expected_numeric(pd.DataFrame({"porosity": ["30.5", "错误", None]}))
    assert converted["porosity"].iloc[0] == 30.5
    assert pd.isna(converted["porosity"].iloc[1])
    assert invalid["porosity"] == 1


def test_quality_report_flags_ratio_sum():
    frame = pd.DataFrame({"air_permeability": [1, 2], "cotton_ratio": [50, 20], "polyester_ratio": [50, 20]})
    quality = analyze_quality(frame, "air_permeability")
    assert quality["fiber_ratio_sum_outside_99_101"] == 1
