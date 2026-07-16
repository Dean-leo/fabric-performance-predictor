from copy import deepcopy

import pandas as pd
import pytest

from fabric_predictor.config import FEATURE_COLUMNS
from fabric_predictor.predict import (
    InputValidationError,
    PredictionBlockedError,
    load_artifacts,
    predict_batch,
    predict_one,
)


def test_single_prediction_returns_number(sample_frame, fitted_artifacts, canonical_input_units):
    model, metadata = fitted_artifacts
    value, warnings = predict_one(
        sample_frame[FEATURE_COLUMNS].iloc[0].to_dict(),
        model,
        metadata,
        input_units=canonical_input_units,
    )
    assert isinstance(value, float)
    assert isinstance(warnings, list)


def test_batch_prediction_keeps_row_count(sample_frame, fitted_artifacts, canonical_input_units):
    model, metadata = fitted_artifacts
    output, _ = predict_batch(
        sample_frame[FEATURE_COLUMNS].iloc[:4],
        model,
        metadata,
        input_units=canonical_input_units,
    )
    assert len(output) == 4
    assert "predicted_air_permeability" in output
    assert output["prediction_status"].eq("VALID").all()
    assert output["predicted_air_permeability"].notna().all()


def test_missing_feature_for_prediction_is_clear(sample_frame, fitted_artifacts, canonical_input_units):
    model, metadata = fitted_artifacts
    with pytest.raises(ValueError, match="缺少必要输入列"):
        predict_batch(
            sample_frame[["porosity"]],
            model,
            metadata,
            input_units=canonical_input_units,
        )


def test_unknown_category_is_rejected_without_number(
    sample_frame, fitted_artifacts, canonical_input_units
):
    model, metadata = fitted_artifacts
    row = sample_frame[FEATURE_COLUMNS].iloc[[0]].copy()
    row.loc[:, "weave_type"] = "new_weave"
    output, messages = predict_batch(
        row,
        model,
        metadata,
        input_units=canonical_input_units,
    )
    assert len(output) == 1
    assert output.loc[output.index[0], "prediction_status"] == "REJECTED"
    assert pd.isna(output.loc[output.index[0], "predicted_air_permeability"])
    assert "未见类别" in output.loc[output.index[0], "prediction_error"]
    assert any("未见类别" in item for item in messages)


def test_release_gate_blocks_unreleased_model(
    sample_frame, fitted_artifacts, canonical_input_units
):
    model, metadata = fitted_artifacts
    blocked_metadata = deepcopy(metadata)
    blocked_metadata["prediction_enabled"] = False
    blocked_metadata["prediction_blocking_reasons"] = ["仅有合成演示数据"]

    with pytest.raises(PredictionBlockedError, match="仅有合成演示数据"):
        predict_batch(
            sample_frame[FEATURE_COLUMNS].iloc[[0]],
            model,
            blocked_metadata,
            input_units=canonical_input_units,
        )


def test_missing_units_are_not_guessed(sample_frame, fitted_artifacts):
    model, metadata = fitted_artifacts
    with pytest.raises(InputValidationError, match="必须逐列明确输入单位"):
        predict_one(sample_frame[FEATURE_COLUMNS].iloc[0].to_dict(), model, metadata)


def test_incompatible_unit_is_rejected(
    sample_frame, fitted_artifacts, canonical_input_units
):
    model, metadata = fitted_artifacts
    wrong_units = {**canonical_input_units, "porosity": "g/m²"}
    with pytest.raises(InputValidationError, match="物理量不兼容"):
        predict_one(
            sample_frame[FEATURE_COLUMNS].iloc[0].to_dict(),
            model,
            metadata,
            input_units=wrong_units,
        )


def test_equivalent_input_units_produce_the_same_prediction(
    sample_frame, fitted_artifacts, canonical_input_units
):
    model, metadata = fitted_artifacts
    canonical_row = sample_frame[FEATURE_COLUMNS].iloc[0].to_dict()
    converted_row = dict(canonical_row)
    converted_row["cotton_ratio"] /= 100
    converted_row["polyester_ratio"] /= 100
    converted_row["warp_yarn_linear_density"] *= 10
    converted_row["weft_yarn_linear_density"] *= 10
    converted_row["thickness"] *= 1000
    converted_units = {
        **canonical_input_units,
        "cotton_ratio": "fraction",
        "polyester_ratio": "fraction",
        "warp_yarn_linear_density": "dtex",
        "weft_yarn_linear_density": "dtex",
        "thickness": "µm",
    }

    canonical_value, _ = predict_one(
        canonical_row, model, metadata, input_units=canonical_input_units
    )
    converted_value, _ = predict_one(
        converted_row, model, metadata, input_units=converted_units
    )
    assert converted_value == pytest.approx(canonical_value, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda row: row.update({"cotton_ratio": 99.0, "polyester_ratio": 99.0}), "比例合计"),
        (lambda row: row.update({"porosity": -999.0}), "物理下限"),
        (lambda row: row.update({"fabric_weight": "not-a-number"}), "无法解析"),
        (lambda row: row.update({"fiber_type": ""}), "缺失/空类别"),
    ],
    ids=["composition-198-percent", "negative-sentinel", "invalid-number", "empty-category"],
)
def test_invalid_rows_are_rejected_without_numeric_prediction(
    sample_frame,
    fitted_artifacts,
    canonical_input_units,
    mutator,
    message,
):
    model, metadata = fitted_artifacts
    row = sample_frame[FEATURE_COLUMNS].iloc[0].to_dict()
    mutator(row)

    output, messages = predict_batch(
        pd.DataFrame([row]),
        model,
        metadata,
        input_units=canonical_input_units,
    )

    assert output.loc[output.index[0], "prediction_status"] == "REJECTED"
    assert pd.isna(output.loc[output.index[0], "predicted_air_permeability"])
    assert message in output.loc[output.index[0], "prediction_error"]
    assert any(message in item for item in messages)


def test_out_of_training_domain_is_rejected_by_default(
    sample_frame, fitted_artifacts, canonical_input_units
):
    model, metadata = fitted_artifacts
    row = sample_frame[FEATURE_COLUMNS].iloc[0].to_dict()
    row["fabric_weight"] = metadata["numeric_ranges"]["fabric_weight"]["max"] + 1

    output, _ = predict_batch(
        pd.DataFrame([row]),
        model,
        metadata,
        input_units=canonical_input_units,
    )

    assert output.loc[output.index[0], "prediction_status"] == "REJECTED"
    assert pd.isna(output.loc[output.index[0], "predicted_air_permeability"])
    assert "超出训练域" in output.loc[output.index[0], "prediction_error"]


def test_batch_validates_rows_independently(
    sample_frame, fitted_artifacts, canonical_input_units
):
    model, metadata = fitted_artifacts
    rows = sample_frame[FEATURE_COLUMNS].iloc[:2].copy()
    rows.iloc[1, rows.columns.get_loc("porosity")] = -1

    output, _ = predict_batch(
        rows,
        model,
        metadata,
        input_units=canonical_input_units,
    )

    assert output["prediction_status"].tolist() == ["VALID", "REJECTED"]
    assert pd.notna(output.iloc[0]["predicted_air_permeability"])
    assert pd.isna(output.iloc[1]["predicted_air_permeability"])


def test_missing_model_prompts_training(tmp_path):
    with pytest.raises(FileNotFoundError, match="先运行"):
        load_artifacts(tmp_path / "missing.joblib", tmp_path / "missing.json")
