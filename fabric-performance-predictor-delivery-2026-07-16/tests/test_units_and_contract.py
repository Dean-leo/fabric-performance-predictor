from copy import deepcopy
import json
import math

import pandas as pd
import pytest

from fabric_predictor.config import CANONICAL_UNITS, FIELD_SCHEMA, SCHEMA_VERSION, TARGET_SCHEMA
from fabric_predictor.data_contract import (
    DataContractError,
    load_data_contract,
    normalize_dataframe_units,
    validate_data_contract,
)
from fabric_predictor.standards import (
    AS_OF_DATE,
    STANDARD_CATALOG,
    UnknownStandardError,
    get_standard,
    require_standard_topic,
)
from fabric_predictor.units import (
    INTERNATIONAL_POUND_G,
    INTERNATIONAL_YARD_M,
    IncompatibleUnitError,
    SUPPORTED_UNIT_FAMILIES,
    UnitError,
    UnknownUnitError,
    convert_decimal,
    convert_value,
    normalize_unit,
    unit_family,
)


def _column_units() -> dict[str, str]:
    schema = {**FIELD_SCHEMA, **TARGET_SCHEMA}
    return {
        column: spec["canonical_unit"]
        for column, spec in schema.items()
        if spec.get("kind") == "numeric"
    }


def _demo_contract() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "data_kind": "synthetic_demo",
        "release_status": "demo_only",
        "target": "air_permeability",
        "source_description": "由固定随机种子和演示公式生成，仅验证软件流程。",
        "column_units": _column_units(),
        "target_measurement": {
            "measurement_origin": "synthetic_formula",
            "standard": None,
            "pressure_difference_pa": None,
            "test_area_cm2": None,
            "conditioning_standard": None,
            "material_scope": None,
            "specimen_state": None,
            "airflow_direction": None,
            "tested_face": None,
            "instrument": None,
            "calibration_date": None,
            "laboratory": None,
            "report_id": None,
            "replicate_policy": None,
            "aggregation_rule": None,
            "measurement_date": None,
        },
        "input_measurements": {
            "yarn_linear_density": {
                "measurement_origin": "synthetic_formula",
                "standard": None,
                "specimen_source": None,
                "moisture_basis": None,
                "ply_definition": None,
            },
            "thread_density": {
                "measurement_origin": "synthetic_formula",
                "standard": None,
            },
            "mass_per_area": {
                "measurement_origin": "synthetic_formula",
                "standard": None,
                "sampling_option": None,
            },
            "thickness": {
                "measurement_origin": "synthetic_formula",
                "standard": None,
                "pressure_pa": None,
            },
            "porosity": {
                "measurement_origin": "synthetic_formula",
                "definition": None,
                "method": None,
            },
        },
        "external_validation": {"performed": False, "description": None},
    }


def _real_contract() -> dict:
    contract = _demo_contract()
    contract.update(
        {
            "data_kind": "real_experiment",
            "release_status": "research_development",
            "source_description": "样品来自实验批次 B-2026-07，原始记录归档于报告 R-001。",
            "target_measurement": {
                "measurement_origin": "laboratory_measurement",
                "standard": "GB/T 5453-1997",
                "pressure_difference_pa": 100,
                "test_area_cm2": 20,
                "conditioning_standard": "GB/T 6529-2008",
                "material_scope": "机织服用织物",
                "specimen_state": "按报告记录调湿后的原样",
                "airflow_direction": "织物正面到反面",
                "tested_face": "织物正面",
                "instrument": {"model": "AP-TEST", "serial_number": "SN-001"},
                "calibration_date": "2026-06-15",
                "laboratory": {"name": "示例校验实验室", "record_id": "LAB-001"},
                "report_id": "R-001",
                "replicate_policy": {"count": 5, "rule": "不同位置独立试样"},
                "aggregation_rule": "按原始报告声明的算术平均值汇总",
                "measurement_date": "2026-07-01",
            },
            "input_measurements": {
                "yarn_linear_density": {
                    "measurement_origin": "laboratory_or_supplier_record",
                    "standard": "GB/T 4743-2009",
                    "specimen_source": "从同批织物拆取并关联原始记录",
                    "moisture_basis": "调湿后质量基准",
                    "ply_definition": "记录值对应成品股线总线密度",
                },
                "thread_density": {
                    "measurement_origin": "laboratory_measurement",
                    "standard": "GB/T 4668-1995",
                },
                "mass_per_area": {
                    "measurement_origin": "laboratory_measurement",
                    "standard": "GB/T 4669-2008",
                    "sampling_option": "按报告 R-001 所列取样方案",
                },
                "thickness": {
                    "measurement_origin": "laboratory_measurement",
                    "standard": "GB/T 3820-1997",
                    "pressure_pa": 1000,
                },
                "porosity": {
                    "measurement_origin": "laboratory_or_calculation",
                    "definition": "孔隙体积占织物表观体积的比例",
                    "method": "按报告 R-001 中记录的质量-密度计算法",
                },
            },
        }
    )
    return contract


@pytest.mark.parametrize(
    ("family", "value"),
    [
        ("yarn_linear_density", 25.0),
        ("thread_density", 80.0),
        ("mass_per_area", 180.0),
        ("length", 2.5),
        ("air_permeability", 12.0),
        ("percentage", 0.4),
        ("temperature", 300.0),
        ("time", 12.0),
        ("pressure", 1234.0),
        ("area", 0.25),
    ],
)
def test_every_supported_unit_round_trips(family, value):
    units = SUPPORTED_UNIT_FAMILIES[family]
    base = units[0]
    for unit in units:
        converted = convert_value(value, unit, base)
        restored = convert_value(converted, base, unit)
        assert restored == pytest.approx(value, rel=1e-12, abs=1e-12)


def test_exact_international_yard_pound_constants_are_used_for_ne_and_oz():
    expected_ne = INTERNATIONAL_POUND_G * 1000 / (840 * INTERNATIONAL_YARD_M)
    assert convert_decimal(1, "Ne", "tex") == expected_ne

    ounce_g = INTERNATIONAL_POUND_G / 16
    square_yard_m2 = INTERNATIONAL_YARD_M**2
    assert convert_decimal(1, "oz/yd²", "g/m²") == ounce_g / square_yard_m2


@pytest.mark.parametrize(
    ("value", "source", "target", "expected"),
    [
        (1, "dtex", "tex", 0.1),
        (9, "den", "tex", 1.0),
        (1, "threads/in", "threads/cm", 1 / 2.54),
        (1, "in", "mm", 25.4),
        (1, "ft³/(ft²·min)", "mm/s", 5.08),
        (1, "m³/(m²·min)", "mm/s", 1000 / 60),
        (32, "°F", "°C", 0),
        (273.15, "K", "°C", 0),
        (100, "%", "fraction", 1),
        (1, "h", "min", 60),
    ],
)
def test_known_conversions(value, source, target, expected):
    assert convert_value(value, source, target) == pytest.approx(expected)


def test_unit_aliases_are_explicit_and_normalized():
    assert normalize_unit("Ne(cotton 840 yd/lb)") == "Ne (cotton, 840 yd/lb)"
    assert normalize_unit("L/m2/s") == "L/(m²·s)"
    assert normalize_unit("μm") == "µm"
    assert unit_family("gsm") == "mass_per_area"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_values_are_rejected(value):
    with pytest.raises(UnitError):
        convert_value(value, "mm", "cm")


@pytest.mark.parametrize("value", [0, -1, -0.01])
@pytest.mark.parametrize("source,target", [("Nm", "tex"), ("Ne", "tex"), ("tex", "Nm")])
def test_zero_or_negative_inverse_yarn_counts_are_rejected(value, source, target):
    with pytest.raises(UnitError):
        convert_value(value, source, target)


def test_unknown_and_incompatible_units_are_rejected():
    with pytest.raises(UnknownUnitError):
        convert_value(1, "mystery-unit", "mm")
    with pytest.raises(IncompatibleUnitError):
        convert_value(1, "mm", "g/m²")


def test_standard_catalog_has_required_records_and_no_test_parameter_fields():
    required = {
        "GB/T 5453-1997",
        "GB/T 5453-2025",
        "ISO 9237:1995",
        "ASTM D737-18(2023)",
        "ISO 1144:2016",
        "GB/T 4743-2009",
        "ISO 7211-2:2024",
        "GB/T 4668-1995",
        "ISO 5084:1996",
        "GB/T 3820-1997",
        "ISO 3801:1977",
        "GB/T 4669-2008",
        "ISO 139:2005",
        "GB/T 6529-2008",
    }
    assert required <= STANDARD_CATALOG.keys()
    assert all(record.verified_as_of == AS_OF_DATE for record in STANDARD_CATALOG.values())
    assert get_standard("ASTM D737").identifier == "ASTM D737-18(2023)"
    with pytest.raises(UnknownStandardError):
        require_standard_topic("ISO 139:2005", "air_permeability")


def test_valid_demo_contract_passes_and_is_not_mutated():
    contract = _demo_contract()
    original = deepcopy(contract)
    validated = validate_data_contract(contract)
    assert validated["release_status"] == "demo_only"
    assert contract == original


def test_demo_contract_rejects_any_claimed_standard_condition():
    contract = _demo_contract()
    contract["target_measurement"]["standard"] = "ISO 9237:1995"
    with pytest.raises(DataContractError, match="必须为空"):
        validate_data_contract(contract)


@pytest.mark.parametrize("release_status", [None, "research_development"])
def test_synthetic_contract_must_be_demo_only(release_status):
    contract = _demo_contract()
    contract["release_status"] = release_status
    with pytest.raises(DataContractError, match="demo_only"):
        validate_data_contract(contract)


def test_valid_real_contract_passes_and_normalizes_aliases():
    contract = _real_contract()
    contract["target_measurement"]["standard"] = "ASTM D737"
    validated = validate_data_contract(contract)
    assert validated["target_measurement"]["standard"] == "ASTM D737-18(2023)"


@pytest.mark.parametrize(
    "field",
    [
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
    ],
)
def test_real_air_permeability_contract_fails_closed_when_condition_missing(field):
    contract = _real_contract()
    contract["target_measurement"][field] = None
    with pytest.raises(DataContractError):
        validate_data_contract(contract)


@pytest.mark.parametrize(
    ("group", "field"),
    [
        ("yarn_linear_density", "standard"),
        ("yarn_linear_density", "specimen_source"),
        ("yarn_linear_density", "moisture_basis"),
        ("yarn_linear_density", "ply_definition"),
        ("thread_density", "standard"),
        ("mass_per_area", "standard"),
        ("mass_per_area", "sampling_option"),
        ("thickness", "standard"),
        ("thickness", "pressure_pa"),
        ("porosity", "definition"),
        ("porosity", "method"),
    ],
)
def test_real_input_measurement_contract_fails_closed(group, field):
    contract = _real_contract()
    contract["input_measurements"][group][field] = None
    with pytest.raises(DataContractError):
        validate_data_contract(contract)


@pytest.mark.parametrize("field", ["pressure_difference_pa", "test_area_cm2"])
@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), "not-a-number"])
def test_real_target_requires_finite_positive_pressure_and_area(field, value):
    contract = _real_contract()
    contract["target_measurement"][field] = value
    with pytest.raises(DataContractError):
        validate_data_contract(contract)


def test_real_contract_rejects_unknown_or_wrong_topic_standard():
    contract = _real_contract()
    contract["target_measurement"]["standard"] = "UNKNOWN 123"
    with pytest.raises(DataContractError, match="未列入"):
        validate_data_contract(contract)

    contract = _real_contract()
    contract["target_measurement"]["standard"] = "ISO 139:2005"
    with pytest.raises(DataContractError, match="不能用于"):
        validate_data_contract(contract)


def test_not_yet_effective_standard_is_rejected_for_real_measurements():
    contract = _real_contract()
    contract["target_measurement"]["standard"] = "GB/T 5453-2025"
    with pytest.raises(DataContractError, match="尚未生效"):
        validate_data_contract(contract)


def test_column_units_are_required_known_and_compatible():
    contract = _real_contract()
    contract["column_units"].pop("air_permeability")
    with pytest.raises(DataContractError, match="禁止猜测"):
        validate_data_contract(contract)

    contract = _real_contract()
    contract["column_units"]["air_permeability"] = "g/m²"
    with pytest.raises(DataContractError, match="air_permeability"):
        validate_data_contract(contract)

    contract = _real_contract()
    contract["column_units"]["air_permeability"] = "made-up-unit"
    with pytest.raises(DataContractError, match="未知单位"):
        validate_data_contract(contract)


def test_contract_json_loader_validates_before_returning(tmp_path):
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(_demo_contract(), ensure_ascii=False), encoding="utf-8")
    assert load_data_contract(path)["data_kind"] == "synthetic_demo"

    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(DataContractError, match="不是有效 JSON"):
        load_data_contract(path)


def test_dataframe_unit_normalization_uses_contract_without_mutating_input():
    contract = _demo_contract()
    contract["column_units"].update(
        {
            "warp_yarn_linear_density": "dtex",
            "weft_yarn_linear_density": "Ne",
            "warp_density": "threads/in",
            "weft_density": "threads/cm",
            "fabric_weight": "kg/m²",
            "thickness": "µm",
            "porosity": "fraction",
            "finishing_temperature": "°F",
            "finishing_time": "s",
            "air_permeability": "m³/(m²·s)",
        }
    )
    row = {
        "cotton_ratio": 60,
        "polyester_ratio": 40,
        "warp_yarn_linear_density": 200,
        "weft_yarn_linear_density": 20,
        "warp_density": 100,
        "weft_density": 20,
        "fabric_weight": 0.18,
        "thickness": 500,
        "porosity": 0.4,
        "finishing_temperature": 212,
        "finishing_time": 120,
        "air_permeability": 0.5,
    }
    frame = pd.DataFrame([row])
    original = frame.copy(deep=True)
    result = normalize_dataframe_units(frame, contract, CANONICAL_UNITS)

    pd.testing.assert_frame_equal(frame, original)
    assert result.loc[0, "warp_yarn_linear_density"] == pytest.approx(20)
    assert result.loc[0, "warp_density"] == pytest.approx(100 / 2.54 * 10)
    assert result.loc[0, "fabric_weight"] == pytest.approx(180)
    assert result.loc[0, "thickness"] == pytest.approx(0.5)
    assert result.loc[0, "porosity"] == pytest.approx(40)
    assert result.loc[0, "finishing_temperature"] == pytest.approx(100)
    assert result.loc[0, "finishing_time"] == pytest.approx(2)
    assert result.loc[0, "air_permeability"] == pytest.approx(500)
    assert result.attrs["column_units"] == CANONICAL_UNITS


def test_dataframe_unit_normalization_rejects_nonfinite_real_values():
    contract = _real_contract()
    frame = pd.DataFrame([{column: 1.0 for column in CANONICAL_UNITS}])
    frame.loc[0, "thickness"] = math.nan
    with pytest.raises(UnitError):
        normalize_dataframe_units(frame, contract, CANONICAL_UNITS)

