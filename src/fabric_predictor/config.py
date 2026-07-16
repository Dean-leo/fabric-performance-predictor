"""项目配置与字段数据契约。

模型内部只使用这里声明的规范单位。原始数据使用什么单位，必须在
``config/dataset_profile.json`` 中逐列声明，训练时再在内存中换算；
不得根据数值大小猜测单位。
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "demo" / "fabric_air_permeability_synthetic.csv"
DATASET_PROFILE_PATH = PROJECT_ROOT / "config" / "dataset_profile.json"

SCHEMA_VERSION = "2.0"
TARGET_COLUMN = "air_permeability"
TARGET_NAME_ZH = "透气率"
TARGET_UNIT = "mm/s"

RANDOM_STATE = 42
TEST_SIZE = 0.20
ID_COLUMNS = ["sample_id"]
GROUP_COLUMN = "batch_id"

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"  # 兼容旧脚本的快照；网页不直接信任它。
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
BUNDLE_ROOT = PROJECT_ROOT / "models" / "bundles"
BUNDLE_MANIFEST_PATH = PROJECT_ROOT / "models" / "current_bundle.json"
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_MANIFEST_PATH = REPORT_DIR / "current_report.json"
FIGURE_DIR = REPORT_DIR / "figures"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

NUMERIC_FEATURES = [
    "cotton_ratio", "polyester_ratio", "warp_yarn_linear_density", "weft_yarn_linear_density",
    "warp_density", "weft_density", "fabric_weight", "thickness", "porosity",
    "finishing_temperature", "finishing_time",
]
CATEGORICAL_FEATURES = ["fiber_type", "weave_type", "finishing_type"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# quantity 对应 units.py 中的单位族。physical_min/max 是物理边界，不是经验“正常值”。
FIELD_SCHEMA = {
    "cotton_ratio": {
        "label_zh": "棉纤维质量比例", "kind": "numeric", "quantity": "percentage",
        "canonical_unit": "%", "physical_min": 0.0, "physical_max": 100.0,
    },
    "polyester_ratio": {
        "label_zh": "涤纶质量比例", "kind": "numeric", "quantity": "percentage",
        "canonical_unit": "%", "physical_min": 0.0, "physical_max": 100.0,
    },
    "warp_yarn_linear_density": {
        "label_zh": "经纱线密度（纱支）", "kind": "numeric", "quantity": "yarn_linear_density",
        "canonical_unit": "tex", "physical_min_exclusive": 0.0,
    },
    "weft_yarn_linear_density": {
        "label_zh": "纬纱线密度（纱支）", "kind": "numeric", "quantity": "yarn_linear_density",
        "canonical_unit": "tex", "physical_min_exclusive": 0.0,
    },
    "warp_density": {
        "label_zh": "经密", "kind": "numeric", "quantity": "thread_density",
        "canonical_unit": "threads/10 cm", "physical_min_exclusive": 0.0,
    },
    "weft_density": {
        "label_zh": "纬密", "kind": "numeric", "quantity": "thread_density",
        "canonical_unit": "threads/10 cm", "physical_min_exclusive": 0.0,
    },
    "fabric_weight": {
        "label_zh": "织物单位面积质量", "kind": "numeric", "quantity": "mass_per_area",
        "canonical_unit": "g/m²", "physical_min_exclusive": 0.0,
    },
    "thickness": {
        "label_zh": "厚度", "kind": "numeric", "quantity": "length",
        "canonical_unit": "mm", "physical_min_exclusive": 0.0,
        "method_note": "厚度必须同时记录测量压力；只有长度单位相同并不代表测试结果可比。",
    },
    "porosity": {
        "label_zh": "孔隙率", "kind": "numeric", "quantity": "percentage",
        "canonical_unit": "%", "physical_min": 0.0, "physical_max": 100.0,
    },
    "finishing_temperature": {
        "label_zh": "整理温度", "kind": "numeric", "quantity": "temperature",
        "canonical_unit": "°C", "physical_min": -273.15,
    },
    "finishing_time": {
        "label_zh": "整理时间", "kind": "numeric", "quantity": "time",
        "canonical_unit": "min", "physical_min": 0.0,
    },
    "fiber_type": {"label_zh": "纤维种类", "kind": "categorical"},
    "weave_type": {"label_zh": "织物组织", "kind": "categorical"},
    "finishing_type": {"label_zh": "后整理方式", "kind": "categorical"},
}

TARGET_SCHEMA = {
    "air_permeability": {
        "label_zh": "透气率", "kind": "numeric", "quantity": "air_permeability",
        "canonical_unit": "mm/s", "physical_min": 0.0,
        "definition": "规定压差下，垂直通过规定试验面积的空气体积流量除以该面积。",
        "method_note": "单位换算不能消除压差、试验面积、调湿条件、仪器和气流方向差异。",
    }
}

# 旧界面兼容结构；真实来源以 FIELD_SCHEMA 和训练时固化的元数据为准。
FEATURE_INFO = {
    name: (spec["label_zh"], spec.get("canonical_unit", "类别"))
    for name, spec in FIELD_SCHEMA.items()
}
CANONICAL_UNITS = {
    name: spec["canonical_unit"]
    for name, spec in {**FIELD_SCHEMA, **TARGET_SCHEMA}.items()
    if "canonical_unit" in spec
}

# 常见中英文原始列名映射。映射只解决“列叫什么”，绝不代表单位已确认；
# 单位仍必须在 dataset_profile.json 或预测界面中明确选择。
COLUMN_ALIASES = {
    "样品编号": "sample_id", "样品id": "sample_id", "批次": "batch_id",
    "纤维种类": "fiber_type", "棉比例": "cotton_ratio", "棉纤维比例": "cotton_ratio",
    "涤纶比例": "polyester_ratio", "warp_yarn_count": "warp_yarn_linear_density",
    "weft_yarn_count": "weft_yarn_linear_density", "经纱纱支": "warp_yarn_linear_density",
    "纬纱纱支": "weft_yarn_linear_density", "经纱线密度": "warp_yarn_linear_density",
    "纬纱线密度": "weft_yarn_linear_density", "织物组织": "weave_type",
    "经密": "warp_density", "纬密": "weft_density", "克重": "fabric_weight",
    "单位面积质量": "fabric_weight", "厚度": "thickness", "孔隙率": "porosity",
    "后整理方式": "finishing_type", "整理温度": "finishing_temperature",
    "整理时间": "finishing_time", "透气率": "air_permeability",
}
