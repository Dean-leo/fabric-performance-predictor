"""校验数据契约、规范化单位并生成数据质量报告。

本脚本和训练流程共用同一套 fail-closed 门禁：单位、测试来源或关键字段
没有明确声明时直接失败，不根据列名或数值范围猜测。
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fabric_predictor.config import (  # noqa: E402
    CANONICAL_UNITS,
    DATA_PATH,
    DATASET_PROFILE_PATH,
    NUMERIC_FEATURES,
    REPORT_DIR,
    TARGET_COLUMN,
)
from fabric_predictor.data_contract import (  # noqa: E402
    load_data_contract,
    normalize_dataframe_units,
)
from fabric_predictor.data_loader import coerce_expected_numeric, load_data  # noqa: E402
from fabric_predictor.data_validation import (  # noqa: E402
    analyze_quality,
    enforce_training_gate,
    write_quality_report,
)
from fabric_predictor.utils import sha256_file  # noqa: E402


def _inspect() -> int:
    profile = load_data_contract(DATASET_PROFILE_PATH)
    if profile["target"] != TARGET_COLUMN:
        raise ValueError(
            f"数据契约目标 {profile['target']!r} 与配置目标 {TARGET_COLUMN!r} 不一致；"
            "系统拒绝猜测目标列。"
        )

    raw_frame = load_data(DATA_PATH, target_column=TARGET_COLUMN)
    frame, invalid = coerce_expected_numeric(
        raw_frame,
        [*NUMERIC_FEATURES, TARGET_COLUMN],
    )
    frame = normalize_dataframe_units(frame, profile, CANONICAL_UNITS)

    quality = analyze_quality(frame, TARGET_COLUMN)
    report_path = REPORT_DIR / "data_quality_report.md"
    write_quality_report(
        quality,
        report_path,
        data_path=DATA_PATH,
        target=TARGET_COLUMN,
        demo=profile["data_kind"] == "synthetic_demo",
        data_sha256=sha256_file(DATA_PATH),
    )

    print(f"数据契约：{DATASET_PROFILE_PATH.relative_to(ROOT)}")
    print(f"数据类型：{profile['data_kind']}")
    print(f"发布状态：{profile['release_status']}")
    print(f"数据：{len(frame)} 行 × {len(frame.columns)} 列")
    print(f"规范单位：{frame.attrs.get('column_units', {})}")
    print(f"无法解析的数值：{invalid}")
    print(f"质量报告：{report_path.relative_to(ROOT)}")

    enforce_training_gate(
        frame,
        TARGET_COLUMN,
        invalid_numeric=invalid,
        data_kind=profile["data_kind"],
    )

    if profile["release_status"] == "demo_only":
        print(
            "检查结果：合成数据仅通过软件流程检查；demo_only 模型必须禁用数值预测，"
            "其统计量不能解释为行业标准或真实材料性能。"
        )
    else:
        print(
            "检查结果：数据已通过当前数据门禁；是否可发布预测仍须由训练质量门禁和"
            "声明的适用范围共同决定。"
        )
    return 0


def main() -> int:
    try:
        return _inspect()
    except (OSError, ValueError) as exc:
        print(f"检查失败（未训练、未预测）：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
