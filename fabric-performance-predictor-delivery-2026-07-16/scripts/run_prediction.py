"""严格的命令行单样品预测入口。

未通过发布门禁（包括 demo_only）的模型只报告阻断原因，不输出数值。
已发布模型也必须同时提供样品 JSON 和逐列单位 JSON；本脚本不使用训练
中位数、首个类别或任何隐含单位填充未知输入。
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fabric_predictor.artifacts import ArtifactIntegrityError  # noqa: E402
from fabric_predictor.predict import (  # noqa: E402
    InputValidationError,
    PredictionBlockedError,
    load_artifacts,
    predict_one,
)


def _json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"找不到{label}文件：{path}") from exc
    except OSError as exc:
        raise ValueError(f"无法读取{label}文件 {path}：{exc}") from exc
    except UnicodeError as exc:
        raise ValueError(f"{label}文件必须是 UTF-8 编码：{path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{label}不是有效 JSON：第 {exc.lineno} 行第 {exc.colno} 列"
        ) from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label}必须是一个 JSON object。")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="使用已通过发布门禁的模型做严格单样品估计。"
    )
    parser.add_argument("--sample", type=Path, help="包含全部模型输入字段的 JSON object")
    parser.add_argument(
        "--units",
        type=Path,
        help="数值输入字段到单位的 JSON object；必须逐列明确填写",
    )
    parser.add_argument(
        "--output-unit",
        help="目标输出单位；不填时使用模型元数据中的规范单位",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        model, metadata = load_artifacts()
    except (FileNotFoundError, ArtifactIntegrityError, OSError, ValueError) as exc:
        print(f"无法加载可校验模型包（未输出预测数字）：{exc}", file=sys.stderr)
        return 2

    if metadata.get("prediction_enabled") is not True:
        print("未输出任何预测数字：当前模型未通过数值预测发布门禁。")
        if metadata.get("artifact_id"):
            print(f"模型版本：{metadata['artifact_id']}")
        reasons = metadata.get("prediction_blocking_reasons") or ["模型元数据未声明 prediction_enabled=true"]
        for reason in reasons:
            print(f"- {reason}")
        return 0

    if args.sample is None or args.units is None:
        parser.error("已发布模型预测时必须同时提供 --sample 和 --units；系统不填默认值、不猜单位。")

    try:
        sample = _json_object(args.sample, "样品")
        units = _json_object(args.units, "单位")
        value, warnings = predict_one(
            sample,
            model,
            metadata,
            input_units=units,
            output_unit=args.output_unit,
            strict_domain=True,
        )
    except (InputValidationError, PredictionBlockedError, ValueError) as exc:
        print(f"拒绝预测：{exc}", file=sys.stderr)
        return 2

    result = {
        "status": "VALID",
        "target": metadata["target"],
        "estimate": value,
        "unit": args.output_unit or metadata["target_unit"],
        "messages": warnings,
        "notice": "模型估计不能替代按适用标准完成的实验检测。",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
