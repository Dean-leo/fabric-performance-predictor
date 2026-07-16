"""生成只用于软件流程验证的织物透气率演示合成数据。"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fabric_predictor.config import DATA_PATH, RANDOM_STATE  # noqa: E402


def generate_demo_data(rows: int = 240, output: Path = DATA_PATH) -> pd.DataFrame:
    """生成带批次结构、完整字段和可学习关系的演示数据。"""
    rng = np.random.default_rng(RANDOM_STATE)
    batch_size = 6
    batches = np.repeat([f"b{i:03d}" for i in range((rows + batch_size - 1) // batch_size)], batch_size)[:rows]
    cotton = rng.uniform(0, 100, rows).round(1)
    polyester = (100 - cotton).round(1)
    weave = rng.choice(["plain", "twill", "satin"], rows, p=[0.45, 0.35, 0.20])
    finishing = rng.choice(["none", "softener", "resin"], rows, p=[0.35, 0.40, 0.25])
    fiber = np.where(cotton > 90, "cotton", np.where(cotton < 10, "polyester", "cotton/polyester"))
    warp_density = rng.normal(300, 45, rows).clip(190, 420).round(0)
    weft_density = rng.normal(250, 40, rows).clip(150, 360).round(0)
    weight = rng.normal(165, 32, rows).clip(90, 260).round(1)
    thickness = (0.18 + weight / 520 + rng.normal(0, 0.045, rows)).clip(0.22, 0.85).round(3)
    porosity = (78 - 0.06 * warp_density - 0.05 * weft_density - 0.055 * weight + rng.normal(0, 3.0, rows)).clip(12, 55).round(1)
    temp = rng.normal(150, 18, rows).clip(100, 190).round(0)
    time = rng.uniform(1, 8, rows).round(1)
    weave_effect = pd.Series(weave).map({"plain": -18, "twill": 5, "satin": 16}).to_numpy()
    finish_effect = pd.Series(finishing).map({"none": 6, "softener": 2, "resin": -12}).to_numpy()
    batch_effect_map = {b: rng.normal(0, 5) for b in np.unique(batches)}
    batch_effect = np.array([batch_effect_map[b] for b in batches])
    target = (40 + 5.3 * porosity - 0.18 * warp_density - 0.12 * weft_density - 24 * thickness + weave_effect + finish_effect + batch_effect + rng.normal(0, 10, rows)).clip(5, None).round(2)
    frame = pd.DataFrame({
        "sample_id": [f"demo_{i:04d}" for i in range(rows)], "batch_id": batches,
        "fiber_type": fiber, "cotton_ratio": cotton, "polyester_ratio": polyester,
        "warp_yarn_linear_density": rng.uniform(10, 40, rows).round(1),
        "weft_yarn_linear_density": rng.uniform(10, 40, rows).round(1),
        "weave_type": weave, "warp_density": warp_density, "weft_density": weft_density,
        "fabric_weight": weight, "thickness": thickness, "porosity": porosity,
        "finishing_type": finishing, "finishing_temperature": temp,
        "finishing_time": time, "air_permeability": target,
    })
    # 演示数据保持完整；缺失值处理由独立单元测试验证，避免网页默认模型依赖静默填补。
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame


if __name__ == "__main__":
    data = generate_demo_data()
    print(f"已生成演示合成数据：{DATA_PATH}（{len(data)} 行，{len(data.columns)} 列）")
    print("注意：该数据仅用于验证程序流程，不具有真实纺织科研意义。")
