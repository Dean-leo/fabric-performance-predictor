"""命令行训练入口。"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fabric_predictor.train import train_project  # noqa: E402

if __name__ == "__main__":
    info = train_project()
    print(f"训练完成。最佳模型：{info['best_model']}")
    print(f"测试集指标：{info['metrics']}")
    if info["is_demo_synthetic"]:
        print("警告：以上结果仅用于验证程序流程，不具有真实纺织科研意义。")
