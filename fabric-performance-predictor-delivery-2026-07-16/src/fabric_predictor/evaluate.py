"""回归指标、图表与误差分析。"""

import os
from pathlib import Path
import tempfile
from typing import Any

# 在主目录不可写的受限环境中使用独立临时缓存；用户显式配置时不覆盖。
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "fabric-performance-predictor-matplotlib"),
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score


def regression_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """计算测试集评价指标。MAE/RMSE 越低越好，R² 越高越好。"""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
        "medae": float(median_absolute_error(y_true, y_pred)),
    }


def save_diagnostic_figures(
    y_true: pd.Series,
    y_pred: np.ndarray,
    output_dir: Path,
    *,
    target_label: str = "target",
    target_unit: str = "",
    is_demo: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    residual = np.asarray(y_true) - y_pred
    lo = float(min(np.min(y_true), np.min(y_pred)))
    hi = float(max(np.max(y_true), np.max(y_pred)))
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(y_true, y_pred, alpha=0.75)
    ax.plot([lo, hi], [lo, hi], "--", color="black", linewidth=1)
    origin = "Synthetic reference" if is_demo else "Measured"
    unit = f" ({target_unit})" if target_unit else ""
    ax.set(
        xlabel=f"{origin} {target_label}{unit}",
        ylabel=f"Model estimate{unit}",
        title="Reference vs model estimate",
    )
    fig.tight_layout(); fig.savefig(output_dir / "actual_vs_predicted.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(y_pred, residual, alpha=0.75)
    ax.axhline(0, linestyle="--", color="black", linewidth=1)
    ax.set(
        xlabel=f"Model estimate{unit}",
        ylabel=f"Residual (reference - estimate){unit}",
        title="Residual analysis",
    )
    fig.tight_layout(); fig.savefig(output_dir / "residual_plot.png", dpi=160); plt.close(fig)


def calculate_permutation_importance(model: Any, X_test: pd.DataFrame, y_test: pd.Series, output_dir: Path, random_state: int) -> pd.DataFrame:
    """在测试集上置换原始输入列，作为模型无关的全局解释后备方案。"""
    result = permutation_importance(model, X_test, y_test, scoring="neg_root_mean_squared_error", n_repeats=12, random_state=random_state, n_jobs=1)
    importance = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(output_dir.parent / "feature_importance.csv", index=False)
    plot = importance.sort_values("importance_mean").tail(15)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(plot["feature"], plot["importance_mean"], xerr=plot["importance_std"], alpha=0.8)
    ax.set(xlabel="Increase in RMSE after permutation", title="Permutation feature importance")
    fig.tight_layout(); fig.savefig(output_dir / "feature_importance.png", dpi=160); plt.close(fig)
    return importance


def build_error_analysis(test_rows: pd.DataFrame, y_true: pd.Series, y_pred: np.ndarray, target: str, output_csv: Path) -> pd.DataFrame:
    """逐样品保存残差与高误差标记，不删除任何样品。"""
    out = test_rows.copy().reset_index(drop=True)
    out[f"true_{target}"] = np.asarray(y_true)
    out[f"predicted_{target}"] = y_pred
    out["residual_true_minus_pred"] = np.asarray(y_true) - y_pred
    out["absolute_error"] = np.abs(out["residual_true_minus_pred"])
    threshold = out["absolute_error"].quantile(0.90)
    out["high_error_top_10pct"] = out["absolute_error"] >= threshold
    out["target_region"] = pd.qcut(out[f"true_{target}"], q=3, labels=["low", "middle", "high"], duplicates="drop")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.sort_values("absolute_error", ascending=False).to_csv(output_csv, index=False)
    return out


def write_error_report(
    errors: pd.DataFrame,
    path: Path,
    *,
    is_demo: bool = False,
    target_unit: str = "",
) -> None:
    residual = errors["residual_true_minus_pred"]
    region = errors.groupby("target_region", observed=True)["absolute_error"].agg(["count", "mean", "median"]).round(3)
    sections = []
    for column in ["weave_type", "fiber_type"]:
        if column in errors:
            table = errors.groupby(column, dropna=False)["absolute_error"].agg(["count", "mean", "median"]).round(3)
            sections.append(f"### 按 `{column}` 分组\n\n{table.to_markdown()}\n")
    top_cols = [c for c in ["sample_id", "batch_id", "weave_type", "fiber_type", "absolute_error", "residual_true_minus_pred"] if c in errors]
    bias = "整体偏低估" if residual.mean() > 0 else "整体偏高估"
    status = "本分析基于合成演示数据，只用于软件自检，不是实验误差结论。" if is_demo else "本分析基于留出的测试批次。"
    unit_note = f"；残差单位为 `{target_unit}`" if target_unit else ""
    content = f"""# 误差分析

本分析只标记高误差样品，不自动删除。{status}

## 总体情况

- 平均残差（参考值 - 模型估计）：{residual.mean():.3f}{unit_note}，当前表现为：{bias}。
- 残差标准差：{residual.std():.3f}。
- 高误差标记：测试集中绝对误差最高的 10%。

## 不同目标值区域

{region.to_markdown()}

## 类别分组

{''.join(sections)}

## 误差最大的样品

{errors.nlargest(10, 'absolute_error')[top_cols].to_markdown(index=False)}

## 解读限制

大误差可能来自随机噪声、批次效应、单位/录入错误或未进入模型的特殊工艺。真实数据中应逐条回查原始实验记录；不得为了提高指标直接删除这些样品。残差随预测值扩大可能提示异方差，但当前测试集较小，不能据此下定论。
"""
    path.write_text(content, encoding="utf-8")
