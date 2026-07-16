"""解释性分析入口；核心流程始终保留置换重要性。"""

from typing import Any


def shap_status(model: Any) -> dict[str, str]:
    """探测 SHAP 是否可用；不让可选依赖导致训练失败。"""
    try:
        import shap  # noqa: F401
    except Exception as exc:
        return {"available": "false", "message": f"SHAP 未安装或不可用（{type(exc).__name__}）；已使用 permutation importance。"}
    return {"available": "true", "message": "SHAP 已安装；本版以模型无关的 permutation importance 作为稳定的默认全局解释。"}
