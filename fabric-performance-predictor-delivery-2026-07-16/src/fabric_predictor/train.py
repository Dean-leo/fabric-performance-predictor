"""完整训练流程：数据契约、单位规范化、分组验证、模型发布与报告。"""

from datetime import datetime, timezone
import os
from pathlib import Path
import platform
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from .artifacts import publish_bundle
from .config import (
    BUNDLE_MANIFEST_PATH,
    BUNDLE_ROOT,
    CANONICAL_UNITS,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    DATASET_PROFILE_PATH,
    FEATURE_COLUMNS,
    FIELD_SCHEMA,
    GROUP_COLUMN,
    ID_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    REPORT_DIR,
    SCHEMA_VERSION,
    TARGET_COLUMN,
    TARGET_SCHEMA,
    TEST_SIZE,
)
from .data_contract import load_data_contract, normalize_dataframe_units
from .data_loader import coerce_expected_numeric, load_data
from .data_validation import analyze_quality, enforce_training_gate, write_quality_report
from .evaluate import (
    build_error_analysis,
    calculate_permutation_importance,
    regression_metrics,
    save_diagnostic_figures,
    write_error_report,
)
from .explain import shap_status
from .preprocessing import build_preprocessor
from .utils import save_json, sha256_file, sha256_json, to_jsonable


# 部分受限 macOS 环境无法通过 sysctl 返回物理核心数。本项目本来就按普通
# 电脑的单进程配置训练，因此把 loky 后端默认限制为 1；尊重用户已有设置。
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")


def model_candidates() -> dict[str, Any]:
    """保留均值基线，并使用适合普通电脑的回归模型。"""
    return {
        "DummyRegressor": DummyRegressor(strategy="mean"),
        "Ridge": Ridge(alpha=1.0),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=180,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=140,
            learning_rate=0.05,
            max_depth=2,
            random_state=RANDOM_STATE,
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            max_iter=160,
            learning_rate=0.06,
            max_leaf_nodes=15,
            random_state=RANDOM_STATE,
        ),
    }


def _split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    group_count = int(frame[GROUP_COLUMN].nunique(dropna=True)) if GROUP_COLUMN in frame else 0
    if group_count >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
        train_idx, test_idx = next(splitter.split(frame, groups=frame[GROUP_COLUMN]))
        details = {
            "method": "GroupShuffleSplit",
            "group_column": GROUP_COLUMN,
            "groups_total": group_count,
            "groups_train": int(frame.iloc[train_idx][GROUP_COLUMN].nunique()),
            "groups_test": int(frame.iloc[test_idx][GROUP_COLUMN].nunique()),
        }
    else:
        train_idx, test_idx = train_test_split(
            np.arange(len(frame)), test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        details = {
            "method": "random train_test_split",
            "group_column": None,
            "groups_total": group_count,
            "groups_train": None,
            "groups_test": None,
        }
    return frame.iloc[train_idx].copy(), frame.iloc[test_idx].copy(), details


def _cv(frame: pd.DataFrame) -> tuple[Any, pd.Series | None, dict[str, Any]]:
    group_count = int(frame[GROUP_COLUMN].nunique(dropna=True)) if GROUP_COLUMN in frame else 0
    if group_count >= 3:
        n_splits = min(5, group_count)
        return (
            GroupKFold(n_splits=n_splits),
            frame[GROUP_COLUMN],
            {"method": "GroupKFold", "n_splits": n_splits, "group_column": GROUP_COLUMN},
        )
    n_splits = min(5, len(frame))
    return (
        KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE),
        None,
        {"method": "KFold", "n_splits": n_splits, "group_column": None},
    )


def _feature_metadata(train: pd.DataFrame) -> tuple[dict, dict]:
    ranges: dict[str, dict[str, float]] = {}
    categories: dict[str, list[str]] = {}
    for column in NUMERIC_FEATURES:
        values = pd.to_numeric(train[column], errors="coerce")
        ranges[column] = {"min": float(values.min()), "max": float(values.max())}
    for column in CATEGORICAL_FEATURES:
        categories[column] = sorted(train[column].dropna().astype(str).unique().tolist())
    return ranges, categories


def _tuning_space(name: str) -> dict[str, list]:
    spaces = {
        "Ridge": {"model__alpha": [0.05, 0.2, 1.0, 5.0, 20.0]},
        "RandomForestRegressor": {
            "model__n_estimators": [120, 200, 300],
            "model__max_depth": [None, 5, 9],
            "model__min_samples_leaf": [1, 2, 4],
        },
        "GradientBoostingRegressor": {
            "model__n_estimators": [80, 140, 220],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [1, 2, 3],
        },
        "HistGradientBoostingRegressor": {
            "model__max_iter": [100, 160, 240],
            "model__learning_rate": [0.03, 0.06, 0.1],
            "model__max_leaf_nodes": [7, 15, 31],
        },
    }
    return spaces[name]


def _safe_data_label(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _score_row(name: str, scores: dict, test_metrics: dict) -> dict[str, Any]:
    return {
        "model": name,
        **{f"test_{key}": value for key, value in test_metrics.items()},
        "cv_mae_mean": float(-scores["test_mae"].mean()),
        "cv_mae_std": float(scores["test_mae"].std()),
        "cv_rmse_mean": float(-scores["test_rmse"].mean()),
        "cv_rmse_std": float(scores["test_rmse"].std()),
        "cv_r2_mean": float(scores["test_r2"].mean()),
        "cv_r2_std": float(scores["test_r2"].std()),
    }


def train_project(
    data_path: Path = DATA_PATH,
    target: str = TARGET_COLUMN,
    *,
    profile_path: Path = DATASET_PROFILE_PATH,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
    report_dir: Path = REPORT_DIR,
    processed_dir: Path = PROCESSED_DIR,
    bundle_root: Path | None = None,
    bundle_manifest_path: Path | None = None,
) -> dict:
    """训练并原子发布完整 Pipeline；所有数值先按显式单位契约规范化。"""
    data_path = Path(data_path)
    profile = load_data_contract(profile_path)
    if profile["target"] != target:
        raise ValueError(
            f"训练参数 target={target} 与数据契约 target={profile['target']} 不一致；系统拒绝猜测目标。"
        )
    if target not in TARGET_SCHEMA:
        raise ValueError(f"目标 {target} 尚未在 TARGET_SCHEMA 中定义物理量、单位和边界。")

    raw_frame = load_data(data_path, target_column=target)
    frame, invalid_numeric = coerce_expected_numeric(raw_frame, [*NUMERIC_FEATURES, target])
    frame = normalize_dataframe_units(frame, profile, CANONICAL_UNITS)
    enforce_training_gate(
        frame,
        target,
        invalid_numeric=invalid_numeric,
        data_kind=profile["data_kind"],
    )

    data_sha256 = sha256_file(data_path)
    contract_sha256 = sha256_json(profile)
    is_demo = profile["data_kind"] == "synthetic_demo"
    quality = analyze_quality(frame, target)
    report_dir = Path(report_dir)
    figure_dir = report_dir / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(exist_ok=True)
    write_quality_report(
        quality,
        report_dir / "data_quality_report.md",
        data_path=data_path,
        target=target,
        demo=is_demo,
        data_sha256=data_sha256,
    )

    train_rows, test_rows, split_details = _split(frame)
    split_info = frame[[c for c in [*ID_COLUMNS, GROUP_COLUMN] if c in frame]].copy()
    row_hashes = pd.util.hash_pandas_object(frame.astype(str), index=False)
    split_info["row_hash"] = [f"{int(value):016x}" for value in row_hashes]
    split_info["split"] = np.where(frame.index.isin(test_rows.index), "test", "train")
    split_info["data_sha256"] = data_sha256
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    split_info.to_csv(processed_dir / "data_split.csv", index=False)

    X_train, y_train = train_rows[FEATURE_COLUMNS], train_rows[target]
    X_test, y_test = test_rows[FEATURE_COLUMNS], test_rows[target]
    cv, groups, cv_details = _cv(train_rows)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    rows: list[dict] = []
    fitted: dict[str, Pipeline] = {}
    predictions_by_name: dict[str, np.ndarray] = {}
    for name, estimator in model_candidates().items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("model", estimator),
        ])
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            groups=groups,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
        )
        pipe.fit(X_train, y_train)
        prediction = pipe.predict(X_test)
        rows.append(_score_row(name, scores, regression_metrics(y_test, prediction)))
        fitted[name] = pipe
        predictions_by_name[name] = prediction

    base_table = pd.DataFrame(rows).sort_values("cv_rmse_mean", kind="stable")
    best_non_dummy_name = str(
        base_table.loc[base_table["model"] != "DummyRegressor"].iloc[0]["model"]
    )
    search = RandomizedSearchCV(
        clone(fitted[best_non_dummy_name]),
        _tuning_space(best_non_dummy_name),
        n_iter=5,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train, groups=groups)
    tuned = search.best_estimator_
    tuned_prediction = tuned.predict(X_test)
    tuned_name = f"{best_non_dummy_name}（有限调参）"
    tuned_row = {
        "model": tuned_name,
        **{f"test_{key}": value for key, value in regression_metrics(y_test, tuned_prediction).items()},
        "cv_mae_mean": None,
        "cv_mae_std": None,
        "cv_rmse_mean": float(-search.best_score_),
        "cv_rmse_std": None,
        "cv_r2_mean": None,
        "cv_r2_std": None,
    }
    # 直接由记录构造，避免全空调参统计列触发 pandas 的拼接类型推断警告。
    comparison = pd.DataFrame([*base_table.to_dict(orient="records"), tuned_row])
    comparison = comparison.sort_values("cv_rmse_mean", kind="stable", na_position="last")
    fitted[tuned_name] = tuned
    predictions_by_name[tuned_name] = tuned_prediction

    best_name = str(comparison.iloc[0]["model"])
    best_model = fitted[best_name]
    predictions = predictions_by_name[best_name]
    final_metrics = regression_metrics(y_test, predictions)
    dummy_cv_rmse = float(base_table.loc[base_table["model"] == "DummyRegressor", "cv_rmse_mean"].iloc[0])
    selected_cv_rmse = float(comparison.iloc[0]["cv_rmse_mean"])
    beats_dummy = best_name != "DummyRegressor" and selected_cv_rmse < dummy_cv_rmse

    comparison.to_csv(report_dir / "model_comparison.csv", index=False)
    target_spec = TARGET_SCHEMA[target]
    save_diagnostic_figures(
        y_test,
        predictions,
        figure_dir,
        # 诊断图使用稳定的 ASCII 字段名，避免无中文字体的科研/CI 环境丢字。
        target_label=target,
        target_unit=target_spec["canonical_unit"],
        is_demo=is_demo,
    )
    importance = calculate_permutation_importance(
        best_model, X_test, y_test, figure_dir, RANDOM_STATE
    )
    errors = build_error_analysis(
        test_rows,
        y_test,
        predictions,
        target,
        report_dir / "error_analysis.csv",
    )
    write_error_report(
        errors,
        report_dir / "error_analysis.md",
        is_demo=is_demo,
        target_unit=target_spec["canonical_unit"],
    )
    ranges, categories = _feature_metadata(train_rows)

    release_status = profile["release_status"]
    blocking_reasons: list[str] = []
    if is_demo:
        blocking_reasons.append("当前模型来自人为合成公式，不是标准实验数据")
    if not beats_dummy:
        blocking_reasons.append("所选模型在训练集分组交叉验证中未优于均值基线")
    if release_status == "demo_only":
        blocking_reasons.append("数据契约发布状态为 demo_only")
    prediction_enabled = (
        profile["data_kind"] == "real_experiment"
        and release_status in {"research_development", "validated_for_scope"}
        and beats_dummy
    )

    absolute_error = np.abs(np.asarray(y_test) - predictions)
    now = datetime.now(timezone.utc)
    artifact_id = f"{now.strftime('%Y%m%dT%H%M%SZ')}-{data_sha256[:10]}-{uuid4().hex[:8]}"
    model_parameters = best_model.named_steps["model"].get_params(deep=True)
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "artifact_id": artifact_id,
        "project": "织物性能智能预测与可解释分析系统",
        "created_at_utc": now.isoformat(),
        "data_path": _safe_data_label(data_path),
        "data_sha256": data_sha256,
        "data_contract_sha256": contract_sha256,
        "dataset_contract": profile,
        "data_kind": profile["data_kind"],
        "is_demo_synthetic": is_demo,
        "release_status": release_status,
        "prediction_enabled": prediction_enabled,
        "prediction_blocking_reasons": blocking_reasons,
        "rows_total": len(frame),
        "rows_train": len(train_rows),
        "rows_test": len(test_rows),
        "target": target,
        "target_name_zh": target_spec["label_zh"],
        "target_definition": target_spec["definition"],
        "target_unit": target_spec["canonical_unit"],
        "target_measurement": profile["target_measurement"],
        "target_range": {
            "train_min": float(y_train.min()),
            "train_max": float(y_train.max()),
            "test_min": float(y_test.min()),
            "test_max": float(y_test.max()),
        },
        "features": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "field_schema": {name: FIELD_SCHEMA[name] for name in FEATURE_COLUMNS},
        "canonical_units": {name: CANONICAL_UNITS[name] for name in [*NUMERIC_FEATURES, target]},
        "source_units": profile["column_units"],
        "excluded_columns": [c for c in [*ID_COLUMNS, GROUP_COLUMN] if c in frame],
        "split": split_details,
        "cross_validation": cv_details,
        "random_state": RANDOM_STATE,
        "best_model": best_name,
        "best_model_parameters": model_parameters,
        "tuning_best_parameters": search.best_params_ if best_name == tuned_name else None,
        "model_quality_gate": {
            "selected_cv_rmse": selected_cv_rmse,
            "dummy_cv_rmse": dummy_cv_rmse,
            "beats_dummy": beats_dummy,
        },
        "metrics": final_metrics,
        "holdout_absolute_error": {
            "median": float(np.quantile(absolute_error, 0.5)),
            "p90": float(np.quantile(absolute_error, 0.9)),
            "note": "留出测试批次的描述性绝对误差分位数，不是单样品置信区间。",
        },
        "model_comparison": comparison.replace({np.nan: None}).to_dict(orient="records"),
        "numeric_ranges": ranges,
        "categorical_values": categories,
        "feature_importance": importance.to_dict(orient="records"),
        "invalid_numeric_values": invalid_numeric,
        "explanation": shap_status(best_model),
        "software": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    _write_model_report(metadata, comparison, report_dir / "model_report.md")

    published_metadata = publish_bundle(
        best_model,
        to_jsonable(metadata),
        model_path=Path(model_path),
        metadata_path=Path(metadata_path),
        bundle_root=bundle_root,
        manifest_path=bundle_manifest_path,
    )
    report_manifest_path = report_dir / "current_report.json"
    save_json(
        {
            "schema_version": SCHEMA_VERSION,
            "artifact_id": artifact_id,
            "data_sha256": data_sha256,
            "files": [
                "data_quality_report.md",
                "model_report.md",
                "error_analysis.md",
                "error_analysis.csv",
                "model_comparison.csv",
                "feature_importance.csv",
                "figures/actual_vs_predicted.png",
                "figures/residual_plot.png",
                "figures/feature_importance.png",
            ],
        },
        report_manifest_path,
    )
    return published_metadata


def _write_model_report(metadata: dict, comparison: pd.DataFrame, path: Path) -> None:
    table = comparison.round(4).to_markdown(index=False)
    metrics = metadata["metrics"]
    contract = metadata["dataset_contract"]
    if metadata["is_demo_synthetic"]:
        lead = (
            "> **当前为合成数据软件自检。下列数值不代表真实织物性能、行业水平或科研成果，网页已禁用数字预测。**"
        )
        source = contract["source_description"]
    else:
        lead = "> 模型结果只适用于下述数据契约和实验协议，不能替代标准实验。"
        source = contract["source_description"]
    measurement = contract["target_measurement"]
    model_gate = metadata["model_quality_gate"]
    content = f"""# 模型研究报告

{lead}

## 研究问题与数据

目标为 `{metadata['target']}`（{metadata['target_name_zh']}），规范单位 `{metadata['target_unit']}`。数据来源声明：{source}  
数据文件 SHA-256：`{metadata['data_sha256']}`；数据契约 SHA-256：`{metadata['data_contract_sha256']}`。共 {metadata['rows_total']} 行；训练集 {metadata['rows_train']} 行，测试集 {metadata['rows_test']} 行。

目标定义：{metadata['target_definition']}

## 测量协议

- 标准：{measurement.get('standard') or '无（合成数据，不得冒充标准试验）'}
- 压差：{measurement.get('pressure_difference_pa') if measurement.get('pressure_difference_pa') is not None else '未设置'} Pa
- 试验面积：{measurement.get('test_area_cm2') if measurement.get('test_area_cm2') is not None else '未设置'} cm²
- 调湿标准：{measurement.get('conditioning_standard') or '未设置'}
- 气流方向：{measurement.get('airflow_direction') or '未设置'}
- 仪器/实验室：{measurement.get('instrument') or '未设置'} / {measurement.get('laboratory') or '未设置'}

单位换算只改变表达单位，不能消除以上试验条件差异。真实数据缺少协议字段时训练会失败。

## 预处理与划分

原始数值按契约声明单位换算为训练时固化的规范单位。数值变量在 Pipeline 内处理；类别变量独热编码。划分实际采用 `{metadata['split']['method']}`，交叉验证实际采用 `{metadata['cross_validation']['method']}`（{metadata['cross_validation']['n_splits']} 折），随机种子 {metadata['random_state']}。测试集不参与模型候选选择。

## 指标说明

- MAE、RMSE 的单位均为 `{metadata['target_unit']}`，越低越好；RMSE 对大误差更敏感。
- R² 越高越好，外部数据中可为负；它不是“准确率”。
- 交叉验证只反映当前批次结构下的内部稳定性，不能代替外部实验室验证。

## 模型比较

{table}

## 选择与发布门禁

按训练集交叉验证 RMSE 选择：**{metadata['best_model']}**。留出测试集 MAE={metrics['mae']:.4f} {metadata['target_unit']}，RMSE={metrics['rmse']:.4f} {metadata['target_unit']}，R²={metrics['r2']:.4f}。  
所选模型 CV RMSE={model_gate['selected_cv_rmse']:.4f}，Dummy 基线 CV RMSE={model_gate['dummy_cv_rmse']:.4f}，是否优于基线：{model_gate['beats_dummy']}。  
发布状态：`{metadata['release_status']}`；网页数字预测是否启用：`{metadata['prediction_enabled']}`；阻断原因：{metadata['prediction_blocking_reasons'] or '无'}。

## 误差与解释性

逐样品误差见 `error_analysis.csv`。全局解释采用 permutation importance；{metadata['explanation']['message']} 特征重要性只说明模型关联，不代表因果关系或纺织机理。留出集绝对误差 90 分位数为 {metadata['holdout_absolute_error']['p90']:.4f} {metadata['target_unit']}，它只是描述性统计，不是单样品置信区间。

## 当前局限与下一步

{('当前没有真实标准试验数据，因此不能发布任何真实性能预测。' if metadata['is_demo_synthetic'] else '当前结论仍受样本量、批次覆盖和实验室来源限制。')} 下一步应使用同一协议、完整单位与试验条件的真实数据，并保留独立批次/实验室做外部验证；不同协议默认分库、分模型，不做经验折算。
"""
    path.write_text(content, encoding="utf-8")
