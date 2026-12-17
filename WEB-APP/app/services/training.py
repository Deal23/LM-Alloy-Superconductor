"""
Lightweight training service.
"""

import json
import logging
import os
import re
import time
import uuid
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import numpy as np
from joblib import dump

from app.services.models import ModelService
from utils.scope import ELEMENTS, parse_scoped_formula

logger = logging.getLogger(__name__)

DEFAULT_DATASET_MARKER = "superconductors"


def _dataset_slug(data_path: str) -> str:
    """Return a short filesystem-key fragment, not a user-visible dataset label."""
    if not data_path or DEFAULT_DATASET_MARKER in os.path.basename(data_path):
        return ""
    base = os.path.splitext(os.path.basename(data_path))[0]
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", base).strip("_")
    return slug[:20]


def build_model_key(
    model_type: str,
    n_estimators: int,
    max_depth,
    min_samples_split: int,
    min_samples_leaf: int,
    max_features,
    data_path: str,
) -> str:
    """Build a descriptive, distinguishable model key.

    Example: ET_web_20260826_203015_n300_mdAuto_ms2_ml1_mfsqrt_dsMyAlloy
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    md = max_depth if max_depth not in (None, "", "None", 0) else "Auto"
    mf = max_features if max_features not in (None, "", "None") else "Auto"
    params = f"n{n_estimators}_md{md}_ms{min_samples_split}_ml{min_samples_leaf}_mf{mf}"
    slug = _dataset_slug(data_path)
    suffix = f"_ds{slug}" if slug else ""
    return f"{model_type}_web_{ts}_{params}{suffix}"


def build_display_name(
    model_type: str,
    n_estimators: int,
    data_path: str,
    created_at: datetime,
    dataset_name: Optional[str] = None,
) -> str:
    algo = "Extra-Trees" if model_type == "ET" else "Random Forest"
    dt = created_at.strftime("%Y-%m-%d %H:%M")
    if dataset_name is None:  # Path-only callers have no upload index or table schema.
        filename = os.path.basename(data_path or "")
        dataset_name = "" if filename == "superconductors.csv" else os.path.splitext(filename)[0]
    source = f"数据集 {dataset_name}" if dataset_name else "默认数据集"
    return f"{algo} · {dt} · n={n_estimators} · {source}"


class TrainingService:
    """Train tree-based models and register them on the fly."""

    @classmethod
    def train(
        cls,
        project_root: str,
        data_path: str,
        model_type: str = "ET",
        test_size: float = 0.2,
        n_estimators: int = 300,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: str | int | float | None = "sqrt",
        display_name: Optional[str] = None,
        progress=None,
        validation_mode: str = "composition",
        auto_tune: bool = False,
        dataset_name: Optional[str] = None,
    ) -> Tuple[bool, Dict[str, Any]]:
        try:
            from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
            from app.services.model_validation import (
                SEED, composition_groups, holdout_metrics, holdout_split, tune_max_features,
            )
        except ImportError as e:
            logger.error(f"scikit-learn not installed: {e}")
            return False, {"error": "scikit-learn is required for training"}

        import pandas as pd

        try:
            data_path = os.fspath(data_path)
            if not os.path.exists(data_path):
                return False, {"error": f"Data file not found: {data_path}"}
            if model_type not in ("ET", "RF"):
                return False, {"error": "model_type 必须为 ET 或 RF"}
            if not isinstance(auto_tune, (bool, np.bool_)):
                return False, {"error": "auto_tune 必须为布尔值"}
            if isinstance(test_size, np.generic):
                test_size = test_size.item()
            if test_size is None or isinstance(test_size, bool):
                return False, {"error": "test_size 必须指定验证集大小"}
            total = int(n_estimators)
            if total < 1:
                return False, {"error": "n_estimators 必须为正整数"}

            if progress:
                progress("准备数据", 5)
            if data_path.endswith(".xlsx"):
                df = pd.read_excel(data_path)
            else:
                df = pd.read_csv(data_path, low_memory=False)

            # Never use the technetium column as the target of a damaged LM modeling table.
            builtin = os.path.basename(data_path) == "superconductors.csv" and (
                "Tc_K" in df or ELEMENTS.issubset(df.columns)
            )
            if builtin:
                if not {"formula", "Tc_K", *ELEMENTS}.issubset(df.columns):
                    return False, {"error": "内置建模表需要 formula、Tc_K 和完整的元素原子分数列"}
                for formula in df["formula"]:
                    parse_scoped_formula(formula, allow_zero=True)
                X = df[sorted(ELEMENTS)].apply(pd.to_numeric, errors="coerce")
                target = "Tc_K"
            else:
                if "formula" not in df or "Tc" not in df:
                    return False, {"error": "数据集需要 formula 和 Tc 列（或 LM-based 建模表）"}
                rows = [parse_scoped_formula(formula, unrestricted=True) for formula in df["formula"]]
                X = pd.DataFrame(rows).fillna(0).sort_index(axis=1)
                target = "Tc"
            y = pd.to_numeric(df[target], errors="coerce")
            temperatures = y.to_numpy(dtype=np.float64, na_value=np.nan)
            if pd.api.types.is_bool_dtype(y) or not np.isfinite(temperatures).all() or (temperatures < 0).any():
                return False, {"error": f"{target} 必须为非负有限温度（K）"}
            if len(X) < 2:
                return False, {"error": "划分训练集和验证集至少需要 2 行样本"}

            compositions, groups = composition_groups(X)
            train, test, validation = holdout_split(groups, validation_mode, test_size)
            X_train, y_train = X.iloc[train], y.iloc[train]
            train_groups = groups[train]
            max_features_val = None if max_features in (None, "None", "") else max_features
            if isinstance(max_features_val, np.generic):
                max_features_val = max_features_val.item()
            params = {
                "n_estimators": total,
                "max_depth": None if max_depth in (None, "None", "", 0) else int(max_depth),
                "min_samples_split": int(min_samples_split),
                "min_samples_leaf": int(min_samples_leaf),
                "max_features": max_features_val,
                "random_state": SEED,
            }
            ModelClass = ExtraTreesRegressor if model_type == "ET" else RandomForestRegressor
            start = time.perf_counter()
            tuning = tune_max_features(ModelClass, params, X_train, y_train, train_groups, auto_tune, progress)
            if tuning["status"] == "selected":
                params["max_features"] = tuning["selected"]

            model = ModelClass(**params, n_jobs=-1, warm_start=True)
            if progress:
                progress(f"训练决策树 0/{total}", 10)
            step = max(1, min(20, total // 10))
            for offset in range(0, total, step):
                count = min(offset + step, total)
                model.set_params(n_estimators=count)
                model.fit(X_train, y_train)
                if progress:
                    progress(f"训练决策树 {count}/{total}", 10 + 75 * count // total)
            train_time = time.perf_counter() - start
            # Keep input semantics and reference tied to this estimator even if its sidecar is moved.
            model.lmsc_feature_encoding_ = "atomic_fraction"
            model.lmsc_composition_scope_ = "builtin" if builtin else "custom"
            model.lmsc_training_compositions_ = compositions[np.unique(train_groups)]
            model.lmsc_training_compositions_.setflags(write=False)

            metrics = holdout_metrics(y.iloc[test], model.predict(X.iloc[test]), groups[test])

            features = list(X.columns)
            created_at = datetime.now()
            model_key = build_model_key(
                model_type=model_type,
                n_estimators=total,
                max_depth=params["max_depth"],
                min_samples_split=params["min_samples_split"],
                min_samples_leaf=params["min_samples_leaf"],
                max_features=params["max_features"],
                data_path=data_path,
            ) + "_" + uuid.uuid4().hex[:8]
            if dataset_name is None:
                dataset_name = "" if builtin else os.path.splitext(os.path.basename(data_path))[0]
            display_name = (display_name or "").strip() or build_display_name(
                model_type=model_type,
                n_estimators=total,
                data_path=data_path,
                created_at=created_at,
                dataset_name=dataset_name,
            )
            if progress:
                progress("评估并保存模型", 90)

            model_dir = os.path.join(project_root, "ml", "models")
            os.makedirs(model_dir, exist_ok=True)
            model_path = os.path.join(model_dir, f"{model_key}.joblib")
            feature_path = os.path.join(model_dir, f"{model_key}_feature.joblib")
            dump(model, model_path)
            dump(features, feature_path)

            metrics_path = os.path.join(model_dir, f"{model_key}_metrics.json")
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2, allow_nan=False)

            rel_data_path = (
                os.path.relpath(data_path, project_root)
                if os.path.abspath(data_path).startswith(os.path.abspath(project_root) + os.sep)
                else os.path.basename(data_path)
            )
            metadata = {
                "model_key": model_key,
                "model_type": model_type,
                "display_name": display_name,
                "created_at": created_at.isoformat(),
                "data_path": rel_data_path,
                "dataset": {
                    "path": rel_data_path,
                    "name": dataset_name or "默认数据集",
                },
                "hyperparameters": {**params, "test_size": test_size},
                "validation": validation,
                "tuning": tuning,
                "metrics": metrics,
                "feature_count": len(features),
                "feature_encoding": model.lmsc_feature_encoding_,
                "composition_scope": model.lmsc_composition_scope_,
                "train_time": round(train_time, 2),
                "n_samples_train": len(train),
                "n_samples_test": len(test),
            }
            metadata_path = os.path.join(model_dir, f"{model_key}_metadata.json")
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2, allow_nan=False)

            ModelService.register(model_key, model, features, metrics)

            return True, {
                "model_key": model_key,
                "name": display_name,
                "metrics": metrics,
                "train_time": round(train_time, 2),
                "n_estimators": total,
                "n_samples_train": len(train),
                "n_samples_test": len(test),
                "validation": validation,
                "tuning": tuning,
                "hyperparameters": metadata["hyperparameters"],
                "dataset": metadata["dataset"],
                "created_at": metadata["created_at"],
            }
        except Exception as e:
            logger.exception("Training failed")
            return False, {"error": str(e)}
