"""
Lightweight model registry and prediction service.
"""

import json
import logging
import math
import os
import re
import threading
from datetime import datetime
from numbers import Real
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import load

from app.config import config
from utils import ELEMENT_MASS, parse_formula
from utils.scope import parse_scoped_formula, parse_scoped_mass_ratio

logger = logging.getLogger(__name__)


def valid_model_key(key) -> bool:
    """Accept a nonempty local filename stem, never a POSIX or Windows path."""
    return (isinstance(key, str) and bool(key.strip()) and key not in (".", "..")
            and not re.search(r"[/\\:\x00-\x1f\x7f]", key))


def _same_model(record, key):
    return isinstance(record, dict) and (key is None or all(record.get(k, key) == key for k in ("key", "model_key")))


def _finite_metrics(raw, key=None) -> Dict[str, float]:
    """Retain measured values field by field; a bad field is not a zero."""
    if not _same_model(raw, key):
        return {}
    metrics = {}
    for name, value in raw.items():
        if not isinstance(name, str) or name in ("model_key", "key"):
            continue
        if isinstance(value, bool) or not isinstance(value, (Real, str)):
            continue
        try:
            number = float(value)
        except (ValueError, OverflowError):
            continue
        if not math.isfinite(number) or (name == "R2" and number > 1):
            continue
        if name in ("RMSE", "MAE", "group_MAE", "MSE", "MARE", "SMAPE", "accuracy") and number < 0:
            continue
        metrics[name] = number
    return metrics


class ModelService:
    """Thread-safe model registry + prediction helper."""

    _instance = None
    _lock = threading.RLock()

    # model registry: model_key -> {"model": obj, "features": list, "metrics": dict}
    _registry: Dict[str, Dict[str, Any]] = {}

    # current active model key
    _active_key: Optional[str] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    # --- registry helpers -------------------------------------------------

    @classmethod
    def _model_dir(cls, project_root: str) -> str:
        return os.path.join(project_root, "ml", "models")

    @classmethod
    def _load_metrics(cls, model_dir: str, key: str, metadata=None) -> Dict[str, float]:
        """Use only this exact key's records; a valid metrics-file field takes precedence."""
        if not valid_model_key(key):
            raise ValueError("Invalid model key")
        if metadata is None:
            metadata = cls._read_metadata_file(model_dir, key)
        metrics = _finite_metrics(metadata.get("metrics"), key) if _same_model(metadata, key) else {}
        path = os.path.join(model_dir, f"{key}_metrics.json")
        try:
            with open(path, encoding="utf-8") as f:
                metrics.update(_finite_metrics(json.load(f), key))
        except FileNotFoundError:
            pass
        except (OSError, ValueError, RecursionError) as exc:
            logger.warning("Failed to read metrics for %s: %s", key, exc)
        return metrics

    @classmethod
    def _read_metadata_file(cls, model_dir: str, key: str) -> Dict[str, Any]:
        if not valid_model_key(key):
            raise ValueError("Invalid model key")
        path = os.path.join(model_dir, f"{key}_metadata.json")
        if not os.path.exists(path):
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            return metadata if _same_model(metadata, key) else {}
        except Exception as e:
            logger.warning(f"Failed to load metadata for {key}: {e}")
            return {}

    @classmethod
    def get_metadata(cls, key: str, project_root: str) -> Dict[str, Any]:
        """Return enriched metadata for a model on disk (no model loading)."""
        model_dir = cls._model_dir(project_root)
        meta = cls._read_metadata_file(model_dir, key)
        metrics = cls._load_metrics(model_dir, key, meta)
        validation = meta["validation"] if _same_model(meta.get("validation"), key) else {}
        recorded = meta.get("metrics")
        # The web trainer records null for an undefined holdout R² (e.g. constant Tc).
        # Keep it in the displayed report without treating missing legacy scores as measurements.
        if (validation.get("mode") in ("composition", "row") and _same_model(recorded, key)
                and "R2" in recorded and recorded["R2"] is None and "R2" not in metrics):
            metrics = {**metrics, "R2": None}

        model_path = os.path.join(model_dir, f"{key}.joblib")
        feature_path = os.path.join(model_dir, f"{key}_feature.joblib")

        file_size = 0
        created_at = meta.get("created_at")
        if os.path.exists(model_path):
            file_size = os.path.getsize(model_path)
            if not created_at:
                created_at = datetime.fromtimestamp(os.path.getmtime(model_path)).isoformat()

        feature_count = meta.get("feature_count")
        if not feature_count and os.path.exists(feature_path):
            try:
                feature_count = len(load(feature_path))
            except Exception:
                feature_count = 0

        model_type = meta.get("model_type") or (key.split("_")[0] if "_" in key else key)
        return {
            "key": key,
            "name": meta.get("display_name") or cls.display_name(key, project_root),
            "type": model_type,
            "created_at": created_at,
            "file_size": file_size,
            "feature_count": feature_count or 0,
            "metrics": metrics,
            "validation": validation,
            "tuning": meta["tuning"] if _same_model(meta.get("tuning"), key) else {},
            "hyperparameters": meta.get("hyperparameters", {}),
            "dataset": meta.get("dataset", {}),
            "train_info": {
                "train_time": meta.get("train_time"),
                "n_samples_train": meta.get("n_samples_train"),
                "n_samples_test": meta.get("n_samples_test"),
            },
            "files": {
                "model": f"{key}.joblib",
                "feature": f"{key}_feature.joblib",
                "metrics": f"{key}_metrics.json",
                "metadata": f"{key}_metadata.json",
            },
        }

    @classmethod
    def list_enriched(cls, project_root: str) -> List[Dict[str, Any]]:
        """List all usable models with enriched metadata, newest first."""
        model_dir = cls._model_dir(project_root)
        if not os.path.isdir(model_dir):
            return []
        with cls._lock:
            active_key = cls._active_key
        models = []
        for fn in os.listdir(model_dir):
            if fn.endswith(".joblib") and not fn.endswith("_feature.joblib"):
                key = fn[:-7]
                if valid_model_key(key) and os.path.exists(os.path.join(model_dir, f"{key}_feature.joblib")):
                    try:
                        info = cls.get_metadata(key, project_root)
                        info["active"] = (key == active_key)
                        models.append(info)
                    except Exception as e:
                        logger.warning(f"Failed to read metadata for {key}: {e}")
        models.sort(key=lambda m: m.get("created_at") or "", reverse=True)
        return models

    @classmethod
    def delete(cls, key: str, project_root: str) -> Tuple[bool, str]:
        """Delete a model from disk and registry. Falls back to another model if active."""
        if not valid_model_key(key):
            return False, "Invalid model key"
        model_dir = cls._model_dir(project_root)
        files = [f"{key}.joblib", f"{key}_feature.joblib", f"{key}_metrics.json", f"{key}_metadata.json"]
        removed = []
        with cls._lock:
            for fn in files:
                path = os.path.join(model_dir, fn)
                if os.path.exists(path):
                    try:
                        os.remove(path)
                        removed.append(fn)
                    except Exception as e:
                        return False, f"Failed to delete {fn}: {e}"

            cls._registry.pop(key, None)
            if cls._active_key == key:
                cls._active_key = None
            if cls._active_key is None and not cls.select("ET", project_root, by_type=True):
                available = cls.list_available(project_root)
                if available:
                    cls.select(available[0]["key"], project_root, by_type=True)
        return True, f"Deleted {key} ({len(removed)} files)"

    @classmethod
    def register(cls, key: str, model: Any, features: List[str], metrics: Optional[Dict] = None):
        if not valid_model_key(key):
            raise ValueError("Invalid model key")
        with cls._lock:
            entry = {"model": model, "features": list(features)}
            if metrics is not None:
                entry["metrics"] = _finite_metrics(metrics, key)
            cls._registry[key] = entry
            cls._active_key = key

    @classmethod
    def load(cls, key: str, project_root: str) -> Optional[str]:
        """Load and activate this exact artifact pair from disk, never an alias."""
        if not valid_model_key(key):
            return None
        model_dir = cls._model_dir(project_root)
        model_path = os.path.join(model_dir, f"{key}.joblib")
        feature_path = os.path.join(model_dir, f"{key}_feature.joblib")
        with cls._lock:
            if not os.path.isfile(model_path) or not os.path.isfile(feature_path):
                return None
            try:
                model = load(model_path)
                features = load(feature_path)
                cls.register(key, model, features, cls._load_metrics(model_dir, key))
            except Exception as e:
                logger.error("Failed to load model %s: %s", key, e)
                return None
            logger.info("Loaded model: %s", key)
            return key

    @classmethod
    def select(cls, key: str, project_root: str, *, by_type: bool = False) -> Optional[Dict[str, Any]]:
        """Activate and snapshot one entry. Only legacy algorithm requests try *_web first."""
        if not valid_model_key(key):
            return None
        candidates = (f"{key}_web", key) if by_type and key in ("ET", "RF") else (key,)
        with cls._lock:
            for candidate in candidates:
                if candidate not in cls._registry and cls.load(candidate, project_root) is None:
                    continue
                cls._active_key = candidate
                # register() replaces whole entries; this pair survives a later switch or deletion.
                return {**cls._registry[candidate], "key": candidate}
        return None

    @classmethod
    def ensure_loaded(cls, key: str, project_root: str) -> Optional[str]:
        entry = cls.select(key, project_root)
        return entry["key"] if entry is not None else None

    @classmethod
    def list_available(cls, project_root: str) -> List[Dict[str, Any]]:
        model_dir = cls._model_dir(project_root)
        if not os.path.isdir(model_dir):
            return []

        models = []
        for fn in sorted(os.listdir(model_dir)):
            if fn.endswith(".joblib") and not fn.endswith("_feature.joblib"):
                key = fn[:-7]
                feature_file = f"{key}_feature.joblib"
                if valid_model_key(key) and os.path.exists(os.path.join(model_dir, feature_file)):
                    models.append({
                        "key": key,
                        "name": cls.display_name(key, project_root),
                        "file": fn,
                    })
        return models

    @classmethod
    def active(cls) -> Optional[Dict[str, Any]]:
        with cls._lock:
            if cls._active_key and cls._active_key in cls._registry:
                return {"key": cls._active_key, "metrics": {}, **cls._registry[cls._active_key]}
            return None

    @classmethod
    def status(cls, entry: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        # A load response describes its own selection, not a later request's active key.
        active = entry if entry is not None else cls.active()
        if not active:
            return {"loaded": False, "name": "未加载"}
        return {
            "loaded": True,
            "key": active["key"],
            "name": cls.display_name(active["key"]),
            "features_count": len(active.get("features", [])),
            "metrics": _finite_metrics(active.get("metrics"), active["key"]),
        }

    @classmethod
    def display_name(cls, key: str, project_root: Optional[str] = None) -> str:
        root = project_root or config.PROJECT_ROOT
        meta = cls._read_metadata_file(cls._model_dir(root), key)
        if meta.get("display_name"):
            return meta["display_name"]
        algo = "Extra-Trees" if key.startswith("ET") else "Random Forest" if key.startswith("RF") else key
        # Legacy keys embed a unix timestamp: ET_web_1787728251
        m = re.search(r"_(\d{10})$", key)
        if m:
            try:
                dt = datetime.fromtimestamp(int(m.group(1)))
                return f"{algo} · {dt.strftime('%Y-%m-%d %H:%M')}"
            except (ValueError, OSError):
                pass
        if "_web" in key:
            algo += " (web trained)"
        return algo

    # --- prediction helpers ------------------------------------------------

    @classmethod
    def default_prediction_key(cls, project_root: Optional[str]) -> Optional[str]:
        """Use the active key, selecting the legacy ET default only on a cold prediction."""
        with cls._lock:
            if cls._active_key is None and project_root:
                cls.select("ET", project_root, by_type=True)
            return cls._active_key

    @classmethod
    def predict_formula(cls, formula: str, model_key: Optional[str] = None, project_root: Optional[str] = None) -> Dict[str, Any]:
        """Predict Tc from a chemical formula or an explicitly written elemental mass ratio."""
        if model_key is not None and not valid_model_key(model_key):
            return {"error": "Invalid model key"}
        with cls._lock:
            key = cls.default_prediction_key(project_root) if model_key is None else model_key
            if key is None:
                return {"error": "No model loaded"}
            entry = cls._registry.get(key)
            if entry is None and project_root:
                entry = cls.select(key, project_root)
        if entry is None:
            return {"error": f"Model {key} not loaded"}

        model = entry["model"]
        features = entry["features"]
        named = getattr(model, "feature_names_in_", None)
        if (not features or not all(isinstance(e, str) for e in features) or len(set(features)) != len(features)
                or getattr(model, "n_features_in_", len(features)) != len(features)
                or (named is not None and list(named) != list(features))):
            return {"formula": formula, "error": "所选模型和特征文件的列数或顺序不符，请恢复配套的特征文件。"}
        model_dir = cls._model_dir(project_root or config.PROJECT_ROOT)
        metadata = cls._read_metadata_file(model_dir, key)
        if not _same_model(metadata, key):
            metadata = {}
        # Even an empty evaluation snapshot belongs to this loaded estimator. Do not
        # pair it with a new file (or a different project) that happens to reuse the key.
        metrics = (_finite_metrics(entry["metrics"], key) if "metrics" in entry
                   else cls._load_metrics(model_dir, key, metadata))

        custom = getattr(model, "lmsc_composition_scope_", metadata.get("composition_scope")) == "custom"
        encoding = getattr(model, "lmsc_feature_encoding_", metadata.get("feature_encoding"))
        source: Dict[str, Any] = {"formula": formula}  # Keep the original input for history and batch rows.
        try:
            if isinstance(formula, str) and re.search(r"[:：=＝]", formula):
                fractions = parse_scoped_mass_ratio(formula, unrestricted=custom)
                source["input_basis"] = "mass_ratio"
                # Mass parts determine atomic fractions, not the subscript scale of a legacy model.
                if encoding != "atomic_fraction":
                    raise ValueError("质量比预测需要使用原子分数编码的模型，请选择工作台新训练的模型，或改用原子化学式。")
                source["atomic_fractions"] = fractions
            else:
                fractions = parse_scoped_formula(formula, unrestricted=custom)
        except ValueError as e:
            return {**source, "error": str(e)}
        unsupported = sorted(fractions.keys() - set(features))
        if unsupported:
            return {**source, "error": "配方含有该模型训练特征之外的元素：" + ", ".join(unsupported)}
        ratios = fractions if encoding == "atomic_fraction" else parse_formula(formula)

        if not ratios:
            return {"error": "Invalid formula"}

        unknown = [e for e in ratios.keys() if e not in ELEMENT_MASS]
        if unknown:
            return {"error": f"Unknown elements: {unknown}"}

        values = np.array([[ratios.get(e, 0.0) for e in features]], dtype=float)
        input_df = None

        def predict_one(estimator):
            nonlocal input_df
            # sklearn fits forest members without column names. Reuse one ordered array
            # for those estimators, but preserve named inputs for legacy/custom predictors.
            if (type(estimator).__module__.startswith("sklearn.")
                    and getattr(estimator, "feature_names_in_", None) is None):
                return float(estimator.predict(values)[0])
            if input_df is None:
                input_df = pd.DataFrame(values, columns=features)
            return float(estimator.predict(input_df)[0])

        trees = getattr(model, "estimators_", None)
        std = None
        if trees is not None and len(trees):
            tree_preds = np.array([predict_one(tree) for tree in trees])
            with np.errstate(over="ignore", invalid="ignore"):
                pred = float(np.mean(tree_preds))
                std = float(np.std(tree_preds))
        else:
            pred = predict_one(model)
        if not math.isfinite(pred) or (std is not None and not math.isfinite(std)):
            return {**source, "error": "模型返回了非有限的预测值，无法报告 Tc。"}

        # Legacy predictors can use raw stoichiometry. Proximity always uses atomic fractions.
        query = np.array([fractions.get(e, 0.0) for e in features])
        proximity = cls._training_proximity(query, getattr(model, "lmsc_training_compositions_", None))
        reliability = cls._reliability(pred, std, proximity, metrics)
        return {
            **source,
            "predicted_tc": round(pred, 2),
            "unit": "K",
            "model": cls.display_name(key, project_root),
            "model_key": key,
            "reliability": reliability,
            "interpretation": reliability.get("reason") or cls._interpretation(pred, reliability["level"]),
        }

    @classmethod
    def _reliability(cls, pred: float, std: Optional[float], proximity: Tuple[Optional[float], Optional[float], int],
                     metrics: Dict) -> Dict[str, Any]:
        measured = _finite_metrics(metrics)
        r2 = measured.get("R2")
        similarity, nearest, count = proximity
        report = {
            "score": None, "level": "未评估",
            # Tree spread is descriptive, not a calibrated confidence or prediction interval.
            "confidence_interval": None,
            "details": {
                "ensemble_std": round(std, 3) if std is not None else None,
                "training_proximity": similarity,
                "nearest_distance_pp": nearest,
                "neighbor_count": count,
                "model_r2": r2,
                "rmse": measured.get("RMSE"),
            },
        }
        if similarity is None:
            report["proximity_note"] = "该模型未保存可用的训练集配比参照，无法计算邻近度。"
            if r2 is not None:
                report["proximity_note"] += "仅在综合评分中使用中性默认值 50%，不是测得的相似度。"
        if r2 is None:
            report["reason"] = "此模型没有保存有效的验证集 R²，无法计算综合评分。预测 Tc 不是实测结果，不能证明超导性。"
            return report

        # Keep the legacy score weights and defaults; never expose defaults as measurements.
        std_score = max(0.0, 100.0 - (std if std is not None else 0.0) * 5.0)
        proximity_score = similarity if similarity is not None else 50.0
        final = (std_score * 0.35 + proximity_score * 0.30
                 + (r2 * 100.0) * 0.25 + (cls._plausibility(pred) * 100.0) * 0.10)
        final = min(100.0, max(0.0, final))
        report["score"] = round(final, 1)
        report["level"] = "高" if final >= 75 else "中" if final >= 50 else "低"
        return report

    @staticmethod
    def _training_proximity(query: np.ndarray, reference) -> Tuple[Optional[float], Optional[float], int]:
        """Similarity (%), minimum total-variation distance (at.%-points), and distinct neighbors used."""
        unavailable = (None, None, 0)
        if reference is None:
            return unavailable
        try:
            rows = np.asarray(reference)
        except (TypeError, ValueError, OverflowError):
            return unavailable
        if (rows.ndim != 2 or rows.shape[1] != query.size or not rows.size
                or rows.dtype.kind not in "iuf" or not np.isfinite(rows).all()
                or rows.min() < 0 or rows.max() > 1):
            return unavailable

        # Rounding each fraction to 12 decimals may slightly perturb the unit sum.
        # Reject malformed references rather than renormalizing counts or percentages.
        rows = np.round(rows.astype(np.float64, copy=False), 12)
        if not np.allclose(rows.sum(axis=1), 1.0, rtol=0, atol=query.size * 1e-12):
            return unavailable
        total = float(query.sum())
        if not math.isfinite(total) or total <= 0 or (query < 0).any():
            return unavailable
        query = np.round(query / total, 12)
        distances = np.clip(50.0 * np.abs(rows - query).sum(axis=1), 0.0, 100.0)

        # The persisted rows are distinct by construction. Defend against repeats without
        # sorting/uniquing the entire composition matrix on each prediction.
        seen, nearest = set(), []
        for idx in np.argsort(distances):
            composition = tuple(rows[idx])
            if composition not in seen:
                seen.add(composition)
                nearest.append(distances[idx])
                if len(nearest) == 5:
                    break
        return 100.0 - float(np.mean(nearest)), float(nearest[0]), len(nearest)

    @classmethod
    def _plausibility(cls, tc: float) -> float:
        if tc < 0:
            return 0.0
        if tc > 300:
            return 0.0
        if tc > 200:
            return 0.3
        if tc > 100:
            return 0.7
        return 1.0

    @classmethod
    def _interpretation(cls, tc: float, level: str) -> str:
        if tc < 0:
            return "预测 Tc 为负值，没有物理意义，不能据此判断超导性。"
        return f"模型预测 Tc 为 {tc:.2f} K（启发式评分：{level}）。该估计仅供筛选，不能证明超导性，仍需实验验证。"
