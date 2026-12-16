"""Nominal weighing plans, with opt-in batch prediction from a local model."""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Blueprint, current_app, jsonify, request
from joblib import load
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from app.config import config
from app.services.models import ModelService
from app.services.recipes import build_plan
from utils.recipe_masses import MOLAR_MASS
from utils.scope import ELEMENTS, METALS

recipes_bp = Blueprint("recipes", __name__, url_prefix="/api/recipes")


class _ModelIssue(ValueError):
    """A validation message safe to return to the client (not a loader/estimator error)."""


def _project_root():
    return current_app.config.get("PROJECT_ROOT", config.PROJECT_ROOT)


def _metadata(model_dir, key):
    # get_metadata() enriches old metadata and may deserialize the feature file.
    meta = ModelService._read_metadata_file(model_dir, key)
    return meta if isinstance(meta, dict) and all(meta.get(k, key) == key for k in ('key', 'model_key')) else {}


def _model_info(item):
    name = item.get("name")
    return {"key": item["key"], "name": name if isinstance(name, str) and name else item["key"]}


@recipes_bp.route("/options", methods=["GET"])
def options():
    root = _project_root()
    model_dir = ModelService._model_dir(root)
    try:
        models = []
        for item in ModelService.list_available(root):
            meta = _metadata(model_dir, item["key"])
            if meta.get("feature_encoding") == "atomic_fraction" and meta.get("composition_scope", "builtin") in ("builtin", "custom"):
                models.append(_model_info(item))
    except Exception:
        # A damaged model library must not take the weighing calculator offline.
        current_app.logger.warning("Recipe model list unavailable", exc_info=True)
        return jsonify(elements=list(MOLAR_MASS), models=[],
                       model_warning="本地模型列表不可用，仍可生成称量单。请检查模型目录后重试。")
    return jsonify(elements=list(MOLAR_MASS), models=models)


@lru_cache(maxsize=1)
def _disk_snapshot(model_file, feature_file, _revision):
    """Reuse the last explicitly chosen disk model while adjusting a recipe."""
    return load(model_file), load(feature_file)


def _snapshot(model_dir, key):
    # register() replaces whole entries. Hold onto this pair, never the active key.
    with ModelService._lock:
        entry = ModelService._registry.get(key)
        if entry is not None:
            return entry["model"], entry["features"]
    # load()/ensure_loaded() change the active model and may resolve ET to ET_web.
    # Only deserialize exact, locally listed artifacts when explicitly requested.
    directory = Path(model_dir)
    pair = (directory / f"{key}.joblib", directory / f"{key}_feature.joblib")
    revision = tuple((s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in (p.stat() for p in pair))
    return _disk_snapshot(*pair, revision)


def _feature_order(model, features, meta):
    if not isinstance(features, (list, tuple, np.ndarray, pd.Index)):
        raise _ModelIssue("模型缺少有序的训练特征列表，请检查特征文件或更换模型。")
    features = list(features)
    if (not features or any(not isinstance(e, str) or e not in MOLAR_MASS for e in features)
            or len(features) != len(set(features))):
        raise _ModelIssue("模型训练特征必须是不重复的元素符号，请检查特征文件或更换模型。")
    size = len(features)
    names = getattr(model, "feature_names_in_", None)
    if (getattr(model, "n_features_in_", size) != size or meta.get("feature_count", size) != size
            or (names is not None and list(names) != features)):
        raise _ModelIssue("模型与特征文件的维度或列顺序不一致，请恢复配套文件或更换模型。")
    return features


def _feature_frame(rows, features, custom):
    records = []
    for i, row in enumerate(rows, start=1):
        fractions = {}
        for part in row["components"]:
            pct = part["at_pct"]
            if not math.isfinite(pct) or pct < 0:
                raise _ModelIssue(f"第 {i} 个候选的原子百分比无效，请调整配比后重试。")
            if pct > 0 or part["wt_pct"] > 0:
                fraction = pct / 100.0
                if fraction == 0:
                    raise _ModelIssue(f"第 {i} 个候选含有低于计算精度的原子分数，请调整配比或取消预测。")
                fractions[part["element"]] = fraction
        present = set(fractions)
        if not custom:
            outside = present - ELEMENTS
            if outside:
                raise _ModelIssue(f"第 {i} 个候选超出默认模型的 81 元素范围：{'、'.join(sorted(outside))}。"
                                  "请选择覆盖这些元素的自定义模型，或取消预测。")
            if not present.intersection(METALS):
                raise _ModelIssue(f"默认模型要求每个候选都含有金属；第 {i} 个候选不符合，请调整配比或更换模型。")
        missing = present.difference(features)
        if missing:
            raise _ModelIssue(f"第 {i} 个候选含有训练特征未覆盖的元素：{'、'.join(sorted(missing))}。"
                              "请更换覆盖这些元素的模型，或取消预测。")
        records.append([fractions.get(e, 0.0) for e in features])
    return pd.DataFrame(records, columns=features, dtype=float)


def _predict(plan, key):
    root = _project_root()
    item = next((m for m in ModelService.list_available(root) if m["key"] == key), None)
    if item is None:
        raise _ModelIssue("所选模型不在本地可用列表中，请刷新模型选项并重新选择。")
    model_dir = ModelService._model_dir(root)
    meta = _metadata(model_dir, key)
    if meta.get("feature_encoding") != "atomic_fraction":
        raise _ModelIssue("模型未明确使用原子分数编码（atomic_fraction），请更换模型或取消预测。")
    scope = meta.get("composition_scope", "builtin")
    if scope not in ("builtin", "custom"):
        raise _ModelIssue("模型的适用范围标记无效，请检查模型元数据或更换模型。")

    model, raw_features = _snapshot(model_dir, key)
    features = _feature_order(model, raw_features, meta)
    rows = plan["rows"]
    frame = _feature_frame(rows, features, scope == "custom")
    result = model.predict(frame)
    if np.ma.is_masked(result):
        raise _ModelIssue("部分候选缺少预测结果，请检查模型或取消预测。")
    predictions = np.asarray(result)
    if predictions.shape != (len(rows),) or predictions.dtype.kind not in "iuf":
        raise _ModelIssue("模型必须为每个候选返回一个数值，预测结果的维度或类型不符，请更换模型。")
    values = predictions.astype(float, copy=False)
    if not np.isfinite(values).all() or (values < 0).any():
        raise _ModelIssue("模型预测的 Tc 含非有限值或负温度，不能用于比较；请更换模型或仅计算称量。")
    for row, tc in zip(rows, values):
        row["predicted_tc_k"] = float(tc)
    plan["model"] = _model_info(item)


@recipes_bp.route("/plan", methods=["POST"])
def plan_recipe():
    try:
        payload = request.get_json(silent=True)
    except RequestEntityTooLarge:
        return jsonify(error="请求体过大，请仅提交当前配比和梯度参数。"), 413
    except (BadRequest, RecursionError):
        payload = None
    if not isinstance(payload, dict):
        return jsonify(error="请求体必须是有效的 JSON 对象，请使用 application/json 提交配比。"), 400
    try:
        plan = build_plan(payload)
    except ValueError as exc:  # The math service's validation messages describe the offending field.
        return jsonify(error=str(exc)), 400

    key = payload.get("model_key")
    if key is not None:
        if not isinstance(key, str) or not key.strip():
            return jsonify(error="模型键必须是本地选项中的非空字符串；仅称量时请省略 model_key。"), 400
        try:
            _predict(plan, key)
        except _ModelIssue as exc:
            return jsonify(error=str(exc)), 400
        except Exception:
            return jsonify(error="无法加载模型或完成预测，请检查模型文件及版本兼容性，或取消选择模型后仅计算称量。"), 503
    # A zero-target element may still be present on the balance. Include its mass
    # too, so the browser can review actual compositions without sending measurements.
    return jsonify(**plan, molar_masses_g_mol={e: MOLAR_MASS[e] for e in plan["elements"]})
