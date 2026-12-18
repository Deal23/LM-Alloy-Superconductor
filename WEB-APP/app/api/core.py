"""
Core API blueprint for the lightweight LMSC web app.
"""

import glob
import json
import logging
import os
import threading
import uuid
import time
from typing import Any, Dict

import pandas as pd
from flask import Blueprint, jsonify, request, send_file

from app.config import config
from app.services.models import ModelService, valid_model_key
from app.services.tasks import TaskService
from app.services.training import TrainingService
from scripts.venv_path import APP_ID, checkout_id

logger = logging.getLogger(__name__)

core_bp = Blueprint("core", __name__, url_prefix="/api")
_training_jobs = {}
_training_lock = threading.Lock()


@core_bp.route("/resources", methods=["GET"])
def resources():
    from app.services.resources import system_resources
    return jsonify(system_resources())


def _local_update_request():
    from urllib.parse import urlsplit
    from app.services.updates import is_local
    if not is_local(request.remote_addr) or request.host.split(":")[0] not in {"localhost", "127.0.0.1"}:
        return False
    origin = request.headers.get("Origin")
    return not origin or (urlsplit(origin).netloc == request.host and urlsplit(origin).scheme in {"http", "https"})


@core_bp.route("/updates", methods=["GET"])
def check_updates():
    if not _local_update_request():
        return jsonify({"error": "更新功能仅允许本机访问"}), 403
    try:
        from app.services.updates import latest_release
        info = latest_release()
        return jsonify(info)
    except Exception as exc:
        logger.warning("Update check failed: %s", exc)
        return jsonify({"error": "无法检查更新，请检查网络或稍后重试"}), 502


@core_bp.route("/updates/apply", methods=["POST"])
def update_app():
    if not _local_update_request() or not request.is_json:
        return jsonify({"error": "更新功能仅允许本机页面操作"}), 403
    with _training_lock:
        if any(job.get("status") in {"queued", "running"} for job in _training_jobs.values()):
            return jsonify({"error": "请等待训练任务结束后再更新"}), 409
    with TaskService._lock:
        if any(status in {"queued", "running"} for status in TaskService._status.values()):
            return jsonify({"error": "请等待筛选任务结束后再更新"}), 409
    from ml.visualization.phase_jobs import JOBS, LOCK
    with LOCK:
        if any(job.get("status") in {"queued", "running"} for job in JOBS.values()):
            return jsonify({"error": "请等待相图任务结束后再更新"}), 409
    try:
        from app.services.updates import apply_update
        result = apply_update(config.PROJECT_ROOT, (request.get_json(silent=True) or {}).get("version"))
        restart = os.environ.get("LMSC_SUPERVISED") == "1"
        if restart:
            timer = threading.Timer(1.5, lambda: os._exit(75))
            timer.daemon = True
            timer.start()
        return jsonify({"success": True, "restarting": restart, **result})
    except Exception as exc:
        logger.warning("Update failed: %s", exc)
        return jsonify({"error": f"更新失败：{exc}。程序已尝试恢复；如恢复失败，请查看服务日志并重新安装。"}), 400


def _default_data_path() -> str:
    return os.path.join(config.PROJECT_ROOT, "data", "superconductors.csv")


def _resolve_dataset_source(dataset_id: str | None) -> tuple[str, str | None]:
    """Resolve the storage path and human-readable name from the same index entry."""
    if dataset_id in (None, "", "builtin"):
        return _default_data_path(), ""  # Use the default label, not the bundled filename.
    from app.api.data_center import _load_metadata

    if isinstance(dataset_id, str):
        info = _load_metadata().get(dataset_id)
        if info is not None:
            path = os.path.join(config.PROJECT_ROOT, info["file_path"])
            name = info.get("name")
            return path, name if isinstance(name, str) and name.strip() else None
    raise ValueError("数据集不存在，请重新选择；不会改用基础数据训练")


def _resolve_dataset(dataset_id: str) -> str:
    path, _ = _resolve_dataset_source(dataset_id)
    return path


# ---------------------------------------------------------------------------
# Health & status
# ---------------------------------------------------------------------------


@core_bp.route("/health", methods=["GET"])
def health():
    active = ModelService.active()
    model_dir = os.path.join(config.PROJECT_ROOT, "ml", "models")
    model_files = any(f.endswith(".joblib") and not f.endswith("_feature.joblib") for f in os.listdir(model_dir)) if os.path.isdir(model_dir) else False
    data_files = os.path.exists(_default_data_path())
    return jsonify({
        "app_id": APP_ID,
        "checkout_id": checkout_id(),
        "status": "healthy" if active and data_files else "degraded",
        "model_loaded": active is not None,
        "model_files": model_files,
        "data_files": data_files,
    })


@core_bp.route("/model_status", methods=["GET"])
def model_status():
    return jsonify(ModelService.status())


@core_bp.route("/model_options", methods=["GET"])
def model_options():
    return jsonify({"options": ModelService.list_available(config.PROJECT_ROOT)})


@core_bp.route("/models", methods=["GET"])
def list_models():
    return jsonify({"models": ModelService.list_enriched(config.PROJECT_ROOT)})


def _invalid_model_key():
    return jsonify({"success": False, "error": "模型键必须是非空文件名，不能是路径"}), 400


def _load_model(key, *, by_type=False):
    if not valid_model_key(key):
        return _invalid_model_key()
    entry = ModelService.select(key, config.PROJECT_ROOT, by_type=by_type)
    if entry is not None:
        return jsonify({"success": True, "model_info": ModelService.status(entry)})
    return jsonify({
        "success": False,
        "error": f"Model {key} not found",
        "available": ModelService.list_available(config.PROJECT_ROOT),
    }), 404


@core_bp.route("/models/<path:key>/load", methods=["POST"])
def load_model_by_key(key: str):
    return _load_model(key)


@core_bp.route("/models/<path:key>", methods=["DELETE"])
def delete_model(key: str):
    if not valid_model_key(key):
        return _invalid_model_key()
    if not os.path.exists(os.path.join(config.PROJECT_ROOT, "ml", "models", f"{key}.joblib")):
        return jsonify({"success": False, "error": f"Model {key} not found"}), 404
    success, message = ModelService.delete(key, config.PROJECT_ROOT)
    if success:
        return jsonify({"success": True, "message": message, "model_info": ModelService.status()})
    return jsonify({"success": False, "error": message}), 500


@core_bp.route("/models/<path:key>/rename", methods=["POST"])
def rename_model(key: str):
    if not valid_model_key(key):
        return _invalid_model_key()
    available = {item["key"] for item in ModelService.list_available(config.PROJECT_ROOT)}
    if key not in available:
        return jsonify({"error": "模型不存在"}), 404
    name = (request.get_json(silent=True) or {}).get("name", "")
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80:
        return jsonify({"error": "名称不能为空且最多 80 个字符"}), 400
    model_dir = ModelService._model_dir(config.PROJECT_ROOT)
    meta = ModelService._read_metadata_file(model_dir, key)
    meta["display_name"] = name.strip()
    with open(os.path.join(model_dir, f"{key}_metadata.json"), "w", encoding="utf-8") as file:
        json.dump(meta, file, ensure_ascii=False, indent=2)
    return jsonify({"success": True, "model_info": ModelService.status()})


@core_bp.route("/models/batch_delete", methods=["POST"])
def batch_delete_models():
    payload = request.get_json(silent=True) or {}
    keys = payload.get("keys", [])
    if not keys or not isinstance(keys, list):
        return jsonify({"success": False, "error": "No keys provided"}), 400
    if not all(valid_model_key(key) for key in keys):
        return _invalid_model_key()

    deleted, failed = [], []
    for key in keys:
        if not os.path.exists(os.path.join(config.PROJECT_ROOT, "ml", "models", f"{key}.joblib")):
            failed.append({"key": key, "error": "not found"})
            continue
        success, message = ModelService.delete(key, config.PROJECT_ROOT)
        if success:
            deleted.append(key)
        else:
            failed.append({"key": key, "error": message})

    return jsonify({
        "success": len(failed) == 0,
        "deleted": deleted,
        "failed": failed,
        "model_info": ModelService.status(),
    })


@core_bp.route("/load_model", methods=["POST"])
def load_model():
    payload = request.get_json(silent=True) or {}
    return _load_model(payload.get("model_type", "ET"), by_type=True)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


@core_bp.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "预测请求必须是 JSON 对象"}), 400
    formula, model_key = payload.get("formula"), payload.get("model_key")
    if model_key is not None and not valid_model_key(model_key):
        return _invalid_model_key()
    if not isinstance(formula, str) or not formula.strip():
        return jsonify({"error": "请提供非空的化学式或元素质量比，例如 Ga3In 或 Ga:In=3:1"}), 400
    result = ModelService.predict_formula(formula.strip(), model_key, config.PROJECT_ROOT)
    return jsonify(result)


@core_bp.route("/batch_predict", methods=["POST"])
def batch_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "预测请求必须是 JSON 对象"}), 400
    formulas, model_key = payload.get("formulas"), payload.get("model_key")
    if model_key is not None and not valid_model_key(model_key):
        return _invalid_model_key()
    if not isinstance(formulas, list) or not formulas or not all(isinstance(f, str) for f in formulas):
        return jsonify({"error": "请提供非空的配方字符串列表，每项为化学式或元素质量比"}), 400
    if len(formulas) > 1000:
        return jsonify({"error": "单次最多预测 1000 条配方，请分批提交"}), 400
    if model_key is None:
        # Bind even a default batch to one key; another request can switch the active model.
        model_key = ModelService.default_prediction_key(config.PROJECT_ROOT)
        if model_key is None:
            return jsonify({"results": [{"error": "No model loaded"} for _ in formulas]})
    # Same exact input and model within this request: infer it once, but keep every requested row.
    names = [f.strip() for f in formulas]
    unique = {f: ModelService.predict_formula(f, model_key, config.PROJECT_ROOT) for f in dict.fromkeys(names)}
    return jsonify({"results": [unique[f] for f in names]})


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _training_arguments(payload, *, min_trees):
    """Both entry points must evaluate the dataset and split the user actually chose."""
    if not isinstance(payload, dict):
        raise ValueError("训练请求必须是 JSON 对象")
    mode = payload.get("validation_mode", "composition")
    if mode not in ("composition", "row"):
        raise ValueError("验证方式须为 composition（按组成）或 row（按记录）")
    tune = payload.get("auto_tune", False)
    if not isinstance(tune, bool):
        raise ValueError("auto_tune 须为布尔值 true 或 false")
    algo = payload.get("model_type", "ET")
    if algo not in ("ET", "RF"):
        raise ValueError("不支持的算法，请选择 ET 或 RF")
    name = payload.get("display_name")
    if name is None:
        name = ""
    if not isinstance(name, str) or len(name.strip()) > 80:
        raise ValueError("模型名称须为最多 80 个字符的文本")

    def integer(value, label, minimum):
        if isinstance(value, str) and value.strip().isdecimal():
            value = int(value.strip())
        if type(value) is not int or value < minimum:
            raise ValueError(f"{label}须为不小于 {minimum} 的整数")
        return value

    trees = integer(payload.get("n_estimators", 300), "树数量", min_trees)
    if trees > 2000:
        raise ValueError("树数量不能超过 2000")
    split = integer(payload.get("min_samples_split", 2), "分裂最少样本", 2)
    leaf = integer(payload.get("min_samples_leaf", 1), "叶节点最少样本", 1)
    depth = payload.get("max_depth")
    if isinstance(depth, bool):
        raise ValueError("最大深度须为正整数或留空")
    depth = None if depth in (None, "None", "", 0, "0") else integer(depth, "最大深度", 1)
    mf = payload.get("max_features", "sqrt")
    if mf in (None, "None", ""):
        mf = None
    elif not (mf in ("sqrt", "log2") or type(mf) is float and 0 < mf <= 1 or type(mf) is int and mf > 0):
        raise ValueError("max_features 须为 sqrt、log2、空值、正整数或 (0, 1] 的小数")
    size = payload.get("test_size", 0.2)
    try:
        size = float(size) if not isinstance(size, bool) else None
    except (TypeError, ValueError, OverflowError):
        size = None
    if size is None or not 0 < size < 1:
        raise ValueError("留出比例须在 0 与 1 之间（不含两端）")
    path, dataset_name = _resolve_dataset_source(payload.get("dataset_id"))
    if not os.path.isfile(path):
        raise ValueError("找不到所选数据文件，请检查基础数据或重新导入数据集")
    return dict(project_root=config.PROJECT_ROOT, data_path=path, dataset_name=dataset_name, model_type=algo,
                n_estimators=trees, max_depth=depth, min_samples_split=split, min_samples_leaf=leaf,
                max_features=mf, display_name=name.strip(), test_size=size, validation_mode=mode, auto_tune=tune)


@core_bp.route("/train", methods=["POST"])
def train():
    try:
        args = _training_arguments(request.get_json(silent=True), min_trees=1)
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    success, result = TrainingService.train(**args)
    if success:
        return jsonify({"success": True, "model_info": result})
    return jsonify({"success": False, "error": result.get("error", "Training failed")}), 500


@core_bp.route("/training_jobs", methods=["POST"])
def start_training_job():
    try:
        args = _training_arguments(request.get_json(silent=True), min_trees=10)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    with _training_lock:
        if any(job["status"] == "running" for job in _training_jobs.values()):
            return jsonify({"error": "已有训练任务正在进行，请等待完成"}), 409
        job_id = uuid.uuid4().hex
        _training_jobs[job_id] = {"status": "running", "stage": "等待训练", "progress": 0, "started_at": time.time(), "eta_seconds": None}

    fit_anchor = None

    def update(stage, progress):
        nonlocal fit_anchor
        with _training_lock:
            job = _training_jobs[job_id]
            elapsed = time.time() - job["started_at"]
            # Timings of pilot folds and disk writes cannot predict the speed of growing the final forest.
            eta = None
            if stage.startswith("训练决策树") and 10 <= progress < 85:
                now = time.monotonic()
                if fit_anchor is None:
                    fit_anchor = (progress, now)
                elif progress > fit_anchor[0]:
                    eta = (85 - progress) * (now - fit_anchor[1]) / (progress - fit_anchor[0])
            job.update(stage=stage, progress=progress, elapsed_seconds=round(elapsed, 1), eta_seconds=round(eta) if eta is not None else None)

    def run():
        try:
            success, result = TrainingService.train(**args, progress=update)
            with _training_lock:
                _training_jobs[job_id].update(status="completed" if success else "failed",
                    stage="训练完成" if success else "训练失败", progress=100 if success else _training_jobs[job_id]["progress"],
                    result=result if success else None, error=None if success else result.get("error", "训练失败"))
        except Exception as exc:
            logger.exception("Training job failed")
            with _training_lock:
                _training_jobs[job_id].update(status="failed", stage="训练失败", error=str(exc))

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"job_id": job_id}), 202


@core_bp.route("/training_jobs/<job_id>", methods=["GET"])
def training_job_status(job_id):
    with _training_lock:
        job = _training_jobs.get(job_id)
        if not job:
            return jsonify({"error": "训练任务不存在，服务可能已重启"}), 404
        return jsonify(dict(job))


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------


@core_bp.route("/tasks", methods=["GET"])
def list_tasks():
    return jsonify({"tasks": TaskService.list_scripts()})


@core_bp.route("/run_task", methods=["POST"])
def run_task():
    payload = request.get_json(silent=True) or {}
    task_name = payload.get("task_name")
    params = payload.get("params", {})
    if task_name == "alloy_predict":
        from utils.scope import METALS
        elements = params.get("elements", [])
        if not isinstance(elements, list) or len(set(elements)) != len(elements) or any(e not in METALS for e in elements):
            return jsonify({"error": "高通量筛选仅支持当前范围内的金属元素，且不能重复或包含 O/H"}), 400
        if len(elements) < int(params.get("num_elements", 3)):
            return jsonify({"error": "目标元素数量不足，请调整最大元素数"}), 400
    task_id = TaskService.submit(config.PROJECT_ROOT, task_name, params)
    if task_id is None:
        return jsonify({"error": "Unknown task or script missing"}), 400
    return jsonify({"task_id": task_id, "status": "started"})


@core_bp.route("/task_status/<task_id>", methods=["GET"])
def task_status(task_id: str):
    return jsonify(TaskService.status(task_id))


@core_bp.route("/stop_task/<task_id>", methods=["POST"])
def stop_task(task_id: str):
    return jsonify(TaskService.stop(task_id))


@core_bp.route("/task_result/<task_name>", methods=["GET"])
def task_result(task_name: str):
    """Return the latest CSV result for a known task."""
    if task_name == "alloy_predict":
        pattern = os.path.join(config.PROJECT_ROOT, "results", "predictions", "*Alloy_*.csv")
        files = glob.glob(pattern)
        if not files:
            return jsonify({"ready": False, "error": "No result files found"})
        latest = max(files, key=os.path.getmtime)
        df = pd.read_csv(latest)
        if "Predicted_Tc" in df.columns:
            df = df.sort_values("Predicted_Tc", ascending=False)
        return jsonify({
            "ready": True,
            "file": os.path.basename(latest),
            "total": len(df),
            "columns": list(df.columns),
            "top10": df.head(10).to_dict("records"),
        })

    return jsonify({"ready": False, "error": f"Unknown task: {task_name}"}), 400


@core_bp.route("/task_download/<task_name>", methods=["GET"])
def task_download(task_name: str):
    if task_name == "alloy_predict":
        pattern = os.path.join(config.PROJECT_ROOT, "results", "predictions", "*Alloy_*.csv")
        files = glob.glob(pattern)
        if not files:
            return "No result file found", 404
        latest = max(files, key=os.path.getmtime)
        return send_file(latest, mimetype="text/csv", as_attachment=True, download_name=os.path.basename(latest))
    return "Unknown task", 400


# ---------------------------------------------------------------------------
# Reliability explanation
# ---------------------------------------------------------------------------


@core_bp.route("/reliability_explanation", methods=["GET"])
def reliability_explanation():
    return jsonify({
        "description": "以下权重用于启发式比较，不是实验成功概率；缺少验证 R² 时不计算综合评分。",
        "factors": [
            {"name": "ensemble_std", "weight": "35%", "description": "树间预测的标准差，反映树间分歧，不是经校准的预测区间"},
            {"name": "training_proximity", "weight": "30%", "description": "与此模型实际训练的最多 5 个最近不同配比的平均相似度；缺少训练参考时不报告实测邻近度，评分中仅用中性值"},
            {"name": "model_r2", "weight": "25%", "description": "该模型留出验证的 R²，请结合验证划分解读"},
            {"name": "tc_plausibility", "weight": "10%", "description": "预测温度是否在物理合理范围"},
        ],
        "levels": {
            "高": "分数 ≥ 75，仍需实验验证",
            "中": "50 ≤ 分数 < 75，供研究参考",
            "低": "分数 < 50，需谨慎解释",
            "未评估": "缺少有效验证 R²，不报告综合评分",
        },
    })
