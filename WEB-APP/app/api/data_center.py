import csv
import os
import json
import time
import uuid
import math
from collections import Counter
from functools import lru_cache
from typing import Any, Dict, NamedTuple

import pandas as pd
from flask import Blueprint, request, jsonify
from werkzeug.utils import secure_filename

from app.config import config
from utils.scope import ALL_ELEMENTS, parse_scoped_formula


data_center_bp = Blueprint("data_center", __name__, url_prefix="/api/dataset")

UPLOAD_DIR = config.UPLOADS_DIR
METADATA_FILE = os.path.join(UPLOAD_DIR, "datasets.json")
BUILTIN_ID = "builtin"
BUILTIN_FILE = "data/superconductors.csv"
SAMPLE_PAGE_SIZE = 6


def _file_version(path):
    stat = os.stat(path)
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=1)
def _builtin_counts(path, _version):
    # Only cache counts, not a mutable DataFrame. Replacing the frozen CSV invalidates the key.
    data = pd.read_csv(path, usecols=["formula", "Tc_K"])
    return len(data), int(data["Tc_K"].count())


def _builtin_dataset():
    path = os.path.join(config.PROJECT_ROOT, BUILTIN_FILE)
    available = os.path.isfile(path)
    rows = valid_rows = None
    if available:
        try:
            rows, valid_rows = _builtin_counts(path, _file_version(path))
        except (OSError, ValueError, pd.errors.ParserError):
            available = False
    return {
        "id": BUILTIN_ID, "name": "LM 基础数据",
        "file_path": BUILTIN_FILE, "builtin": True,
        "rows": rows, "valid_rows": valid_rows, "available": available,
        "description": "不含 O/H、至少含一种金属的超导材料组成与临界温度数据。",
    }


def _load_metadata() -> Dict[str, Any]:
    path = METADATA_FILE
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        return {}


def _save_metadata(data: Dict[str, Any]):
    os.makedirs(os.path.dirname(METADATA_FILE), exist_ok=True)
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


@data_center_bp.route("/list", methods=["GET"])
def list_datasets():
    metadata = _load_metadata()
    datasets = sorted(metadata.values(), key=lambda x: x.get("created_at", ""), reverse=True)
    return jsonify({"success": True, "datasets": [_builtin_dataset(), *datasets]})


class _Sample(NamedTuple):
    row: int
    formula: str
    tc_k: float
    composition: dict[str, float]


@lru_cache(maxsize=1)
def _read_builtin_samples(path, _file_version):
    """Cache one sorted snapshot; keep only positive element fractions in memory."""
    samples = []
    with open(path, encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        header = next(reader, [])
        elements = [(i, name) for i, name in enumerate(header) if name in ALL_ELEMENTS]
        if not {"formula", "Tc_K"}.issubset(header) or not elements or len(set(header)) != len(header):
            raise ValueError("表头须包含 formula、Tc_K 和元素原子分数列，且列名不能重复")
        formula_col, tc_col = header.index("formula"), header.index("Tc_K")
        for row, fields in enumerate(reader, start=2):
            if not fields:
                continue
            if len(fields) != len(header):
                raise ValueError(f"第 {row} 行与表头列数不符")
            try:
                formula, tc_k = fields[formula_col], float(fields[tc_col])
                if not formula.strip() or not math.isfinite(tc_k) or tc_k < 0:
                    raise ValueError
                composition = {}
                for i, symbol in elements:
                    fraction = float(fields[i])
                    if not 0 <= fraction <= 1:
                        raise ValueError
                    if fraction > 0:
                        composition[symbol] = fraction
                if not composition:
                    raise ValueError
            except ValueError:
                raise ValueError(f"第 {row} 行的化学式、Tc_K 或原子分数无效") from None
            samples.append(_Sample(row, formula, tc_k, composition))
    samples.sort(key=lambda sample: sample.tc_k, reverse=True)  # Stable for repeated measurements.
    return samples


def _sample_query(args):
    if any(key not in ("elements", "min_tc", "page") or len(values) != 1 for key, values in args.lists()):
        raise ValueError("仅支持 elements、min_tc 和 page 参数，每项只能提供一次")
    raw = args.get("elements", "").strip()
    elements = [part.strip() for part in raw.split(",")] if raw else []
    if len(elements) > 6:
        raise ValueError("最多指定 6 个元素符号")
    if not all(symbol in ALL_ELEMENTS for symbol in elements):
        raise ValueError("元素符号无效，请注意大小写并用英文逗号分隔")
    if len(set(elements)) != len(elements):
        raise ValueError("元素符号不能重复")

    raw_tc = args.get("min_tc", "0")
    try:
        min_tc = float(raw_tc)
        if not math.isfinite(min_tc) or min_tc < 0 or "_" in raw_tc:
            raise ValueError
    except ValueError:
        raise ValueError("min_tc 必须为非负有限数值") from None
    raw_page = args.get("page", "1").strip()
    try:
        page = int(raw_page)
        if not raw_page.isdecimal() or page < 1:
            raise ValueError
    except ValueError:
        raise ValueError("页码 page 必须为正整数") from None
    return set(elements), min_tc, page


def _builtin_sample_snapshot():
    path = os.path.join(config.PROJECT_ROOT, BUILTIN_FILE)
    try:
        return _read_builtin_samples(path, _file_version(path)), None
    except FileNotFoundError:
        message, status = "内置数据文件不存在", 404
    except (OSError, UnicodeError, csv.Error):
        message, status = "无法读取内置数据文件，请检查文件权限、UTF-8 编码和 CSV 格式", 500
    except ValueError as exc:
        message, status = f"内置数据格式错误：{exc}", 500
    return None, (jsonify(error=message), status)


@data_center_bp.route("/builtin/samples", methods=["GET"])
def builtin_samples():
    try:
        required, min_tc, page = _sample_query(request.args)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    records, error = _builtin_sample_snapshot()
    if error:
        return error

    matches = [sample for sample in records
               if sample.tc_k >= min_tc and required <= sample.composition.keys()]
    start = (page - 1) * SAMPLE_PAGE_SIZE
    samples = [{"row": s.row, "formula": s.formula, "tc_k": s.tc_k,
                "composition": [{"element": e, "fraction": f} for e, f in s.composition.items()]}
               for s in matches[start:start + SAMPLE_PAGE_SIZE]]
    return jsonify({"total": len(matches), "page": page, "page_size": SAMPLE_PAGE_SIZE, "samples": samples})


def _reference_components(payload):
    if not isinstance(payload, dict):
        raise ValueError("请使用 JSON 对象提交候选的原子百分比")
    components = payload.get("components")
    if not isinstance(components, list) or not 1 <= len(components) <= 6:
        raise ValueError("components 必须是包含 1 至 6 个组分的数组")
    percents = {}
    for part in components:
        if not isinstance(part, dict):
            raise ValueError("每个组分必须包含 element 和 at_pct")
        element, pct = part.get("element"), part.get("at_pct")
        if not isinstance(element, str) or element not in ALL_ELEMENTS:
            raise ValueError("元素符号无效，请检查大小写")
        if element in percents:
            raise ValueError(f"元素 {element} 不能重复")
        if type(pct) not in (int, float) or not 0 <= pct <= 100 + 1e-6:
            raise ValueError(f"{element} 的 at_pct 必须为 0 至 100 的有限数值（容差 1e-6）")
        percents[element] = pct
    total = math.fsum(percents.values())
    if abs(total - 100) > 1e-6:
        raise ValueError("原子百分比合计必须为 100（容差 1e-6 个百分点）")
    # Compare like with like: harmless rounding of the total is not compositional distance.
    return {e: pct * (100 / total) for e, pct in percents.items() if pct > 0}


@data_center_bp.route("/builtin/composition-reference", methods=["POST"])
def builtin_composition_reference():
    try:
        percents = _reference_components(request.get_json(silent=True))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    records, error = _builtin_sample_snapshot()
    if error:
        return error

    matches = []
    for sample in records:
        fractions = sample.composition
        if fractions.keys() != percents.keys():
            continue
        total = math.fsum(fractions.values())
        distance = 0.5 * math.fsum(abs(pct - 100 * (fractions[e] / total)) for e, pct in percents.items())
        matches.append((distance, sample))
    minimum = min((d for d, _ in matches), default=math.inf)
    # Compare every row to the true minimum; tolerance ties are not transitive.
    nearest = sorted((s for d, s in matches if d - minimum <= 1e-8), key=lambda s: s.row)
    temperatures = [s.tc_k for s in nearest]
    return jsonify(system_count=len(matches), nearest_count=len(nearest), distance_pp=minimum if nearest else None,
                   min_tc_k=min(temperatures, default=None), max_tc_k=max(temperatures, default=None),
                   samples=[{"row": s.row, "formula": s.formula, "tc_k": s.tc_k} for s in nearest[:3]])


@data_center_bp.route("/<dataset_id>/analysis", methods=["GET"])
def analyze_dataset(dataset_id):
    builtin = dataset_id == BUILTIN_ID
    metadata = _load_metadata()
    if not builtin and dataset_id not in metadata:
        return jsonify({"error": "数据集不存在"}), 404
    info = _builtin_dataset() if builtin else metadata[dataset_id]
    path = os.path.join(config.PROJECT_ROOT, info["file_path"])
    if not os.path.isfile(path):
        return jsonify({"error": "数据文件不存在"}), 404
    try:
        threshold = request.args.get("threshold", type=float) if "threshold" in request.args else 0.0
        if threshold is None or not math.isfinite(threshold) or threshold < 0:
            return jsonify({"error": "Tc 阈值必须为非负数"}), 400
        df = pd.read_csv(path) if path.endswith(".csv") else pd.read_excel(path)
        target = "Tc_K" if builtin else "Tc"
        df[target] = pd.to_numeric(df[target], errors="coerce")
        df = df[df[target].notna() & (df[target] >= threshold)]
        if df.empty:
            return jsonify({"name": info["name"], "count": 0, "histogram": [], "elements": [], "components": []})
        counts, components = Counter(), Counter()
        for formula in df["formula"]:
            fractions = parse_scoped_formula(formula, allow_zero=builtin, unrestricted=not builtin)
            counts.update(fractions.keys())
            components[len(fractions)] += 1
        values = df[target].to_numpy(dtype=float)
        low, high = float(values.min()), float(values.max())
        bins = min(12, max(1, len(values))) if high > low else 1
        import numpy as np
        frequencies, edges = np.histogram(values, bins=bins)
        return jsonify({"name": info["name"], "count": len(df), "mean": float(values.mean()),
            "min": low, "max": high,
            "histogram": [{"label": f"{edges[i]:.1f}–{edges[i+1]:.1f}", "count": int(n)} for i, n in enumerate(frequencies)],
            "elements": [{"label": symbol, "count": n} for symbol, n in counts.most_common(15)],
            "components": [{"label": str(n), "count": count} for n, count in sorted(components.items())]})
    except (ValueError, KeyError, OSError) as exc:
        return jsonify({"error": f"无法分析数据集：{exc}"}), 400


@data_center_bp.route("/upload", methods=["POST"])
def upload_dataset():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"success": False, "error": "No file selected"}), 400

    if not (file.filename.endswith(".csv") or file.filename.endswith(".xlsx")):
        return jsonify({"success": False, "error": "Only CSV and Excel files are supported"}), 400

    if file.filename.endswith(".xlsx"):
        from importlib.util import find_spec
        if find_spec("openpyxl") is None:
            return jsonify({"success": False, "error": "Excel 导入为可选功能，请安装 openpyxl>=3.1.0；也可以将文件另存为 CSV 后上传。"}), 400

    dataset_name = request.form.get("name", "").strip() or file.filename
    if len(dataset_name) > 100:
        return jsonify({"success": False, "error": "数据集名称不能超过 100 个字符"}), 400
    timestamp = int(time.time())
    dataset_id = f"ds_{uuid.uuid4().hex}"
    filename = secure_filename(file.filename)
    ext = os.path.splitext(filename)[1]
    save_name = f"{dataset_id}{ext}"
    save_path = os.path.join(UPLOAD_DIR, save_name)

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    file.save(save_path)

    try:
        df = pd.read_csv(save_path) if ext == ".csv" else pd.read_excel(save_path)
        columns = list(df.columns)

        if "formula" not in columns or "Tc" not in columns:
            os.remove(save_path)
            return jsonify({"success": False, "error": "Dataset must contain 'formula' and 'Tc' columns"}), 400

        if df.empty:
            os.remove(save_path)
            return jsonify({"success": False, "error": "数据集为空"}), 400
        problems = []
        invalid_count = 0
        for index, row in df.iterrows():
            try:
                if pd.isna(row["formula"]):
                    raise ValueError("化学式为空")
                parse_scoped_formula(row["formula"], unrestricted=True)
                tc = float(row["Tc"])
                if not math.isfinite(tc) or tc < 0:
                    raise ValueError("Tc 必须为非负有限数值")
            except (ValueError, TypeError) as exc:
                invalid_count += 1
                if len(problems) < 5:
                    problems.append(f"第 {index + 2} 行：{exc}")
        if invalid_count:
            os.remove(save_path)
            return jsonify({"success": False, "error": f"共 {invalid_count} 行不符合要求，未保存。" + "；".join(problems)}), 400
        metadata = _load_metadata()
        metadata[dataset_id] = {
            "id": dataset_id,
            "name": dataset_name,
            "file_path": os.path.relpath(save_path, config.PROJECT_ROOT),
            "rows": len(df),
            "valid_rows": len(df),
            "columns": columns,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(timestamp)),
        }
        _save_metadata(metadata)

        return jsonify({
            "success": True,
            "message": "Dataset uploaded",
            "dataset": metadata[dataset_id],
        })
    except Exception as e:
        if os.path.exists(save_path):
            os.remove(save_path)
        return jsonify({"success": False, "error": f"无法读取数据文件：{e}"}), 400


@data_center_bp.route("/<dataset_id>/preview", methods=["GET"])
def preview_dataset(dataset_id: str):
    builtin = dataset_id == BUILTIN_ID
    metadata = _load_metadata()
    if not builtin and dataset_id not in metadata:
        return jsonify({"success": False, "error": "数据集不存在"}), 404

    ds_info = _builtin_dataset() if builtin else metadata[dataset_id]
    full_path = os.path.join(config.PROJECT_ROOT, ds_info["file_path"])
    if not os.path.exists(full_path):
        return jsonify({"success": False, "error": "Dataset file missing on disk"}), 404

    try:
        page = request.args.get("page", default=1, type=int)
        if page is None or page < 1 or page > 100000:
            return jsonify({"success": False, "error": "页码无效"}), 400
        df = pd.read_csv(full_path) if full_path.endswith(".csv") else pd.read_excel(full_path)
        target = "Tc_K" if builtin else "Tc"
        # The built-in table has 81 element columns. Show the formula, temperature
        # and actual nonzero composition, not a wide, mostly empty table.
        if builtin:
            elements = [c for c in df.columns if c not in ("formula", "Tc_K")]
            selected = df.iloc[(page - 1) * 20:page * 20]
            view = selected[["formula", "Tc_K"]].copy()
            view["组成（原子分数）"] = selected[elements].apply(
                lambda row: ", ".join(f"{name}: {value:.4g}" for name, value in row.items() if value > 0), axis=1)
            description_path = os.path.join(config.PROJECT_ROOT, "data", "README.md")
            with open(description_path, encoding="utf-8") as file:
                description = file.read()
        else:
            view = df.iloc[(page - 1) * 20:page * 20]
            description = "自定义数据集，包含化学式 formula 和临界温度 Tc（K）。"
        page_size = 20
        total = len(df)
        preview_data = view.astype(object).where(pd.notna(view), None).to_dict(orient="records")
        tc_stats = {
            "min": float(df[target].min()),
            "max": float(df[target].max()),
            "mean": float(df[target].mean()),
            "count": int(df[target].count()),
        }

        return jsonify({
            "success": True,
            "preview": preview_data,
            "stats": tc_stats,
            "info": ds_info,
            "description": description,
            "page": page, "page_size": page_size, "total": total,
        })
    except Exception as e:
        return jsonify({"success": False, "error": f"Read error: {e}"}), 500


@data_center_bp.route("/<dataset_id>", methods=["DELETE"])
def delete_dataset(dataset_id: str):
    if dataset_id == BUILTIN_ID:
        return jsonify({"success": False, "error": "基础数据集不能删除"}), 403
    metadata = _load_metadata()
    if dataset_id not in metadata:
        return jsonify({"success": False, "error": "Dataset not found"}), 404

    ds_info = metadata[dataset_id]
    full_path = os.path.join(config.PROJECT_ROOT, ds_info["file_path"])
    if os.path.exists(full_path):
        os.remove(full_path)

    del metadata[dataset_id]
    _save_metadata(metadata)

    return jsonify({"success": True, "message": "Dataset deleted"})
