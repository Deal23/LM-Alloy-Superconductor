"""Web training and the legacy synchronous endpoint use the same explicit evaluation settings."""
import json
from pathlib import Path

import pytest
from flask import Flask

from app.api import core
from app.config import config


@pytest.fixture
def bench(tmp_path, monkeypatch):
    app = Flask(__name__)
    app.testing = True
    app.register_blueprint(core.core_bp)
    path = tmp_path / "data" / "superconductors.csv"
    path.parent.mkdir()
    path.touch()  # Service spy never reads it or serializes an estimator.
    monkeypatch.setattr(config, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(core, "_training_jobs", {})
    calls = []

    def fit(**kwargs):
        calls.append(kwargs)
        if progress := kwargs.get("progress"):
            progress("训练决策树 10/10", 85)
        return True, {"model_key": "test", "metrics": {"group_MAE": 0.0}, "validation": {"mode": kwargs["validation_mode"]}}

    # Run the background function inline; no sleeping or races while verifying its response contract.
    class InlineThread:
        def __init__(self, *, target, daemon):
            self.start = target

    monkeypatch.setattr(core.TrainingService, "train", fit)
    monkeypatch.setattr(core.threading, "Thread", InlineThread)
    return app.test_client(), calls


@pytest.mark.parametrize("route", ["/api/train", "/api/training_jobs"])
@pytest.mark.parametrize("options", [{}, {"validation_mode": "row", "auto_tune": True, "test_size": 0.25,
                                        "max_features": 0.5, "max_depth": "4", "dataset_id": "builtin"}])
def test_training_modes_forward_exactly(bench, route, options):
    client, calls = bench
    response = client.post(route, json=options)
    if route.endswith("jobs"):
        assert response.status_code == 202
        job = client.get(f"{route}/{response.json['job_id']}").json
        assert job["status"] == "completed" and job["progress"] == 100
        result = job["result"]
    else:
        assert response.status_code == 200
        result = response.json["model_info"]
    args, = calls
    assert args["validation_mode"] == result["validation"]["mode"] == options.get("validation_mode", "composition")
    assert args["auto_tune"] is options.get("auto_tune", False)
    assert args["test_size"] == options.get("test_size", 0.2)
    assert args["max_features"] == options.get("max_features", "sqrt")
    assert args["max_depth"] == (4 if options else None)
    assert Path(args["data_path"]).is_file()
    assert result["metrics"]["group_MAE"] == 0.0


@pytest.mark.parametrize("route", ["/api/train", "/api/training_jobs"])
@pytest.mark.parametrize("payload", [[], {"validation_mode": "unknown"}, {"validation_mode": []},
                                     {"auto_tune": "false"}, {"auto_tune": 1}, {"dataset_id": "absent"},
                                     {"test_size": 0}, {"test_size": "NaN"}, {"n_estimators": 10.2},
                                     {"max_features": []}, {"max_depth": True}])
def test_invalid_options_never_start_a_training_run(bench, route, payload):
    client, calls = bench
    response = client.post(route, json=payload)
    assert response.status_code == 400 and response.json["error"]
    assert calls == [] and core._training_jobs == {}


@pytest.mark.parametrize("model_name", [None, "我的模型…自选...名称"])
def test_training_persists_full_indexed_dataset_name(tmp_path, monkeypatch, model_name):
    from app.api import data_center
    from app.services.models import ModelService

    monkeypatch.setattr(config, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(ModelService, "_registry", {})
    monkeypatch.setattr(ModelService, "_active_key", None)
    relpath = "data/uploads/ds_0123456789abcdef0123456789abcdef.csv"
    data = tmp_path / relpath
    data.parent.mkdir(parents=True)
    data.write_text("formula,Tc\nGa,1\nIn,2\nSn,3\nBi,4\n", encoding="utf-8")
    dataset_name = "镓铟系液态合金分批退火后的低温输运测量原始记录…复核...终稿"
    monkeypatch.setattr(data_center, "METADATA_FILE", str(data.parent / "datasets.json"))
    data_center._save_metadata({  # Same storage path does not make the first entry's label interchangeable.
        "other": {"file_path": relpath, "name": "另一批"},
        "chosen": {"file_path": relpath, "name": dataset_name},
    })
    app = Flask(__name__)
    app.register_blueprint(core.core_bp)
    client = app.test_client()
    response = client.post("/api/train", json={
        "dataset_id": "chosen", "display_dataset": "前端伪名", "dataset_name": "也不是索引名称",
        "display_name": model_name, "n_estimators": 1,
    })
    assert response.status_code == 200, response.json
    info = response.json["model_info"]
    assert info["dataset"] == {"path": str(data.relative_to(tmp_path)), "name": dataset_name}
    if model_name is None:
        assert info["name"].endswith(f" · 数据集 {dataset_name}")
    else:
        assert info["name"] == model_name
    key = info["model_key"]
    assert f"_ds{data.stem[:20]}_" in key and key.isascii()
    saved = json.loads((tmp_path / "ml/models" / f"{key}_metadata.json").read_text(encoding="utf-8"))
    entry, = client.get("/api/models").json["models"]
    assert entry["dataset"] == saved["dataset"] == info["dataset"]
    assert entry["name"] == saved["display_name"] == info["name"]


def test_new_composition_report_and_train_only_references_survive_a_cold_reload(tmp_path, monkeypatch):
    from app.api import data_center
    from app.services.models import ModelService

    app = Flask(__name__)
    app.testing = True
    app.register_blueprint(core.core_bp)
    client = app.test_client()
    monkeypatch.setattr(config, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(ModelService, "_registry", {})
    monkeypatch.setattr(ModelService, "_active_key", None)
    data = tmp_path / "data" / "series.csv"
    data.parent.mkdir()
    # Two differently spelled measurements per physical composition.
    data.write_text("formula,Tc\n" + "".join(f"Ga{i}In,{i}\nIn2Ga{2*i},{i+.5}\n" for i in range(1, 11)))
    monkeypatch.setattr(data_center, "_load_metadata", lambda: {"series": {"file_path": "data/series.csv"}})
    response = client.post("/api/train", json={"dataset_id": "series", "n_estimators": 10, "model_type": "RF", "auto_tune": True})
    assert response.status_code == 200, response.json
    info = response.json["model_info"]
    key = info["model_key"]
    validation = info["validation"]
    assert [validation[k] for k in ("mode", "train_groups", "test_groups", "overlap_groups")] == ["composition", 8, 2, 0]
    assert info["tuning"]["status"] == "selected" and info["n_samples_test"] == 4
    assert info["metrics"]["group_MAE"] >= 0
    ModelService._registry.clear()
    monkeypatch.setattr(ModelService, "_active_key", None)
    entry, = client.get("/api/models").json["models"]
    assert entry["validation"] == validation and entry["tuning"] == info["tuning"]
    assert ModelService.active() is None  # Viewing a report doesn't deserialize or activate the estimator.
    formulas = [f"InGa{i}" for i in range(1, 11)]
    batch = client.post("/api/batch_predict", json={"model_key": key, "formulas": formulas}).json["results"]
    nearest = [item["reliability"]["details"]["nearest_distance_pp"] for item in batch]
    assert sum(d == 0 for d in nearest) == 8 and sum(d > 0 for d in nearest) == 2
    assert all(item["reliability"]["details"]["neighbor_count"] == 5 for item in batch)
    same = client.post("/api/predict", json={"formula": "Ga6In2", "model_key": key}).json
    assert same["predicted_tc"] == batch[2]["predicted_tc"] and same["reliability"] == batch[2]["reliability"]
    # A copied model pair must not start using raw subscripts if the sidecar is missing or mismatched.
    (tmp_path / "ml" / "models" / f"{key}_metadata.json").write_text(json.dumps({"model_key": "other"}))
    ModelService._registry.clear()
    again = client.post("/api/predict", json={"formula": "Ga6In2", "model_key": key}).json
    assert again["predicted_tc"] == same["predicted_tc"] and again["reliability"] == same["reliability"]
    json.dumps([info, entry, batch], allow_nan=False)
