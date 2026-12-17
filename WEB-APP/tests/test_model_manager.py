import json
import os
import sys

import pytest
from joblib import dump

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import config
from app.services.models import ModelService


class TestModelService:
    """Test lightweight model service"""

    def test_list_available_models(self):
        models = ModelService.list_available(os.environ.get("PROJECT_ROOT", os.getcwd()))
        assert isinstance(models, list)

    def test_load_model_invalid(self):
        result = ModelService.load("NONEXISTENT_MODEL_12345", os.getcwd())
        assert result is None

    def test_active_model_initially_none(self):
        active = ModelService.active()
        # Either None or a dict if default model auto-loaded
        assert active is None or isinstance(active, dict)

    def test_status(self):
        status = ModelService.status()
        assert isinstance(status, dict)
        assert "loaded" in status

    def test_predict_invalid_formula(self):
        result = ModelService.predict_formula("not_a_formula", project_root=os.getcwd())
        assert "error" in result


LEGACY = "ET_web_1787728251"


class _SavedModel:
    def predict(self, frame):
        return [12.75] * len(frame)


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    directory = tmp_path / "ml/models"
    directory.mkdir(parents=True)
    dump(_SavedModel(), directory / f"{LEGACY}.joblib")
    dump(["Nb", "Sn"], directory / f"{LEGACY}_feature.joblib")
    monkeypatch.setattr(config, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(ModelService, "_registry", {})
    monkeypatch.setattr(ModelService, "_active_key", None)
    return directory


def _save(directory, filename, data):
    (directory / filename).write_text(json.dumps(data), encoding="utf-8")


def test_unmeasured_legacy_model_still_predicts_without_borrowing_scores(tmp_path, model_dir):
    for other in ("ET", "ET_web", "RF", "another_run"):
        _save(model_dir, f"{other}_metrics.json", {"R2": 0.94, "RMSE": 7.89})
    enriched, = ModelService.list_enriched(str(tmp_path))
    option, = ModelService.list_available(str(tmp_path))
    result = ModelService.predict_formula("Nb3Sn", LEGACY, str(tmp_path))
    status = ModelService.status()
    assert enriched["metrics"] == status["metrics"] == {}
    for label in (option["name"], enriched["name"], status["name"], result["model"]):
        assert "R²=" not in label and "RMSE" not in label
    assert result["predicted_tc"] == 12.75 and result["model_key"] == LEGACY
    report = result["reliability"]
    assert report["score"] is None and report["level"] == "未评估"
    assert report["details"]["model_r2"] is None and report["details"]["rmse"] is None
    assert "R²" in report["reason"] and report["reason"] in result["interpretation"]
    json.dumps([result, enriched, status], allow_nan=False)


@pytest.mark.parametrize("metric_file", [None, "{", "[]", "null"])
def test_same_run_metadata_can_supply_missing_or_unreadable_metrics(tmp_path, model_dir, metric_file):
    _save(model_dir, f"{LEGACY}_metadata.json", {"model_key": LEGACY, "metrics": {"R2": "-0.12543", "RMSE": 0}})
    if metric_file is not None:
        (model_dir / f"{LEGACY}_metrics.json").write_text(metric_file, encoding="utf-8")
    assert ModelService.get_metadata(LEGACY, str(tmp_path))["metrics"] == {"R2": -0.12543, "RMSE": 0.0}
    result = ModelService.predict_formula("Nb3Sn", LEGACY, str(tmp_path))
    report = result["reliability"]
    assert report["details"]["model_r2"] == -0.12543 and report["details"]["rmse"] == 0.0
    assert report["score"] == 56.9 and report["level"] == "中"


def test_comparison_preserves_explicitly_undefined_r2_without_borrowing_other_models(tmp_path, model_dir):
    meta = {"model_key": LEGACY, "display_name": "series", "dataset": {"name": "series"},
            "validation": {"mode": "composition"}, "metrics": {"R2": None, "MAE": 0}}
    _save(model_dir, f"{LEGACY}_metadata.json", meta)
    entry = ModelService.get_metadata(LEGACY, str(tmp_path))
    assert entry["metrics"] == {"R2": None, "MAE": 0} and entry["name"] == "series"
    _save(model_dir, f"{LEGACY}_metrics.json", {"R2": 0})
    assert ModelService.get_metadata(LEGACY, str(tmp_path))["metrics"]["R2"] == 0
    _save(model_dir, f"{LEGACY}_metadata.json", {**meta, "model_key": "other"})
    entry, = ModelService.list_enriched(str(tmp_path))
    assert entry["metrics"] == {"R2": 0} and entry["dataset"] == entry["validation"] == {}
    assert entry["name"] != "series" and ModelService.active() is None


def test_primary_metrics_override_metadata_individually_including_zero(model_dir):
    _save(model_dir, f"{LEGACY}_metadata.json", {"metrics": {"R2": -0.15, "RMSE": 2.3, "MARE": 0.01}})
    _save(model_dir, f"{LEGACY}_metrics.json", {"R2": 0, "RMSE": "NaN", "SMAPE": "0.25", "group_MAE": -1})
    assert ModelService._load_metrics(str(model_dir), LEGACY) == {"R2": 0.0, "RMSE": 2.3, "MARE": 0.01, "SMAPE": 0.25}


@pytest.mark.parametrize(("r2", "expected", "level"), [(0, 60, "中"), (-0.6, 45, "低"), (0.9, 82.5, "高"), (-10, 0, "低")])
def test_real_r2_keeps_original_weight_even_if_rmse_unknown(tmp_path, model_dir, r2, expected, level):
    _save(model_dir, f"{LEGACY}_metrics.json", {"R2": r2})
    report = ModelService.predict_formula("Nb3Sn", LEGACY, str(tmp_path))["reliability"]
    assert (report["score"], report["level"]) == (expected, level)
    assert report["details"]["model_r2"] == r2 and report["details"]["rmse"] is None


@pytest.mark.parametrize(("r2", "rmse", "valid_rmse"), [
    (float("nan"), float("inf"), None), ("-Infinity", "bad", None), (True, False, None),
    (None, 0, 0.0), ("", "2.125", 2.125), (1.001, -0.1, None), ([], {}, None), (10**400, None, None),
])
def test_bad_metrics_are_unknown_not_zero_or_nan(tmp_path, model_dir, r2, rmse, valid_rmse):
    _save(model_dir, f"{LEGACY}_metrics.json", {"R2": r2, "RMSE": rmse, "SMAPE": float("nan")})
    enriched, = ModelService.list_enriched(str(tmp_path))
    result = ModelService.predict_formula("Nb3Sn", LEGACY, str(tmp_path))
    status = ModelService.status()
    assert enriched["metrics"] == status["metrics"] == ({} if valid_rmse is None else {"RMSE": valid_rmse})
    assert result["predicted_tc"] == 12.75
    report = result["reliability"]
    assert report["score"] is None and report["level"] == "未评估"
    assert report["details"]["model_r2"] is None and report["details"]["rmse"] == valid_rmse
    json.dumps([enriched, status, result], allow_nan=False)


def test_conflicting_embedded_model_key_or_non_object_metadata_is_not_a_source(model_dir):
    _save(model_dir, f"{LEGACY}_metrics.json", {"model_key": "other", "RMSE": 1.5})
    for metadata in ([1, 2], {"model_key": "other", "metrics": {"R2": 0.95}},
                     {"key": "other", "metrics": {"RMSE": 0.8}}):
        _save(model_dir, f"{LEGACY}_metadata.json", metadata)
        assert ModelService._load_metrics(str(model_dir), LEGACY) == {}


def test_loaded_model_does_not_take_metrics_from_a_different_root(tmp_path, model_dir, monkeypatch):
    assert ModelService.load(LEGACY, str(tmp_path)) == LEGACY
    other = tmp_path / "unrelated"
    directory = other / "ml/models"
    directory.mkdir(parents=True)
    _save(directory, f"{LEGACY}_metrics.json", {"R2": 0.99, "RMSE": 0.01})
    monkeypatch.setattr(config, "PROJECT_ROOT", str(other))
    assert ModelService.predict_formula("Nb3Sn")["reliability"]["score"] is None


def test_register_without_metrics_can_use_same_key_records(tmp_path, model_dir):
    ModelService.register(LEGACY, _SavedModel(), ["Nb", "Sn"])
    _save(model_dir, f"{LEGACY}_metadata.json", {"model_key": LEGACY, "metrics": {"R2": 0, "RMSE": 0}})
    result = ModelService.predict_formula("Nb3Sn", LEGACY, str(tmp_path))
    assert result["reliability"]["details"]["model_r2"] == 0.0
    assert result["reliability"]["details"]["rmse"] == 0.0


def test_register_filters_bad_live_metrics_like_disk_metrics(tmp_path, model_dir):
    ModelService.register(LEGACY, _SavedModel(), ["Nb", "Sn"], {"R2": float("nan"), "RMSE": 0})
    status = ModelService.status()
    result = ModelService.predict_formula("Nb3Sn", LEGACY, str(tmp_path))
    assert status["metrics"] == {"RMSE": 0.0}
    assert result["reliability"]["score"] is None and result["predicted_tc"] == 12.75
    json.dumps([status, result], allow_nan=False)
