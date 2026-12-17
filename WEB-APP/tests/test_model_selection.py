"""Exercise artifact-key vs. algorithm selection using only temporary model pairs."""
import pytest
from flask import Flask
from joblib import dump

from app.api.core import core_bp
from app.config import config
from app.services.models import ModelService, valid_model_key


class ConstantModel:
    def __init__(self, tc):
        self.tc = tc

    def predict(self, frame):
        return [self.tc] * len(frame)


@pytest.fixture
def save_model(tmp_path, monkeypatch):
    directory = tmp_path / "ml" / "models"
    directory.mkdir(parents=True)
    monkeypatch.setattr(config, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(ModelService, "_registry", {})
    monkeypatch.setattr(ModelService, "_active_key", None)

    def save(key, tc):
        dump(ConstantModel(tc), directory / f"{key}.joblib")
        dump(["Nb", "Sn"], directory / f"{key}_feature.joblib")

    return save


@pytest.fixture
def client():
    app = Flask(__name__)
    app.testing = True
    app.register_blueprint(core_bp)
    return app.test_client()


@pytest.mark.parametrize("algorithm", ["ET", "RF"])
@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
def test_prediction_by_key_uses_exact_artifact(client, save_model, algorithm, batch):
    save_model(algorithm, 11)
    save_model(f"{algorithm}_web", 22)
    if batch:
        response = client.post("/api/batch_predict", json={"model_key": algorithm, "formulas": ["Nb3Sn", "Nb"]})
        results = response.json["results"]
        assert len(results) == 2
    else:
        response = client.post("/api/predict", json={"model_key": algorithm, "formula": "Nb3Sn"})
        results = [response.json]
    assert all((r["model_key"], r["predicted_tc"]) == (algorithm, 11) for r in results)


@pytest.mark.parametrize("algorithm", ["ET", "RF"])
def test_load_by_key_vs_legacy_type_and_delete_fallback(client, save_model, algorithm):
    web = f"{algorithm}_web"
    save_model(algorithm, 11)
    save_model(web, 22)

    assert client.post(f"/api/models/{algorithm}/load").json["model_info"]["key"] == algorithm
    assert client.post("/api/predict", json={"formula": "Nb3Sn"}).json["predicted_tc"] == 11
    # Even a cached bare key must not take precedence over _web for an algorithm request.
    assert client.post("/api/load_model", json={"model_type": algorithm}).json["model_info"]["key"] == web
    assert client.post("/api/predict", json={"formula": "Nb3Sn"}).json["predicted_tc"] == 22
    save_model("retiring", 11)
    assert client.post("/api/models/retiring/load").json["model_info"]["key"] == "retiring"
    assert client.delete("/api/models/retiring").json["model_info"]["key"] == web
    assert client.delete(f"/api/models/{web}").json["model_info"]["key"] == algorithm
    assert client.post("/api/load_model", json={"model_type": algorithm}).json["model_info"]["key"] == algorithm


def test_cold_prediction_prefers_et_web(client, save_model):
    save_model("ET", 11)
    save_model("ET_web", 22)
    result = client.post("/api/predict", json={"formula": "Nb3Sn"}).json
    assert (result["model_key"], result["predicted_tc"]) == ("ET_web", 22)


@pytest.mark.parametrize('batch', [False, True])
def test_null_optional_key_uses_default_like_an_omitted_key(client, save_model, batch):
    save_model('ET_web', 22)
    if batch:
        result, = client.post('/api/batch_predict', json={'formulas': ['Nb'], 'model_key': None}).json['results']
    else:
        result = client.post('/api/predict', json={'formula': 'Nb', 'model_key': None}).json
    assert (result['model_key'], result['predicted_tc']) == ('ET_web', 22)


@pytest.mark.parametrize(('url', 'payload'), [('/api/predict', ['Nb']), ('/api/predict', {'formula': 12}),
                                               ('/api/batch_predict', ['Nb']), ('/api/batch_predict', {'formulas': [None]})])
def test_malformed_prediction_inputs_return_a_client_error_before_selection(client, monkeypatch, url, payload):
    monkeypatch.setattr(ModelService, 'select', lambda *a, **k: pytest.fail('unexpected model selection'))
    response = client.post(url, json=payload)
    assert response.status_code == 400 and response.json.get('error')


def test_no_key_batch_keeps_initial_default_if_active_switches(client, save_model, monkeypatch):
    save_model("ET", 11)
    save_model("ET_web", 22)
    predict = ConstantModel.predict

    def switch_during_prediction(self, frame):
        ModelService.select("ET", config.PROJECT_ROOT)
        return predict(self, frame)

    monkeypatch.setattr(ConstantModel, "predict", switch_during_prediction)
    results = client.post("/api/batch_predict", json={"formulas": ["Nb3Sn", "Nb"]}).json["results"]
    assert [(r["model_key"], r["predicted_tc"]) for r in results] == [("ET_web", 22)] * 2


def test_repeated_batch_formulas_share_inference_but_keep_all_rows_and_errors(client, monkeypatch):
    calls = []

    def predict(formula, key, root):
        calls.append((formula, key))
        return {"formula": formula, **({"predicted_tc": 0} if formula == "Nb3Sn" else {"error": "无效"})}

    monkeypatch.setattr(ModelService, "predict_formula", predict)
    payload = {"formulas": [" Nb3Sn ", "bad!", "Nb3Sn", "bad!"], "model_key": "local"}
    results = client.post("/api/batch_predict", json=payload).json["results"]
    assert [r["formula"] for r in results] == ["Nb3Sn", "bad!", "Nb3Sn", "bad!"]
    assert results[0] == results[2] and results[0]["predicted_tc"] == 0
    assert results[1] == results[3] and "error" in results[1]
    assert calls == [("Nb3Sn", "local"), ("bad!", "local")]
    payload["model_key"] = "other"
    client.post("/api/batch_predict", json=payload)
    assert calls[-2:] == [("Nb3Sn", "other"), ("bad!", "other")]
    assert client.post("/api/batch_predict", json={"formulas": ["Nb3Sn"] * 1001}).status_code == 400
    assert len(calls) == 4


def test_missing_key_does_not_borrow_active_or_family_model(client, save_model):
    save_model("ET_web", 22)
    assert client.post("/api/models/ET_web/load").status_code == 200
    assert client.post("/api/models/ET/load").status_code == 404
    single = client.post("/api/predict", json={"formula": "Nb3Sn", "model_key": "ET"}).json
    batch = client.post("/api/batch_predict", json={"formulas": ["Nb", "Sn"], "model_key": "ET"}).json
    for result in [single, *batch["results"]]:
        assert "error" in result and "predicted_tc" not in result
    assert client.get("/api/model_status").json["key"] == "ET_web"


def test_phase_validation_captures_exact_estimator(save_model):
    from ml.visualization.phase_jobs import validate

    save_model("ET_web", 22)
    payload = {"model_key": "ET", "elements": ["Nb", "Sn"], "steps": 4}
    with pytest.raises(ValueError, match="可用模型"):
        validate(payload)
    save_model("ET", 11)
    _, _, _, _, key, model, features, total = validate(payload)
    ModelService.ensure_loaded("ET_web", config.PROJECT_ROOT)
    assert (key, features, total) == ("ET", ["Nb", "Sn"], 5)
    assert model.predict([[.75, .25]]) == [11]


def test_map_and_load_response_keep_the_selected_snapshot(client, save_model, monkeypatch):
    from ml.visualization.composition_map import composition_map

    save_model("ET_web", 22)
    args = (["Nb", "Sn"], "ET", 4, 0, 72)
    with pytest.raises(ValueError, match="可用模型"):
        composition_map(*args)
    save_model("ET", 11)
    # Interleave a second activation immediately after the real selection.
    select = ModelService.select

    def switch_after_select(key, root, **kwargs):
        entry = select(key, root, **kwargs)
        select("ET_web", root)
        return entry

    monkeypatch.setattr(ModelService, "select", switch_after_select)
    assert client.post("/api/models/ET/load").json["model_info"]["key"] == "ET"
    result = composition_map(*args)
    assert ModelService.active()["key"] == "ET_web"
    assert [point["tc"] for point in result["points"]] == [11] * 5


def test_key_validation_keeps_filename_stems_not_paths():
    assert valid_model_key("ET_web_试验-1_mf0.5")
    for invalid in (None, [], {}, 1, "", "  ", ".", "..", "folder/sample", r"folder\sample", "D:sample", "a\x00b", "a\nb"):
        assert not valid_model_key(invalid)


def test_invalid_keys_rejected_before_model_library_access(client, monkeypatch):
    class NoLibraryAccess:
        def __fspath__(self):
            pytest.fail("invalid key reached the filesystem")

    monkeypatch.setattr(config, "PROJECT_ROOT", NoLibraryAccess())
    for path, payload in [
        ("/api/predict", {"formula": "Nb", "model_key": 17}),
        ("/api/batch_predict", {"formulas": ["Nb"], "model_key": []}),
        ("/api/load_model", {"model_type": "folder/sample"}),
        ("/api/models/folder/sample/load", {}),
        ("/api/models/folder/sample/rename", {"name": "示例"}),
        # Validate the entire list before deleting the first (valid) key.
        ("/api/models/batch_delete", {"keys": ["ET", "folder/sample"]}),
    ]:
        assert client.post(path, json=payload).status_code == 400, path
    assert client.delete("/api/models/folder/sample").status_code == 400
    assert ModelService.load("folder/sample", config.PROJECT_ROOT) is None
    assert not ModelService.delete("folder/sample", config.PROJECT_ROOT)[0]

    from ml.visualization.composition_map import composition_map
    from ml.visualization.phase_jobs import validate
    with pytest.raises(ValueError, match="可用模型"):
        composition_map(["Nb", "Sn"], "folder/sample", 4, 0, 72)
    with pytest.raises(ValueError, match="可用模型"):
        validate({"elements": ["Nb", "Sn"], "model_key": [], "steps": 4})
