"""Inference evidence must come from the selected, fitted estimator, not a dataset on disk."""
import json
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from flask import Flask

from app.api.core import core_bp
from app.config import config
from app.services.models import ModelService
from app.services.training import TrainingService


class ConstantModel:
    def __init__(self, reference=None):
        if reference is not None:
            self.lmsc_training_compositions_ = reference

    def predict(self, frame):
        assert isinstance(frame, pd.DataFrame)
        return [12.0] * len(frame)


@pytest.fixture
def library(tmp_path, monkeypatch):
    directory = tmp_path / "ml" / "models"
    directory.mkdir(parents=True)
    monkeypatch.setattr(ModelService, "_registry", {})
    monkeypatch.setattr(ModelService, "_active_key", None)
    monkeypatch.setattr(config, "PROJECT_ROOT", str(tmp_path))
    return directory


def predict(formula, key="selected"):
    result = ModelService.predict_formula(formula, key, config.PROJECT_ROOT)
    assert "error" not in result, result
    json.dumps(result, allow_nan=False)
    return result


def forbid_csv(*args, **kwargs):
    pytest.fail("prediction tried to reconstruct the training split from a CSV")


@pytest.mark.parametrize(("metrics", "score"), [({}, None), ({"R2": 0}, 60.0)])
def test_legacy_reference_is_unknown_even_with_matching_builtin_data(tmp_path, library, monkeypatch, metrics, score):
    data = tmp_path / "data"
    data.mkdir()
    (data / "superconductors.csv").write_text("formula,Sn,Nb,Tc_K\nNb3Sn,0.25,0.75,12\n")
    ModelService.register("selected", ConstantModel(), ["Sn", "Nb"], metrics)
    # Neither the active model's reference nor an array in JSON is training evidence for this key.
    ModelService.register("other", ConstantModel(np.array([[0.25, 0.75]])), ["Sn", "Nb"], {"R2": 1})
    (library / "selected_metadata.json").write_text(json.dumps({
        "model_key": "selected", "lmsc_training_compositions_": [[0.25, 0.75]],
    }))
    monkeypatch.setattr(pd, "read_csv", forbid_csv)
    result = predict("Nb3Sn")
    report = result["reliability"]
    assert result["predicted_tc"] == 12 and report["score"] == score
    assert report["details"]["training_proximity"] is None
    assert report["details"]["nearest_distance_pp"] is None
    assert report["details"]["neighbor_count"] == 0
    assert ("50%" in report["proximity_note"]) == (score is not None)


@pytest.mark.parametrize("bad_reference", [
    np.empty((0, 2)), np.array([1, 0]), np.ones((1, 3)), [[1, 0], [1]],
    [["0.25", "0.75"]], [[True, False]], [[0.25, 0.75], [float("nan"), 0]],
    [[0, float("inf")]], [[-0.1, 1.1]], [[0, 0]], [[0.1, 0.2]], [[25, 75]],
])
def test_invalid_reference_does_not_invent_evidence_or_block_prediction(library, bad_reference):
    ModelService.register("selected", ConstantModel(bad_reference), ["Sn", "Nb"], {"R2": 0})
    report = predict("Nb3Sn")["reliability"]
    assert report["score"] == 60.0
    assert report["details"]["training_proximity"] is None
    assert report["details"]["nearest_distance_pp"] is None
    assert report["details"]["neighbor_count"] == 0


def test_up_to_five_distinct_neighbors_in_trained_column_order(library):
    # Sn first, even though the query starts with Nb. Include an unsorted, repeated row and
    # equidistant but distinct neighbors. Nearest distances are 0, 12.5, 12.5, 25, 37.5 pp.
    sn = np.array([1, 0.875, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.25])
    model = ConstantModel(np.column_stack((sn, 1 - sn)))
    ModelService.register("selected", model, ["Sn", "Nb"], {"R2": 0.8})
    for formula in ("Nb3Sn", "Sn2Nb6", "Sn0.25Nb0.75"):
        result = predict(formula)
        report = result["reliability"]
        assert report["details"]["nearest_distance_pp"] == 0
        assert report["details"]["training_proximity"] == 82.5
        assert report["details"]["neighbor_count"] == 5
        assert report["score"] == 89.8
        assert "不能证明超导性" in result["interpretation"]


def test_nearest_zero_means_same_canonical_composition_not_display_rounding(library):
    model = ConstantModel(np.array([[0.333333333333, 0.666666666667]]))
    ModelService.register("selected", model, ["Sn", "Nb"], {})
    exact = predict("Nb2Sn")["reliability"]["details"]
    adjacent = predict("Sn0.333333333334Nb0.666666666666")["reliability"]["details"]
    assert exact["nearest_distance_pp"] == 0
    assert exact["training_proximity"] == 100
    assert 0 < adjacent["nearest_distance_pp"] < 1e-9
    assert adjacent["training_proximity"] < 100


@pytest.mark.parametrize(("r2", "score"), [(0.0, 45.0), (float("nan"), None)])
def test_genuine_zero_similarity_and_missing_r2_are_independent(library, r2, score):
    ModelService.register("selected", ConstantModel(np.array([[1.0, 0.0]])), ["Sn", "Nb"], {"R2": r2, "RMSE": 0})
    report = predict("Nb")["reliability"]
    details = report["details"]
    assert details["training_proximity"] == 0 and details["nearest_distance_pp"] == 100
    assert details["neighbor_count"] == 1 and details["rmse"] == 0
    assert report["score"] == score and "50%" not in report.get("proximity_note", "")
    if score is None:
        assert details["model_r2"] is None and report["level"] == "未评估"


@pytest.mark.parametrize("bad_tc", [float("nan"), float("inf")])
def test_nonfinite_model_output_does_not_escape_as_a_forecast(library, bad_tc):
    model = SimpleNamespace(predict=lambda frame: [bad_tc])
    ModelService.register("selected", model, ["Nb"], {"R2": 0.8})
    result = ModelService.predict_formula("Nb", "selected", config.PROJECT_ROOT)
    assert "error" in result and "predicted_tc" not in result
    json.dumps(result, allow_nan=False)


def test_reordered_feature_file_is_not_used_for_prediction_or_reference(library):
    model = ConstantModel(np.array([[.25, .75]]))
    model.feature_names_in_ = np.array(["Sn", "Nb"])
    ModelService.register("selected", model, ["Nb", "Sn"], {})
    result = ModelService.predict_formula("Nb3Sn", "selected", config.PROJECT_ROOT)
    assert "顺序" in result["error"] and "predicted_tc" not in result


def test_partial_feature_legacy_model_rejects_in_scope_untrained_elements(library):
    ModelService.register("selected", ConstantModel(), ["Nb", "Sn"], {})
    result = ModelService.predict_formula("NbGa", "selected", config.PROJECT_ROOT)
    assert "Ga" in result["error"] and "predicted_tc" not in result


@pytest.mark.parametrize("algorithm", ["ET", "RF"])
def test_sklearn_forest_reuses_one_ordered_array_without_feature_warnings(library, monkeypatch, algorithm):
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

    features = ["Sn", "Nb"]
    frame = pd.DataFrame([[1, 3], [3, 1], [2, 1], [0, 4]], columns=features)
    cls = ExtraTreesRegressor if algorithm == "ET" else RandomForestRegressor
    model = cls(n_estimators=4, random_state=23).fit(frame, [13, 31, 21, 4])
    ModelService.register("selected", model, features, {"R2": 0.8})
    expected_tc = model.predict(frame.iloc[[0]])[0]
    values = np.array([[1, 3]])  # This model uses legacy stoichiometry, not atomic fractions.
    expected_std = np.std([tree.predict(values)[0] for tree in model.estimators_])
    tree_type = type(model.estimators_[0])
    original_predict = tree_type.predict
    inputs = []

    def record_input(tree, data, *args, **kwargs):
        assert isinstance(data, np.ndarray)
        inputs.append(data)
        return original_predict(tree, data, *args, **kwargs)

    monkeypatch.setattr(tree_type, "predict", record_input)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = predict("Nb3Sn")
    assert len(inputs) == model.n_estimators and all(row is inputs[0] for row in inputs)
    np.testing.assert_array_equal(inputs[0], values)
    assert result["predicted_tc"] == round(float(expected_tc), 2)
    assert result["reliability"]["details"]["ensemble_std"] == round(float(expected_std), 3)
    assert result["reliability"]["confidence_interval"] is None


def test_named_sklearn_and_dataframe_aware_custom_tree_keep_column_names(library):
    from sklearn.tree import DecisionTreeRegressor

    features = ["Sn", "Nb"]
    frame = pd.DataFrame([[1, 3], [3, 1]], columns=features)
    named_tree = DecisionTreeRegressor(random_state=42).fit(frame, [10, 20])

    class LegacyTree:
        def predict(self, data):
            assert list(data.columns) == features
            return data["Nb"] * 10 + data["Sn"]

    model = SimpleNamespace(estimators_=[named_tree, LegacyTree()])
    ModelService.register("selected", model, features, {})
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = predict("Nb3Sn")
    assert result["predicted_tc"] == (10 + 31) / 2
    report = result["reliability"]
    assert report["score"] is None and report["details"]["ensemble_std"] == 10.5


def test_validation_and_tuning_come_only_from_same_run_metadata_without_loading(library, monkeypatch):
    key = "selected"
    path = library / f"{key}_metadata.json"
    (library / f"{key}.joblib").touch()
    monkeypatch.setattr("app.services.models.load", lambda *args: pytest.fail("metadata loaded the estimator"))
    sections = {"validation": {"mode": "composition"}, "tuning": {"enabled": False}}
    for record, expected in [({"model_key": key, **sections}, sections),
                             ({"key": "other", **sections}, {"validation": {}, "tuning": {}}),
                             ({}, {"validation": {}, "tuning": {}})]:
        path.write_text(json.dumps(record), encoding="utf-8")
        metadata = ModelService.get_metadata(key, config.PROJECT_ROOT)
        assert {section: metadata[section] for section in sections} == expected


def test_custom_holdout_evidence_persists_and_matches_single_and_batch(tmp_path, library, monkeypatch):
    # Distinct custom oxygen-containing compositions. Evaluate both a training formula and a
    # held-out formula after reloading only the saved model pair (no dataset access).
    samples = [f"Sn{i}O" for i in range(1, 9)]
    path = tmp_path / "custom.csv"
    path.write_text("formula,Tc\n" + "".join(f"{formula},{i}\n" for i, formula in enumerate(samples)))
    success, info = TrainingService.train(project_root=str(tmp_path), data_path=str(path), n_estimators=10, test_size=0.25)
    assert success, info
    key = info["model_key"]
    entry = ModelService.active()
    reference = entry["model"].lmsc_training_compositions_
    distances = {}
    for i, formula in enumerate(samples, 1):
        fractions = {"O": 1 / (1 + i), "Sn": i / (1 + i)}
        query = np.array([fractions[e] for e in entry["features"]])
        query = np.round(query / query.sum(), 12)
        distances[formula] = np.sort(50 * np.abs(reference - query).sum(axis=1))[:5]
    training = [formula for formula, d in distances.items() if d[0] == 0]
    held_out = [formula for formula, d in distances.items() if d[0] > 0]
    assert len(training) == info["n_samples_train"] == 6
    assert len(held_out) == info["n_samples_test"] == 2

    monkeypatch.setattr(pd, "read_csv", forbid_csv)
    monkeypatch.setattr(ModelService, "_registry", {})
    monkeypatch.setattr(ModelService, "_active_key", None)
    app = Flask(__name__)
    app.testing = True
    app.register_blueprint(core_bp)
    client = app.test_client()
    formulas = [training[0], held_out[0]]
    batch = client.post("/api/batch_predict", json={"model_key": key, "formulas": formulas}).get_json()["results"]
    for formula, result in zip(formulas, batch, strict=True):
        single = client.post("/api/predict", json={"model_key": key, "formula": formula}).get_json()
        assert result == single and result["model_key"] == key
        details = result["reliability"]["details"]
        expected = distances[formula]
        assert details["neighbor_count"] == len(expected)
        assert details["training_proximity"] == pytest.approx(100 - expected.mean())
        assert details["nearest_distance_pp"] == pytest.approx(expected[0])
