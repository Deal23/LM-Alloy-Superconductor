"""Mass parts are an alternative declaration of composition, not model feature values."""
import pytest
from flask import Flask

from app.api.core import core_bp
from app.config import config
from app.services.models import ModelService
from utils.scope import parse_scoped_mass_ratio


class RecordingModel:
    lmsc_feature_encoding_ = "atomic_fraction"
    lmsc_training_compositions_ = [[0.25, 0, 0.75]]  # In, Sn, Ga

    def __init__(self):
        self.rows = []

    def predict(self, frame):
        self.rows.append(frame.iloc[0].to_dict())
        return [frame.iloc[0, -1] * 100]


@pytest.fixture
def bench(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(ModelService, "_registry", {})
    monkeypatch.setattr(ModelService, "_active_key", None)
    model = RecordingModel()
    ModelService.register("selected", model, ["In", "Sn", "Ga"], {"R2": 0.8})
    app = Flask(__name__)
    app.testing = True
    app.register_blueprint(core_bp)
    return app.test_client(), model


@pytest.mark.parametrize("text", ["Ga:In=3:1", "Ga:75, In:25", " In：1；Ga：3 ", "Ga／In＝.3／.1",
                                  "Ga:In=3e-312:1e-312", "Ga:In=1.5e308:5e307"])
def test_scale_and_notation_do_not_change_the_physical_composition(text):
    ga = (3 / 69.723) / (3 / 69.723 + 1 / 114.818)
    assert parse_scoped_mass_ratio(text) == pytest.approx({"Ga": ga, "In": 1 - ga}, rel=1e-14)


@pytest.mark.parametrize("text", ["Ga:In=3", "Ga:In=3:1:2", "Ga:Ga=2:1", "ga:3, In:1", "Ga:3, In:1,",
                                  "Ga:3, In:1junk", "Ga:3, In", "Ga:3", "Ga:In=0:1", "Ga:In=-3:1",
                                  "Ga:In=NaN:1", "Ga:In=inf:1", "Ga:In=1e99999999:1", "Ga:In=1e-300:1e250",
                                  "Ga:Xx=3:1", "Ga:O=3:1", "Ga:H=3:1", "B:C=3:1"])
def test_invalid_ratios_and_out_of_scope_compositions_are_rejected(text):
    with pytest.raises(ValueError):
        parse_scoped_mass_ratio(text)


def test_ternary_mass_input_matches_the_weighing_calculator():
    from app.services.recipes import build_plan

    weights = {"Ga": 67, "In": 20.5, "Sn": 12.5}
    plan = build_plan({"sample_mass_g": 10, "basis": "wt",
                       "components": [{"element": e, "percent": w} for e, w in weights.items()]})
    expected = {c["element"]: c["at_pct"] / 100 for c in plan["rows"][0]["components"]}
    assert parse_scoped_mass_ratio("Ga:In:Sn=67:20.5:12.5") == pytest.approx(expected, rel=1e-14)


def test_single_and_mixed_batch_use_the_same_fraction_row_and_training_reference(bench):
    client, model = bench
    # Mass of three moles of Ga to one mole of In, using the project's molar masses.
    mass = "Ga:In=209.169:114.818"
    single = client.post("/api/predict", json={"formula": f" {mass} ", "model_key": "selected"}).json
    assert single["formula"] == mass and single["input_basis"] == "mass_ratio"
    assert single["atomic_fractions"] == {"Ga": .75, "In": .25}
    expected_row = {"In": .25, "Sn": 0, "Ga": .75}
    assert model.rows == [expected_row]
    assert single["reliability"]["details"]["nearest_distance_pp"] == 0

    inputs = ["Ga3In", mass, "Ga:3, In:0", f" {mass}", "Ga:In=3:1"]
    results = client.post("/api/batch_predict", json={"formulas": inputs, "model_key": "selected"}).json["results"]
    assert [row["formula"] for row in results] == [s.strip() for s in inputs]
    atomic, mass_a, invalid, mass_b, three_to_one = results
    assert single == mass_a == mass_b
    assert atomic["predicted_tc"] == single["predicted_tc"] == 75
    assert atomic["reliability"] == single["reliability"]
    assert "error" in invalid and "predicted_tc" not in invalid
    assert three_to_one["predicted_tc"] == 83.17  # 3:1 by mass, not by atom count.
    assert len(model.rows) == 4 and model.rows[1:3] == [expected_row, expected_row]


def test_custom_model_scope_and_trained_columns_are_still_enforced(bench):
    client, model = bench
    mass = "H:O=2.016:15.999"
    model.lmsc_composition_scope_ = "custom"
    # Custom scope admits O/H, but the original feature file does not.
    missing = client.post("/api/predict", json={"formula": mass}).json
    assert "训练特征" in missing["error"] and not model.rows
    ModelService.register("oxide", model, ["O", "H"])
    result = client.post("/api/predict", json={"formula": mass, "model_key": "oxide"}).json
    assert result["model_key"] == "oxide" and result["predicted_tc"] == 66.67
    assert model.rows == [{"O": 1 / 3, "H": 2 / 3}]


def test_previously_trained_fraction_model_can_use_its_encoding_metadata(bench, tmp_path, monkeypatch):
    client, _ = bench
    monkeypatch.delattr(RecordingModel, "lmsc_feature_encoding_")
    directory = tmp_path / "ml" / "models"
    directory.mkdir(parents=True)
    (directory / "selected_metadata.json").write_text('{"model_key":"selected","feature_encoding":"atomic_fraction"}')
    result = client.post("/api/predict", json={"formula": "Ga:In=69.723:114.818"}).json
    assert result["predicted_tc"] == 50 and result["atomic_fractions"] == {"Ga": .5, "In": .5}


@pytest.mark.parametrize("encoding", [None, "raw_counts"])
def test_legacy_model_never_treats_mass_parts_as_subscripts(bench, encoding):
    client, model = bench
    model.lmsc_feature_encoding_ = encoding
    result = client.post("/api/predict", json={"formula": "Ga:In=3:1"}).json
    assert "原子分数" in result["error"] and "predicted_tc" not in result and not model.rows
    atomic = client.post("/api/predict", json={"formula": "Ga3In"}).json
    assert "predicted_tc" in atomic and model.rows == [{"In": 1, "Sn": 0, "Ga": 3}]
