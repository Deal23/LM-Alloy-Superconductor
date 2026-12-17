"""Training partitions, scores and artifacts, independent of any installed models."""

import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from joblib import load
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold, train_test_split

from app.services.models import ModelService
from app.services.training import TrainingService
from utils.scope import ELEMENTS, parse_scoped_formula


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch):
    monkeypatch.setattr(ModelService, "_registry", {})
    monkeypatch.setattr(ModelService, "_active_key", None)


def train_frame(root, frame, filename="custom.csv", **options):
    path = root / filename
    frame.to_csv(path, index=False)
    return TrainingService.train(str(root), str(path), **{"n_estimators": 3, **options})


def fitted(root, frame, **options):
    ok, info = train_frame(root, frame, **options)
    assert ok, info
    json.dumps(info, allow_nan=False)
    key = info["model_key"]
    directory = root / "ml/models"
    assert {p.name.removeprefix(key) for p in directory.glob(f"{key}*")} == {
        ".joblib", "_feature.joblib", "_metrics.json", "_metadata.json",
    }
    meta = json.loads((directory / f"{key}_metadata.json").read_text(), parse_constant=pytest.fail)
    scores = json.loads((directory / f"{key}_metrics.json").read_text(), parse_constant=pytest.fail)
    assert scores == info["metrics"]
    for field in ("metrics", "validation", "tuning", "hyperparameters", "n_samples_train", "n_samples_test"):
        assert meta[field] == info[field]
    model = load(directory / f"{key}.joblib")
    features = load(directory / f"{key}_feature.joblib")
    for param, value in info["hyperparameters"].items():
        if param != "test_size":
            assert model.get_params()[param] == value
    refs = model.lmsc_training_compositions_
    live = ModelService.active()
    assert live["key"] == key and live["features"] == features
    assert not live["model"].lmsc_training_compositions_.flags.writeable
    np.testing.assert_array_equal(live["model"].lmsc_training_compositions_, refs)
    assert type(refs) is np.ndarray and refs.dtype == np.float64 and refs.dtype.isnative
    assert refs.shape == (info["validation"]["train_groups"], len(features))
    assert len({tuple(row) for row in refs}) == len(refs)
    return info, model, features


def builtin_frame():
    # Scramble the feature order. The source formula is not the authority for encoded fractions.
    frame = pd.DataFrame(0.0, columns=sorted(ELEMENTS, reverse=True), index=range(6))
    frame["Ga"] = [0.75, 0.750000375, 0.4, 0.5, 0.6, 0.7]
    frame["Tc"] = [0.25, 0.250000125, 0.6, 0.5, 0.4, 0.3]
    frame["formula"] = "GaTc"
    frame["Tc_K"] = 39.0
    return frame


def test_builtin_uses_encoded_fractions_and_tc_k_not_technetium(tmp_path):
    frame = builtin_frame()
    info, model, features = fitted(tmp_path, frame, filename="superconductors.csv")
    assert features == sorted(ELEMENTS) and "Tc" in features and "Tc_K" not in features
    assert info["validation"] == {
        "mode": "composition", "train_groups": 4, "test_groups": 1, "overlap_groups": 0,
        "group_decimals": 12, "seed": 42,
    }
    # If element Tc were used as the temperature this would fit values below 1 K.
    np.testing.assert_array_equal(model.predict(frame[features]), np.full(len(frame), 39.0))
    assert info["metrics"] == {"MAE": 0, "RMSE": 0, "R2": None, "group_MAE": 0}
    # First two vectors differ before renormalizing, but must be in the same group.
    rows = frame[features].to_numpy()
    distinct = np.unique(np.round(rows / rows.sum(axis=1, keepdims=True), 12), axis=0)
    expected, _ = train_test_split(list(map(tuple, distinct)), test_size=0.2, random_state=42)
    np.testing.assert_array_equal(model.lmsc_training_compositions_, sorted(expected))


@pytest.mark.parametrize(("algorithm", "mode"), [("ET", "composition"), ("RF", "row")])
def test_holdout_identity_sizes_reference_and_scores(tmp_path, algorithm, mode):
    formulas = [
        "Ga3In", "In2Ga6", "Ga0.75In0.25", "Nb3Sn", "Sn2Nb6", "Ti", "Ti3",
        "Ti0.9999999999998Sn0.0000000000002", "Ti0.999999999998Sn0.000000000002",
        "TcNb", "NbTc", "Al", "Ni", "Mo",
    ]
    frame = pd.DataFrame({"formula": formulas, "Tc": np.arange(len(formulas)) ** 2, "Tc_K": -99})
    options = {} if mode == "composition" else {"validation_mode": mode}  # exercise the default
    info, model, features = fitted(tmp_path, frame, model_type=algorithm, test_size=0.4, **options)
    assert isinstance(model, ExtraTreesRegressor if algorithm == "ET" else RandomForestRegressor)
    assert features == sorted(features) and "Tc" in features
    X = pd.DataFrame([parse_scoped_formula(s, unrestricted=True) for s in formulas]).fillna(0)[features]
    keys = [tuple(round(v / sum(row), 12) for v in row) for row in X.to_numpy()]
    assert keys[0] == keys[1] == keys[2] and keys[3] == keys[4]
    assert keys[5] == keys[6] == keys[7] != keys[8]  # trace below vs above the rounding precision
    if mode == "composition":
        fit_keys, test_keys = train_test_split(sorted(set(keys)), test_size=0.4, random_state=42)
        train = [i for i, key in enumerate(keys) if key in fit_keys]
        test = [i for i, key in enumerate(keys) if key in test_keys]
    else:
        train, test = train_test_split(np.arange(len(frame)), test_size=0.4, random_state=42)
    fit_keys, test_keys = {keys[i] for i in train}, {keys[i] for i in test}
    assert bool(fit_keys & test_keys) == (mode == "row")
    assert info["n_samples_train"] == len(train) and info["n_samples_test"] == len(test)
    assert info["validation"] == {
        "mode": mode, "train_groups": len(fit_keys), "test_groups": len(test_keys),
        "overlap_groups": len(fit_keys & test_keys), "group_decimals": 12, "seed": 42,
    }
    np.testing.assert_array_equal(model.lmsc_training_compositions_, sorted(fit_keys))
    truth = frame.Tc.to_numpy()[test]
    errors = np.abs(truth - model.predict(X.iloc[test]))
    expected = {
        "MAE": errors.mean(), "RMSE": np.sqrt(np.mean(errors ** 2)),
        "R2": 1 - np.sum(errors ** 2) / np.sum((truth - truth.mean()) ** 2),
        "group_MAE": np.mean([np.mean([err for i, err in zip(test, errors) if keys[i] == key]) for key in test_keys]),
    }
    assert info["metrics"] == pytest.approx(expected)


def test_pilot_is_train_only_grouped_and_uses_pooled_group_mae(tmp_path, monkeypatch):
    elements = sorted("Ag Al Au Fe Ga Mg Nb Sn Tc Ti".split())
    # Lexicographical order of one-hot vectors is the reverse of the column order.
    train_elements, _ = train_test_split(elements[::-1], test_size=0.2, random_state=42)
    frequent = train_elements[0]
    # Eight outer training groups; one group is measured many more times than the others.
    labels = elements + [frequent] * 20
    train = {i for i, label in enumerate(labels) if label in train_elements}
    test = set(range(len(labels))) - train
    frame = pd.DataFrame({"formula": labels, "Tc": np.arange(len(labels), dtype=float)})
    fits, predictions, updates = [], [], []
    real_fit = ExtraTreesRegressor.fit

    def fit(self, X, y):
        assert list(X.index) == list(y.index)
        np.testing.assert_array_equal(y.to_numpy(), frame.Tc.iloc[X.index])
        assert (self.max_depth, self.min_samples_split, self.min_samples_leaf, self.random_state) == (5, 4, 2, 42)
        fits.append((self.max_features, set(X.index), self.n_estimators))
        return real_fit(self, X, y)

    def predict(self, X):
        predictions.append((self.max_features, fits[-1][1], set(X.index)))
        # Deliberately create competing objectives. Baseline wins row-weighted MAE and
        # the unweighted mean of fold group MAEs, but loses the pooled group MAE to 0.5.
        if self.max_features == "sqrt":
            errors = np.where(X[frequent] == 1, 0, 9)
        else:
            errors = 7 if self.max_features == 0.5 else 12
        return frame.Tc.iloc[X.index].to_numpy() + errors

    monkeypatch.setattr(ExtraTreesRegressor, "fit", fit)
    monkeypatch.setattr(ExtraTreesRegressor, "predict", predict)
    info, model, _ = fitted(tmp_path, frame, auto_tune=True, n_estimators=55, max_depth=5,
                            min_samples_split=4, min_samples_leaf=2, progress=lambda s, p: updates.append((s, p)))
    assert info["tuning"] == {
        "status": "selected", "selected": 0.5, "features_per_split": 5, "folds": 3, "pilot_trees": 48,
        "candidates": [{"max_features": "sqrt", "features_per_split": 3, "group_MAE": 9 * 7 / 8},
                       {"max_features": 0.5, "features_per_split": 5, "group_MAE": 7},
                       {"max_features": 1.0, "features_per_split": 10, "group_MAE": 12}],
    }
    assert model.max_features == 0.5 and len(model.estimators_) == 55
    pilots, holdout = predictions[:-1], predictions[-1]
    assert holdout == (0.5, train, test) and len(pilots) == 9
    for value in ("sqrt", 0.5, 1.0):
        seen = Counter()
        for choice, fit_rows, valid in pilots:
            if choice == value:
                assert fit_rows | valid == train
                assert {labels[i] for i in fit_rows}.isdisjoint(labels[i] for i in valid)
                seen.update(valid)
        assert seen == Counter(train)  # all training rows held out exactly once per candidate
    for choice, fit_rows, trees in fits:
        if fit_rows == train:
            assert choice == 0.5
        else:
            assert fit_rows < train and trees == 48
    assert [p for _, p in updates] == sorted(p for _, p in updates)
    assert all(5 <= p <= 10 for s, p in updates if "调优" in s)
    tree_progress = [p for s, p in updates if s.startswith("训练决策树")]
    assert tree_progress[0] == 10 and tree_progress[-1] == 85 and updates[-1][1] == 90


@pytest.mark.parametrize(("baseline", "choices"), [(None, [None, 0.5]), (1, [1, 0.5, 1.0])])
def test_tie_preserves_baseline_and_only_distinct_effective_choices(tmp_path, baseline, choices):
    frame = pd.DataFrame({"formula": "Ag Al Au Fe Ga Nb Sn Tc".split(), "Tc": 4.0})
    info, _, _ = fitted(tmp_path, frame, auto_tune=True, max_features=baseline)
    assert info["validation"]["train_groups"] == 6
    counts = [8, 4] if baseline is None else [1, 4, 8]
    assert info["tuning"] == {
        "status": "selected", "selected": baseline, "features_per_split": counts[0], "folds": 3, "pilot_trees": 3,
        "candidates": [{"max_features": value, "features_per_split": n, "group_MAE": 0} for value, n in zip(choices, counts)],
    }
    assert info["hyperparameters"]["max_features"] == baseline
    assert info["metrics"]["R2"] is None  # perfect predictions on a constant target are not a defined R²


@pytest.mark.parametrize(("auto", "status"), [(False, "off"), (True, "insufficient_groups")])
def test_no_pilot_when_off_or_too_few_training_groups(tmp_path, auto, status, monkeypatch):
    monkeypatch.setattr(GroupKFold, "split", lambda *a, **kw: pytest.fail("pilot CV must not run"))
    # The threshold is applied *after* splitting, not to the number of groups in the whole dataset.
    formulas = "Ag Fe Ga Mg Nb Tc".split() if auto else "Ag Al Au Fe Ga Mg Nb Sn Tc Ti".split()
    frame = pd.DataFrame({"formula": formulas, "Tc": np.arange(len(formulas))})
    info, _, _ = fitted(tmp_path, frame, max_features="log2", auto_tune=auto)
    assert info["tuning"] == {"status": status, "selected": None, "candidates": [], "folds": 0, "pilot_trees": 0}
    assert info["hyperparameters"]["max_features"] == "log2"


def test_one_holdout_row_has_no_r2(tmp_path):
    info, _, _ = fitted(tmp_path, pd.DataFrame({"formula": ["Ga", "Nb"], "Tc": [1, 8]}))
    assert info["metrics"] == {"MAE": 7, "RMSE": 7, "R2": None, "group_MAE": 7}


def test_explicit_row_mode_permits_repeated_single_group(tmp_path):
    frame = pd.DataFrame({"formula": ["Ga", "Ga2", "Ga3"], "Tc": [3, 3, 3]})
    info, _, _ = fitted(tmp_path, frame, validation_mode="row", test_size=0.5)
    assert info["validation"]["overlap_groups"] == 1 and info["metrics"]["R2"] is None


@pytest.mark.parametrize(("formulas", "options", "message"), [
    ([], {}, "2 行"), (["Ga"], {}, "2 行"), (["Ga2In", "In2Ga4"], {}, "2 个不同"),
    (["Ga", "Nb"], {"test_size": 0.9}, ""), (["Ga", "Nb"], {"validation_mode": "unknown"}, "validation_mode"),
    (["Ga", "Nb"], {"auto_tune": "false"}, "auto_tune"), (["Ga", "Nb"], {"n_estimators": 0}, "n_estimators"),
    (["Ga", "Nb" + "9" * 310], {}, ""),
])
def test_invalid_or_unsplittable_data_never_falls_back(tmp_path, formulas, options, message):
    frame = pd.DataFrame({"formula": formulas, "Tc": [3] * len(formulas)})
    ok, result = train_frame(tmp_path, frame, **options)
    assert not ok and result["error"] and message in result["error"]
    assert not (tmp_path / "ml").exists() and ModelService.active() is None


@pytest.mark.parametrize("bad", [-1, np.nan, np.inf, -np.inf, "bad"])
@pytest.mark.parametrize("builtin", [False, True])
def test_rejects_nonphysical_or_missing_target(tmp_path, bad, builtin):
    if builtin:
        frame, target, filename = builtin_frame(), "Tc_K", "superconductors.csv"
    else:
        frame = pd.DataFrame({"formula": ["Ga", "NbTc"], "Tc": [1, 2], "Tc_K": 99})
        target, filename = "Tc", "custom.csv"
    frame[target] = frame[target].astype(object)
    frame.loc[0, target] = bad
    ok, result = train_frame(tmp_path, frame, filename)
    assert not ok and target in result["error"] and not (tmp_path / "ml").exists()


@pytest.mark.parametrize(("ga", "tc"), [(np.nan, 1), (np.inf, 0), (-0.1, 1.1), (0.2, 0.2), (0, 0)])
def test_rejects_invalid_builtin_features(tmp_path, ga, tc):
    frame = builtin_frame()
    frame.loc[0, ["Ga", "Tc"]] = [ga, tc]
    ok, result = train_frame(tmp_path, frame, "superconductors.csv")
    assert not ok and "原子分数" in result["error"] and not (tmp_path / "ml").exists()


def test_missing_builtin_target_cannot_be_replaced_by_element_tc(tmp_path):
    ok, result = train_frame(tmp_path, builtin_frame().drop(columns="Tc_K"), "superconductors.csv")
    assert not ok and "Tc_K" in result["error"] and not (tmp_path / "ml").exists()
