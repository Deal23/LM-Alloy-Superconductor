import sys
from types import SimpleNamespace

import pytest

from lmsc import train
from lmsc.analysis import plot_training


def test_tuned_holdout_uses_optuna_winner_even_when_it_is_the_default(monkeypatch):
    params = dict(train.DEFAULT_PARAMS["ExtraTrees"], weight_alpha=1.0, weight_power=1.0)
    study = SimpleNamespace(best_params=params)
    monkeypatch.setattr(train, "fit_candidate", lambda *args: args)
    assert train.fit_best_trial(study, "X", "y") == (
        train.WEIGHTED, train.DEFAULT_PARAMS["ExtraTrees"], 1.0, 1.0, "X", "y",
    )
    assert study.best_params["weight_alpha"] == 1.0


def test_replot_refuses_to_reconstruct_holdout_with_different_data(tmp_path, monkeypatch):
    (tmp_path / "metrics.json").write_text('{"data_sha256": "a different dataset"}')
    monkeypatch.setattr(train, "TABLE_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["plot-training"])
    with pytest.raises(SystemExit, match="dataset SHA256"):
        plot_training.main()
