import sys

import numpy as np
import pandas as pd
import pytest

from lmsc.composition import ELEMENTS
from lmsc.discovery import scan


class DummyModel:
    def predict(self, X):
        return np.asarray(X)[:, ELEMENTS.index("Nb")] * 10


def test_one_result_per_base_includes_overview_and_current_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "load_artifacts", lambda: (DummyModel(), ELEMENTS))
    monkeypatch.setattr(scan, "ROOT", tmp_path)
    for key in ("FIG_DIR", "TAB_DIR"):
        monkeypatch.setattr(scan, key, tmp_path / "scan")
    monkeypatch.setattr(sys, "argv", ["scan", "--bases", "Ga", "Sn", "--top", "1",
                                      "--min-support", "1400", "--screen-grid", "3", "--final-grid", "3"])
    scan.main()
    top = pd.read_csv(scan.TAB_DIR / "base_scan_top_systems.csv")
    assert top["base"].tolist() == ["Ga", "Sn"]
    assert (top["n_observed_rows"] > 0).all()
    assert (scan.FIG_DIR / "base_scan_overview.png").is_file()
    calibration = pd.read_csv(scan.TAB_DIR / "base_scan_calibration.csv").set_index("formula")
    assert calibration.loc["FeSe", "error_K"] == -8.0
    assert "verdict" not in calibration


def test_infeasible_final_grid_is_reported_before_scanning(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["scan", "--min-fraction", "0.33", "--screen-grid", "51",
                                      "--final-grid", "50"])
    monkeypatch.setattr(scan, "load_artifacts", lambda: pytest.fail("should validate before loading the model"))
    with pytest.raises(SystemExit) as exc:
        scan.main()
    assert exc.value.code == 2
    assert "16/50 for --final-grid=50" in capsys.readouterr().err
