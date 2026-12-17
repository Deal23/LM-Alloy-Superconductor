import pandas as pd

from lmsc.discovery import predict


def test_analysis_only_needs_a_prediction_log(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(predict, "ROOT", tmp_path)
    monkeypatch.setattr(predict, "FIG_DIR", tmp_path)
    monkeypatch.setattr(predict, "METRICS_PATH", tmp_path / "missing_metrics.json")
    monkeypatch.setattr(predict, "LOG_PATH", tmp_path / "predict_log.csv")
    pd.DataFrame({"formula": ["Nb3Sn"], "tc_predicted_K": [18.0]}).to_csv(predict.LOG_PATH, index=False)
    predict.run_analysis()
    assert (tmp_path / "predict_top_tc_ranking.png").is_file()
    assert '"tc_max": 18.0' in capsys.readouterr().out
