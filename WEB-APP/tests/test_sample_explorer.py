"""Read-only queries against the frozen sample table (independent of models/uploads)."""

import os
from pathlib import Path

import pytest
from flask import Flask

from app.api import data_center


URL = "/api/dataset/builtin/samples"


@pytest.fixture
def client():
    app = Flask(__name__)
    app.config["TESTING"] = True
    app.register_blueprint(data_center.data_center_bp)
    return app.test_client()


@pytest.fixture
def table(tmp_path, monkeypatch):
    monkeypatch.setattr(data_center.config, "PROJECT_ROOT", str(tmp_path))
    path = tmp_path / "data/superconductors.csv"
    path.parent.mkdir()
    path.write_text(
        "formula,Nb,Sn,Ti,Tc,Tc_K\n"
        "Nb3Sn,.75,.25,0,0,12\n"       # row 2; repeated verbatim in row 4
        "NbSnTi,.5,.3,.2,0,18\n"        # stored fractions, not parsed stoichiometry
        "Nb3Sn,.75,.25,0,0,12\n"
        "NbSn0,1,0,0,0,42\n"            # Sn in formula, zero in the feature column
        "NbTc,.5,0,0,.5,0\n"
        "Sn,0,1,0,0,5\n"
        "NbSn,.5,.5,0,0,12\n"
        "NbSn,.5,.5,0,0,12\n"
        "NbSn,.5,.5,0,0,12\n"
        "NbSn,.5,.5,0,0,12\n"          # equal-temperature tie across pages
        "NbSn,.5,.5,0,0,0\n"
        "Tc,0,0,0,1,3\n",
        encoding="utf-8",
    )
    return path


def test_dataset_menu_counts_only_reread_after_snapshot_changes(client, table, monkeypatch):
    monkeypatch.setattr(data_center, '_load_metadata', lambda: {})
    calls = []
    read_csv = data_center.pd.read_csv

    def counted(*args, **kwargs):
        calls.append(args[0])
        return read_csv(*args, **kwargs)

    monkeypatch.setattr(data_center.pd, 'read_csv', counted)

    def menu():
        return client.get('/api/dataset/list').json['datasets'][0]

    assert menu()['rows'] == menu()['valid_rows'] == 12
    assert calls == [str(table)]
    replacement = table.with_name('replacement.csv')
    replacement.write_text('formula,Tc_K\nNb,9\nSn,\n', encoding='utf-8')
    replacement.replace(table)
    assert menu()['rows'] == 2 and menu()['valid_rows'] == 1
    assert calls == [str(table), str(table)]
    table.rename(replacement)
    assert menu()['available'] is False and menu()['rows'] is None


def test_element_intersection_preserves_measurements_and_pages(client, table):
    query = {"elements": "Nb, Sn"}
    response = client.get(URL, query_string=query)
    assert response.status_code == 200
    first = response.json
    assert set(first) == {"total", "page", "page_size", "samples"}
    assert (first["total"], first["page"], first["page_size"]) == (8, 1, 6)
    assert [s["row"] for s in first["samples"]] == [3, 2, 4, 8, 9, 10]
    assert first["samples"][0] == {
        "row": 3, "formula": "NbSnTi", "tc_k": 18,
        "composition": [{"element": "Nb", "fraction": .5}, {"element": "Sn", "fraction": .3},
                        {"element": "Ti", "fraction": .2}],
    }
    second = client.get(URL, query_string={**query, "page": 2}).json
    assert (second["total"], second["page"], second["page_size"]) == (8, 2, 6)
    assert [(s["row"], s["tc_k"]) for s in second["samples"]] == [(11, 12), (12, 0)]
    assert client.get(URL, query_string={**query, "page": 3}).json == {
        "total": 8, "page": 3, "page_size": 6, "samples": [],
    }
    assert client.get(URL, query_string={**query, "min_tc": "1.2e1"}).json["total"] == 7


def test_tc_feature_is_not_temperature_and_zero_is_included(client, table):
    samples = client.get(URL, query_string={"elements": "Tc"}).json["samples"]
    assert [(s["formula"], s["tc_k"]) for s in samples] == [("Tc", 3), ("NbTc", 0)]
    assert samples[1]["composition"] == [{"element": "Nb", "fraction": .5}, {"element": "Tc", "fraction": .5}]
    assert client.get(URL, query_string={"elements": "Tc", "min_tc": 3}).json["total"] == 1
    assert client.get(URL, query_string={"elements": "Tc", "min_tc": 4}).json["total"] == 0


def test_empty_filters_absent_symbols_and_builtin_only(client, table, monkeypatch):
    monkeypatch.setattr(data_center, "_load_metadata", lambda: pytest.fail("query must not read upload metadata"))
    default = client.get(URL).json
    assert default == client.get(URL, query_string={"elements": "", "min_tc": 0, "page": 1}).json
    assert default["total"] == 12
    for elements in ("O", "Nb,Sn,O", "Nb,Sn,Ti,Tc,H,Og"):
        result = client.get(URL, query_string={"elements": elements})
        assert result.status_code == 200
        assert result.json == {"total": 0, "page": 1, "page_size": 6, "samples": []}
    assert client.get("/api/dataset/custom/samples").status_code == 404
    assert client.post(URL).status_code == 405


@pytest.mark.parametrize(("query", "message"), [
    ({"elements": "Nb,Xx"}, "元素"), ({"elements": "nb"}, "元素"), ({"elements": "Tc_K"}, "元素"),
    ({"elements": "Nb,,Sn"}, "元素"), ({"elements": "Nb,Nb"}, "重复"),
    ({"elements": "Nb,Sn,Ti,Tc,H,O,Ag"}, "6"), ([("elements", "Nb"), ("elements", "Xx")], "参数"),
    ({"element": "Nb"}, "参数"), ({"min_tc": "-1"}, "非负"), ({"min_tc": ""}, "非负"),
    ({"min_tc": "abc"}, "非负"), ({"min_tc": "NaN"}, "非负"), ({"min_tc": "inf"}, "非负"),
    ({"min_tc": "1e400"}, "非负"), ({"page": "0"}, "正整数"), ({"page": "-2"}, "正整数"),
    ({"page": "1.5"}, "正整数"), ({"page": ""}, "正整数"), ({"page": "abc"}, "正整数"),
])
def test_invalid_parameters_are_not_silently_ignored(client, query, message):
    response = client.get(URL, query_string=query)
    assert response.status_code == 400
    assert message in response.json["error"]


def test_file_replacement_and_removal(client, table):
    assert client.get(URL).json["samples"][0]["tc_k"] == 42
    replacement = table.with_suffix(".new")
    replacement.write_text(table.read_text(encoding="utf-8").replace(",42\n", ",52\n"), encoding="utf-8")
    stat = table.stat()
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))  # same path, size and mtime after replace
    replacement.replace(table)
    assert client.get(URL).json["samples"][0]["tc_k"] == 52
    table.rename(replacement)
    response = client.get(URL)
    assert response.status_code == 404
    assert "不存在" in response.json["error"]


@pytest.mark.parametrize(("csv_text", "message"), [
    ("formula,Nb,Tc\nNb,1,9\n", "Tc_K"), ("formula,Nb,Tc_K\nNb,1\n", "第 2 行"),
    ("formula,Nb,Tc_K\nNb,not-numeric,9\n", "第 2 行"), ("formula,Nb,Tc_K\nNb,1,inf\n", "第 2 行"),
])
def test_malformed_builtin_is_reported(client, table, csv_text, message):
    table.write_text(csv_text, encoding="utf-8")
    response = client.get(URL)
    assert response.status_code == 500
    assert message in response.json["error"]


def test_query_frozen_table(client, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(data_center.config, "PROJECT_ROOT", str(root))
    assert client.get(URL).json["total"] == 12290
    response = client.get(URL, query_string={"elements": "Nb,Sn", "min_tc": 15})
    assert response.status_code == 200
    assert response.json["total"] >= len(response.json["samples"]) == 6
    for sample in response.json["samples"]:
        assert sample["tc_k"] >= 15
        assert {"Nb", "Sn"} <= {entry["element"] for entry in sample["composition"]}
        assert all(entry["fraction"] > 0 for entry in sample["composition"])
