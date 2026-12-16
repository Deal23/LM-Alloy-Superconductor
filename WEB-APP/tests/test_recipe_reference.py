"""Exact-element-system references from the versioned built-in CSV, not from a model."""
from pathlib import Path

import pytest
from flask import Flask

from app.api import data_center


URL = "/api/dataset/builtin/composition-reference"
EXPLORER = "/api/dataset/builtin/samples"
EMPTY = {"system_count": 0, "nearest_count": 0, "distance_pp": None,
         "min_tc_k": None, "max_tc_k": None, "samples": []}


def body(*pairs):
    return {"components": [{"element": e, "at_pct": p} for e, p in pairs]}


@pytest.fixture
def client(monkeypatch):
    app = Flask(__name__)
    app.config["TESTING"] = True
    app.register_blueprint(data_center.data_center_bp)

    def forbidden(*args, **kwargs):
        pytest.fail("参照查询不能读取上传索引或重新解析化学式")

    monkeypatch.setattr(data_center, "_load_metadata", forbidden)
    monkeypatch.setattr(data_center, "parse_scoped_formula", forbidden)
    return app.test_client()


@pytest.fixture
def table(tmp_path, monkeypatch):
    monkeypatch.setattr(data_center.config, "PROJECT_ROOT", str(tmp_path))
    path = tmp_path / "data/superconductors.csv"
    path.parent.mkdir()
    path.write_text(
        "formula,Nb,Sn,Ti,Tc,Tc_K\n"
        "Nb13Sn7,.325,.175,0,0,11\n"                # normalize to 65:35
        "Nb3Sn2,.6,.399999,.000001,0,99\n"          # trace Ti excludes this entire row
        "Nb11Sn9,.55,.45,0,0,12\n"
        "Nb13Sn7,.65,.35,0,0,14\n"
        "Nb13Sn7,.65000000005,.34999999995,0,0,0\n"  # near-tie; neither extreme fits in samples[:3]
        "Nb13Sn7,.65,.35,0,0,31\n"
        "Nb13Sn7,.65000000014,.34999999986,0,0,50\n"  # outside tolerance from the true minimum
        "NbSn0,.9,0,0,0,0\n"
        "NbTc,.5,0,0,.5,3\n"
        "Nb2Sn3Ti2Tc3,.2,.3,.2,.3,7\n",
        encoding="utf-8",
    )
    return path


def test_exact_system_normalization_distance_and_all_ties(client, table):
    response = client.post(URL, json=body(("Sn", 40), ("Nb", 60)))
    assert response.status_code == 200
    assert response.json == {
        "system_count": 6, "nearest_count": 5, "distance_pp": pytest.approx(5),
        "min_tc_k": 0, "max_tc_k": 31, "samples": [
            {"row": 2, "formula": "Nb13Sn7", "tc_k": 11},
            {"row": 4, "formula": "Nb11Sn9", "tc_k": 12},
            {"row": 5, "formula": "Nb13Sn7", "tc_k": 14},
        ],
    }


def test_distance_is_half_l1_in_atomic_percentage_points(client, table):
    # Two elements each shift up by 10 pp and two shift down by 10 pp (max shift alone is not the distance).
    payload = body(("Nb", 30), ("Sn", 40), ("Ti", 10), ("Tc", 20), ("O", 0), ("H", 0))
    result = client.post(URL, json=payload).json
    assert result["system_count"] == result["nearest_count"] == 1
    assert result["distance_pp"] == pytest.approx(20)


def test_zero_endpoints_and_zero_kelvin(client, table):
    expected = {"system_count": 1, "nearest_count": 1, "distance_pp": 0,
                "min_tc_k": 0, "max_tc_k": 0, "samples": [{"row": 9, "formula": "NbSn0", "tc_k": 0}]}
    for payload in (body(("Nb", 100)), body(("Sn", 0), ("Nb", 100), ("O", 0))):
        assert client.post(URL, json=payload).json == expected
    assert client.post(URL, json=body(("Nb", 50), ("Tc", 50))).json["min_tc_k"] == 3  # Tc is an element
    assert client.post(URL, json=body(("Nb", 100 - 1e-10), ("H", 1e-10))).json == EMPTY


def test_only_builtin_post_and_valid_absent_system(client, table):
    response = client.post(URL, json=body(("Og", 100)))
    assert response.status_code == 200 and response.json == EMPTY
    assert client.get(URL).status_code == 405
    assert client.post(URL.replace("builtin", "custom"), json=body(("Nb", 100))).status_code == 404


@pytest.mark.parametrize("payload", [
    [], {}, {"components": {}}, body(), {"components": [None]}, {"components": [{}]},
    body(*[(e, 100 if e == "Nb" else 0) for e in ("Nb", "O", "H", "Sn", "Ti", "Fe", "Tc")]),
    body(("Nb", 0), ("Nb", 100)), body(("Xx", 0), ("Nb", 100)), body(("nb", 100)), body(([], 100)),
    body(("Nb", True), ("Sn", 99)), body(("Nb", 100), ("Sn", False)), body(("Nb", "100")), body(("Nb", None)),
    body(("Nb", float("nan"))), body(("Nb", float("inf"))), body(("Nb", 10**400)),
    body(("Nb", -0.0000001), ("Sn", 100)), body(("Nb", 0)), body(("Nb", 99.999998)), body(("Nb", 100.000002)),
])
def test_bad_input_is_400_before_reading_file(client, tmp_path, monkeypatch, payload):
    monkeypatch.setattr(data_center.config, "PROJECT_ROOT", str(tmp_path))
    response = client.post(URL, json=payload)
    assert response.status_code == 400 and response.json["error"]


def test_malformed_json_and_missing_content_type(client):
    for data, mime in [("{", "application/json"), ("null", "application/json"), ("{}", "text/plain")]:
        response = client.post(URL, data=data, content_type=mime)
        assert response.status_code == 400 and "JSON" in response.json["error"]


@pytest.mark.parametrize("pct", [99.999999, 100.000001])
def test_sum_tolerance_does_not_create_a_false_distance_for_a_pure_element(client, table, pct):
    response = client.post(URL, json=body(("Nb", pct)))
    assert response.status_code == 200
    assert response.json["distance_pp"] == pytest.approx(0.0, abs=1e-12)


def test_shared_cache_and_data_errors_are_not_empty_matches(client, table):
    client.get(EXPLORER)
    before = data_center._read_builtin_samples.cache_info()
    assert client.post(URL, json=body(("Nb", 100))).json["distance_pp"] == 0
    after = data_center._read_builtin_samples.cache_info()
    assert after.hits == before.hits + 1 and after.misses == before.misses

    for content, message in [(b"formula,Nb,Tc_K\nNb,1,oops\n", "第 2 行"),
                             (b"formula,Nb,Tc_K\nNb,1,-1\n", "第 2 行"),
                             (b"formula,Nb,Tc_K\nNb,0,2\n", "第 2 行"),
                             (b"formula,Nb,Sn,Tc_K\nNb,1,-.01,0\n", "第 2 行"),
                             (b"formula,Nb,Sn,Tc_K\nNbSn,1e308,1e308,0\n", "第 2 行"), (b"\xff", "UTF-8")]:
        table.write_bytes(content)
        response = client.post(URL, json=body(("Og", 100)))
        assert response.status_code == 500 and message in response.json["error"]
    table.rename(table.with_suffix(".missing"))
    response = client.post(URL, json=body(("Og", 100)))
    assert response.status_code == 404 and "不存在" in response.json["error"]


def test_frozen_table_has_no_exact_binary_ga_in_system(client, monkeypatch):
    monkeypatch.setattr(data_center.config, "PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
    assert client.get(EXPLORER, query_string={"elements": "Ga,In"}).json["total"] > 0
    response = client.post(URL, json=body(("Ga", 75), ("In", 25)))
    assert response.status_code == 200 and response.json == EMPTY
