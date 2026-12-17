"""Known stock is used whole per specimen; the target is not a list of feeds."""
from copy import deepcopy
from math import fsum, isfinite

import pytest
from flask import Flask

from app.api import recipes as api
from app.services.recipes import build_plan
from utils.recipe_masses import MOLAR_MASS

PLAN = "/api/recipes/plan"


def components(**percent):
    return [{"element": e, "percent": p} for e, p in percent.items()]


def ratios(**relative):
    return [{"element": e, "ratio": r} for e, r in relative.items()]


def alloy(**overrides):
    return {"basis": "wt", "components": components(Ga=75, In=25), "mass_g": 8, **overrides}


def ratio_stock(**overrides):
    return {"basis": "mass_ratio", "components": ratios(Ga=3, In=1), "mass_g": 8, **overrides}


def recipe(stock, *, basis="wt", sweep=None, **target):
    return {"basis": basis, "components": components(**(target or {"Ga": 60, "In": 20, "Sn": 20})),
            "fixed_stock": stock, "sweep": sweep}


def formula_recipe(target="Nb3Sn", feed="Nb3Sn", mass_g=1, **fields):
    stock = {"basis": "formula", "formula": feed, "mass_g": mass_g, "policy": "minimum"}
    return {"target_formula": target, "fixed_stock": stock, "sweep": None, **fields}


def check_balances(plan):
    stock = plan["fixed_stock"]
    q = stock["wt_fractions"]
    assert fsum(q.values()) == pytest.approx(1, rel=1e-15)
    assert all(0 < f <= 1 for f in q.values())
    for row in plan["rows"]:
        parts, total = row["components"], row["sample_mass_g"]
        assert [p["element"] for p in parts] == plan["elements"]
        assert stock["mass_g"] <= total <= 1e6
        for key, expected in (("wt_pct", 100), ("at_pct", 100), ("mass_g", total), ("stock_g", stock["mass_g"])):
            assert fsum(p[key] for p in parts) == pytest.approx(expected, rel=1e-14, abs=0)
        assert stock["mass_g"] + fsum(p["add_g"] for p in parts) == pytest.approx(total, rel=1e-14, abs=0)
        for p in parts:
            assert all(isfinite(p[k]) and p[k] >= 0 for k in ("stock_g", "add_g", "mass_g"))
            assert p["stock_g"] == pytest.approx(q.get(p["element"], 0) * stock["mass_g"], rel=1e-14, abs=0)
            assert p["stock_g"] + p["add_g"] == pytest.approx(p["mass_g"], rel=1e-14, abs=0)
            assert p["mass_g"] == pytest.approx(total * p["wt_pct"] / 100, rel=1e-14, abs=0)


@pytest.mark.parametrize("options", [{}, {"policy": "outside"}])
def test_exact_internal_ratio_and_only_outside_addition(options):
    payload = recipe(alloy(**options))
    original = deepcopy(payload)
    plan = build_plan(payload)
    assert payload == original
    assert plan["sample_mass_g"] is plan["fixed_component"] is plan["model"] is None
    assert plan["fixed_stock"] == {**alloy(), "policy": options.get("policy", "minimum"),
                                  "wt_fractions": {"Ga": .75, "In": .25}}
    row, = plan["rows"]
    assert row["sample_mass_g"] == 10
    assert [(p["stock_g"], p["add_g"], p["mass_g"]) for p in row["components"]] == [(6, 0, 6), (2, 0, 2), (0, 2, 2)]
    check_balances(plan)


@pytest.mark.parametrize("ga, indium", [(3, 1), (75, 25), (300, 100), (.3, .1)])
@pytest.mark.parametrize("policy", ["minimum", "outside"])
def test_mass_ratio_stock_keeps_declared_ratios_and_adds_only_tin(client, ga, indium, policy):
    raw = ratios(In=indium, Ga=ga)
    stock = ratio_stock(components=raw, policy=policy)
    response = client.post(PLAN, json=recipe(stock))
    assert response.status_code == 200, response.json
    plan = response.json
    assert plan["fixed_stock"] == {**stock, "wt_fractions": {"In": .25, "Ga": .75}}
    assert "target_mass_ratio" not in plan and "target_formula" not in plan
    row, = plan["rows"]
    assert row["sample_mass_g"] == 10
    assert [(c["stock_g"], c["add_g"]) for c in row["components"]] == [(6, 0), (2, 0), (0, 2)]
    check_balances(plan)


@pytest.mark.parametrize("mass", [.119, 1e6])
@pytest.mark.parametrize("policy", ["minimum", "outside"])
def test_matching_and_scaled_ratio_shortcuts_need_no_headroom(client, mass, policy):
    # 1:6 has repeating percentages; never reconstruct the baseline from their float display values.
    stock = ratio_stock(components=ratios(In=.6, Ga=.1), mass_g=mass, policy=policy)
    for target in (stock["components"], ratios(Ga=100, In=600)):
        response = client.post(PLAN, json={"target_mass_ratio": target, "fixed_stock": stock, "sweep": None})
        assert response.status_code == 200, response.json
        plan = response.json
        assert plan["basis"] == "wt" and plan["target_mass_ratio"] == target and "target_formula" not in plan
        assert plan["elements"] == [p["element"] for p in target]
        row, = plan["rows"]
        assert row["sample_mass_g"] == mass and all(c["add_g"] == 0 for c in row["components"])
        check_balances(plan)
    if mass == 1e6:
        with pytest.raises(ValueError, match="总质量"):
            build_plan({"target_mass_ratio": ratios(Ga=100, In=600, Sn=1e-100), "fixed_stock": stock})


def test_atomic_counts_and_mass_ratios_are_not_interchangeable():
    # Ga3In supplies less than 75 wt.% Ga; the two directions require different additions.
    stock = ratio_stock()
    by_formula = {"target_formula": "Ga3In", "fixed_stock": stock}
    by_ratio = {"target_mass_ratio": ratios(Ga=3, In=1),
                "fixed_stock": {"basis": "formula", "formula": "Ga3In", "mass_g": 8}}
    for payload, limiting, other in ((by_formula, "Ga", "In"), (by_ratio, "In", "Ga")):
        plan = build_plan(payload)
        row, = plan["rows"]
        feeds = {c["element"]: c["add_g"] for c in row["components"]}
        assert feeds[limiting] == 0 and feeds[other] > 0 and row["sample_mass_g"] > 8
        assert ("target_mass_ratio" in plan) == (payload is by_ratio)
        check_balances(plan)
        payload["fixed_stock"]["policy"] = "outside"
        with pytest.raises(ValueError, match="比例不匹配"):
            build_plan(payload)


@pytest.mark.parametrize("stock_basis,target_basis", [
    ("formula", "mass_ratio"), ("at", "mass_ratio"), ("mass_ratio", "formula"), ("mass_ratio", "at"),
])
def test_compatible_atomic_and_mass_ratio_inputs_only_add_the_outside_element(stock_basis, target_basis):
    # The frozen molar masses give 3 Ga : 1 In atomic counts a 209169 : 114818 MASS ratio.
    stock = {
        "at": {"basis": "at", "components": components(Ga=75, In=25)},
        "formula": {"basis": "formula", "formula": "Ga3In"},
        "mass_ratio": {"basis": "mass_ratio", "components": ratios(Ga=209169, In=114818)},
    }[stock_basis]
    target = {
        "at": {"basis": "at", "components": components(Ga=60, In=20, Sn=20)},
        "formula": {"target_formula": "Ga3InSn"},
        "mass_ratio": {"target_mass_ratio": ratios(Ga=209169, In=114818, Sn=118710)},
    }[target_basis]
    plan = build_plan({**target, "fixed_stock": {**stock, "mass_g": 3.23987, "policy": "outside"}})
    row, = plan["rows"]
    assert [c["at_pct"] for c in row["components"]] == pytest.approx([60, 20, 20], rel=1e-15)
    assert [c["add_g"] for c in row["components"]] == [0, 0, 1.1871]
    assert row["sample_mass_g"] == 4.42697
    check_balances(plan)


def test_mixed_additions_under_minimum():
    plan = build_plan(recipe(alloy(), Ga=60, In=25, Sn=15))
    row, = plan["rows"]
    assert row["sample_mass_g"] == 10 and [p["add_g"] for p in row["components"]] == [0, .5, 1.5]
    check_balances(plan)


@pytest.mark.parametrize(("formula", "canonical"), [("Nb3Sn", "Nb3Sn"), (" Nb₃Sn ", "Nb3Sn"), ("Nb1.5Sn0.5", "Nb1.5Sn0.5")])
def test_compound_uses_atomic_counts_and_frozen_masses(formula, canonical):
    stock = {"basis": "formula", "formula": formula, "mass_g": 3.9742911}
    plan = build_plan(recipe(stock, basis="at", Nb=60, Sn=20, Ga=20))
    assert plan["fixed_stock"]["formula"] == canonical and "components" not in plan["fixed_stock"]
    row, = plan["rows"]
    assert [p["at_pct"] for p in row["components"]] == [60, 20, 20]
    assert [p["add_g"] for p in row["components"]] == [0, 0, .69723]
    assert [p["stock_g"] for p in row["components"]] == pytest.approx([.03 * MOLAR_MASS["Nb"], .01 * MOLAR_MASS["Sn"], 0])
    check_balances(plan)


def percents(wt, basis):
    if basis == "wt":
        return wt
    atoms = {e: p / MOLAR_MASS[e] for e, p in wt.items()}
    return {e: 100 * n / fsum(atoms.values()) for e, n in atoms.items()}


@pytest.mark.parametrize("policy", ["minimum", "outside"])
@pytest.mark.parametrize("stock_basis", ["wt", "at"])
@pytest.mark.parametrize("target_basis", ["wt", "at"])
def test_independent_stock_and_target_bases(stock_basis, target_basis, policy):
    stock = alloy(basis=stock_basis, components=components(**percents({"In": 25, "Ga": 75}, stock_basis)), policy=policy)
    target = percents({"Ga": 60, "In": 20, "Sn": 20}, target_basis)
    plan = build_plan(recipe(stock, basis=target_basis, **target))
    assert [p["element"] for p in plan["fixed_stock"]["components"]] == ["In", "Ga"]
    assert plan["fixed_stock"]["wt_fractions"] == pytest.approx({"Ga": .75, "In": .25}, rel=1e-15)
    row, = plan["rows"]
    assert row["sample_mass_g"] == pytest.approx(10, rel=1e-15)
    ga, indium, sn = row["components"]
    assert ga["add_g"] == indium["add_g"] == 0 and sn["add_g"] == pytest.approx(2, rel=1e-15)
    check_balances(plan)


def test_six_constituents_with_two_limiting_elements():
    stock = alloy(components=components(Ga=30, In=20, Sn=10, Nb=15, Ti=15, Al=10))
    plan = build_plan(recipe(stock, Ga=24, In=16, Sn=10, Nb=20, Ti=20, Al=10))
    row, = plan["rows"]
    assert row["sample_mass_g"] == 10
    assert [p["add_g"] for p in row["components"]] == [0, 0, .2, .8, .8, .2]
    check_balances(plan)


def test_small_stock_sum_residual_is_corrected_without_mutating_request():
    stock = alloy(components=components(Ga=74.9999995, In=25))
    plan = build_plan(recipe(stock))
    assert stock["components"][0]["percent"] == 74.9999995
    assert plan["fixed_stock"]["components"] == components(Ga=75, In=25)
    assert plan["fixed_stock"]["wt_fractions"] == {"Ga": .75, "In": .25}


@pytest.mark.parametrize("policy", ["outside", "minimum"])
def test_converted_stock_target_stays_compatible_when_a_gradient_is_enabled(client, policy):
    # Dilute a 1:1 Ga/In master alloy to 1/1/98 wt.%, then use the UI's wt.% -> at.% conversion.
    target = components(Ga=1, In=1, Sn=98)
    converted = client.post(PLAN, json={"basis": "wt", "components": target, "sample_mass_g": 1}).json
    atoms = {c["element"]: c["at_pct"] for c in converted["rows"][0]["components"]}
    stock = ratio_stock(components=ratios(Ga=1, In=1), mass_g=.1, policy=policy)
    baseline = recipe(stock, basis="at", **atoms)
    plain = client.post(PLAN, json=baseline)
    sweep = {"vary": "Ga", "balance": "In", "step": .2, "each_side": 1}
    swept = client.post(PLAN, json={**baseline, "sweep": sweep})
    assert plain.status_code == swept.status_code == 200, swept.json
    row = next(r for r in swept.json["rows"] if r["offset"] == 0)
    assert plain.json["rows"] == [row]
    assert [p["add_g"] for p in row["components"]] == pytest.approx([0, 0, 4.9], rel=1e-14, abs=0)
    assert swept.json["skipped_mass"] == (2 if policy == "outside" else 0)


@pytest.mark.parametrize("policy", ["outside", "minimum"])
def test_copying_rounded_percentages_does_not_change_an_exact_stock_ratio(client, policy):
    # A rounded six-decimal target sums to 99.999999, but Ga:In is still exactly 2:1.
    stock = ratio_stock(components=ratios(Ga=2, In=1), mass_g=3, policy=policy)
    response = client.post(PLAN, json=recipe(stock, Ga=44.444444, In=22.222222, Sn=33.333333))
    assert response.status_code == 200, response.json
    row, = response.json["rows"]
    assert [p["add_g"] for p in row["components"]] == pytest.approx([0, 0, 1.5], rel=1e-14, abs=0)
    check_balances(response.json)


def test_tiny_in_stock_addition_is_real_relative_to_its_constituent():
    stock = alloy(components=components(Ga=100, In=1e-20), mass_g=1e-6)
    payload = recipe(stock, Ga=100, In=2e-20)
    plan = build_plan(payload)
    ga, indium = plan["rows"][0]["components"]
    assert ga["add_g"] == 0
    assert indium["add_g"] == pytest.approx(1e-28, abs=0, rel=1e-14)
    check_balances(plan)
    stock["policy"] = "outside"
    with pytest.raises(ValueError, match="比例不匹配"):
        build_plan(payload)


@pytest.mark.parametrize("basis", ["wt", "at"])
@pytest.mark.parametrize("policy", ["minimum", "outside"])
def test_stock_at_cap_has_no_headroom_even_for_subnormal_outside_trace(basis, policy):
    stock = alloy(basis=basis, mass_g=1e6, policy=policy)
    payload = recipe(stock, basis=basis, Ga=75, In=25, Sn=0)
    assert build_plan(payload)["rows"][0]["sample_mass_g"] == 1e6
    payload["components"][2]["percent"] = 5e-324
    with pytest.raises(ValueError, match="总质量"):
        build_plan(payload)


@pytest.mark.parametrize("value", [1e308, 5e-324])
def test_normalization_uses_relative_values_not_their_float_sum_or_magnitude(value):
    raw = ratios(Ga=value, In=value, Sn=value, Nb=value, Ti=value, Al=value)
    plan = build_plan({"fixed_stock": ratio_stock(components=raw, mass_g=1e6), "target_mass_ratio": raw})
    assert plan["target_mass_ratio"] == plan["fixed_stock"]["components"] == raw
    assert plan["rows"][0]["sample_mass_g"] == 1e6
    assert all(c["add_g"] == 0 for c in plan["rows"][0]["components"])
    check_balances(plan)


def test_fixed_component_uses_exact_baseline_ratio_at_the_total_cap():
    anchor = {"element": "Ga", "mass_g": 500000}
    row, = build_plan({"target_mass_ratio": ratios(Ga=1, In=1), "fixed_component": anchor})["rows"]
    assert row["sample_mass_g"] == 1e6
    with pytest.raises(ValueError, match="总质量"):
        build_plan({"target_mass_ratio": ratios(Ga=1, In=1, Sn=1e-30), "fixed_component": anchor})


def test_representable_trace_survives_mass_ratio_normalization():
    plan = build_plan({"target_mass_ratio": ratios(Ga=1e308, In=.01), "sample_mass_g": 1000})
    trace = plan["rows"][0]["components"][1]
    assert trace["wt_pct"] == 1e-308 and trace["mass_g"] == 1e-307 and trace["at_pct"] > 0


def test_integer_ratios_are_not_rounded_to_binary64_before_balancing():
    # These integers would collapse to one float, hiding a real addition.
    n = 2**53
    target = ratios(Ga=n + 1, In=n)
    payload = {"fixed_stock": ratio_stock(components=ratios(Ga=1, In=1)), "target_mass_ratio": target}
    plan = build_plan(payload)
    assert plan["target_mass_ratio"] == target
    ga, indium = plan["rows"][0]["components"]
    assert ga["add_g"] == 4 / n and indium["add_g"] == 0
    payload["fixed_stock"]["policy"] = "outside"
    with pytest.raises(ValueError, match="比例不匹配"):
        build_plan(payload)


@pytest.mark.parametrize("payload", [
    recipe(ratio_stock(components=ratios(Ga=1e308, In=5e-324))),  # positive stock fraction would disappear
    {"target_mass_ratio": ratios(Ga=1e308, In=5e-324), "sample_mass_g": 8},  # zero displayed wt.%
    {"target_mass_ratio": ratios(H=1e308, Og=.01), "sample_mass_g": 1e6},  # wt.% is reportable, at.% is not
    {"target_mass_ratio": ratios(Ga=1e308, In=1e-2), "sample_mass_g": 1e-6},  # badly rounded trace grams
    {"target_mass_ratio": ratios(Ga=1e308, In=1e-2), "fixed_component": {"element": "Ga", "mass_g": 1e-6}},
    {"target_mass_ratio": ratios(Ga=1e308, In=1e308, Sn=1e-2),
     "fixed_stock": ratio_stock(components=ratios(Ga=1, In=1), mass_g=1e-6)},
])
def test_unreportable_ratios_are_precision_errors_not_silent_trace_loss(client, payload):
    response = client.post(PLAN, json=payload)
    assert response.status_code == 400, response.json
    assert "精度" in response.json["error"] and "请" in response.json["error"]


@pytest.mark.parametrize("policy", ["minimum", "outside"])
def test_required_total_at_cap_plus_unrounded_trace(policy):
    stock = alloy(components=components(Ga=50, In=50), mass_g=500000, policy=policy)
    assert build_plan(recipe(stock, Ga=25, In=25, Sn=50))["rows"][0]["sample_mass_g"] == 1e6
    with pytest.raises(ValueError, match="总质量"):
        build_plan(recipe(stock, Ga=25, In=25, Sn=50, Nb=1e-30))


@pytest.mark.parametrize("policy", ["minimum", "outside"])
def test_subnormal_target_is_not_lost_when_feasible(policy):
    plan = build_plan(recipe(alloy(mass_g=1000, policy=policy), Ga=75, In=25, Sn=5e-324))
    tin = plan["rows"][0]["components"][-1]
    assert tin["stock_g"] == 0 and tin["mass_g"] == tin["add_g"] == 5e-323
    assert tin["wt_pct"] == tin["at_pct"] == 5e-324  # both are positive, even though the intermediate molar amount underflows
    with pytest.raises(ValueError, match="Sn.*精度"):
        build_plan(recipe(alloy(mass_g=1e-6, policy=policy), Ga=75, In=25, Sn=5e-324))


@pytest.fixture
def client(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("仅称量及验证失败的请求不应访问模型")
    app = Flask(__name__)
    app.config.update(TESTING=True, PROJECT_ROOT=str(tmp_path))
    app.register_blueprint(api.recipes_bp)
    monkeypatch.setattr(api, "_predict", forbidden)
    monkeypatch.setattr(api.ModelService, "list_available", forbidden)
    monkeypatch.setattr(api, "load", forbidden)
    return app.test_client()


@pytest.mark.parametrize(("basis", "trace"), [("at", 5e-324), ("at", 5e-322), ("wt", 5e-324)])
def test_unreportable_percentage_is_a_precision_400(client, basis, trace):
    pair = {"Ga": 75, "In": 25} if basis == "at" else {"H": 75, "He": 25}
    stock = alloy(basis=basis, components=components(**pair), mass_g=1000)
    response = client.post(PLAN, json=recipe(stock, basis=basis, **pair, Sn=trace))
    assert response.status_code == 400 and set(response.json) == {"error"}
    assert all(word in response.json["error"] for word in ("Sn", "百分比", "精度", "请"))


def test_subnormal_weight_percentage_is_recovered_or_skipped_per_row(client):
    stock = alloy(basis="at", components=components(H=75, He=25), mass_g=1000)
    sweep = {"vary": "Ga", "balance": "H", "step": 40, "each_side": 1}
    response = client.post(PLAN, json=recipe(stock, basis="at", sweep=sweep, H=75, He=25, Ga=0, Sn=1e-311))
    assert response.status_code == 200, response.json
    plan = response.json
    assert (plan["skipped"], plan["skipped_mass"]) == (2, 1)  # negative Ga, then too coarse a wt% in the heavier mix
    row, = plan["rows"]
    tin = row["components"][-1]
    assert row["offset"] == 0 and tin["at_pct"] == 1e-311 and tin["wt_pct"] > 0
    check_balances(plan)  # published wt% must reproduce the tin grams, with no absolute tolerance floor


def test_formula_weighing_is_unrestricted_and_stateless(client, tmp_path):
    payload = recipe({"basis": "formula", "formula": "H₂O", "mass_g": 18.015, "policy": "outside"},
                     basis="at", H=50, O=25, He=25)
    response = client.post(PLAN, json=payload)
    assert response.status_code == 200, response.json
    plan = response.json
    assert plan["molar_masses_g_mol"] == {e: MOLAR_MASS[e] for e in ("H", "O", "He")}
    assert plan["model"] is plan["rows"][0]["predicted_tc_k"] is None
    assert [p["add_g"] for p in plan["rows"][0]["components"]] == [0, 0, MOLAR_MASS["He"]]
    check_balances(plan)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("raw, canonical, atoms", [
    (" Nb₃Sn ", "Nb3Sn", {"Nb": 3, "Sn": 1}),
    ("Ga(In)₂", "Ga(In)2", {"Ga": 1, "In": 2}),
    ("Ca(OH)₂", "Ca(OH)2", {"Ca": 1, "O": 2, "H": 2}),
    ("Ca（OH）₂", "Ca(OH)2", {"Ca": 1, "O": 2, "H": 2}),
    ("(Nb0.9Ti0.1)₃Sn", "(Nb0.9Ti0.1)3Sn", {"Nb": 2.7, "Ti": .3, "Sn": 1}),
    ("Ba(Fe₀.₉Co₀.₁)₂As₂", "Ba(Fe0.9Co0.1)2As2", {"Ba": 1, "Fe": 1.8, "Co": .2, "As": 2}),
    ("((Fe₂Co)₂Fe)₀.₅B", "((Fe2Co)2Fe)0.5B", {"Fe": 2.5, "Co": 1, "B": 1}),
    ("FeCoNiCuAl(MnFe)2", "FeCoNiCuAl(MnFe)2", {"Fe": 3, "Co": 1, "Ni": 1, "Cu": 1, "Al": 1, "Mn": 2}),
])
def test_matching_formulas_need_only_the_whole_stock(client, raw, canonical, atoms):
    response = client.post(PLAN, json=formula_recipe(raw, raw))  # shorthand defaults to at
    assert response.status_code == 200, response.json
    plan = response.json
    assert plan["target_formula"] == plan["fixed_stock"]["formula"] == canonical
    assert plan["basis"] == "at" and plan["elements"] == list(atoms)
    assert plan["molar_masses_g_mol"] == {e: MOLAR_MASS[e] for e in atoms}
    row, = plan["rows"]
    assert row["sample_mass_g"] == 1 and plan["model"] is row["predicted_tc_k"] is None
    assert [c["at_pct"] for c in row["components"]] == pytest.approx([100 * n / sum(atoms.values()) for n in atoms.values()])
    assert all(c["add_g"] == 0 for c in row["components"])
    check_balances(plan)


def test_target_nb3snga_adds_only_gallium(client):
    response = client.post(PLAN, json=formula_recipe("Nb3SnGa", basis="at"))
    assert response.status_code == 200, response.json
    plan = response.json
    row, = plan["rows"]
    nb, sn, ga = row["components"]
    assert plan["target_formula"] == "Nb3SnGa" and plan["elements"] == ["Nb", "Sn", "Ga"]
    assert [c["at_pct"] for c in (nb, sn, ga)] == [60, 20, 20]
    assert nb["add_g"] == sn["add_g"] == ga["stock_g"] == 0
    expected = MOLAR_MASS["Ga"] / (3 * MOLAR_MASS["Nb"] + MOLAR_MASS["Sn"])
    assert ga["add_g"] == ga["mass_g"] == pytest.approx(expected, rel=1e-15)
    assert row["sample_mass_g"] == pytest.approx(1 + expected, rel=1e-15)
    check_balances(plan)


@pytest.mark.parametrize("mass", [.119, 1e6])
def test_equivalent_formulas_with_repeating_percentages_do_not_need_headroom(mass):
    payload = formula_recipe("Sn₂Nb", "(NbSnSn)3", mass)
    plan = build_plan(payload)
    assert plan["elements"] == ["Sn", "Nb"]
    row, = plan["rows"]
    assert row["sample_mass_g"] == mass
    assert all(c["add_g"] == 0 for c in row["components"])
    check_balances(plan)
    if mass == 1e6:
        payload["target_formula"] += "Ga0.00000000000000000001"
        with pytest.raises(ValueError, match="总质量"):
            build_plan(payload)


def test_true_decimal_formula_difference_is_not_a_percentage_roundoff_tie():
    payload = formula_recipe("Nb3Sn1.0000000000000001")
    nb, sn = build_plan(payload)["rows"][0]["components"]
    assert nb["add_g"] == 0 and sn["add_g"] > 0
    payload["fixed_stock"]["policy"] = "outside"
    with pytest.raises(ValueError, match="比例不匹配"):
        build_plan(payload)


def test_large_counts_can_keep_a_trace_across_the_full_weighing_table():
    plan = build_plan({"target_formula": "Og" + "9" * 253 + "H", "sample_mass_g": 1})
    assert plan["elements"] == ["Og", "H"]
    trace = plan["rows"][0]["components"][1]
    assert trace["at_pct"] == 1e-251 and trace["mass_g"] > 0


def test_gradient_reweighs_whole_stock_and_counts_mass_skips(client):
    sweep = {"vary": "Ga", "balance": "Sn", "step": 10, "each_side": 3}
    payload = recipe(alloy(mass_g=160000), sweep=sweep, Ga=20, In=20, Sn=60)
    response = client.post(PLAN, json=payload)
    assert response.status_code == 200, response.json
    plan = response.json
    assert (plan["skipped"], plan["skipped_mass"]) == (3, 2)  # negative, zero, oversized
    assert [r["offset"] for r in plan["rows"]] == [0, 1, 2, 3]
    assert [r["sample_mass_g"] for r in plan["rows"]] == [600000, 400000, 300000, 240000]
    check_balances(plan)


def test_outside_policy_skips_ratio_breaking_gradients(client):
    sweep = {"vary": "In", "balance": "Sn", "step": 1, "each_side": 2}
    plan = client.post(PLAN, json=recipe(alloy(policy="outside"), sweep=sweep)).json
    assert (plan["skipped"], plan["skipped_mass"]) == (4, 4)
    assert [r["offset"] for r in plan["rows"]] == [0]


@pytest.mark.parametrize(("stock", "target", "reason"), [
    (alloy(policy="outside"), {"Ga": 60, "In": 25, "Sn": 15}, "比例"),
    (alloy(), {"Ga": 80, "Sn": 20}, "In"),
    (alloy(), {"Ga": 0, "In": 80, "Sn": 20}, "Ga"),
    (alloy(), {"Ga": 1e-308, "In": 80, "Sn": 20}, "总质量"),
])
def test_bad_baseline_is_actionable_400_before_prediction(client, stock, target, reason):
    sweep = {"vary": "Ga", "balance": "Sn", "step": 1, "each_side": 1}
    payload = {**recipe(stock, sweep=sweep, **target), "model_key": "unused"}
    response = client.post(PLAN, json=payload)
    assert response.status_code == 400 and set(response.json) == {"error"}
    assert reason in response.json["error"] and "请" in response.json["error"]


@pytest.mark.parametrize("fields, reason", [
    ({}, "只提供一项"), ({"target_formula": "Nb3Sn", "components": None}, "只提供一项"),
    ({"target_formula": None, "components": components(Nb=75, Sn=25)}, "只提供一项"),
    ({"target_formula": "Nb3Sn", "components": components(Nb=75, Sn=25)}, "只提供一项"),
    ({"target_formula": " "}, "目标化学式"), ({"components": components(Nb=75, Sn=25)}, "基准"),
])
def test_target_alternatives_are_exclusive_by_presence(client, fields, reason):
    response = client.post(PLAN, json={**fields, "sample_mass_g": 1, "model_key": "unused"})
    assert response.status_code == 400 and reason in response.json["error"]


@pytest.mark.parametrize("basis", ["wt", "formula", "AT", "", None, False, []])
def test_formula_target_rejects_conflicting_or_invalid_basis(client, basis):
    response = client.post(PLAN, json=formula_recipe(basis=basis, model_key="unused"))
    assert response.status_code == 400 and "at" in response.json["error"]


@pytest.mark.parametrize("basis", ["at", "formula", "mass_ratio", "WT", "", None, False, []])
def test_mass_ratio_target_rejects_every_explicit_non_wt_basis(client, basis):
    response = client.post(PLAN, json={"basis": basis, "target_mass_ratio": ratios(Ga=3, In=1), "sample_mass_g": 8})
    assert response.status_code == 400 and "wt" in response.json["error"]


@pytest.mark.parametrize("fields", [
    {"target_mass_ratio": None, "target_formula": "Ga3In"},
    {"target_mass_ratio": ratios(Ga=3, In=1), "target_formula": ""},
    {"target_mass_ratio": None, "components": components(Ga=75, In=25)},
    {"target_mass_ratio": ratios(Ga=3, In=1), "components": None},
    {"target_mass_ratio": [], "components": [], "target_formula": None},
])
def test_ratio_target_exclusivity_is_by_presence(client, fields):
    response = client.post(PLAN, json={"sample_mass_g": 1, **fields})
    assert response.status_code == 400 and "只提供一项" in response.json["error"]


@pytest.mark.parametrize("extra", [{"fixed_component": None}, {"sample_mass_g": 1},
                                    {"fixed_component": {"element": "Ga", "mass_g": 1}, "sample_mass_g": None}])
def test_mass_modes_are_mutually_exclusive(client, extra):
    response = client.post(PLAN, json={**recipe(alloy()), **extra})
    assert response.status_code == 400 and "只提供一项" in response.json["error"]


@pytest.mark.parametrize("role", ["stock", "target"])
@pytest.mark.parametrize("raw", [
    None, {}, [], ratios(Ga=1), ratios(Ga=1, In=1, Sn=1, Nb=1, Ti=1, H=1, He=1),
    [*ratios(Ga=1), *ratios(Ga=2)], ratios(Xx=1, In=2), [None, *ratios(In=1)],
    components(Ga=75, In=25), [{"element": "Ga"}, *ratios(In=1)],
    ratios(Ga=0, In=1), ratios(Ga=-1, In=1), ratios(Ga=True, In=1), ratios(Ga="3", In=1),
    ratios(Ga=float("nan"), In=1), ratios(Ga=float("inf"), In=1), ratios(Ga=10**400, In=1),
])
def test_invalid_mass_ratios_get_a_field_specific_400_before_prediction(client, role, raw):
    payload = recipe(ratio_stock(components=raw)) if role == "stock" else {"target_mass_ratio": raw, "sample_mass_g": 1}
    response = client.post(PLAN, json={**payload, "model_key": "unused"})
    assert response.status_code == 400 and set(response.json) == {"error"}
    assert ("固定原料" if role == "stock" else "目标质量比") in response.json["error"]


@pytest.mark.parametrize("basis", ["wt", "at"])
def test_ratios_do_not_relax_percentages_or_change_their_fields(basis):
    with pytest.raises(ValueError, match="合计必须为 100"):
        build_plan(recipe(alloy(basis=basis, components=components(Ga=3, In=1))))
    with pytest.raises(ValueError, match="百分比"):
        build_plan(recipe(alloy(basis=basis, components=ratios(Ga=75, In=25))))
    with pytest.raises(ValueError, match="formula"):
        build_plan(recipe(ratio_stock(formula=None)))


@pytest.mark.parametrize("stock", [
    None, [], {}, alloy(basis="name"), alloy(policy=None), alloy(policy="mixed"),
    alloy(basis="formula", formula="GaIn"), alloy(formula=None), alloy(components=None),
    {"basis": "formula", "mass_g": 1}, {"basis": "wt", "mass_g": 1},
    alloy(components=components(Ga=100)), alloy(components=components(Ga=100, In=0)),
    alloy(components=[*components(Ga=50), *components(Ga=50)]), alloy(components=components(Ga=90, Xx=10)),
    alloy(components=components(Ga=55, In=44.99)), alloy(basis="at", components=components(Ga=.75, In=.25)),
    alloy(components=components(Ga=100, In=5e-324)),  # cannot expose a positive normalized mass fraction
    alloy(components=components(Ga=100, In=6e-322), mass_g=1000),  # nonzero float fraction misstates supplied grams
    alloy(mass_g=1e-6, components=components(Ga=100, In=1e-320)),  # positive fraction, unrepresentable stock_g
    alloy(components=components(Ga=75, In="25")), alloy(components=components(Ga=float("nan"), In=25)),
    alloy(mass_g=True), alloy(mass_g=9.99e-7), alloy(mass_g=1000001), alloy(mass_g=float("inf")),
])
def test_invalid_stock_definitions_give_chinese_errors(stock):
    with pytest.raises(ValueError, match=r"[\u4e00-\u9fff]"):
        build_plan(recipe(stock))


@pytest.mark.parametrize("field, label", [("target", "目标化学式"), ("feed", "固定原料化学式")])
@pytest.mark.parametrize("formula", [None, [], 3, "", "   ", "XxSn", "Ga0In", "Ga-2In", "Ga(In)0", "Ga(In", "GaIn)",
                                     "Ga()In", "Ga(2In)", "Ga[In]2", "Ga(In)2.", "Ga(In)²", "Ga(In)2+",
                                     "CuSO4·5H2O", "CoCl2.6H2O", "CuSO₄.₅(H₂O)", "Nb1-xSn", "Nb3Sn!", "Nb1e3Sn", "Nb 3Sn",
                                     "Galinstan", "EGaIn", "Ga75%In25%", "Ga" + "9" * 400 + "In", "(" * 64 + "GaIn" + ")" * 64])
def test_invalid_or_unsupported_formulas_are_not_partially_parsed(formula, field, label):
    with pytest.raises(ValueError, match=label):  # identify the field, not a later target/stock mismatch
        build_plan(formula_recipe(**{field: formula}))


@pytest.mark.parametrize("field", ["target", "feed"])
@pytest.mark.parametrize("formula", ["Ga", "Ga(Ga)2", "FeNiCrCuAlMnCo"])
def test_formula_constituent_count(formula, field):
    with pytest.raises(ValueError, match="2 至 6"):
        build_plan(formula_recipe(**{field: formula}))


@pytest.mark.parametrize("spec", [{"sample_mass_g": 2}, {"fixed_component": {"element": "Nb", "mass_g": 1}},
                                  {"fixed_stock": {"basis": "formula", "formula": "Nb3Sn", "mass_g": 1}}])
def test_formula_is_shorthand_for_the_same_mass_modes_and_sweep(spec):
    common = {"basis": "at", "sweep": {"vary": "Nb", "balance": "Sn", "each_side": 1, "step": 5}, **spec}
    manual = build_plan({**common, "components": components(Nb=60, Sn=20, Ga=20)})
    assert "target_formula" not in manual
    assert build_plan({**common, "target_formula": "Nb3SnGa"}) == {**manual, "target_formula": "Nb3SnGa"}


@pytest.mark.parametrize("spec", [
    {"sample_mass_g": 10}, {"fixed_component": {"element": "Ga", "mass_g": 6}},
    {"fixed_stock": ratio_stock()}, {"fixed_stock": ratio_stock(policy="outside")},
])
def test_mass_ratio_shorthand_uses_existing_mass_modes_and_weight_percentage_sweeps(spec):
    common = {"basis": "wt", "sweep": {"vary": "Ga", "balance": "Sn", "each_side": 2, "step": 10}, **spec}
    raw = ratios(Ga=300, In=100, Sn=100)
    payload = {**common, "target_mass_ratio": raw}
    original = deepcopy(payload)
    plan = build_plan(payload)
    assert payload == original
    manual = build_plan({**common, "components": components(Ga=60, In=20, Sn=20)})
    assert plan == {**manual, "target_mass_ratio": raw}


@pytest.mark.parametrize("spec", [{"sample_mass_g": 10}, {"fixed_component": {"element": "Ga", "mass_g": 6}}])
def test_legacy_modes_add_no_stock_fields(spec):
    plan = build_plan({"basis": "wt", "components": components(Ga=60, In=20, Sn=20), **spec})
    assert "fixed_stock" not in plan and plan["rows"][0]["sample_mass_g"] == 10
    for p in plan["rows"][0]["components"]:
        assert set(p) == {"element", "mass_g", "at_pct", "wt_pct"}
