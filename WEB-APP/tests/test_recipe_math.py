"""Recipe calculations require no Flask application, model or workspace data."""

from copy import deepcopy
from math import fsum

import pytest

from app.services.recipes import build_plan
from utils.recipe_masses import MOLAR_MASS


def recipe(basis="wt", pairs=(("In", 25), ("Ga", 75)), **fields):
    if "fixed_component" not in fields:
        fields.setdefault("sample_mass_g", 3.75)
    return {"basis": basis, "components": [{"element": e, "percent": p} for e, p in pairs], **fields}


def sweep(**fields):
    return {"vary": "Ga", "balance": "In", "step": 2.5, "each_side": 2, **fields}


def assert_conservation(components, mass):
    for key, total in (("wt_pct", 100), ("at_pct", 100), ("mass_g", mass)):
        values = [c[key] for c in components]
        assert all(0 <= v <= total for v in values)
        assert fsum(values) == pytest.approx(total, rel=1e-14, abs=0)
    for c in components:
        assert c["mass_g"] == pytest.approx(mass * c["wt_pct"] / 100, rel=1e-14, abs=0)


@pytest.mark.parametrize("basis", ["wt", "at"])
def test_binary_conversion_and_round_trip(basis):
    ga, indium = MOLAR_MASS["Ga"], MOLAR_MASS["In"]
    assert (ga, indium, MOLAR_MASS["Sn"]) == (69.723, 114.818, 118.71)
    wt_in = 25 if basis == "wt" else 100 * 25 * indium / (25 * indium + 75 * ga)
    at_in = 25 if basis == "at" else 100 * 25 * ga / (25 * ga + 75 * indium)
    plan = build_plan(recipe(basis, model_key="ignored"))
    assert set(plan) == {"basis", "sample_mass_g", "fixed_component", "elements", "sweep",
                         "rows", "skipped", "skipped_mass", "model"}
    assert (plan["basis"], plan["sample_mass_g"], plan["elements"]) == (basis, 3.75, ["In", "Ga"])
    assert plan["fixed_component"] is plan["sweep"] is plan["model"] is None
    assert plan["skipped"] == plan["skipped_mass"] == 0
    row, = plan["rows"]
    assert set(row) == {"offset", "delta_pct", "sample_mass_g", "components", "predicted_tc_k"}
    assert row["sample_mass_g"] == plan["sample_mass_g"]
    assert (row["offset"], row["delta_pct"], row["predicted_tc_k"]) == (0, 0, None)
    parts = row["components"]
    assert [c["element"] for c in parts] == ["In", "Ga"]
    assert all(set(c) == {"element", "wt_pct", "at_pct", "mass_g"} for c in parts)
    assert [c["wt_pct"] for c in parts] == pytest.approx([wt_in, 100 - wt_in], rel=1e-13)
    assert [c["at_pct"] for c in parts] == pytest.approx([at_in, 100 - at_in], rel=1e-13)
    assert_conservation(parts, 3.75)

    other = "at" if basis == "wt" else "wt"
    back = build_plan(recipe(other, [(c["element"], c[f"{other}_pct"]) for c in parts], sweep=None))
    assert [c[f"{basis}_pct"] for c in back["rows"][0]["components"]] == pytest.approx([25, 75], rel=1e-13)


def test_research_alloy_matches_the_published_rounded_atomic_composition():
    # JMaterSci_2025_60/data/inputs/alloy_prediction.csv, row 2. The source
    # formula records atomic fractions rounded to three decimal places.
    base, = build_plan(recipe(pairs=[('Ga', 67), ('In', 20.5), ('Sn', 12.5)],
                              sample_mass_g=10))['rows']
    assert [c['at_pct'] for c in base['components']] == pytest.approx([77.2, 14.3, 8.5], abs=.05)
    assert [c['mass_g'] for c in base['components']] == pytest.approx([6.70, 2.05, 1.25])
    assert base['predicted_tc_k'] is None  # the paper's recorded Tc is not a prediction


@pytest.mark.parametrize("basis", ["wt", "at"])
def test_sweep_in_input_percentage_points(basis):
    payload = recipe(basis, [("Sn", 10), ("In", 60), ("Ga", 30)], sweep=sweep())
    original = deepcopy(payload)
    plan = build_plan(payload)
    assert payload == original
    assert plan["sweep"] == sweep()
    assert plan["skipped"] == 0
    assert [r["offset"] for r in plan["rows"]] == [-2, -1, 0, 1, 2]
    for row in plan["rows"]:
        delta = row["offset"] * 2.5
        assert row["delta_pct"] == delta
        assert row["predicted_tc_k"] is None
        parts = row["components"]
        assert [c["element"] for c in parts] == ["Sn", "In", "Ga"]
        assert [c[f"{basis}_pct"] for c in parts] == [10, 60 - delta, 30 + delta]
        assert_conservation(parts, 3.75)


def test_equivalent_wt_and_at_recipes_give_the_same_fixed_component_weighing():
    anchor = {"element": "Ga", "mass_g": 7.5}
    mol_ga, mol_in = 75 / MOLAR_MASS["Ga"], 25 / MOLAR_MASS["In"]
    at_ga = 100 * mol_ga / (mol_ga + mol_in)
    for basis, ga in (("wt", 75), ("at", at_ga)):
        plan = build_plan(recipe(basis, [("In", 100 - ga), ("Ga", ga)], fixed_component=anchor))
        assert plan["sample_mass_g"] is None and plan["fixed_component"] == anchor
        assert plan["skipped"] == plan["skipped_mass"] == 0
        row, = plan["rows"]
        assert row["offset"] == row["delta_pct"] == 0 and row["predicted_tc_k"] is None
        assert row["sample_mass_g"] == pytest.approx(10)
        indium, gallium = row["components"]
        assert gallium["mass_g"] == 7.5 and indium["mass_g"] == pytest.approx(2.5)
        assert gallium["wt_pct"] == pytest.approx(75) and gallium["at_pct"] == pytest.approx(at_ga)
        assert_conservation(row["components"], row["sample_mass_g"])


@pytest.mark.parametrize("basis", ["wt", "at"])
@pytest.mark.parametrize("anchor", ["Ga", "In", "Sn"])  # varied, balanced, or unchanged in the input basis
def test_fixed_component_sweep_uses_each_rows_weight_fraction(basis, anchor):
    pairs = [("Sn", 10), ("In", 60), ("Ga", 30)]
    payload = recipe(basis, pairs, sweep=sweep(), fixed_component={"element": anchor, "mass_g": 7.5})
    original = deepcopy(payload)
    plan = build_plan(payload)
    assert payload == original
    assert plan["skipped"] == plan["skipped_mass"] == 0
    assert [r["offset"] for r in plan["rows"]] == [-2, -1, 0, 1, 2]
    for row in plan["rows"]:
        delta = row["offset"] * 2.5
        percentages = {"Sn": 10, "In": 60 - delta, "Ga": 30 + delta}
        weights = {e: p * MOLAR_MASS[e] if basis == "at" else p for e, p in percentages.items()}
        expected_mass = 7.5 * fsum(weights.values()) / weights[anchor]
        assert row["sample_mass_g"] == pytest.approx(expected_mass, rel=1e-14)
        assert row["delta_pct"] == delta and row["predicted_tc_k"] is None
        assert [c["element"] for c in row["components"]] == list(percentages)
        for c in row["components"]:
            element = c["element"]
            assert c[f"{basis}_pct"] == percentages[element]
            if element == anchor:
                assert c["mass_g"] == 7.5  # never reconstruct the given mass from a rounded fraction
        assert_conservation(row["components"], row["sample_mass_g"])


@pytest.mark.parametrize("basis", ["wt", "at"])
def test_sweep_keeps_pure_endpoints_and_skips_outside(basis):
    plan = build_plan(recipe(basis, [("Ga", 0), ("In", 100)], sweep=sweep(step=100)))
    assert [r["offset"] for r in plan["rows"]] == [0, 1]
    assert (plan["skipped"], plan["skipped_mass"]) == (3, 0)
    for row, expected in zip(plan["rows"], ([0, 100], [100, 0])):
        assert row["sample_mass_g"] == plan["sample_mass_g"]
        parts = row["components"]
        assert [c["wt_pct"] for c in parts] == [c["at_pct"] for c in parts] == expected
        assert_conservation(parts, 3.75)


@pytest.mark.parametrize(("ga", "step"), [(0.3, 0.1), (0.9, 0.3)])
def test_floating_point_endpoint(ga, step):
    plan = build_plan(recipe(pairs=[("Ga", ga), ("In", 100 - ga)], sweep=sweep(step=step, each_side=4)))
    assert [r["offset"] for r in plan["rows"]] == list(range(-3, 5))
    assert plan["skipped"] == 1
    assert [c["wt_pct"] for c in plan["rows"][0]["components"]] == [0, 100]


def test_minimum_step_does_not_permit_negative_percentages():
    plan = build_plan(recipe(pairs=[("Ga", 0), ("In", 0), ("Sn", 100)], sweep=sweep(step=1e-6, each_side=5)))
    assert [r["offset"] for r in plan["rows"]] == [0]
    assert plan["skipped"] == 10


@pytest.mark.parametrize("basis", ["wt", "at"])
@pytest.mark.parametrize(("wt_ga", "grams"), [(70, 700000), (0.0003, 3), (1e-10, 1e-6)])
def test_fixed_mass_inclusive_total_cap_and_feasible_traces(basis, wt_ga, grams):
    ga = wt_ga
    if basis == "at":
        n_ga, n_in = wt_ga / MOLAR_MASS["Ga"], (100 - wt_ga) / MOLAR_MASS["In"]
        ga = 100 * n_ga / (n_ga + n_in)
    fixed = {"element": "Ga", "mass_g": grams}
    payload = recipe(basis, [("Ga", ga), ("In", 100 - ga)], fixed_component=fixed)
    row, = build_plan(payload)["rows"]
    assert row["sample_mass_g"] <= 1e6
    assert row["sample_mass_g"] == pytest.approx(1e6, rel=1e-15)
    assert row["components"][0]["mass_g"] == grams
    assert_conservation(row["components"], row["sample_mass_g"])
    fixed["mass_g"] = grams * (1 + 1e-12)  # A real excess, not a few ulps of conversion roundoff.
    with pytest.raises(ValueError, match="总质量"):
        build_plan(payload)


@pytest.mark.parametrize(("mass", "trace"), [(0.119, 0), (1000, 5e-324)])
def test_fixed_mass_with_zero_or_subnormal_companion(mass, trace):
    payload = recipe(pairs=[("In", trace), ("Ga", 100)], fixed_component={"element": "Ga", "mass_g": mass})
    row, = build_plan(payload)["rows"]
    assert row["sample_mass_g"] == mass
    assert [c["mass_g"] for c in row["components"]] == [mass * trace / 100, mass]
    assert_conservation(row["components"], mass)


@pytest.mark.parametrize("basis", ["wt", "at"])
def test_anchor_already_at_total_cap_leaves_no_mass_even_for_a_trace(basis):
    payload = recipe(basis, [("Ga", 100), ("In", 5e-324)], fixed_component={"element": "Ga", "mass_g": 1e6})
    with pytest.raises(ValueError, match="总质量"):
        build_plan(payload)


@pytest.mark.parametrize("basis", ["wt", "at"])
def test_pure_anchor_at_maximum_mass_has_no_feasible_controls(basis):
    payload = recipe(basis, [("Ga", 100), ("In", 0)], fixed_component={"element": "Ga", "mass_g": 1e6},
                     sweep=sweep(vary="In", balance="Ga"))
    plan = build_plan(payload)
    assert (plan["skipped"], plan["skipped_mass"]) == (4, 2)
    row, = plan["rows"]
    assert row["offset"] == 0 and row["sample_mass_g"] == 1e6
    assert [c["mass_g"] for c in row["components"]] == [1e6, 0]


@pytest.mark.parametrize("mass", [1e-6, 1e6])
@pytest.mark.parametrize("last", [49.999999, 50.000001])
def test_mass_and_sum_limits_with_six_elements(mass, last):
    pairs = [("He", 10), ("In", 0), ("Ga", 15), ("O", 5), ("Sn", 20), ("H", last)]
    plan = build_plan(recipe(pairs=pairs, sample_mass_g=mass))
    assert plan["elements"] == [e for e, p in pairs]
    assert_conservation(plan["rows"][0]["components"], mass)


@pytest.mark.parametrize("payload", [
    None, True, [], "wt", {}, recipe(basis=True), recipe(basis="WT"), recipe(basis=["wt"]),
    recipe(components=None), recipe(components={}), recipe(components=[]), recipe(pairs=[("In", 100)]),
    recipe(pairs=[(e, p) for e, p in zip(("Ga", "In", "Sn", "He", "H", "Ti", "V"), [100] + [0] * 6)]),
    recipe(components=[None, False]), recipe(components=[{}, {}]),
    recipe(pairs=[("Ga", 0), ("Ga", 100)]), recipe(pairs=[("Xx", 0), ("Ga", 100)]),
    recipe(pairs=[([], 0), ("Ga", 100)]), recipe(pairs=[("ga", 0), ("In", 100)]),
    recipe(pairs=[("Ga", -1e-12), ("In", 100)]), recipe(pairs=[("Ga", 100.0000001), ("In", 0)]),
    recipe(pairs=[("Ga", 49.9999989), ("In", 50)]), recipe(pairs=[("Ga", 50.0000011), ("In", 50)]),
    recipe(pairs=[("Ga", 0.75), ("In", 0.25)]), recipe(pairs=[("Ga", True), ("In", 99)]),
    recipe(pairs=[("Ga", False), ("In", 100)]), recipe(pairs=[("Ga", "25"), ("In", 75)]),
    recipe(pairs=[("Ga", float("nan")), ("In", 75)]), recipe(pairs=[("Ga", float("inf")), ("In", 0)]),
])
def test_invalid_recipe(payload):
    with pytest.raises(ValueError, match=r"[\u4e00-\u9fff]"):
        build_plan(payload)


@pytest.mark.parametrize("mass", [None, True, 0, -1, 9.99e-7, 1_000_001, "2", [], float("nan"), float("-inf"), 10**400])
@pytest.mark.parametrize("mode", ["sample_mass_g", "fixed_component"])
def test_invalid_mass(mass, mode):
    value = mass if mode == "sample_mass_g" else {"element": "Ga", "mass_g": mass}
    with pytest.raises(ValueError, match="质量"):
        build_plan(recipe(**{mode: value}))


@pytest.mark.parametrize("settings", [
    False, [], "", {}, sweep(vary="Sn"), sweep(balance="Sn"), sweep(balance="Ga"), sweep(vary=[]),
    sweep(step=None), sweep(step=True), sweep(step="5"), sweep(step=0), sweep(step=9.99e-7),
    sweep(step=100.000001), sweep(step=float("nan")), sweep(step=float("inf")),
    sweep(each_side=0), sweep(each_side=6), sweep(each_side=True), sweep(each_side=1.0), sweep(each_side="1"),
])
def test_invalid_sweep(settings):
    with pytest.raises(ValueError, match=r"[\u4e00-\u9fff]"):
        build_plan(recipe(sweep=settings))
