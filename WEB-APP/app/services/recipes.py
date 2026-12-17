"""Pure wt%/at% conversion and per-sample weighing plans."""

from fractions import Fraction
from math import fsum, ulp
from sys import float_info

from app.services.recipe_stock import (
    FixedStock, InfeasibleMass, parse_stock_formula, percent_basis, ratio_float, repair_trace_percentages,
)
from utils.recipe_masses import MOLAR_MASS

_MIN_MASS_G = 1e-6
_MAX_MASS_G = 1e6


def _number(value, low, high, label):
    # Check JSON number types and bounds before casting (bool and huge ints included).
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"{label}必须是 {low:g} 至 {high:g} 之间的有限数值")
    return float(value)


def _read_components(components, *, field="percent"):
    if not isinstance(components, list) or not 2 <= len(components) <= 6:
        raise ValueError("组分必须是包含 2 至 6 个元素的数组")
    parts = {}
    for component in components:
        if not isinstance(component, dict):
            label = "质量比（ratio）" if field == "ratio" else "百分比"
            raise ValueError(f"每个组分必须是包含元素和{label}的对象")
        element = component.get("element")
        if not isinstance(element, str) or element not in MOLAR_MASS:
            raise ValueError("组分中的元素符号无效")
        if element in parts:
            raise ValueError(f"元素 {element} 重复")
        value = component.get(field)
        if field == "ratio":
            # Bound before conversion; don't round a legitimate JSON integer through float.
            if type(value) not in (int, float) or not 0 < value <= float_info.max:
                raise ValueError(f"{element} 的质量比（ratio）必须是大于 0 的有限数值，例如 3 和 1；数值过大时请同比缩小。")
            parts[element] = value
        else:
            parts[element] = _number(value, 0, 100, f"{element} 的百分比")
    return parts


def _component_rows(parts, field):
    return [{"element": e, field: v} for e, v in parts.items()]


def _read_target(payload):
    if sum(key in payload for key in ("target_formula", "target_mass_ratio", "components")) != 1:
        raise ValueError("请在目标化学式（target_formula）、目标质量比（target_mass_ratio）和目标组分（components）中只提供一项")
    if "target_formula" in payload:
        if payload.get("basis", "at") != "at":
            raise ValueError("目标化学式按原子比计算，请省略 basis 或指定为 at")
        formula, counts = parse_stock_formula(payload["target_formula"], label="目标化学式")
        total = sum(counts.values())
        parts = {e: float(100 * n / total) for e, n in counts.items()}
        return "formula", parts, {"target_formula": formula}, counts
    if "target_mass_ratio" in payload:
        if payload.get("basis", "wt") != "wt":
            raise ValueError("目标质量比按质量计算，请省略 basis 或指定为 wt")
        try:
            declared = _read_components(payload["target_mass_ratio"], field="ratio")
        except ValueError as exc:
            raise ValueError(f"目标质量比：{exc}") from exc
        ratios = {e: Fraction(str(r)) for e, r in declared.items()}
        total = sum(ratios.values())  # A sum of valid JSON numbers can overflow a float.
        exact_pct = {e: 100 * r / total for e, r in ratios.items()}
        parts = {e: ratio_float(p, f"目标中 {e} 的质量百分比") for e, p in exact_pct.items()}
        return "mass_ratio", parts, {"target_mass_ratio": _component_rows(declared, "ratio")}, exact_pct
    basis = payload.get("basis")
    if not isinstance(basis, str) or basis not in ("wt", "at"):
        raise ValueError("配方基准必须为 wt 或 at")
    return basis, _read_components(payload["components"]), {}, None


def _read_stock(spec, target):
    if not isinstance(spec, dict):
        raise ValueError("固定原料必须是包含配比和质量的对象")
    basis, policy = spec.get("basis"), spec.get("policy", "minimum")
    if basis not in ("formula", "mass_ratio", "wt", "at"):
        raise ValueError("固定原料的配比基准必须为 formula、mass_ratio、wt 或 at")
    if policy not in ("minimum", "outside"):
        raise ValueError("固定原料的补料策略必须为 minimum 或 outside")
    mass = _number(spec.get("mass_g"), _MIN_MASS_G, _MAX_MASS_G, "每份固定原料质量（g）")
    if basis == "formula":
        if "components" in spec:
            raise ValueError("固定原料按化学式定义时只填写 formula，不要同时填写 components")
        formula, amounts = parse_stock_formula(spec.get("formula"))
        details = {"formula": formula}
    else:
        if "formula" in spec:
            label = "质量比" if basis == "mass_ratio" else "百分比"
            raise ValueError(f"固定原料按{label}定义时只填写 components，不要同时填写 formula")
        field = "ratio" if basis == "mass_ratio" else "percent"
        try:
            amounts = _read_components(spec.get("components"), field=field)
            if field == "percent":
                _check_total(amounts, None)
        except ValueError as exc:
            raise ValueError(f"固定原料：{exc}") from exc
        if not all(amounts.values()):
            raise ValueError("固定原料必须包含 2 至 6 种不同元素，且每种元素的配比都必须大于 0")
        details = {"components": _component_rows(amounts, field)}
    missing = amounts.keys() - target.keys()
    if missing:
        raise ValueError(f"固定原料中的 {'、'.join(sorted(missing))} 不在目标配方内，请补全目标组分或更换原料。")
    return FixedStock({"basis": basis, "mass_g": mass, "policy": policy, **details}, amounts)


def _read_mass(payload, parts):
    if sum(key in payload for key in ("sample_mass_g", "fixed_component", "fixed_stock")) != 1:
        raise ValueError("请在样品总质量（sample_mass_g）、固定组分质量（fixed_component）和固定原料（fixed_stock）中只提供一项")
    if "sample_mass_g" in payload:
        return _number(payload["sample_mass_g"], _MIN_MASS_G, _MAX_MASS_G, "每份样品质量（g）"), None, None
    if "fixed_stock" in payload:
        return None, None, _read_stock(payload["fixed_stock"], parts)
    fixed = payload["fixed_component"]
    if not isinstance(fixed, dict):
        raise ValueError("固定组分必须是包含元素（element）和质量（mass_g）的对象")
    element = fixed.get("element")
    if not isinstance(element, str) or element not in parts:
        raise ValueError("固定质量的元素必须属于当前配方，请从组分中选择一个元素")
    mass = _number(fixed.get("mass_g"), _MIN_MASS_G, _MAX_MASS_G, f"固定组分 {element} 的质量（g）")
    return None, {"element": element, "mass_g": mass}, None


def _read_sweep(sweep, parts):
    if sweep is None:
        return None
    if not isinstance(sweep, dict):
        raise ValueError("梯度设置必须是对象或 null")
    vary, balance = sweep.get("vary"), sweep.get("balance")
    if not all(isinstance(e, str) and e in parts for e in (vary, balance)):
        raise ValueError("变化元素和补偿元素都必须属于当前配方")
    if vary == balance:
        raise ValueError("变化元素和补偿元素不能相同")
    step = _number(sweep.get("step"), 1e-6, 100, "梯度步长（百分点）")
    n = sweep.get("each_side")
    if type(n) is not int or not 1 <= n <= 5:
        raise ValueError("每侧对照数必须是 1 至 5 的整数")
    return {"vary": vary, "balance": balance, "step": step, "each_side": n}


def _check_total(parts, sweep, *, stock=None, basis=None):
    total = fsum(parts.values())
    residual = 100 - total
    if abs(residual) > 1e-6:
        raise ValueError("组分百分比合计必须为 100，允许的误差最多为 1e-6 个百分点")
    if residual:
        # A fixed-stock baseline must not depend on which elements vary in other specimens.
        movable = (sweep["vary"], sweep["balance"]) if sweep and stock is None else parts
        target = max(movable, key=parts.get)
        if not parts[target] or parts[target] + residual < 0:
            target = max(parts, key=parts.get)
        if stock is not None and target in stock.supplied and stock.matches_ratios(basis, parts):
            # Putting the whole rounding residual in one constituent would break a compatible stock ratio.
            factor = 100 / total
            for e in parts:
                parts[e] *= factor
        else:
            parts[target] += residual


def _shift(percent, delta):
    shifted = percent + delta
    # E.g. 0.3 - 3 * 0.1: allow machine roundoff, not the input sum tolerance.
    if abs(shifted) <= max(ulp(percent), ulp(delta)):
        return 0.0
    if abs(shifted - 100) <= ulp(100.0):
        return 100.0
    return shifted


def _fixed_total(fixed, wt_pct, parts):
    element, grams = fixed["element"], fixed["mass_g"]
    if wt_pct == 0:
        raise InfeasibleMass(f"基准配方中 {element} 的质量占比为 0 或低于计算精度，请提高其比例或更换固定组分。")
    # Compare in percentage points before dividing: tiny positive traces can underflow as fractions.
    if isinstance(wt_pct, Fraction):  # Mass-ratio shorthand supplies an exact anchor fraction.
        grams = Fraction(str(grams))
        min_pct = 100 * grams / int(_MAX_MASS_G)
    else:
        min_pct = grams / (_MAX_MASS_G / 100)
        min_pct -= 4 * ulp(min_pct)  # Tolerate percentage conversion roundoff at equality.
    # At the cap the anchor leaves no mass for another element, even if that trace rounded away in wt%.
    no_headroom = grams == _MAX_MASS_G and any(p > 0 for e, p in parts.items() if e != element)
    if no_headroom or wt_pct < min_pct:
        raise InfeasibleMass(f"按固定组分 {element} 的质量计算，基准样品总质量会超过 {_MAX_MASS_G:.0f} g，"
                             "请减小固定质量或提高该元素的比例。")
    return min(grams / (wt_pct / 100), _MAX_MASS_G)


def _weigh(target_basis, mass, parts, fixed, stock, exact=None):
    basis = percent_basis(target_basis)
    if basis == "wt":
        amounts = {e: p / MOLAR_MASS[e] for e, p in parts.items()}
    else:
        amounts = {e: p * MOLAR_MASS[e] for e, p in parts.items()}
    total = fsum(amounts.values())
    converted = {e: (amount / total) * 100 for e, amount in amounts.items()}
    wt, at = (parts, converted) if basis == "wt" else (converted, parts)
    ratio_target = target_basis == "mass_ratio"
    if stock is not None:
        # A shorthand baseline declares exact ratios; a sweep offset is in percentage points.
        mass, feeds = stock.weigh(target_basis if exact is not None else basis, exact or parts, _MAX_MASS_G)
    else:
        weights = wt
        if ratio_target:
            weights = exact or {e: Fraction(str(p)) for e, p in wt.items()}
        if fixed is not None:
            anchor = fixed["element"]
            mass = _fixed_total(fixed, weights[anchor] if exact is not None else wt[anchor], parts)
        if ratio_target and not isinstance(mass, Fraction):
            mass = Fraction(str(mass))
        if fixed is None:
            grams = {e: mass * (p / 100) for e, p in weights.items()}
        else:
            # Scale before division to retain representable masses of trace components.
            grams = {e: mass * p / 100 for e, p in weights.items()}
            grams[anchor] = fixed["mass_g"]
        if ratio_target:
            grams = {e: ratio_float(g, f"目标中 {e} 的称量克数") for e, g in grams.items()}
        feeds = {e: {"mass_g": g} for e, g in grams.items()}
    if stock is not None or ratio_target:
        trace_parts = exact if ratio_target and exact is not None else parts
        repair_trace_percentages(target_basis, trace_parts, amounts, converted, float(mass), feeds)
    return float(mass), [{"element": e, "wt_pct": wt[e], "at_pct": at[e], **feeds[e]} for e in parts]


def build_plan(payload):
    """Validate a JSON recipe and return the base and feasible offsets in input order."""
    if not isinstance(payload, dict):
        raise ValueError("配方计划必须是对象")
    target_basis, base, definition, exact = _read_target(payload)
    mass, fixed, stock = _read_mass(payload, base)
    sweep = _read_sweep(payload.get("sweep"), base)
    if exact is None:  # Shorthand ratios were normalized exactly before rounding for display/model input.
        _check_total(base, sweep, stock=stock, basis=target_basis)

    n = sweep["each_side"] if sweep else 0
    rows = []
    skipped_mass = 0
    for offset in range(-n, n + 1):
        parts, delta = base, 0.0
        if offset:
            vary, balance = sweep["vary"], sweep["balance"]
            delta = offset * sweep["step"]
            v, b = _shift(base[vary], delta), _shift(base[balance], -delta)
            if not (0 <= v <= 100 and 0 <= b <= 100):
                continue
            parts = {**base, vary: v, balance: b}
        try:
            row_mass, components = _weigh(target_basis, mass, parts, fixed, stock, exact if offset == 0 else None)
        except InfeasibleMass:
            if offset == 0:
                raise
            skipped_mass += 1
            continue
        rows.append({
            "offset": offset, "delta_pct": delta, "sample_mass_g": row_mass,
            "components": components, "predicted_tc_k": None,
        })
    plan = {
        "basis": percent_basis(target_basis), "sample_mass_g": mass, "fixed_component": fixed,
        "elements": list(base), "sweep": sweep, "rows": rows, "skipped": 2 * n + 1 - len(rows),
        "skipped_mass": skipped_mass, "model": None,
    }
    if stock is not None:
        plan["fixed_stock"] = stock.definition
    plan.update(definition)
    return plan
