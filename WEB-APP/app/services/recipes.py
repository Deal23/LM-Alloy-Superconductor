"""Pure wt%/at% conversion and per-sample weighing plans."""

from math import fsum, ulp

from utils.recipe_masses import MOLAR_MASS


def _number(value, low, high, label):
    # Check JSON number types and bounds before casting (bool and huge ints included).
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"{label}必须是 {low:g} 至 {high:g} 之间的有限数值")
    return float(value)


def _read_components(components):
    if not isinstance(components, list) or not 2 <= len(components) <= 6:
        raise ValueError("组分必须是包含 2 至 6 个元素的数组")
    parts = {}
    for component in components:
        if not isinstance(component, dict):
            raise ValueError("每个组分必须是包含元素和百分比的对象")
        element = component.get("element")
        if not isinstance(element, str) or element not in MOLAR_MASS:
            raise ValueError("组分中的元素符号无效")
        if element in parts:
            raise ValueError(f"元素 {element} 重复")
        parts[element] = _number(component.get("percent"), 0, 100, f"{element} 的百分比")
    return parts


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


def _check_total(parts, sweep):
    residual = 100 - fsum(parts.values())
    if abs(residual) > 1e-6:
        raise ValueError("组分百分比合计必须为 100，允许的误差最多为 1e-6 个百分点")
    if residual:
        # Absorb roundoff once, keeping fixed/zero components unchanged when possible.
        movable = (sweep["vary"], sweep["balance"]) if sweep else parts
        target = max(movable, key=parts.get)
        if not parts[target] or parts[target] + residual < 0:
            target = max(parts, key=parts.get)
        parts[target] += residual


def _shift(percent, delta):
    shifted = percent + delta
    # E.g. 0.3 - 3 * 0.1: allow machine roundoff, not the input sum tolerance.
    if abs(shifted) <= max(ulp(percent), ulp(delta)):
        return 0.0
    if abs(shifted - 100) <= ulp(100.0):
        return 100.0
    return shifted


def _weigh(basis, mass, parts):
    if basis == "wt":
        amounts = {e: p / MOLAR_MASS[e] for e, p in parts.items()}
    else:
        amounts = {e: p * MOLAR_MASS[e] for e, p in parts.items()}
    total = fsum(amounts.values())
    components = []
    for element, percent in parts.items():
        converted = (amounts[element] / total) * 100
        wt, at = (percent, converted) if basis == "wt" else (converted, percent)
        components.append({
            "element": element, "wt_pct": wt, "at_pct": at, "mass_g": mass * (wt / 100),
        })
    return components


def build_plan(payload):
    """Validate a JSON recipe and return the base and feasible offsets in input order."""
    if not isinstance(payload, dict):
        raise ValueError("配方计划必须是对象")
    basis = payload.get("basis")
    if not isinstance(basis, str) or basis not in ("wt", "at"):
        raise ValueError("配方基准必须为 wt 或 at")
    mass = _number(payload.get("sample_mass_g"), 1e-6, 1e6, "每份样品质量（g）")
    base = _read_components(payload.get("components"))
    sweep = _read_sweep(payload.get("sweep"), base)
    _check_total(base, sweep)

    n = sweep["each_side"] if sweep else 0
    rows = []
    for offset in range(-n, n + 1):
        parts, delta = base, 0.0
        if offset:
            vary, balance = sweep["vary"], sweep["balance"]
            delta = offset * sweep["step"]
            v, b = _shift(base[vary], delta), _shift(base[balance], -delta)
            if not (0 <= v <= 100 and 0 <= b <= 100):
                continue
            parts = {**base, vary: v, balance: b}
        rows.append({
            "offset": offset, "delta_pct": delta, "components": _weigh(basis, mass, parts),
            "predicted_tc_k": None,
        })
    return {
        "basis": basis, "sample_mass_g": mass, "elements": list(base), "sweep": sweep,
        "rows": rows, "skipped": 2 * n + 1 - len(rows), "model": None,
    }
