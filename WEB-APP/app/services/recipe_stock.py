"""Known-composition stock: strict stoichiometry and per-specimen mass balance."""
import re
from fractions import Fraction
from math import isclose
from sys import float_info

from utils.recipe_masses import MOLAR_MASS

_FORMULA_CHARS = str.maketrans("₀₁₂₃₄₅₆₇₈₉（）", "0123456789()")
# An element or a completed group can take the same positive decimal multiplier.
_TERM = re.compile(r"([A-Z][a-z]?|\))([0-9]+(?:\.[0-9]+)?)?")
_MAX_GROUP_DEPTH = 8
_FORMULA_HELP = ("只支持元素符号、正整数或小数下标和配对的圆括号（如 Nb3Sn、(Nb0.9Ti0.1)3Sn），"
                 "不支持水合物、变量、电荷或合金牌号；若已知元素质量比，可改填质量比（如 Ga:In=3:1）。")
# Independently converted percentages can differ by a few binary64 rounding steps.
# Compare ratios relatively: an absolute tolerance in grams could hide a whole trace element.
_RATIO_ROUNDOFF = 8 * Fraction(float_info.epsilon)


class InfeasibleMass(ValueError):
    """The composition is valid, but the fixed input cannot realize this row."""


def parse_stock_formula(value, *, label="固定原料化学式"):
    """Keep the validated spelling with ASCII subscripts; expand groups into exact atom counts."""
    if not isinstance(value, str) or not (text := value.strip()):
        raise ValueError(f"请填写非空的{label}，例如 Nb3Sn。")
    if len(text) > 256:
        raise ValueError(f"{label}过长，请使用不超过 256 个字符的化学计量式或改填已知的元素质量比。")
    text = text.translate(_FORMULA_CHARS)
    # An ASCII hydrate dot (CoCl2.6H2O, CuSO4.5(H2O)) can look like a decimal.
    if re.search(r"\.[0-9]+\(*H2O", text):
        raise ValueError(f"{label}不支持水合物或有歧义的点号；若已知各元素的质量比，请改填质量比。")
    groups = [{}]  # Each open group accumulates in order of first appearance.
    pos = 0
    while pos < len(text):
        if text[pos] == "(":
            if len(groups) > _MAX_GROUP_DEPTH:
                raise ValueError(f"{label}的圆括号最多可嵌套 {_MAX_GROUP_DEPTH} 层，请展开内层配比。")
            groups.append({})
            pos += 1
            continue
        match = _TERM.match(text, pos)
        if not match:
            raise ValueError(f"{label}{_FORMULA_HELP}")
        term, subscript = match.groups()
        if term == ")":
            if len(groups) == 1 or not groups[-1]:
                raise ValueError(f"{label}含有未配对的圆括号或空括号组。")
            amounts = groups.pop()
        elif term in MOLAR_MASS:
            amounts = {term: 1}
        else:
            raise ValueError(f"{label}含有未知元素 {term}。")
        multiplier = Fraction(subscript or 1)
        if multiplier <= 0:
            raise ValueError(f"{label}中 {term} 后的下标必须大于零。")
        counts = groups[-1]
        for element, n in amounts.items():
            counts[element] = counts.get(element, 0) + n * multiplier
        pos = match.end()
    if len(groups) != 1:
        raise ValueError(f"{label}含有未闭合的圆括号。")
    counts = groups[0]
    if not 2 <= len(counts) <= 6:
        raise ValueError(f"{label}必须包含 2 至 6 种不同元素。")
    return text, counts


def percent_basis(basis):
    return "at" if basis in ("at", "formula") else "wt"


def ratio_float(value, label):
    """Don't publish a vanished or materially misrounded positive ratio-derived quantity."""
    number = float(value)
    if value and number < float_info.min and abs(Fraction(number) / value - 1) > 1e-14:
        raise InfeasibleMass(f"{label}超出计算精度，请调整相对质量比或称量质量。")
    return number


def _weights(basis, amounts):
    # At most six elements. Keeping the declared decimal ratios exact until
    # output avoids both cancellation in pure additions and rounding a total
    # just over the cap down to the cap. Do not use model atomic weights.
    weights = {e: v if isinstance(v, Fraction) else Fraction(str(v)) for e, v in amounts.items()}
    if percent_basis(basis) == "at":
        weights = {e: w * Fraction(str(MOLAR_MASS[e])) for e, w in weights.items()}
    return weights


def repair_trace_percentages(basis, parts, amounts, converted, total_g, feeds):
    # Preserve the usual target/model conversion bit-for-bit unless a positive
    # amount or intermediate fraction entered the subnormal range (including zero).
    traces = [e for e, p in parts.items() if p and
              (amounts[e] < float_info.min or converted[e] < 100 * float_info.min)]
    if not traces:
        return
    other = _weights(basis, parts)
    if percent_basis(basis) == "wt":
        other = {e: w / Fraction(str(MOLAR_MASS[e])) for e, w in other.items()}
    total = sum(other.values())
    for e in traces:
        exact = 100 * other[e] / total
        # Round once, in percentage points, not first as a fraction.
        pct = ratio_float(exact, f"目标中 {e} 的原子百分比") if basis == "mass_ratio" else float(exact)
        if not pct:
            raise InfeasibleMass(f"基准配方中 {e} 的换算百分比低于计算精度，请提高该元素的目标比例。")
        # A nonzero subnormal wt% may still misstate the weighed grams by tens of percent.
        if percent_basis(basis) == "at" and (abs(Fraction(pct) / exact - 1) > 1e-14 or
                                             not isclose(total_g * pct / 100, feeds[e]["mass_g"], rel_tol=1e-14)):
            raise InfeasibleMass(f"基准配方中 {e} 的质量百分比精度不足，无法准确反映其称量克数，请提高目标比例。")
        converted[e] = pct


class FixedStock:
    def __init__(self, definition, amounts):
        mass = Fraction(str(definition["mass_g"]))
        weights = _weights(definition["basis"], amounts)
        total = sum(weights.values())
        fractions = {e: w / total for e, w in weights.items()}
        self.supplied = {e: mass * q for e, q in fractions.items()}
        for e, q in fractions.items():
            if definition["basis"] == "mass_ratio":
                fraction = ratio_float(q, f"固定原料中 {e} 的质量分数")
                grams = ratio_float(self.supplied[e], f"固定原料中 {e} 的供给克数")
            else:
                fraction, grams = float(q), float(self.supplied[e])
            # The browser also uses this fraction to split an actual weighing of the stock.
            if (not fraction or not grams or
                    (fraction < float_info.min and abs(Fraction(fraction) / q - 1) > 1e-12) or
                    not isclose(definition["mass_g"] * fraction, grams, rel_tol=1e-12)):
                raise ValueError(f"固定原料中 {e} 的质量分数或供给克数超出计算精度，请调整原料配比或质量。")
        self.definition = {**definition, "wt_fractions": {e: float(q) for e, q in fractions.items()}}

    def _limits(self, basis, parts):
        weights = _weights(basis, parts)
        scales = {}
        for e, supplied in self.supplied.items():
            if not weights[e]:
                raise InfeasibleMass(f"基准配方中 {e} 的目标比例为 0，但固定原料已含该元素；请提高目标比例或更换原料。")
            scales[e] = supplied / weights[e]
        # scale * w[e] is the final elemental mass. Every stock constituent
        # gives a lower bound on scale; at the maximum bound no removal is needed.
        max_bound = max(scales.values())
        # Formula and mass-ratio declarations are exact, even across bases.
        # Only percentage inputs (including swept targets) need a roundoff tie.
        exact_bases = ("formula", "mass_ratio")
        both_exact = basis in exact_bases and self.definition["basis"] in exact_bases
        tolerance = 0 if both_exact else max_bound * _RATIO_ROUNDOFF
        limiting = {e for e, bound in scales.items() if max_bound - bound <= tolerance}
        return weights, max_bound, limiting

    def matches_ratios(self, basis, parts):
        _, _, limiting = self._limits(basis, parts)
        return len(limiting) == len(self.supplied)

    def weigh(self, basis, parts, cap):
        weights, max_bound, limiting = self._limits(basis, parts)
        outside = self.definition["policy"] == "outside"
        if outside and len(limiting) != len(self.supplied):
            others = '、'.join(e for e in self.supplied if e not in limiting)
            raise InfeasibleMass(f"基准配方与固定原料内的元素比例不匹配（{others}），无法只补原料以外的元素；"
                                 "请调整目标配比，或允许补加原料中已有元素的单质。")
        # Don't prescribe dust for co-limiting elements whose input ratios differ
        # only by conversion roundoff. Anchoring their combined mass conserves
        # stock + additions exactly; all other bounds lie strictly below this scale.
        scale = sum(self.supplied[e] for e in limiting) / sum(weights[e] for e in limiting)
        weight_total = sum(weights.values())
        # For minimum check the unrounded tightest constraint, before reconciling
        # ties. For outside, only the stock itself and outside additions are weighed.
        if (scale if outside else max_bound) * weight_total > cap:
            raise InfeasibleMass(f"按固定原料计算，基准样品总质量会超过 {cap:.0f} g，请减小固定原料质量或调整目标配比。")
        feeds = {}
        for e, w in weights.items():
            supplied = self.supplied.get(e, 0)
            add = 0 if e in limiting else scale * w - supplied
            if "mass_ratio" in (basis, self.definition["basis"]):
                add_g = ratio_float(add, f"基准配方中 {e} 的补料克数")
                grams = ratio_float(supplied + add, f"基准配方中 {e} 的称量克数")
            else:
                add_g, grams = float(add), float(supplied + add)
            if add and not add_g:
                raise InfeasibleMass(f"基准配方中 {e} 的补料克数低于计算精度，请调整目标配比或原料质量。")
            feeds[e] = {"mass_g": grams, "stock_g": float(supplied), "add_g": add_g}
        return float(scale * weight_total), feeds
