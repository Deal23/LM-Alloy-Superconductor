"""Composition scope shared with LM-based-SC's frozen modeling dataset."""
import math
import re
from fractions import Fraction
from sys import float_info

from .data_preprocessor import calculate_atomic_ratio
from .recipe_masses import MOLAR_MASS

ELEMENTS = frozenset((
    "Ag Al Am As Au B Ba Be Bi Br C Ca Cd Ce Cl Co Cr Cs Cu Dy Er Eu F Fe Ga Gd Ge "
    "Hf Hg Ho I In Ir K La Li Lu Mg Mn Mo N Na Nb Nd Ni Np Os P Pa Pb Pd Pr Pt Pu "
    "Rb Re Rh Ru S Sb Sc Se Si Sm Sn Sr Ta Tb Tc Te Th Ti Tl Tm U V W Y Yb Zn Zr"
).split())
NONMETALS = frozenset("B C N F Si P S Cl Ge As Se Br Sb Te I".split())
METALS = ELEMENTS - NONMETALS
TOKEN = re.compile(r"([A-Z][a-z]?)([0-9]+(?:\.[0-9]+)?)?")
ALL_ELEMENTS = frozenset((
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split())


def _check_element(element, unrestricted):
    if not unrestricted and element in {"O", "H"}:
        raise ValueError("当前体系不包含 O 或 H")
    if element not in (ALL_ELEMENTS if unrestricted else ELEMENTS):
        raise ValueError(f"未知元素符号：{element}" if unrestricted else f"元素 {element} 不在当前 81 元素建模范围内")


def _require_metal(elements, unrestricted):
    if not unrestricted and not METALS.intersection(elements):
        raise ValueError("当前体系至少需要包含一种金属元素")


def parse_scoped_formula(formula, allow_zero=False, unrestricted=False):
    text = str(formula).strip()
    amounts = {}
    pos = 0
    for match in TOKEN.finditer(text):
        if match.start() != pos:
            raise ValueError("化学式格式无效，请使用元素符号和正数配比")
        element, number = match.groups()
        _check_element(element, unrestricted)
        value = float(number) if number else 1.0
        if value == 0 and allow_zero and not re.search(r"[1-9]", number):
            pos = match.end()
            continue
        if not math.isfinite(value) or value <= 0:
            raise ValueError("元素配比须为可表示的正数，请同比缩放或检查下标")
        amounts[element] = amounts.get(element, 0.0) + value
        pos = match.end()
    if not amounts or pos != len(text):
        raise ValueError("化学式格式无效，请使用元素符号和正数配比")
    _require_metal(amounts, unrestricted)
    total = sum(amounts.values())
    if not math.isfinite(total):
        raise ValueError("配比总和超出可表示范围，请同比缩小各元素下标")
    fractions = {element: value / total for element, value in amounts.items()}
    if any(f == 0 for f in fractions.values()):
        raise ValueError("有非零元素的原子分数超出可表示范围，请检查配比")
    return fractions


_RATIO_PUNCTUATION = str.maketrans({"：": ":", "＝": "=", "／": "/", "，": ",", "、": ",", "；": ",", ";": ","})
_RATIO_NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def parse_scoped_mass_ratio(text, *, unrestricted=False):
    """Convert explicit mass parts (Ga:In=3:1 or Ga:3, In:1) to model atomic fractions."""
    if len(text) > 256:
        raise ValueError("质量比过长，请使用不超过 256 个字符的配方。")
    text = text.translate(_RATIO_PUNCTUATION)
    if "=" in text:
        left, _, right = text.partition("=")
        elements, values = re.split(r"[:/]", left), re.split(r"[:/]", right)
        if len(elements) != len(values):
            raise ValueError("元素和质量份数须一一对应，例如 Ga:In=3:1。")
        pairs = zip(elements, values)
    else:
        pairs = (part.split(":") for part in text.split(","))

    weights = {}
    for pair in pairs:
        if len(pair) != 2 or not re.fullmatch(r"[A-Z][a-z]?", pair[0].strip()):
            raise ValueError("质量比请写成 Ga:In=3:1 或 Ga:3, In:1。")
        element, number = (part.strip() for part in pair)
        _check_element(element, unrestricted)
        if element in weights:
            raise ValueError(f"质量比中元素 {element} 重复。")
        if not _RATIO_NUMBER.fullmatch(number) or not 0 < float(number) < math.inf:
            raise ValueError(f"{element} 的质量份数须为大于 0 的有限数值，不带单位；请检查数值或同比缩放。")
        weights[element] = Fraction(number)
    if len(weights) < 2:
        raise ValueError("质量比至少需要两种不同元素；预测单质请直接填写元素符号。")
    _require_metal(weights, unrestricted)

    # Keep decimal parts exact until normalization: neither a very small common scale
    # nor the sum of large parts should change the predicted composition.
    masses = {e: Fraction(str(MOLAR_MASS[e])) for e in weights}
    exact = calculate_atomic_ratio(weights, masses)
    fractions = {e: float(x) for e, x in exact.items()}
    for e, x in fractions.items():
        if x < float_info.min and abs(Fraction(x) / exact[e] - 1) > 1e-14:
            raise ValueError(f"{e} 换算后的原子分数低于计算精度，请检查相对质量比。")
    return fractions
