"""The same finite composition is needed for an estimator row, grouping and nearest neighbors."""
import pytest

from utils.scope import parse_scoped_formula


def test_normalized_features_reject_unrepresentable_counts_instead_of_feeding_nan_or_zero():
    huge = "9" * 309
    near_max = "1" + "0" * 308
    tiny = "0." + "0" * 324 + "1"
    for formula in (f"Ga{huge}In1", f"Ga{near_max}In{near_max}", f"Ga{near_max}Ga{near_max}In", f"Ga{tiny}In1",
                    f"Ga{near_max}In0.{'0' * 100}1"):
        with pytest.raises(ValueError):
            parse_scoped_formula(formula, allow_zero=True)
    assert parse_scoped_formula("Ga0.0InSn", allow_zero=True) == {"In": .5, "Sn": .5}
    assert parse_scoped_formula("GaIn2Ga") == {"Ga": .5, "In": .5}
