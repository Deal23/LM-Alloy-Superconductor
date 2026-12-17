import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lmsc.analysis import alloy_screening


def test_screening_table_role_is_not_inferred_from_filename(tmp_path):
    binary, ternary = tmp_path / 'pairs.csv', tmp_path / 'triples.csv'
    for path, label in ((binary, 'In-Sn'), (ternary, 'In-Nb-Sn')):
        pd.DataFrame({'calculated': ['yes'], 'Predicted_Tc': [4.0],
                      'elements': [label], 'Elements': [label.replace('-', '')]}).to_csv(path, index=False)
    rows = alloy_screening.prepare_compositions(alloy_screening.load_data(binary, 2),
                                                alloy_screening.load_data(ternary, 3))
    assert rows['type'].tolist() == ['2-Alloy', '3-Alloy']
    assert rows['elements_label'].tolist() == ['In-Sn', 'In-Nb-Sn']


def test_constant_tc_and_zero_binary_baseline_are_not_density_or_gain_estimates():
    fig, (density, gain) = plt.subplots(1, 2)
    try:
        alloy_screening.plot_kde(density, np.array([0., 0.]), 'blue', '2-Alloy')
        assert list(density.lines[0].get_xdata()) == [0., 0.]
        binary = pd.DataFrame({'elements_label': ['In-Sn'], 'Tc': [0.]})
        ternary = pd.DataFrame({'elements_label': ['In-Nb-Sn'], 'Tc': [3.]})
        alloy_screening.plot_binary_vs_ternary_pairs(gain, binary, ternary)
        assert not gain.collections
        assert 'positive binary baseline' in gain.texts[0].get_text()
    finally:
        plt.close(fig)
