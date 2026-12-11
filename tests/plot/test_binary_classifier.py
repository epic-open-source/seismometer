import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import seismometer.plot.mpl.binary_classifier as undertest
from seismometer.data.performance import calculate_bin_stats


@pytest.fixture
def stats():
    rng = np.random.default_rng(42)
    return calculate_bin_stats(pd.Series(rng.integers(0, 2, 200)), pd.Series(rng.random(200)))


def line_x_range(axis):
    xs = np.concatenate([line.get_xdata() for line in axis.lines])
    return xs.min(), xs.max()


def band_x_range(axis):
    xs = np.concatenate([path.vertices[:, 0] for band in axis.collections for path in band.get_paths()])
    return xs.min(), xs.max()


class TestConfidenceBands:
    def test_performance_metrics_bands_use_the_line_thresholds(self, stats):
        fig, axis = plt.subplots()

        undertest.performance_metrics(stats, conf=0.95, axis=axis)
        (line_min, line_max), (band_min, band_max) = line_x_range(axis), band_x_range(axis)
        plt.close(fig)

        assert len(axis.collections) == 3
        assert line_min <= band_min and band_max <= line_max

    def test_metric_vs_threshold_band_uses_the_line_thresholds(self, stats):
        fig, axis = plt.subplots()

        undertest.metric_vs_threshold(stats, "Sensitivity", conf=0.95, axis=axis)
        (line_min, line_max), (band_min, band_max) = line_x_range(axis), band_x_range(axis)
        plt.close(fig)

        assert len(axis.collections) == 1
        assert line_min <= band_min and band_max <= line_max
