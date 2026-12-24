import matplotlib.pyplot as plt
import numpy as np
import pytest

import seismometer.plot.mpl._lines as undertest


class TestFindThresholds:
    def test_thresholds_increasing_labels(self):
        labels = [0.1, 0.3, 0.5, 0.7, 0.9]
        thresholds = [0.2, 0.6]
        expected_output = [0, 2]

        actual = undertest._find_thresholds(labels, thresholds)

        assert actual == expected_output

    def test_thresholds_decreasing_labels(self):
        labels = [0.9, 0.7, 0.5, 0.3, 0.1]
        thresholds = [0.2, 0.6]
        expected_output = [3, 1]

        actual = undertest._find_thresholds(labels, thresholds)

        assert actual == expected_output

    def test_thresholds_ascending_out_of_range(self):
        labels = [0.1, 0.3, 0.5, 0.7, 0.9]
        thresholds = [-0.1, 1.0]
        expected_output = [0, 4]

        actual = undertest._find_thresholds(labels, thresholds)

        assert actual == expected_output

    def test_thresholds_descending_out_of_range(self):
        labels = [0.9, 0.7, 0.5, 0.3, 0.1]
        thresholds = [-0.1, 1.0]
        expected_output = [4, 0]

        actual = undertest._find_thresholds(labels, thresholds)

        assert actual == expected_output


class TestRocRegionPlot:
    @staticmethod
    def region_vertices(n=10_000, **kwargs):
        x = np.linspace(0, 1, n)
        fig, axis = plt.subplots()
        try:
            undertest.roc_region_plot(axis, x, x**2, x, np.sqrt(x), **kwargs)
            return axis.patches[0].get_xy()
        finally:
            plt.close(fig)

    def test_large_region_is_bounded_by_default(self):
        vertices = self.region_vertices()

        # 2000 points per boundary plus the two corner points.
        assert len(vertices) == 2 * 2000 + 2

    @pytest.mark.parametrize("max_points", [None, 20_000])
    def test_small_or_unbounded_region_keeps_all_points(self, max_points):
        vertices = self.region_vertices(max_points=max_points)

        assert len(vertices) == 2 * 10_000 + 2

    def test_subsampled_region_keeps_curve_endpoints(self):
        vertices = self.region_vertices(max_points=50)

        lower, upper = vertices[:50], vertices[51:101]
        np.testing.assert_allclose(lower[[0, -1]], [[0, 0], [1, 1]])
        np.testing.assert_allclose(upper[[0, -1]], [[1, 1], [0, 0]])
