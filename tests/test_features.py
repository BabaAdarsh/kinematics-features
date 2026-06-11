import numpy as np
import pytest

from kinefeat import (
    spectral_arc_length, normalized_jerk, number_of_submovements,
    endpoint_error, reach_features,
)


def min_jerk(start, end, T, n=160):
    t = np.linspace(0, T, n)
    tau = t / T
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    traj = np.asarray(start) + np.outer(s, (np.asarray(end) - np.asarray(start)))
    return traj, t


def jerky(start, end, T, n=160, wobble=0.3, k=6):
    """A reach with superimposed wobble -> multiple submovements, less smooth."""
    traj, t = min_jerk(start, end, T, n)
    perp = np.array([1.0, 0.0])
    traj = traj + wobble * np.outer(np.sin(2 * np.pi * k * t / T), perp)
    return traj, t


def test_sparc_smoother_for_min_jerk_than_jerky():
    smooth, ts = min_jerk([0, 0], [0, 10], 0.6)
    rough, tr = jerky([0, 0], [0, 10], 0.6)
    s_smooth = spectral_arc_length(smooth, ts)
    s_rough = spectral_arc_length(rough, tr)
    assert s_smooth <= 0 and s_rough <= 0
    assert s_smooth > s_rough   # closer to 0 = smoother


def test_normalized_jerk_lower_for_smooth():
    smooth, ts = min_jerk([0, 0], [0, 10], 0.6)
    rough, tr = jerky([0, 0], [0, 10], 0.6)
    assert normalized_jerk(smooth, ts) < normalized_jerk(rough, tr)


def test_submovement_count():
    smooth, ts = min_jerk([0, 0], [0, 10], 0.6)
    rough, tr = jerky([0, 0], [0, 10], 0.6, k=5)
    assert number_of_submovements(smooth, ts) == 1
    assert number_of_submovements(rough, tr) >= 2


def test_endpoint_error():
    traj, t = min_jerk([0, 0], [0, 10], 0.6)
    assert endpoint_error(traj, [0, 10]) == pytest.approx(0.0, abs=1e-6)
    assert endpoint_error(traj, [3, 14]) == pytest.approx(5.0, abs=1e-6)


def test_reach_features_bundle_and_straightness():
    traj, t = min_jerk([0, 0], [0, 10], 0.6)
    f = reach_features(traj, t, target=[0, 10], go_time=0.0)
    assert set(["duration_s", "smoothness_sparc", "n_submovements",
                "straightness", "endpoint_error"]).issubset(f)
    assert f["straightness"] == pytest.approx(1.0, abs=1e-2)   # straight reach
    assert f["n_submovements"] == 1
