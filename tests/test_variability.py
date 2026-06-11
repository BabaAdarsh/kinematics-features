import numpy as np
import pytest

from kinefeat import trajectory_variability, principal_axis_variability


def min_jerk(start, end, T=0.6, n=100):
    t = np.linspace(0, T, n)
    tau = t / T
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    traj = np.asarray(start, float) + np.outer(s, (np.asarray(end, float) - np.asarray(start, float)))
    return traj, t


def test_variability_increases_with_noise():
    rng = np.random.default_rng(0)
    base, t = min_jerk([0, 0], [0, 10])
    low, high, times = [], [], []
    for _ in range(15):
        low.append(base + rng.normal(0, 0.1, base.shape))
        high.append(base + rng.normal(0, 0.5, base.shape))
        times.append(t)
    v_low = trajectory_variability(low, times)
    v_high = trajectory_variability(high, times)
    assert v_high > v_low > 0


def test_variability_zero_for_single_trial():
    base, t = min_jerk([0, 0], [0, 10])
    assert trajectory_variability([base], [t]) == 0.0


def test_principal_axis_recovers_elongated_cloud():
    rng = np.random.default_rng(1)
    # Endpoints spread mostly along x (major axis ~ 0 deg).
    pts = np.column_stack([rng.normal(0, 2.0, 200), rng.normal(0, 0.3, 200)])
    sd_major, sd_minor, angle = principal_axis_variability(pts)
    assert sd_major > sd_minor
    assert abs((angle + 180) % 180) < 15 or abs(((angle + 180) % 180) - 180) < 15
