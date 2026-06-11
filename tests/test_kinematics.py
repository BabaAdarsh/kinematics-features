import numpy as np
import pytest

from kinefeat import speed_profile, resample_uniform, path_length, movement_onset_offset


def min_jerk(start, end, T, n=120):
    """Minimum-jerk trajectory from start to end over duration T."""
    t = np.linspace(0, T, n)
    tau = t / T
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    traj = start + np.outer(s, (np.asarray(end) - np.asarray(start)))
    return traj, t


def test_speed_profile_bell_shaped_for_min_jerk():
    traj, t = min_jerk([0, 0], [0, 10], 0.6)
    v = speed_profile(traj, t)
    # Peak speed near the middle; near-zero at the ends.
    assert v.argmax() == pytest.approx(len(v) // 2, abs=8)
    assert v[0] < 0.1 * v.max()
    assert v[-1] < 0.1 * v.max()


def test_path_length_straight_reach():
    traj, t = min_jerk([0, 0], [0, 10], 0.6)
    assert path_length(traj) == pytest.approx(10.0, rel=1e-3)


def test_resample_uniform_preserves_endpoints():
    traj, t = min_jerk([0, 0], [3, 4], 0.5)
    # Make timestamps slightly non-uniform.
    t = t + 0.001 * np.sin(np.arange(len(t)))
    ru, tu = resample_uniform(traj, t, fs=200)
    assert np.allclose(ru[0], traj[0], atol=1e-6)
    assert np.allclose(ru[-1], traj[-1], atol=1e-2)
    assert np.allclose(np.diff(tu), np.diff(tu)[0])   # uniform grid


def test_onset_offset_trims_dwell():
    # Dwell, then a reach, then dwell.
    traj, t = min_jerk([0, 0], [0, 10], 0.6, n=60)
    dwell = np.tile([0, 0], (20, 1))
    dwell_end = np.tile([0, 10], (20, 1))
    full = np.vstack([dwell, traj, dwell_end])
    tt = np.arange(len(full)) / 100.0
    on, off = movement_onset_offset(full, tt)
    assert on >= 18 and on <= 30
    assert off >= 70 and off <= 82
