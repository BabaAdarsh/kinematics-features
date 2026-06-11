"""Low-level kinematic helpers: speed, resampling, path length, onset/offset."""
from __future__ import annotations

import numpy as np


def _as_time(t, traj):
    """Return a time vector in seconds for a trajectory.

    `t` may be a 1-D array of timestamps or a scalar sampling rate (Hz).
    """
    n = len(traj)
    if np.isscalar(t):
        return np.arange(n) / float(t)
    t = np.asarray(t, dtype=float)
    if t.shape[0] != n:
        raise ValueError("time vector length must match trajectory length")
    return t


def speed_profile(traj, t):
    """Tangential speed at each sample (central differences).

    Returns an array of length N (same as the trajectory), in units of
    position-per-second.
    """
    traj = np.asarray(traj, dtype=float)
    t = _as_time(t, traj)
    vx = np.gradient(traj[:, 0], t)
    vy = np.gradient(traj[:, 1], t)
    return np.hypot(vx, vy)


def resample_uniform(traj, t, fs):
    """Resample a trajectory onto a uniform time grid at `fs` Hz.

    Returns (traj_uniform, t_uniform). Linear interpolation; robust to mildly
    non-uniform input timestamps (as produced by a browser animation loop).
    """
    traj = np.asarray(traj, dtype=float)
    t = _as_time(t, traj)
    t0, t1 = t[0], t[-1]
    n = max(2, int(round((t1 - t0) * fs)) + 1)
    tu = np.linspace(t0, t1, n)
    xu = np.interp(tu, t, traj[:, 0])
    yu = np.interp(tu, t, traj[:, 1])
    return np.column_stack([xu, yu]), tu


def path_length(traj):
    """Total path length travelled along the trajectory."""
    traj = np.asarray(traj, dtype=float)
    d = np.diff(traj, axis=0)
    return float(np.sum(np.hypot(d[:, 0], d[:, 1])))


def movement_onset_offset(traj, t, speed_frac=0.05):
    """Movement onset/offset by a fraction-of-peak-speed threshold.

    Onset is the first sample exceeding `speed_frac` x peak speed; offset is the
    last such sample. Returns (onset_idx, offset_idx). This is the standard way
    to trim the reach from the surrounding dwell.
    """
    v = speed_profile(traj, t)
    if v.max() <= 0:
        return 0, len(traj) - 1
    thr = speed_frac * v.max()
    above = np.where(v >= thr)[0]
    return int(above[0]), int(above[-1])
