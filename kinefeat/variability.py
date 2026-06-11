"""Trial-to-trial movement variability.

Variability is itself a behavioural marker: motor noise, exploration, and
learning all leave signatures in how much reaches differ from trial to trial.
These functions summarise a *set* of reaches to the same target.
"""
from __future__ import annotations

import numpy as np

from .kinematics import resample_uniform, _as_time


def _stack_resampled(trajectories, times, n=100):
    """Resample each trajectory to n points over its own duration and stack.

    Returns an array of shape (n_trials, n, 2).
    """
    out = []
    for traj, t in zip(trajectories, times):
        traj = np.asarray(traj, dtype=float)
        tt = _as_time(t, traj)
        # Resample to a fixed number of samples by normalized time.
        tn = np.linspace(tt[0], tt[-1], n)
        x = np.interp(tn, tt, traj[:, 0])
        y = np.interp(tn, tt, traj[:, 1])
        out.append(np.column_stack([x, y]))
    return np.stack(out, axis=0)


def trajectory_variability(trajectories, times, n=100):
    """Mean spatial standard deviation across trials, sample by sample.

    Each trajectory is time-normalized to `n` points; at each normalized time
    the across-trial standard deviation of position is computed, and the mean
    over the movement is returned (in position units). Higher = more variable.
    """
    if len(trajectories) < 2:
        return 0.0
    stack = _stack_resampled(trajectories, times, n)        # (trials, n, 2)
    # Std across trials at each time/point, then Euclidean magnitude, then mean.
    sd = stack.std(axis=0)                                   # (n, 2)
    pointwise = np.hypot(sd[:, 0], sd[:, 1])                 # (n,)
    return float(pointwise.mean())


def principal_axis_variability(endpoints):
    """Variability of reach endpoints decomposed onto principal axes.

    Returns (sd_major, sd_minor, angle_deg): standard deviations along the two
    principal axes of the endpoint cloud and the orientation of the major axis.
    Useful for separating variability along vs orthogonal to the reach direction.
    """
    pts = np.asarray(endpoints, dtype=float)
    if pts.shape[0] < 2:
        return 0.0, 0.0, 0.0
    centered = pts - pts.mean(axis=0)
    cov = np.cov(centered, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = np.clip(vals[order], 0, None)
    vecs = vecs[:, order]
    sd_major, sd_minor = np.sqrt(vals[0]), np.sqrt(vals[1])
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    return float(sd_major), float(sd_minor), float(angle)
