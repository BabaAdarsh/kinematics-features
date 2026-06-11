"""Interpretable reach features: smoothness, submovements, accuracy, timing.

Smoothness measures
-------------------
- **SPARC** (spectral arc length; Balasubramanian et al., 2015): a robust,
  amplitude- and duration-invariant smoothness metric computed from the
  arc length of the speed profile's Fourier magnitude spectrum. Smoother
  movements have SPARC closer to 0 from below (typical reaches ~ -1.4 to -1.7);
  jerky movements are more negative.
- **Normalized jerk**: the classic dimensionless jerk cost; larger = less smooth.

Submovements are counted as peaks in the speed profile — a higher count signals
fragmented, less-coordinated movement, as seen after stroke.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from .kinematics import speed_profile, path_length, _as_time, movement_onset_offset


def spectral_arc_length(traj, t, padlevel=4, fc=10.0, amp_th=0.05):
    """SPARC smoothness of a reach (Balasubramanian et al., 2015).

    Parameters
    ----------
    padlevel : int
        Zero-padding exponent for spectral resolution.
    fc : float
        Maximum cut-off frequency (Hz) for the adaptive spectral range.
    amp_th : float
        Normalized amplitude threshold defining the spectral arc's extent.

    Returns
    -------
    float
        SPARC value (<= 0; closer to 0 = smoother).
    """
    v = speed_profile(traj, t)
    if v.max() <= 0:
        return 0.0
    n = len(v)
    nfft = int(2 ** (np.ceil(np.log2(n)) + padlevel))
    spec = np.abs(np.fft.rfft(v, nfft))
    spec = spec / spec.max()
    freq = np.fft.rfftfreq(nfft, d=_dt(t, traj))

    # Adaptive cut-off: extend to fc but stop once amplitude stays below amp_th.
    inrange = freq <= fc
    f_sel = freq[inrange]
    s_sel = spec[inrange]
    above = np.where(s_sel >= amp_th)[0]
    if above.size:
        s_sel = s_sel[: above[-1] + 1]
        f_sel = f_sel[: above[-1] + 1]
    if len(s_sel) < 2:
        return 0.0

    df = f_sel[1] - f_sel[0]
    fnorm = f_sel / f_sel[-1]
    arc = np.sum(np.sqrt((np.diff(fnorm)) ** 2 + (np.diff(s_sel)) ** 2))
    return float(-arc)


def _dt(t, traj):
    tt = _as_time(t, traj)
    return float(np.mean(np.diff(tt)))


def normalized_jerk(traj, t):
    """Dimensionless normalized jerk (lower = smoother).

    Computes integrated squared jerk, normalized by movement duration and peak
    speed so it is comparable across reaches of different size/speed.
    """
    traj = np.asarray(traj, dtype=float)
    tt = _as_time(t, traj)
    dt = np.mean(np.diff(tt))
    vx = np.gradient(traj[:, 0], tt)
    vy = np.gradient(traj[:, 1], tt)
    ax = np.gradient(vx, tt)
    ay = np.gradient(vy, tt)
    jx = np.gradient(ax, tt)
    jy = np.gradient(ay, tt)
    jerk2 = jx ** 2 + jy ** 2
    duration = tt[-1] - tt[0]
    peak_speed = np.hypot(vx, vy).max()
    if peak_speed <= 0 or duration <= 0:
        return 0.0
    integral = np.sum(jerk2) * dt
    # Standard normalization: (duration^5 / peak_speed^2) * integral, sqrt.
    return float(np.sqrt(0.5 * integral * duration ** 5 / peak_speed ** 2))


def number_of_submovements(traj, t, prominence_frac=0.10):
    """Count submovements as prominent peaks in the speed profile.

    A single, well-coordinated reach has one speed peak; fragmented movements
    have several. Peak prominence is set as a fraction of peak speed.
    """
    v = speed_profile(traj, t)
    if v.max() <= 0:
        return 0
    peaks, _ = find_peaks(v, prominence=prominence_frac * v.max())
    return int(max(1, len(peaks)))


def endpoint_error(traj, target, start=None):
    """Distance from the movement endpoint to the target.

    If `start` is given, also interpretable relative to reach amplitude by the
    caller. Returns a non-negative scalar in position units.
    """
    traj = np.asarray(traj, dtype=float)
    target = np.asarray(target, dtype=float)
    return float(np.hypot(*(traj[-1] - target)))


def reaction_time(t, go_time, traj, speed_frac=0.05):
    """Time from a go cue to movement onset (fraction-of-peak-speed threshold)."""
    tt = _as_time(t, traj)
    on, _ = movement_onset_offset(traj, tt, speed_frac=speed_frac)
    return float(tt[on] - go_time)


def reach_features(traj, t, target=None, go_time=None, trim=True):
    """Compute the standard feature set for one reach as a dict.

    If `trim` is True the reach is cropped to its movement onset/offset before
    smoothness and submovement measures are computed (recommended).
    """
    traj = np.asarray(traj, dtype=float)
    tt = _as_time(t, traj)
    if trim:
        on, off = movement_onset_offset(traj, tt)
        seg, segt = traj[on:off + 1], tt[on:off + 1]
    else:
        seg, segt = traj, tt

    v = speed_profile(seg, segt)
    feats = {
        "duration_s": float(segt[-1] - segt[0]),
        "path_length": path_length(seg),
        "peak_speed": float(v.max()),
        "smoothness_sparc": spectral_arc_length(seg, segt),
        "normalized_jerk": normalized_jerk(seg, segt),
        "n_submovements": number_of_submovements(seg, segt),
    }
    # Path straightness: ratio of straight-line to actual path (1 = perfectly straight).
    straight = np.hypot(*(seg[-1] - seg[0]))
    feats["straightness"] = float(straight / feats["path_length"]) if feats["path_length"] > 0 else 0.0
    if target is not None:
        feats["endpoint_error"] = endpoint_error(seg, target)
    if go_time is not None:
        feats["reaction_time_s"] = reaction_time(tt, go_time, traj)
    return feats
