"""
kinefeat — interpretable kinematic features for reaching movements.

Extracts the movement-quality measures used in sensorimotor neuroscience and
rehabilitation from 2-D reach trajectories: timing, accuracy, smoothness
(spectral arc length and normalized jerk), submovement count, and trial-to-trial
variability. The emphasis is on features that are *interpretable* and grounded in
motor-control theory, not opaque descriptors.

Input convention
----------------
A trajectory is an (N, 2) array of x, y positions plus a matching time vector
(seconds) or a constant sampling rate. Helpers tolerate small gaps and resample
to a uniform grid where needed.

Quick start
-----------
>>> import numpy as np
>>> from kinefeat import reach_features
>>> # minimum-jerk-like reach from (0,0) to (0,10) over 0.6 s
>>> t = np.linspace(0, 0.6, 120)
>>> s = 10 * (10*(t/0.6)**3 - 15*(t/0.6)**4 + 6*(t/0.6)**5)
>>> traj = np.column_stack([np.zeros_like(s), s])
>>> feats = reach_features(traj, t)
>>> round(feats["smoothness_sparc"], 2) <= -1.0   # smooth reaches have SPARC near -1.5
True
"""

from .kinematics import (
    speed_profile,
    resample_uniform,
    path_length,
    movement_onset_offset,
)
from .features import (
    spectral_arc_length,
    normalized_jerk,
    number_of_submovements,
    endpoint_error,
    reaction_time,
    reach_features,
)
from .variability import trajectory_variability, principal_axis_variability

__all__ = [
    "speed_profile",
    "resample_uniform",
    "path_length",
    "movement_onset_offset",
    "spectral_arc_length",
    "normalized_jerk",
    "number_of_submovements",
    "endpoint_error",
    "reaction_time",
    "reach_features",
    "trajectory_variability",
    "principal_axis_variability",
]

__version__ = "0.1.0"
