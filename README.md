# kinematics-features

[![Tests](https://github.com/BabaAdarsh/kinematics-features/actions/workflows/tests.yml/badge.svg)](https://github.com/BabaAdarsh/kinematics-features/actions/workflows/tests.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Interpretable **kinematic features** for reaching movements — the movement-quality measures used in sensorimotor neuroscience and rehabilitation, extracted from 2-D trajectories. The design principle is interpretability: every feature is grounded in motor-control theory (minimum-jerk smoothness, submovement decomposition, principal-axis variability), not an opaque descriptor.

<p align="center">
  <img src="figures/smoothness.png" width="800" alt="Smooth vs fragmented reach: paths, speed profiles, and features">
</p>

## Features

| Group | Measures |
|---|---|
| **Timing & accuracy** | movement duration, reaction time, endpoint error, path length, path straightness |
| **Smoothness** | **SPARC** (spectral arc length; Balasubramanian et al., 2015) and normalized jerk |
| **Coordination** | submovement count (speed-profile peaks) |
| **Variability** | across-trial trajectory variability; principal-axis decomposition of endpoint scatter |

These are exactly the markers that distinguish healthy from impaired movement — a fragmented post-stroke reach shows lower (more negative) SPARC, more submovements, and reduced straightness, all of which this toolbox quantifies.

## Install

```bash
git clone https://github.com/BabaAdarsh/kinematics-features.git
cd kinematics-features
pip install -e .
```

Requires Python 3.9+, NumPy, SciPy. Matplotlib optional (examples).

## Quick start

```python
import numpy as np
from kinefeat import reach_features

# traj: (N, 2) positions; t: timestamps (s) or a sampling rate in Hz
feats = reach_features(traj, t, target=[0, 10], go_time=0.0)
# {'duration_s', 'path_length', 'peak_speed', 'smoothness_sparc',
#  'normalized_jerk', 'n_submovements', 'straightness',
#  'endpoint_error', 'reaction_time_s'}
```

### Trial-to-trial variability

```python
from kinefeat import trajectory_variability, principal_axis_variability

v = trajectory_variability(list_of_trajectories, list_of_times)   # mean spatial SD
sd_major, sd_minor, angle = principal_axis_variability(endpoints) # along vs across reach
```

## Example

```bash
python examples/smoothness_demo.py    # produces the figure above
```

## Tests

```bash
pip install pytest
pytest
```

12 tests verify bell-shaped speed for minimum-jerk reaches, correct path length and onset/offset trimming, that SPARC and normalized jerk both rank a smooth reach above a wobbly one, submovement counts, endpoint error, and that variability tracks injected noise.

## Works with the rest of the toolkit

`kinematics-features` consumes trajectories collected by [reach-task](https://github.com/BabaAdarsh/reach-task) and complements [emg-pipeline](https://github.com/BabaAdarsh/emg-pipeline) — together they cover behaviour, physiology, and movement quality, the basis for interpretable movement biomarkers.

## License

MIT © Adarsh Kumar. See [LICENSE](LICENSE).
