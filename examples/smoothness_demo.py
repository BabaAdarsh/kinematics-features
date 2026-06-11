"""Demo: contrast a smooth reach with a fragmented one and show the features.

Generates a minimum-jerk reach and a wobbly multi-submovement reach, computes
the feature set for each, and plots trajectories + speed profiles annotated with
SPARC smoothness and submovement count. Saves figures/smoothness.png.

Run:  python examples/smoothness_demo.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt

from kinefeat import reach_features, speed_profile


def min_jerk(start, end, T=0.6, n=160):
    t = np.linspace(0, T, n)
    tau = t / T
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    traj = np.asarray(start, float) + np.outer(s, (np.asarray(end, float) - np.asarray(start, float)))
    return traj, t


smooth, ts = min_jerk([0, 0], [0, 10])
rough, tr = min_jerk([0, 0], [0, 10])
rough = rough + 0.4 * np.outer(np.sin(2 * np.pi * 5 * tr / tr[-1]), np.array([1.0, 0.0]))

fs_s = reach_features(smooth, ts, target=[0, 10])
fs_r = reach_features(rough, tr, target=[0, 10])

fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.4))

ax[0].plot(smooth[:, 0], smooth[:, 1], color="#0e6e6b", lw=2.4, label="smooth")
ax[0].plot(rough[:, 0], rough[:, 1], color="#d08b1f", lw=2.0, label="fragmented")
ax[0].scatter([0], [10], color="#9b2d8f", zorder=5, label="target")
ax[0].set_aspect("equal"); ax[0].set_title("Reach paths"); ax[0].legend(frameon=False)
ax[0].set_xlabel("x"); ax[0].set_ylabel("y")

ax[1].plot(ts, speed_profile(smooth, ts), color="#0e6e6b", lw=2.4)
ax[1].plot(tr, speed_profile(rough, tr), color="#d08b1f", lw=2.0)
ax[1].set_title("Speed profiles"); ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("speed")
txt = (f"smooth:      SPARC={fs_s['smoothness_sparc']:.2f}, submovements={fs_s['n_submovements']}, "
       f"straightness={fs_s['straightness']:.2f}\n"
       f"fragmented:  SPARC={fs_r['smoothness_sparc']:.2f}, submovements={fs_r['n_submovements']}, "
       f"straightness={fs_r['straightness']:.2f}")
fig.text(0.5, 0.005, txt, ha="center", fontsize=8, family="monospace", color="#1d2b35")

fig.tight_layout(rect=[0, 0.06, 1, 1])
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/smoothness.png", dpi=140)
print(txt)
print("saved figures/smoothness.png")
